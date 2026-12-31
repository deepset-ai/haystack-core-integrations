import asyncio
import io
import json
import os
import select
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from haystack.components.agents import Agent
from haystack.components.agents.state import replace_values
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.core.pipeline import Pipeline
from haystack.dataclasses import ChatMessage
from haystack.tools.errors import ToolInvocationError
from haystack.tools.from_function import tool
from mcp import types

from haystack_integrations.tools.mcp import (
    MCPTool,
    MCPToolNotFoundError,
    MCPToolset,
    SSEServerInfo,
    StdioServerInfo,
    StreamableHttpServerInfo,
)
from haystack_integrations.tools.mcp.mcp_tool import (
    AsyncExecutor,
    MCPClient,
    MCPConnectionError,
    MCPInvocationError,
    StdioClient,
    _extract_first_text_element,
    _MCPClientSessionManager,
)

from .mcp_memory_transport import InMemoryServerInfo
from .mcp_servers_fixtures import calculator_mcp, echo_mcp, image_mcp, state_calculator_mcp


@tool
def simple_haystack_tool(name: str) -> str:
    """A simple Haystack tool for comparison."""
    return f"Hello, {name}!"


def _tools_page(*names: str, next_cursor: str | None = None) -> types.ListToolsResult:
    tools = [{"name": name, "inputSchema": {"type": "object"}} for name in names]
    return types.ListToolsResult.model_validate({"tools": tools, "nextCursor": next_cursor})


def _process_exited(pid: int, timeout: float = 5.0) -> bool:
    """Polls until no process with `pid` exists, or `timeout` seconds pass."""
    deadline = time.monotonic() + timeout
    while True:
        # Signal 0 also succeeds for an unreaped zombie process.
        # Verify that the SDK has both terminated and reaped the subprocess.
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


# from https://modelcontextprotocol.io/specification/draft/server/tools#output-schema
EXAMPLE_MCP_TOOL_CALL_RESULT = {
    "content": [{"type": "text", "text": '{"temperature": 22.5, "conditions": "Partly cloudy", "humidity": 65}'}],
    "structuredContent": {"temperature": 22.5, "conditions": "Partly cloudy", "humidity": 65},
}


def test_extract_first_text_element():
    """Test that extract_first_text skips non-text blocks and parses the first text block."""
    tool_call_result = EXAMPLE_MCP_TOOL_CALL_RESULT
    tool_call_result["content"].insert(0, {"type": "image", "data": "ignored"})
    tool_call_result["content"].insert(1, {"type": "text", "text": '{"answer": 42}'})  # target
    tool_call_result = json.dumps(tool_call_result)

    extracted = _extract_first_text_element(tool_call_result)

    assert extracted == {"answer": 42}


def test_async_executor_run_raises_timeout_error():
    async def never() -> None:
        await asyncio.Event().wait()

    with pytest.raises(TimeoutError, match="timed out"):
        AsyncExecutor.get_instance().run(never(), timeout=0.01)


class TestMCPTool:
    """Tests for the MCPTool class using in-memory servers."""

    @pytest.fixture
    def mcp_add_tool(self, mcp_tool_cleanup):
        """Provides an MCPTool instance for the 'add' tool using the in-memory calculator server."""
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        # The MCPTool constructor will fetch the tool's schema from the in-memory server
        tool = MCPTool(name="add", server_info=server_info, eager_connect=True)
        return mcp_tool_cleanup(tool)

    @pytest.fixture
    def mcp_echo_tool(self, mcp_tool_cleanup):
        """Provides an MCPTool instance for the 'echo' tool using the in-memory echo server."""
        server_info = InMemoryServerInfo(server=echo_mcp._mcp_server)
        tool = MCPTool(name="echo", server_info=server_info, eager_connect=True)
        return mcp_tool_cleanup(tool)

    @pytest.fixture
    def mcp_error_tool(self, mcp_tool_cleanup):
        """Provides an MCPTool instance for the 'divide_by_zero' tool for error testing."""
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        tool = MCPTool(name="divide_by_zero", server_info=server_info, eager_connect=True)
        return mcp_tool_cleanup(tool)

    # New tests using in-memory approach will be added below
    def test_mcp_tool_initialization(self, mcp_add_tool, mcp_echo_tool):
        """Test MCPTool initialization with in-memory servers."""
        # Test add tool initialization
        assert mcp_add_tool.name == "add"
        assert mcp_add_tool.description == "Add two integers."  # Fetched from server
        assert "a" in mcp_add_tool.parameters["properties"]
        assert mcp_add_tool.parameters["properties"]["a"]["type"] == "integer"
        assert "b" in mcp_add_tool.parameters["properties"]
        assert mcp_add_tool.parameters["properties"]["b"]["type"] == "integer"
        assert mcp_add_tool.parameters["required"] == ["a", "b"]
        assert isinstance(mcp_add_tool._server_info, InMemoryServerInfo)

        # Test echo tool initialization
        assert mcp_echo_tool.name == "echo"
        assert mcp_echo_tool.description == "Echo the input text."  # Fetched from server
        assert "text" in mcp_echo_tool.parameters["properties"]
        assert mcp_echo_tool.parameters["properties"]["text"]["type"] == "string"
        assert mcp_echo_tool.parameters["required"] == ["text"]
        assert isinstance(mcp_echo_tool._server_info, InMemoryServerInfo)

    def test_mcp_tool_invoke(self, mcp_add_tool, mcp_echo_tool):
        """Test invoking MCPTools connected to in-memory servers."""
        # Test add tool invocation
        add_result = mcp_add_tool.invoke(a=25, b=17)
        add_result = json.loads(add_result)
        assert add_result["content"][0]["text"] == "42"

        # Test echo tool invocation
        echo_result = mcp_echo_tool.invoke(text="Hello MCP!")
        echo_result = json.loads(echo_result)
        assert echo_result["content"][0]["text"] == "Hello MCP!"

    def test_mcp_tool_outputs_to_state_falls_back_to_full_response_for_non_text_content(self, mcp_tool_cleanup):
        """Test that non-text MCP content returns the full parsed response when state output is enabled."""
        server_info = InMemoryServerInfo(server=image_mcp._mcp_server)
        tool = MCPTool(
            name="image_tool",
            server_info=server_info,
            eager_connect=True,
            outputs_to_state={"image_payload": {}},
        )
        mcp_tool_cleanup(tool)

        result = tool.invoke()

        assert isinstance(result, dict)
        assert len(result["content"]) == 1
        assert result["content"][0]["type"] == "image"
        assert result["content"][0]["data"] == "ZmFrZQ=="
        assert result["content"][0]["mimeType"] == "image/png"
        assert result["isError"] is False

    def test_mcp_tool_outputs_to_state_returns_raw_text_when_text_is_not_json(self, mcp_tool_cleanup):
        """Test that plain text content is returned as-is when state output parsing cannot decode JSON."""
        server_info = InMemoryServerInfo(server=echo_mcp._mcp_server)
        tool = MCPTool(
            name="echo",
            server_info=server_info,
            eager_connect=True,
            outputs_to_state={"echo_payload": {}},
        )
        mcp_tool_cleanup(tool)

        result = tool.invoke(text="Hello MCP!")

        assert result == "Hello MCP!"

    def test_mcp_tool_error_handling(self, mcp_error_tool):
        """Test error handling with the in-memory server."""
        with pytest.raises(ToolInvocationError) as exc_info:
            mcp_error_tool.invoke(a=10)  # Invokes divide_by_zero

        # Check the actual error message content
        error_message = str(exc_info.value)
        # The first part of the message comes from ToolInvocationError's formatting
        assert "Failed to invoke Tool `divide_by_zero`" in error_message

    def test_mcp_tool_lazy_missing_tool_raises_with_available_tools(self, mcp_tool_cleanup):
        """Test that lazy warm-up surfaces missing-tool errors with the available tool names."""
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        tool = MCPTool(name="multiply", server_info=server_info, eager_connect=False)
        mcp_tool_cleanup(tool)

        mock_worker = MagicMock()
        mock_worker.tools.return_value = [
            SimpleNamespace(name="add"),
            SimpleNamespace(name="subtract"),
            SimpleNamespace(name="divide_by_zero"),
        ]

        with (
            patch("haystack_integrations.tools.mcp.mcp_tool._MCPClientSessionManager", return_value=mock_worker),
            pytest.raises(MCPToolNotFoundError) as exc_info,
        ):
            tool.warm_up()

        assert exc_info.value.tool_name == "multiply"
        assert set(exc_info.value.available_tools) == {"add", "subtract", "divide_by_zero"}

    def test_mcp_tool_lazy_no_tools_server_raises_tool_not_found(self, mcp_tool_cleanup):
        """Test that lazy warm-up fails cleanly when the server exposes no tools."""
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        tool = MCPTool(name="anything", server_info=server_info, eager_connect=False)
        mcp_tool_cleanup(tool)

        mock_worker = MagicMock()
        mock_worker.tools.return_value = []

        with (
            patch("haystack_integrations.tools.mcp.mcp_tool._MCPClientSessionManager", return_value=mock_worker),
            pytest.raises(MCPToolNotFoundError) as exc_info,
        ):
            tool.warm_up()

        assert str(exc_info.value) == "No tools available on server"
        assert exc_info.value.tool_name == "anything"
        assert exc_info.value.available_tools == []

    def test_mcp_tool_serde(self, mcp_tool_cleanup):
        """Test serialization and deserialization of MCPTool with in-memory server."""
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)

        tool = MCPTool(
            name="add", server_info=server_info, description="Addition tool for serde testing", eager_connect=True
        )
        # Register tool for cleanup
        mcp_tool_cleanup(tool)

        # Test serialization (to_dict)
        tool_dict = tool.to_dict()

        # Verify serialization format
        # MCP Tool does not preserve the parameters field, but recreates it from mcp server on re-initialization
        assert tool_dict == {
            "type": "haystack_integrations.tools.mcp.mcp_tool.MCPTool",
            "data": {
                "name": "add",
                "description": "Addition tool for serde testing",
                "server_info": server_info.to_dict(),
                "connection_timeout": 30,
                "invocation_timeout": 30,
                "eager_connect": True,
                "outputs_to_string": None,
                "inputs_from_state": None,
                "outputs_to_state": None,
            },
        }

        # Test deserialization (from_dict)
        new_tool = MCPTool.from_dict(tool_dict)
        mcp_tool_cleanup(new_tool)

        assert new_tool.to_dict() == tool_dict

        # Recreated parameters from mcp server on re-initialization
        assert new_tool.parameters is not None
        assert new_tool.parameters == tool.parameters

    def test_mcp_tool_state_mapping_parameters(self, mcp_tool_cleanup):
        """Test that MCPTool correctly initializes with state-mapping parameters."""
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)

        # Create tool with state-mapping parameters
        # Map state key "state_a" to tool parameter "a"
        tool = MCPTool(
            name="add",
            server_info=server_info,
            eager_connect=False,
            outputs_to_string={"source": "result", "handler": str},
            inputs_from_state={"state_a": "a"},
            outputs_to_state={"result": {"source": "output", "handler": str}},
        )
        mcp_tool_cleanup(tool)

        # Verify the parameters are stored correctly
        assert tool._outputs_to_string == {"source": "result", "handler": str}
        assert tool._inputs_from_state == {"state_a": "a"}
        assert tool._outputs_to_state == {"result": {"source": "output", "handler": str}}

        # Warm up the tool to trigger schema adjustment
        tool.warm_up()

        # Verify that "a" was removed from parameters since it's in inputs_from_state
        assert "a" not in tool.parameters["properties"]
        assert "a" not in tool.parameters.get("required", [])
        # Verify that "b" is still present (not removed)
        assert "b" in tool.parameters["properties"]
        assert "b" in tool.parameters["required"]

    def test_mcp_tool_eager_state_mapping_removes_inputs_from_schema(self, mcp_tool_cleanup):
        """Test that eager MCPTool initialization removes state-injected params from its public schema."""
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        tool = MCPTool(
            name="add",
            server_info=server_info,
            eager_connect=True,
            inputs_from_state={"state_a": "a"},
        )
        mcp_tool_cleanup(tool)

        assert "a" not in tool.parameters["properties"]
        assert "a" not in tool.parameters.get("required", [])
        assert "b" in tool.parameters["properties"]
        assert "b" in tool.parameters["required"]

    def test_mcp_tool_serde_with_state_mapping(self, mcp_tool_cleanup):
        """Test serialization and deserialization of MCPTool with state-mapping parameters and output handlers."""
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)

        # Create tool with state-mapping parameters
        # The 'add' tool has parameters 'a' and 'b', so we map to 'a'
        tool = MCPTool(
            name="add",
            server_info=server_info,
            eager_connect=False,
            outputs_to_string={"source": "result", "handler": str},
            inputs_from_state={"state_a": "a"},
            outputs_to_state={"result": {"source": "output", "handler": replace_values}},
        )
        mcp_tool_cleanup(tool)

        # Test serialization (to_dict); handlers are serialized by their qualified name
        tool_dict = tool.to_dict()

        # Verify state-mapping parameters are serialized
        assert tool_dict["data"]["outputs_to_string"] == {"source": "result", "handler": "builtins.str"}
        assert tool_dict["data"]["inputs_from_state"] == {"state_a": "a"}
        assert tool_dict["data"]["outputs_to_state"] == {
            "result": {"source": "output", "handler": "haystack.components.agents.state.state_utils.replace_values"}
        }

        # Test deserialization (from_dict)
        new_tool = MCPTool.from_dict(tool_dict)
        mcp_tool_cleanup(new_tool)

        # Verify state-mapping parameters are restored
        assert new_tool._outputs_to_string == {"source": "result", "handler": str}
        assert new_tool._inputs_from_state == {"state_a": "a"}
        assert new_tool._outputs_to_state == {"result": {"source": "output", "handler": replace_values}}

        # Serialization does not replace the handlers of the original tool
        assert tool._outputs_to_string["handler"] is str
        assert tool._outputs_to_state["result"]["handler"] is replace_values

    def test_mcp_tool_lazy_invalid_parameter_raises_on_warm_up(self, mcp_tool_cleanup):
        """Test that lazy MCPTool defers invalid inputs_from_state validation until warm_up()."""
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        tool = MCPTool(
            name="add",
            server_info=server_info,
            eager_connect=False,
            inputs_from_state={"state_key": "non_existent_param"},
        )
        mcp_tool_cleanup(tool)

        assert tool.parameters == {"type": "object", "properties": {}, "additionalProperties": True}

        with pytest.raises(ValueError, match="unknown parameter"):
            tool.warm_up()

    def test_mcp_tool_invoke_auto_warms_up_once(self, mcp_tool_cleanup):
        """Test that lazy MCPTool initializes on first invoke and reuses that connection."""
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        tool = MCPTool(name="add", server_info=server_info, eager_connect=False)
        mcp_tool_cleanup(tool)

        assert tool.parameters == {"type": "object", "properties": {}, "additionalProperties": True}

        with patch.object(tool, "_connect_and_initialize", wraps=tool._connect_and_initialize) as mock_connect:
            first_result = json.loads(tool.invoke(a=20, b=22))
            second_result = json.loads(tool.invoke(a=1, b=2))

        assert first_result["content"][0]["text"] == "42"
        assert second_result["content"][0]["text"] == "3"
        assert "a" in tool.parameters["properties"]
        assert "b" in tool.parameters["properties"]
        assert mock_connect.call_count == 1

    @pytest.mark.parametrize("eager_connect", [False, True])
    @pytest.mark.parametrize(
        ("description", "expected"),
        [(None, "Add two integers."), ("Custom add description.", "Custom add description.")],
    )
    def test_mcp_tool_description_after_warm_up(self, eager_connect, description, expected, mcp_tool_cleanup):
        """Test that the server description is used after warm_up() unless a custom one is given."""
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        tool = MCPTool(name="add", server_info=server_info, description=description, eager_connect=eager_connect)
        mcp_tool_cleanup(tool)

        tool.warm_up()

        assert tool.tool_spec["description"] == expected

    @pytest.mark.parametrize("eager_connect", [False, True])
    def test_mcp_tool_reopens_after_close(self, eager_connect, mcp_calculator_server, mcp_tool_cleanup):
        port = mcp_calculator_server("sse")
        server_info = SSEServerInfo(url=f"http://127.0.0.1:{port}/sse", max_retries=0)
        tool = mcp_tool_cleanup(MCPTool(name="add", server_info=server_info, eager_connect=eager_connect))

        tool.warm_up()
        assert json.loads(tool.invoke(a=2, b=3))["content"][0]["text"] == "5"

        tool.close()

        tool.warm_up()
        assert json.loads(tool.invoke(a=2, b=3))["content"][0]["text"] == "5"

    @pytest.mark.asyncio
    async def test_mcp_tool_ainvoke_matches_invoke_with_outputs_to_state(self, mcp_tool_cleanup):
        """Test that sync and async invocation paths return the same parsed state output."""
        server_info = InMemoryServerInfo(server=state_calculator_mcp._mcp_server)
        tool = MCPTool(
            name="state_add",
            server_info=server_info,
            eager_connect=True,
            outputs_to_state={"result": {"source": "result"}},
        )
        mcp_tool_cleanup(tool)

        sync_result = tool.invoke(a=20, b=22)
        async_result = await tool.ainvoke(a=20, b=22)

        assert sync_result == {"result": 42}
        assert async_result == sync_result

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "fileno_side_effect,fileno_return_value,notebook_environment",
        [
            (io.UnsupportedOperation("fileno"), None, True),
            (None, 2, False),
        ],
    )
    async def test_stdio_client_stderr_handling(self, fileno_side_effect, fileno_return_value, notebook_environment):
        """Test that StdioClient uses sys.stderr in terminals and falls back to a file in notebooks."""
        client = StdioClient(command="echo", args=["hello"])

        mock_stderr = MagicMock()
        mock_stderr.fileno.side_effect = fileno_side_effect
        mock_stderr.fileno.return_value = fileno_return_value

        with (
            patch.object(client, "exit_stack") as mock_stack,
            patch("haystack_integrations.tools.mcp.mcp_tool.stdio_client") as mock_stdio_client,
            patch("haystack_integrations.tools.mcp.mcp_tool.sys") as mock_sys,
            patch.object(client, "_initialize_session_with_transport", new_callable=AsyncMock) as mock_init,
        ):
            mock_sys.stderr = mock_stderr
            mock_stack.enter_async_context = AsyncMock(return_value=(MagicMock(), MagicMock()))
            mock_init.return_value = []

            await client.connect()

            _, kwargs = mock_stdio_client.call_args
            errlog = kwargs["errlog"]
            if notebook_environment:
                assert errlog is not mock_stderr
                assert hasattr(errlog, "write")
            else:
                assert errlog is mock_stderr

    @pytest.mark.asyncio
    async def test_mcp_client_aclose_clears_references_even_when_cleanup_fails(self, caplog):
        """Test that client cleanup always clears connection state, even if exit_stack cleanup raises."""
        client = StdioClient(command="echo")
        client.session = MagicMock()
        client.stdio = MagicMock()
        client.write = MagicMock()
        client.exit_stack = MagicMock()
        client.exit_stack.aclose = AsyncMock(side_effect=RuntimeError("cleanup failed"))

        with caplog.at_level("WARNING"):
            await client.aclose()

        assert any("Error during MCP client cleanup: cleanup failed" in record.message for record in caplog.records)
        assert client.session is None
        assert client.stdio is None
        assert client.write is None

    @pytest.mark.asyncio
    async def test_initialize_session_wraps_errors_as_connection_error(self):
        client = StdioClient(command="echo")

        with patch.object(client.exit_stack, "enter_async_context", new_callable=AsyncMock) as mock_enter:
            mock_enter.side_effect = RuntimeError("boom")
            with pytest.raises(MCPConnectionError, match="Failed to connect to ctx"):
                await client._initialize_session_with_transport((MagicMock(), MagicMock()), "ctx")

    @pytest.mark.asyncio
    async def test_initialize_session_follows_next_cursor_across_pages(self):
        session = AsyncMock()
        session.__aenter__.return_value = session
        session.list_tools.side_effect = [
            _tools_page("add", next_cursor="page-2"),
            _tools_page("subtract", next_cursor="page-3"),
            _tools_page("echo"),
        ]
        client = StdioClient(command="echo")

        with patch("haystack_integrations.tools.mcp.mcp_tool.ClientSession", return_value=session):
            tools = await client._initialize_session_with_transport((MagicMock(), MagicMock()), "ctx")

        assert [tool.name for tool in tools] == ["add", "subtract", "echo"]
        assert [call.kwargs["params"].cursor for call in session.list_tools.call_args_list[1:]] == ["page-2", "page-3"]

    @pytest.mark.asyncio
    async def test_initialize_session_stops_at_the_tool_list_page_cap(self):
        session = AsyncMock()
        session.__aenter__.return_value = session
        session.list_tools.side_effect = [
            _tools_page("add", next_cursor="page-2"),
            _tools_page("subtract", next_cursor="page-3"),
            _tools_page("echo"),
        ]
        client = StdioClient(command="echo")

        with (
            patch("haystack_integrations.tools.mcp.mcp_tool.ClientSession", return_value=session),
            patch("haystack_integrations.tools.mcp.mcp_tool._MAX_TOOL_LIST_PAGES", 2),
        ):
            tools = await client._initialize_session_with_transport((MagicMock(), MagicMock()), "ctx")

        assert [tool.name for tool in tools] == ["add", "subtract"]
        assert session.list_tools.call_count == 2

    def test_mcp_tool_eager_connect_surfaces_exception_group_inner_message(self):
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        err = ExceptionGroup("outer", [RuntimeError("inner details")])

        with patch(
            "haystack_integrations.tools.mcp.mcp_tool._MCPClientSessionManager",
            side_effect=err,
        ):
            with pytest.raises(MCPConnectionError, match="inner details"):
                MCPTool(name="add", server_info=server_info, eager_connect=True)

    @pytest.mark.asyncio
    async def test_mcp_tool_ainvoke_raises_timeout_error(self, mcp_tool_cleanup):
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        tool = MCPTool(name="add", server_info=server_info, eager_connect=True)
        mcp_tool_cleanup(tool)

        async def hanging(*_args, **_kwargs):
            await asyncio.Event().wait()

        tool._client.call_tool = hanging
        tool._invocation_timeout = 0.01

        with pytest.raises(TimeoutError, match="timed out"):
            await tool.ainvoke(a=1, b=2)

    @pytest.mark.asyncio
    async def test_mcp_tool_ainvoke_wraps_unexpected_errors(self, mcp_tool_cleanup):
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        tool = MCPTool(name="add", server_info=server_info, eager_connect=True)
        mcp_tool_cleanup(tool)

        async def crash(*_args, **_kwargs):
            message = "kaboom"
            raise RuntimeError(message)

        tool._client.call_tool = crash

        with pytest.raises(MCPInvocationError, match="kaboom"):
            await tool.ainvoke(a=1, b=2)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_async", [False, True])
    async def test_mcp_tool_invoke_passes_through_invocation_errors(self, mcp_tool_cleanup, use_async):
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        tool = MCPTool(name="add", server_info=server_info, eager_connect=True)
        mcp_tool_cleanup(tool)

        error = MCPInvocationError("Connection lost during tool call 'add'", "add")

        async def fail(*_args, **_kwargs):
            raise error

        tool._client.call_tool = fail

        with pytest.raises(MCPInvocationError) as exc_info:
            if use_async:
                await tool.ainvoke(a=1, b=2)
            else:
                tool._invoke_tool(a=1, b=2)

        assert exc_info.value is error

    def test_mcp_tool_close_swallows_worker_stop_exceptions(self, mcp_tool_cleanup):
        server_info = InMemoryServerInfo(server=calculator_mcp._mcp_server)
        tool = MCPTool(name="add", server_info=server_info, eager_connect=True)
        mcp_tool_cleanup(tool)

        # Preserve the real worker for cleanup after the simulated failure.
        worker = tool._worker
        assert worker is not None

        try:
            with patch.object(worker, "stop", side_effect=RuntimeError("stop failed")) as mocked_stop:
                tool.close()
                mocked_stop.assert_called_once_with()

            assert tool._worker is None
        finally:
            # Stop the original worker after the simulated failure.
            worker.stop()
        assert worker._worker_future.done(), "Background worker was not terminated"

    def test_session_manager_propagates_connect_failures(self):
        class BrokenClient(MCPClient):
            async def connect(self):
                message = "broken"
                raise RuntimeError(message)

        client = BrokenClient()

        with pytest.raises(RuntimeError, match="broken"):
            _MCPClientSessionManager(client, timeout=5.0)

    def test_session_manager_cleans_up_worker_after_connection_timeout(self):
        class HangingClient(MCPClient):
            def __init__(self):
                super().__init__()
                self.started = threading.Event()
                self.closed = threading.Event()
                self.release = asyncio.Event()
                self.connect_task = None
                self.cleanup_task = None

            async def connect(self):
                self.connect_task = asyncio.current_task()
                self.started.set()
                await self.release.wait()
                return []

            async def aclose(self):
                # Recorded before `closed` is set, so the test thread sees it once `closed.wait()` returns.
                self.cleanup_task = asyncio.current_task()
                self.closed.set()

        executor = AsyncExecutor.get_instance()
        client = HangingClient()

        try:
            with pytest.raises(TimeoutError):
                _MCPClientSessionManager(client, timeout=1.0)

            assert client.started.is_set()
            assert client.closed.wait(timeout=1), "Client cleanup was not performed after connection timeout"
            # The SDK's AnyIO cancel scopes must be exited in the task that entered them.
            assert client.connect_task is client.cleanup_task, "Client was closed in a different task than connected"
        finally:
            # Unblock the hanging connect so a failing run does not leave the worker behind.
            executor.get_loop().call_soon_threadsafe(client.release.set)
            client.closed.wait(timeout=5)

    @pytest.mark.integration
    @pytest.mark.skipif(os.name != "posix", reason="Checking whether a process exists with os.kill(pid, 0) needs POSIX")
    @pytest.mark.parametrize("component", ["tool", "toolset"])
    def test_connection_timeout_terminates_stdio_process(self, tmp_path, component):
        pid_file = tmp_path / "server.pid"
        release_file = tmp_path / "release"
        server_script = tmp_path / "hanging_server.py"

        # Reads the initialize request, records its PID, then never answers, until released or after 45 s.
        server_script.write_text(
            """
import json
import os
import sys
import time
from pathlib import Path

pid_file = Path(sys.argv[1])
release_file = Path(sys.argv[2])

request = json.loads(sys.stdin.readline())
assert request["method"] == "initialize"

pid_file.write_text(str(os.getpid()))

deadline = time.monotonic() + 45
while not release_file.exists() and time.monotonic() < deadline:
    time.sleep(0.05)
"""
        )

        server_info = StdioServerInfo(
            command=sys.executable, args=[str(server_script), str(pid_file), str(release_file)]
        )

        pid = None
        try:
            with pytest.raises(MCPConnectionError) as exc_info:
                if component == "tool":
                    MCPTool(name="add", server_info=server_info, connection_timeout=3, eager_connect=True)
                else:
                    MCPToolset(server_info=server_info, connection_timeout=3, eager_connect=True)

            assert isinstance(exc_info.value.__cause__, TimeoutError)
            assert pid_file.exists(), "Server did not receive the MCP initialization request"

            pid = int(pid_file.read_text())
            assert _process_exited(pid), f"STDIO server process {pid} survived connection timeout"
        finally:
            release_file.touch()
            if pid is not None:
                _process_exited(pid)

    @pytest.mark.integration
    @pytest.mark.parametrize("component", ["tool", "toolset"])
    @pytest.mark.parametrize("transport", ["sse", "streamable-http"])
    def test_connection_timeout_closes_http_transport(self, component, transport):
        initialization_received = threading.Event()
        client_disconnected = threading.Event()
        release = threading.Event()

        class HangingServer(BaseHTTPRequestHandler):
            """Accepts the MCP `initialize` request but never answers it."""

            protocol_version = "HTTP/1.1"

            def _wait_for_disconnect(self):
                # Holds the connection open and reports when the client closes it.
                while not release.is_set():
                    readable, _, _ = select.select([self.connection], [], [], 0.1)
                    if readable:
                        try:
                            data = self.connection.recv(4096)
                        except (ConnectionResetError, ConnectionAbortedError):
                            client_disconnected.set()
                            break
                        if not data:
                            client_disconnected.set()
                            break
                self.close_connection = True

            def do_GET(self):
                # SSE: open the event stream and advertise the endpoint for POSTs, then send nothing more.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"event: endpoint\ndata: /messages\n\n")
                self.wfile.flush()
                self._wait_for_disconnect()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                request = json.loads(self.rfile.read(length))
                if request.get("method") != "initialize":
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                initialization_received.set()
                if transport == "sse":
                    # Accept the POST; the response would arrive on the SSE stream, which stays silent.
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    # Streamable HTTP answers on the POST itself, so leave it unanswered.
                    self._wait_for_disconnect()

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), HangingServer) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{server.server_port}"

            try:
                # The transport timeout is longer than `connection_timeout`, so only the latter can fire.
                if transport == "sse":
                    server_info = SSEServerInfo(url=f"{base_url}/sse", timeout=30)
                else:
                    server_info = StreamableHttpServerInfo(url=f"{base_url}/mcp", timeout=30)

                with pytest.raises(MCPConnectionError) as exc_info:
                    if component == "tool":
                        MCPTool(name="add", server_info=server_info, connection_timeout=3, eager_connect=True)
                    else:
                        MCPToolset(server_info=server_info, connection_timeout=3, eager_connect=True)

                assert isinstance(exc_info.value.__cause__, TimeoutError)
                assert initialization_received.is_set(), "Server did not receive the MCP initialization request"
                assert client_disconnected.wait(timeout=5), f"{transport} connection survived initialization timeout"
            finally:
                release.set()
                server.shutdown()
                thread.join(timeout=5)

    @pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
    @pytest.mark.integration
    def test_pipeline_warmup_with_mcp_tool(self):
        """Test lazy connection with Pipeline.warm_up() - replicates time_pipeline.py."""

        # Replicate time_pipeline.py using MCPTool instead of MCPToolset
        server_info = StdioServerInfo(
            command="uvx", args=["--with", "mcp<2.0.0", "mcp-server-time", "--local-timezone=Europe/Berlin"]
        )

        # Create tool with lazy connection (default behavior)
        tool = MCPTool(name="get_current_time", server_info=server_info)
        try:
            # Build pipeline with Agent, Pipeline will warm up the tool in the agent automatically
            agent = Agent(chat_generator=OpenAIChatGenerator(model="gpt-4.1-mini"), tools=[tool])
            pipeline = Pipeline()
            pipeline.add_component("agent", agent)

            user_input_msg = ChatMessage.from_user(text="What is the time in New York?")
            result = pipeline.run({"agent": {"messages": [user_input_msg]}})
            assert "New York" in result["agent"]["messages"][3].text
        finally:
            if tool:
                tool.close()

    @pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
    @pytest.mark.integration
    def test_agent_with_state_mapping(self):
        """Test Agent with MCPTool using state-mapping to inject location from state."""

        # Create MCPTool with state-mapping that injects home_city from state as timezone parameter
        server_info = StdioServerInfo(
            command="uvx", args=["--with", "mcp<2.0.0", "mcp-server-time", "--local-timezone=Europe/Berlin"]
        )
        tool = MCPTool(
            name="get_current_time",
            server_info=server_info,
            inputs_from_state={"home_city": "timezone"},  # Inject home_city from state as timezone
        )

        try:
            # Build Agent with state schema that includes home_city
            agent = Agent(
                chat_generator=OpenAIChatGenerator(model="gpt-4o-mini"),
                tools=[tool],
                state_schema={"home_city": {"type": str}},
            )
            pipeline = Pipeline()
            pipeline.add_component("agent", agent)

            # Ask for time without mentioning the location - it should use home_city from state
            user_input_msg = ChatMessage.from_user(text="What time is it at home?")
            result = pipeline.run(
                {
                    "agent": {
                        "messages": [user_input_msg],
                        "home_city": "America/New_York",  # Inject New York as home city
                    }
                }
            )

            # Verify the agent got the time for New York
            final_message = result["agent"]["messages"][-1].text

            # The response should mention time
            assert any(keyword in final_message.lower() for keyword in ["time", "o'clock", "am", "pm"]), (
                f"Expected time in response: {final_message}"
            )

            # Verify the response mentions New York or Eastern timezone (proving state-mapping injected it)
            # The user never mentioned location, but timezone info should appear in the response
            assert any(keyword in final_message for keyword in ["New York", "New_York"]), (
                f"Expected timezone reference (New York) to confirm state-mapping: {final_message}"
            )
        finally:
            if tool:
                tool.close()
