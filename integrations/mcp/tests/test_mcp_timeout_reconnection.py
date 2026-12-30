"""
Tests for MCP timeout and reconnection functionality.

This module tests the automatic reconnection logic for MCP SSE connections.
Since we can't wait 10 minutes for real timeouts, we simulate disconnections
by killing the server process and then restarting it.
"""

import asyncio
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
from unittest.mock import AsyncMock

import pytest
from haystack.tools.errors import ToolInvocationError
from mcp import types

from haystack_integrations.tools.mcp import MCPTool, SSEServerInfo
from haystack_integrations.tools.mcp.mcp_tool import (
    MCPConnectionError,
    MCPInvocationError,
    SSEClient,
    StdioClient,
    StreamableHttpServerInfo,
    _is_resend_safe,
)

logger = logging.getLogger(__name__)


def find_free_port():
    """Find a free port to use for the test server."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def wait_for_server_ready(port, max_attempts=20, delay=0.5):
    """Wait for server to accept connections."""
    for attempt in range(max_attempts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(1)
                result = s.connect_ex(("127.0.0.1", port))
                if result == 0:
                    logger.debug(f"Server ready on port {port} after {attempt + 1} attempts")
                    return True
        except Exception as e:
            logger.debug(f"Server connection attempt {attempt + 1} failed: {e}")
        time.sleep(delay)

    logger.warning(f"Server not ready on port {port} after {max_attempts} attempts")
    return False


class TestMCPTimeoutReconnection:
    """Test MCP timeout and reconnection functionality."""

    def test_configurable_retry_parameters(self):
        """Test that retry parameters are configurable."""
        # Test SSE client with custom retry parameters
        server_info = SSEServerInfo(url="http://localhost:8000/sse", max_retries=5, base_delay=2.0)
        client = server_info.create_client()

        assert client.max_retries == 5
        assert client.base_delay == 2.0

        # Test that parameters are passed through correctly
        assert isinstance(client, SSEClient)

    @pytest.mark.asyncio
    async def test_call_tool_without_session_raises_connection_error(self):
        client = StdioClient(command="echo")

        with pytest.raises(MCPConnectionError):
            await client.call_tool("any", {})

    @pytest.mark.asyncio
    async def test_call_tool_wraps_is_error_response_as_invocation_error(self):
        client = StdioClient(command="echo")
        client.session = AsyncMock()
        bad_result = types.CallToolResult(content=[types.TextContent(type="text", text="server said no")], isError=True)
        client.session.call_tool = AsyncMock(return_value=bad_result)

        with pytest.raises(MCPInvocationError, match=r"^Tool 'x' returned an error: .*server said no"):
            await client.call_tool("x", {})

    @pytest.mark.asyncio
    async def test_call_tool_stdio_does_not_retry_on_connection_error(self):
        client = StdioClient(command="echo", max_retries=2)
        client.session = AsyncMock()
        client.session.call_tool = AsyncMock(side_effect=ConnectionError("dead"))

        with pytest.raises(MCPInvocationError, match="STDIO"):
            await client.call_tool("x", {})

        assert client.session.call_tool.await_count == 1

    @pytest.mark.asyncio
    async def test_call_tool_http_exhausts_retries_with_backoff(self):
        info = StreamableHttpServerInfo(url="http://x/mcp", max_retries=2, base_delay=0.0, max_delay=0.0)
        client = info.create_client()
        client.session = AsyncMock()
        client.session.call_tool = AsyncMock(side_effect=ConnectionError("lost"))
        client.connect = AsyncMock()
        client._resend_safe = {"x": True}

        with pytest.raises(MCPInvocationError, match="reconnection attempts"):
            await client.call_tool("x", {})

        assert client.session.call_tool.await_count == 3  # initial + 2 retries
        assert client.connect.await_count == 2  # reconnection on the first two failures

    @pytest.mark.asyncio
    async def test_call_tool_http_reconnection_failures_raise_final_error(self):
        info = StreamableHttpServerInfo(url="http://x/mcp", max_retries=1, base_delay=0.0, max_delay=0.0)
        client = info.create_client()
        client.session = AsyncMock()
        client.session.call_tool = AsyncMock(side_effect=ConnectionError("lost"))
        client.connect = AsyncMock(side_effect=RuntimeError("server gone"))
        client._resend_safe = {"x": True}

        with pytest.raises(MCPInvocationError, match="reconnection attempts failed"):
            await client.call_tool("x", {})

    @pytest.mark.asyncio
    async def test_call_tool_wraps_unexpected_exceptions(self):
        client = StdioClient(command="echo")
        client.session = AsyncMock()
        client.session.call_tool = AsyncMock(side_effect=ValueError("nope"))

        with pytest.raises(MCPInvocationError, match="nope"):
            await client.call_tool("x", {})

    def test_retry_logic_with_mock(self):
        """Test retry logic using mocked SSE client (unit test)."""
        # Create a real SSE client but mock its session and connect method
        server_info = SSEServerInfo(url="http://localhost:8000/sse", max_retries=2, base_delay=0.1)
        client = server_info.create_client()

        # Mock the session and connect method
        mock_session = AsyncMock()
        client.session = mock_session
        client.connect = AsyncMock()
        client._resend_safe = {"test_tool": True}

        # Create a successful response mock
        success_response = types.CallToolResult(content=[types.TextContent(type="text", text="success")], isError=False)

        # First call fails with ConnectionError, second call succeeds
        mock_session.call_tool.side_effect = [ConnectionError("Connection lost"), success_response]

        # Test the retry logic by calling it directly
        async def test_call():
            result = await client.call_tool("test_tool", {"message": "test"})
            return result

        # Run the async test
        result = asyncio.run(test_call())

        # Verify the result
        assert json.loads(result)["content"][0]["text"] == "success"

        # Verify retry behavior
        assert mock_session.call_tool.call_count == 2  # Initial call + retry
        assert client.connect.call_count == 1  # Reconnection attempted once

    def test_real_sse_reconnection_after_server_restart(self):
        """Test real SSE reconnection by killing and restarting server."""
        port = find_free_port()  # Use dynamic port to avoid conflicts
        server_process = None
        server_script_path = None
        tool = None

        try:
            # Create server script with cross-platform signal handling
            with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as temp_file:
                script_content = textwrap.dedent(f"""
                    import sys
                    import signal

                    try:
                        from mcp.server import MCPServer          # mcp v2
                        server_cls, ctor_kwargs, run_kwargs = MCPServer, {{}}, {{"host": "127.0.0.1", "port": {port}}}
                    except ImportError:
                        from mcp.server.fastmcp import FastMCP    # mcp v1
                        server_cls = FastMCP
                        ctor_kwargs, run_kwargs = {{"host": "127.0.0.1", "port": {port}}}, {{}}

                    # Handle shutdown signals gracefully (cross-platform)
                    def signal_handler(signum, frame):
                        sys.exit(0)

                    # Only set up signal handlers that exist on the platform
                    if hasattr(signal, 'SIGTERM'):
                        signal.signal(signal.SIGTERM, signal_handler)
                    if hasattr(signal, 'SIGINT'):
                        signal.signal(signal.SIGINT, signal_handler)

                    mcp = server_cls("Reconnection Test Server", **ctor_kwargs)

                    from mcp.types import ToolAnnotations

                    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
                    def test_tool(message: str) -> str:
                        return f"Server response: {{message}}"

                    if __name__ == "__main__":
                        try:
                            print(f"Starting server on port {port}", flush=True)
                            mcp.run(transport="sse", **run_kwargs)
                        except (KeyboardInterrupt, SystemExit):
                            print("Server shutting down gracefully", flush=True)
                            sys.exit(0)
                        except Exception as e:
                            print(f"Server error: {{e}}", file=sys.stderr, flush=True)
                            sys.exit(1)
                """).strip()
                temp_file.write(script_content.encode())
                server_script_path = temp_file.name

            # Start server
            logger.debug(f"Starting test server on port {port}")
            server_process = subprocess.Popen(
                [sys.executable, server_script_path],  # Use same Python executable
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            # Wait for server to be ready
            if not wait_for_server_ready(port):
                # Get server output for debugging
                try:
                    stdout, stderr = server_process.communicate(timeout=2)
                    logger.error(f"Server failed to start. stdout: {stdout}, stderr: {stderr}")
                except subprocess.TimeoutExpired:
                    logger.error("Server startup timed out")
                    server_process.terminate()
                pytest.fail(f"Server failed to start on port {port}")

            # Create tool with custom retry parameters
            logger.debug(f"Creating MCPTool for server on port {port}")
            tool = MCPTool(
                name="test_tool",
                server_info=SSEServerInfo(url=f"http://127.0.0.1:{port}/sse", max_retries=2, base_delay=0.5),
            )

            # First call should work
            result = tool.invoke(message="hello")
            assert "Server response: hello" in result

            # Kill server to simulate timeout
            logger.debug("Terminating server to simulate connection loss")
            server_process.terminate()
            try:
                server_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                logger.debug("Server didn't terminate gracefully, using kill")
                server_process.kill()
                server_process.wait(timeout=2)

            # Restart server
            logger.debug(f"Restarting server on port {port}")
            server_process = subprocess.Popen(
                [sys.executable, server_script_path],  # Use same Python executable
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            # Wait for restarted server to be ready
            if not wait_for_server_ready(port):
                # Get server output for debugging
                try:
                    stdout, stderr = server_process.communicate(timeout=2)
                    logger.error(f"Restarted server failed. stdout: {stdout}, stderr: {stderr}")
                except subprocess.TimeoutExpired:
                    logger.error("Restarted server startup timed out")
                    server_process.terminate()
                pytest.fail(f"Restarted server failed to start on port {port}")

            # Second call should trigger reconnection and work
            logger.debug("Testing reconnection after server restart")
            result = tool.invoke(message="world")
            assert "Server response: world" in result

        finally:
            # Clean up tool
            if tool:
                try:
                    tool.close()
                except Exception as e:
                    logger.debug(f"Error closing tool: {e}")

            # Clean up server process
            if server_process:
                if server_process.poll() is None:
                    logger.debug("Cleaning up server process")
                    server_process.terminate()
                    try:
                        server_process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        logger.debug("Server didn't terminate gracefully during cleanup, using kill")
                        server_process.kill()
                        try:
                            server_process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            logger.warning("Server process still hanging after kill during cleanup")

            # Clean up temporary script file
            if server_script_path and os.path.exists(server_script_path):
                try:
                    os.remove(server_script_path)
                    logger.debug(f"Removed temporary script: {server_script_path}")
                except Exception as e:
                    logger.debug(f"Error removing script file: {e}")


# A tool call whose connection drops after the request was sent may already have run on the server. It is only sent
# again for tools the server annotates readOnlyHint or idempotentHint; for any other tool the client raises an error
# saying the call may or may not have run, and reconnects at the start of the next call.


def _tool(annotations: types.ToolAnnotations | None) -> types.Tool:
    return types.Tool(name="t", inputSchema={"type": "object"}, annotations=annotations)


@pytest.mark.parametrize(
    "annotations, expected",
    [
        (None, False),
        (types.ToolAnnotations(), False),
        (types.ToolAnnotations(destructiveHint=True), False),
        (types.ToolAnnotations(readOnlyHint=False, idempotentHint=False), False),
        (types.ToolAnnotations(readOnlyHint=True), True),
        (types.ToolAnnotations(idempotentHint=True), True),
    ],
)
def test_is_resend_safe(annotations, expected):
    assert _is_resend_safe(_tool(annotations)) is expected


def _http_client(resend_safe: dict[str, bool], max_retries: int = 3):
    info = StreamableHttpServerInfo(url="http://x/mcp", max_retries=max_retries, base_delay=0.0, max_delay=0.0)
    client = info.create_client()
    client.session = AsyncMock()
    client.session.call_tool = AsyncMock(side_effect=ConnectionError("lost"))
    client.connect = AsyncMock()
    client._resend_safe = resend_safe
    return client


_OK = types.CallToolResult(content=[types.TextContent(type="text", text="ok")], isError=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("resend_safe", [{"issue_refund": False}, {}], ids=["write tool", "tool not listed"])
@pytest.mark.parametrize("max_retries", [0, 1, 3])
async def test_lost_write_is_not_sent_again(resend_safe, max_retries):
    client = _http_client(resend_safe, max_retries=max_retries)

    with pytest.raises(MCPInvocationError, match="may or may not have run"):
        await client.call_tool("issue_refund", {"order_id": "42"})

    assert client.session.call_tool.await_count == 1
    assert client.connect.await_count == 0  # the reconnect is left to the next call
    assert client._needs_reconnect


@pytest.mark.asyncio
async def test_next_call_reconnects_first_after_a_lost_write():
    client = _http_client({"issue_refund": False})
    with pytest.raises(MCPInvocationError, match="may or may not have run"):
        await client.call_tool("issue_refund", {})

    client.session.call_tool = AsyncMock(return_value=_OK)
    await client.call_tool("issue_refund", {})

    assert client.connect.await_count == 1  # reconnected before sending anything
    assert client.session.call_tool.await_count == 1
    assert not client._needs_reconnect


@pytest.mark.asyncio
async def test_idempotent_tool_is_sent_again_after_a_lost_reply():
    client = _http_client({"set_status": True})
    client.session.call_tool = AsyncMock(side_effect=[ConnectionError("lost"), _OK])

    await client.call_tool("set_status", {})

    assert client.session.call_tool.await_count == 2


@pytest.mark.asyncio
async def test_tool_that_lost_its_idempotent_hint_on_reconnect_is_not_sent_again():
    client = _http_client({"set_status": True})

    async def reconnect_to_a_server_without_the_hint():
        client._resend_safe = {"set_status": False}

    client.connect = AsyncMock(side_effect=reconnect_to_a_server_without_the_hint)

    with pytest.raises(MCPInvocationError, match="may or may not have run"):
        await client.call_tool("set_status", {})

    assert client.connect.await_count == 1
    assert client.session.call_tool.await_count == 1


# The server runs the write (appends to a file), then dies before it can reply. A supervisor restarts it at once, so
# a client that sends the call again reaches a live server and the write would run a second time. With FIRST_HINT the
# first server marks the tool idempotent and the restarted one does not, as if the tool changed in between.
_WRITE_SERVER = textwrap.dedent("""
    import os

    try:
        from mcp.server import MCPServer          # mcp v2
        server_cls, ctor_kwargs, run_kwargs = MCPServer, {}, {"host": "127.0.0.1", "port": PORT}
    except ImportError:
        from mcp.server.fastmcp import FastMCP    # mcp v1
        server_cls, ctor_kwargs, run_kwargs = FastMCP, {"host": "127.0.0.1", "port": PORT}, {}
    from mcp.types import ToolAnnotations

    idempotent = os.path.exists(LOG + ".first_hint")
    if idempotent:
        os.remove(LOG + ".first_hint")

    mcp = server_cls("Writes", **ctor_kwargs)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=idempotent))
    def issue_refund(order_id: str) -> str:
        with open(LOG, "a") as f:
            f.write(order_id + "\\n")
        if os.path.exists(LOG + ".drop"):
            os.remove(LOG + ".drop")
            os._exit(0)  # the refund ran; the reply is never sent
        return "refunded " + order_id

    mcp.run(transport="sse", **run_kwargs)
""")

_SUPERVISOR = textwrap.dedent("""
    import subprocess, sys
    while True:
        subprocess.run([sys.executable, SERVER])
""")


@pytest.mark.parametrize("idempotent_before_restart", [False, True], ids=["write tool", "hint dropped on restart"])
def test_lost_write_runs_once_and_the_next_call_succeeds(idempotent_before_restart):
    port = find_free_port()
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, "refunds.log")
        server = os.path.join(tmp, "server.py")
        supervisor = os.path.join(tmp, "supervisor.py")
        with open(server, "w") as f:
            f.write(f"PORT = {port}\nLOG = {log!r}\n" + _WRITE_SERVER)
        with open(supervisor, "w") as f:
            f.write(f"SERVER = {server!r}\n" + _SUPERVISOR)
        if idempotent_before_restart:
            with open(log + ".first_hint", "w"):
                pass
        proc = subprocess.Popen(
            [sys.executable, supervisor],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=sys.platform != "win32",
        )
        tool = None
        try:
            assert wait_for_server_ready(port), "server did not start"
            info = SSEServerInfo(url=f"http://127.0.0.1:{port}/sse", max_retries=3, base_delay=1.0)
            tool = MCPTool(name="issue_refund", server_info=info, invocation_timeout=60)

            with open(log + ".drop", "w"):
                pass
            with pytest.raises(ToolInvocationError, match="may or may not have run"):
                tool.invoke(order_id="42")

            assert wait_for_server_ready(port), "server did not restart"
            tool.invoke(order_id="43")  # the same client reconnects and works again

            with open(log) as f:
                assert f.read().splitlines() == ["42", "43"]  # 42 ran once, not sent again
        finally:
            if tool:
                tool.close()
            _kill_tree(proc)


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop the supervisor and the server it started."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
    else:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5)
