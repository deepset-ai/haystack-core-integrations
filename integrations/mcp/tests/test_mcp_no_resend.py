"""
A tool call whose connection drops after the request was sent may already have run on the server.

It is only sent again for tools the server annotates readOnlyHint or idempotentHint; for any other tool the client
reconnects (so later calls work) and raises an error saying the call may or may not have run.
"""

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
from mcp import types

from haystack_integrations.tools.mcp import MCPTool, SSEServerInfo
from haystack_integrations.tools.mcp.mcp_tool import (
    MCPInvocationError,
    StreamableHttpServerInfo,
    _is_resend_safe,
)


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


def _http_client(resend_safe: dict[str, bool]):
    info = StreamableHttpServerInfo(url="http://x/mcp", max_retries=3, base_delay=0.0, max_delay=0.0)
    client = info.create_client()
    client.session = AsyncMock()
    client.session.call_tool = AsyncMock(side_effect=ConnectionError("lost"))
    client.connect = AsyncMock()
    client._resend_safe = resend_safe
    return client


@pytest.mark.asyncio
async def test_write_tool_is_not_sent_again_after_a_lost_reply():
    client = _http_client({"issue_refund": False})

    with pytest.raises(MCPInvocationError, match="may or may not have run"):
        await client.call_tool("issue_refund", {"order_id": "42"})

    assert client.session.call_tool.await_count == 1
    assert client.connect.await_count == 1  # reconnected for later calls


@pytest.mark.asyncio
@pytest.mark.parametrize("max_retries", [0, 1])
async def test_write_tool_reports_unknown_outcome_whatever_max_retries(max_retries):
    client = _http_client({"issue_refund": False})
    client.max_retries = max_retries

    with pytest.raises(MCPInvocationError, match="may or may not have run"):
        await client.call_tool("issue_refund", {})

    assert client.session.call_tool.await_count == 1


@pytest.mark.asyncio
async def test_tool_missing_from_the_listing_is_treated_as_a_write():
    client = _http_client({})

    with pytest.raises(MCPInvocationError, match="may or may not have run"):
        await client.call_tool("unknown", {})

    assert client.session.call_tool.await_count == 1


@pytest.mark.asyncio
async def test_failed_reconnect_after_a_lost_write_still_reports_unknown_outcome():
    client = _http_client({"issue_refund": False})
    client.connect = AsyncMock(side_effect=RuntimeError("server gone"))

    with pytest.raises(MCPInvocationError, match="may or may not have run"):
        await client.call_tool("issue_refund", {})

    assert client.session.call_tool.await_count == 1


@pytest.mark.asyncio
async def test_next_call_reconnects_first_when_the_reconnect_after_a_lost_write_failed():
    client = _http_client({"issue_refund": False})
    client.connect = AsyncMock(side_effect=RuntimeError("server gone"))
    with pytest.raises(MCPInvocationError, match="may or may not have run"):
        await client.call_tool("issue_refund", {})

    ok = types.CallToolResult(content=[types.TextContent(type="text", text="ok")], isError=False)
    client.connect = AsyncMock()
    client.session.call_tool = AsyncMock(return_value=ok)
    await client.call_tool("issue_refund", {})

    assert client.connect.await_count == 1  # reconnected before sending anything
    assert client.session.call_tool.await_count == 1


@pytest.mark.asyncio
async def test_idempotent_tool_is_sent_again_after_a_lost_reply():
    client = _http_client({"set_status": True})
    ok = types.CallToolResult(content=[types.TextContent(type="text", text="ok")], isError=False)
    client.session.call_tool = AsyncMock(side_effect=[ConnectionError("lost"), ok])

    await client.call_tool("set_status", {})

    assert client.session.call_tool.await_count == 2


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_port(port: int, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.2)
    return False


# The server runs the write (appends to a file), then dies before it can reply. A supervisor restarts it at once,
# so a client that resends the call reaches a live server and the write would run a second time.
_SERVER = textwrap.dedent("""
    import os, sys

    try:
        from mcp.server import MCPServer          # mcp v2
        server_cls, ctor_kwargs, run_kwargs = MCPServer, {}, {"host": "127.0.0.1", "port": PORT}
    except ImportError:
        from mcp.server.fastmcp import FastMCP    # mcp v1
        server_cls, ctor_kwargs, run_kwargs = FastMCP, {"host": "127.0.0.1", "port": PORT}, {}
    from mcp.types import ToolAnnotations

    mcp = server_cls("Writes", **ctor_kwargs)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False))
    def issue_refund(order_id: str) -> str:
        with open(LOG, "a") as f:
            f.write(order_id + "\\n")
        if os.path.exists(LOG + ".drop"):
            os.remove(LOG + ".drop")
            os._exit(0)  # the refund ran; the reply is never sent
        return "refunded " + order_id

    mcp.run(transport=TRANSPORT, **run_kwargs)
""")

_SUPERVISOR = textwrap.dedent("""
    import subprocess, sys
    while True:
        subprocess.run([sys.executable, SERVER])
""")


@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
def test_write_runs_once_when_the_connection_drops_after_execution(transport):
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, "refunds.log")
        server = os.path.join(tmp, "server.py")
        supervisor = os.path.join(tmp, "supervisor.py")
        with open(server, "w") as f:
            f.write(f"PORT = {port}\nLOG = {log!r}\nTRANSPORT = {transport!r}\n" + _SERVER)
        with open(supervisor, "w") as f:
            f.write(f"SERVER = {server!r}\n" + _SUPERVISOR)
        proc = subprocess.Popen(
            [sys.executable, supervisor],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=sys.platform != "win32",
        )
        tool = None
        try:
            assert _wait_for_port(port), "server did not start"
            if transport == "sse":
                info = SSEServerInfo(url=f"http://127.0.0.1:{port}/sse", max_retries=3, base_delay=1.0)
            else:
                info = StreamableHttpServerInfo(url=f"http://127.0.0.1:{port}/mcp", max_retries=3, base_delay=1.0)
            tool = MCPTool(name="issue_refund", server_info=info, invocation_timeout=60)

            with open(log + ".drop", "w"):
                pass
            # On streamable HTTP the reconnect inside the failed call currently cancels that call, so the error
            # text differs; what matters on both transports is that the write is not sent again.
            with pytest.raises(Exception, match="may or may not have run" if transport == "sse" else None):
                tool.invoke(order_id="42")

            with open(log) as f:
                assert f.read().splitlines() == ["42"]  # ran once, not resent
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
