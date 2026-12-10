# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""A scripted A2A agent served by the real a2a-sdk server, for tests."""

import asyncio
import socket
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import uvicorn
from a2a.helpers import new_task_from_user_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes, create_rest_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentExtension,
    AgentInterface,
    AgentSkill,
    Message,
    Part,
)
from google.protobuf.json_format import MessageToDict
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import RedirectResponse, Response
from starlette.routing import Route

from haystack_integrations.tools.a2a.client import STRUCTURED_INPUT_URI


@dataclass
class Turn:
    """One message the agent received, and the context it was received in."""

    text: str
    data: list[Any]
    part_metadata: list[dict[str, Any]]
    task_id: str
    context_id: str
    continued: bool
    extensions: set[str]


@dataclass
class Received:
    """Everything the server saw, for assertions."""

    turns: list[Turn] = field(default_factory=list)
    cancels: list[str] = field(default_factory=list)
    headers: list[dict[str, str]] = field(default_factory=list)

    def texts(self) -> list[str]:
        return [turn.text for turn in self.turns]


class Gate:
    """
    A flag shared between the server's event loop and the test, in any thread or event loop.

    The server side awaits `wait()`; the test calls `open()`. `reached()` tells the test that the server got to
    `wait()`, so a test can act at an exact point of the remote task.
    """

    def __init__(self) -> None:
        self._open = threading.Event()
        self._reached = threading.Event()

    async def wait(self, timeout: float = 10) -> None:
        self._reached.set()
        await asyncio.to_thread(self._open.wait, timeout)

    def open(self) -> None:
        self._open.set()

    def reached(self, timeout: float = 10) -> None:
        if not self._reached.wait(timeout):
            msg = "the server never reached the gate"
            raise TimeoutError(msg)

    async def reached_async(self, timeout: float = 10) -> None:
        await asyncio.to_thread(self.reached, timeout)


class Script:
    """
    The behavior of the scripted agent.

    `handler(turn, updater)` decides what to do with each message. It runs inside the server's event loop and can
    await `Gate`s to let a test control the timing. With `direct_reply` set, the agent answers every message with
    that message instead of a task.
    """

    def __init__(self) -> None:
        self.handler: Callable[[Turn, TaskUpdater], Awaitable[None]] = complete_with_echo
        self.received = Received()
        self.cancel_gate: Gate | None = None
        self.cancel_fails = False
        self.direct_reply: Message | None = None
        self.gates: list[Gate] = []

    def gate(self) -> Gate:
        gate = Gate()
        self.gates.append(gate)
        return gate


async def complete_with_echo(turn: Turn, updater: TaskUpdater) -> None:
    await updater.add_artifact([Part(text=f"echo: {turn.text}")], name="response")
    await updater.complete()


def agent_message(updater: TaskUpdater, text: str, *extra: Part) -> Message:
    return updater.new_agent_message([Part(text=text), *extra])


class _Executor(AgentExecutor):
    def __init__(self, script: Script) -> None:
        self._script = script

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        script = self._script
        message = context.message
        assert message is not None
        if script.direct_reply is not None:
            await event_queue.enqueue_event(script.direct_reply)
            return
        task = context.current_task
        continued = task is not None
        if task is None:
            task = new_task_from_user_message(message)
            await event_queue.enqueue_event(task)
        turn = Turn(
            text=context.get_user_input(),
            data=[MessageToDict(p.data) for p in message.parts if p.HasField("data")],
            part_metadata=[MessageToDict(p.metadata) for p in message.parts if p.HasField("metadata")],
            task_id=task.id,
            context_id=task.context_id,
            continued=continued,
            extensions=set(context.requested_extensions),
        )
        script.received.turns.append(turn)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()
        await script.handler(turn, updater)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        script = self._script
        script.received.cancels.append(context.task_id or "")
        if script.cancel_gate is not None:
            await script.cancel_gate.wait()
        if script.cancel_fails:
            msg = "cancel failed"
            raise RuntimeError(msg)
        await TaskUpdater(event_queue, context.task_id or "", context.context_id or "").cancel()


class _RecordHeaders(BaseHTTPMiddleware):
    def __init__(self, app: Any, script: Script) -> None:
        super().__init__(app)
        self._script = script

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        self._script.received.headers.append({k.lower(): v for k, v in request.headers.items()})
        return await call_next(request)


@dataclass
class Server:
    url: str
    script: Script
    card: AgentCard
    _server: uvicorn.Server
    _thread: threading.Thread

    def stop(self) -> None:
        # Release anything the agent still waits for, so the server can shut down
        for gate in self.script.gates:
            gate.open()
        if self.script.cancel_gate is not None:
            self.script.cancel_gate.open()
        self._server.should_exit = True
        self._thread.join(timeout=10)


def make_card(
    url: str,
    *,
    streaming: bool = True,
    structured_input: bool = False,
    binding: str = "JSONRPC",
    interface_url: str | None = None,
) -> AgentCard:
    extensions = [AgentExtension(uri=STRUCTURED_INPUT_URI)] if structured_input else []
    return AgentCard(
        name="Travel Agent",
        description="Plans and books trips.",
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=streaming, extensions=extensions),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        supported_interfaces=[
            AgentInterface(protocol_binding=binding, url=interface_url or f"{url}/", protocol_version="1.0")
        ],
        skills=[AgentSkill(id="book", name="Book flights", description="Finds and books flights.", tags=["travel"])],
    )


def start_server(
    *,
    streaming: bool = True,
    structured_input: bool = False,
    binding: str = "JSONRPC",
    interface_url: str | None = None,
    redirect_card: bool = False,
    redirect_rpc_to: str | None = None,
    card_body: str | None = None,
    card_status: int | None = None,
) -> Server:
    script = Script()
    # Bound before the server starts, so no other process can take the port in between
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    card = make_card(
        url, streaming=streaming, structured_input=structured_input, binding=binding, interface_url=interface_url
    )
    handler = DefaultRequestHandler(agent_executor=_Executor(script), task_store=InMemoryTaskStore(), agent_card=card)
    if binding == "HTTP+JSON":
        rpc_routes = create_rest_routes(handler)
    else:
        rpc_routes = create_jsonrpc_routes(handler, rpc_url="/")
    if redirect_rpc_to is not None:
        rpc_routes = [Route("/", lambda _: RedirectResponse(redirect_rpc_to, status_code=307), methods=["POST"])]
    routes: list[Any] = [*create_agent_card_routes(card), *rpc_routes]
    card_response: Callable[[Request], Response] | None = None
    if redirect_card:
        card_response = lambda _: RedirectResponse("http://example.invalid/card.json", status_code=302)  # noqa: E731
    elif card_body is not None or card_status is not None:
        card_response = lambda _: Response(card_body or "", status_code=card_status or 200)  # noqa: E731
    if card_response is not None:
        routes = [Route("/.well-known/agent-card.json", card_response), *rpc_routes]
    app = Starlette(routes=routes)
    app.add_middleware(_RecordHeaders, script=script)
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            msg = "test A2A server did not start"
            raise RuntimeError(msg)
        time.sleep(0.01)
    return Server(url=url, script=script, card=card, _server=server, _thread=thread)
