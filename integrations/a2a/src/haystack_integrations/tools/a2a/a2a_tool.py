# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextvars
import inspect
import json
import math
import re
import threading
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import httpx
from haystack.components.agents.state import State
from haystack.core.serialization import generate_qualified_class_name
from haystack.tools import Tool
from haystack.utils import Secret, deserialize_callable, serialize_callable

from a2a.types import AgentCard, Message, TaskState
from a2a.utils.errors import InvalidParamsError, TaskNotFoundError, UnsupportedOperationError

from .client import (
    STRUCTURED_INPUT_URI,
    TERMINAL_STATES,
    Exchange,
    Session,
    artifacts_text,
    build_message,
    cancel_detached,
    create_session,
    fetch_card,
    http_client,
    input_request_parts,
    is_agent_url,
    message_text,
    supports_structured_input,
)
from .errors import A2AConnectionError, A2AInvocationError

# Tool names accepted by the major LLM providers
_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_MAX_QUESTIONS = 20
_MAX_QUESTION_CHARS = 500
_MAX_DESCRIPTION_CHARS = 2000

# Remote cancellations that outlive the call they belong to, kept here so they are not garbage collected
_pending_cancellations: set[asyncio.Task[None]] = set()


@dataclass
class A2AInputRequest:
    """
    A question from a remote agent whose task waits for input.

    :param text: The question as text.
    :param schema: JSON Schema of the expected answer, when the agent uses the Structured Input extension.
    :param validation_error: Why the previous answer was rejected, when the agent reports it.
    :param task_id: The remote task that waits for the answer.
    :param context_id: The remote conversation the task belongs to.
    """

    text: str
    schema: dict[str, Any] | None
    validation_error: dict[str, Any] | None
    task_id: str
    context_id: str | None


InputHandler = Callable[[A2AInputRequest, dict[str, Any]], Any]


class _HandlerError(Exception):
    """Wraps an exception raised by the input handler, so it is not mistaken for a connection error."""


def _run_sync(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run a coroutine to completion from sync code, also when the current thread already runs an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(contextvars.copy_context().run, asyncio.run, coro).result()


def _serialize_headers(headers: dict[str, str | Secret] | None) -> dict[str, Any] | None:
    if headers is None:
        return None
    return {name: value.to_dict() if isinstance(value, Secret) else value for name, value in headers.items()}


def _deserialize_headers(headers: dict[str, Any] | None) -> dict[str, str | Secret] | None:
    if headers is None:
        return None
    return {name: Secret.from_dict(value) if isinstance(value, dict) else value for name, value in headers.items()}


@dataclass
class _Entry:
    """The value the tool keeps under its State key: the remote conversation and the tasks waiting for input."""

    context_id: str | None
    tasks: dict[str, dict[str, str | None]]

    @classmethod
    def parse(cls, value: Any) -> "_Entry":
        if not isinstance(value, dict):
            return cls(context_id=None, tasks={})
        raw_tasks = value.get("tasks")
        tasks = {
            task_id: {"context_id": _text(task.get("context_id")), "question": _text(task.get("question"))}
            for task_id, task in (raw_tasks.items() if isinstance(raw_tasks, dict) else [])
            if isinstance(task_id, str) and task_id and isinstance(task, dict)
        }
        return cls(context_id=_text(value.get("context_id")), tasks=tasks)

    def to_dict(self) -> dict[str, Any]:
        return {"context_id": self.context_id, "tasks": {task_id: dict(task) for task_id, task in self.tasks.items()}}


class A2ATool(Tool):
    """
    A Tool that sends messages to a remote agent over the A2A (Agent2Agent) protocol.

    The LLM sees two parameters: `message`, and an optional `task_id` to answer a question that the remote agent
    asked in an earlier call. A call without `task_id` starts a new request. When the remote agent asks a question,
    the tool result shows it together with the `task_id` to pass when answering.

    The tool keeps the remote conversation and the requests waiting for an answer in the Agent's State, under
    `state_key`. Add `state_schema()` to the Agent's `state_schema`. To continue in a later run, pass the State
    value back, as with `messages`.

    The check on `task_id` guards against mistakes and is not an access control: without an `input_handler`, an
    argument supplied by the LLM can replace the value Haystack reads from State. The remote agent must authorize
    access to its tasks.

    ### Usage example
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack.utils import Secret
    from haystack_integrations.tools.a2a import A2ATool

    travel = A2ATool(
        name="travel_planner",
        url="https://travel.example.com",
        headers={"X-API-Key": Secret.from_env_var("TRAVEL_API_KEY")},
    )
    agent = Agent(chat_generator=OpenAIChatGenerator(), tools=[travel], state_schema=travel.state_schema())

    result = agent.run(messages=[ChatMessage.from_user("Book the cheapest flight to JFK on Dec 3")])
    # The remote agent asks "Window or aisle seat?"; the Agent passes the question on

    result = agent.run(
        messages=[*result["messages"], ChatMessage.from_user("Aisle")],
        a2a_travel_planner=result["a2a_travel_planner"],
    )
    ```
    """

    def __init__(
        self,
        name: str,
        url: str,
        *,
        description: str | None = None,
        headers: dict[str, str | Secret] | None = None,
        input_handler: InputHandler | None = None,
        connection_timeout: float = 30.0,
        invocation_timeout: float = 300.0,
        eager_connect: bool = False,
    ) -> None:
        """
        Create the tool.

        :param name: Name of the tool as the LLM sees it. Letters, digits, `_` and `-`, at most 64 characters.
        :param url: Base URL of the remote agent, or the full URL of its Agent Card when the URL path ends with
            `.json`. Only an Agent Card URL can have a query string.
        :param description: Description for the LLM. If not set, the Agent Card's description and skills are used once
            the card is loaded.
        :param headers: HTTP headers sent with every request, for example credentials. Use `Secret` for sensitive
            values. Headers are sent only to the origin of `url`: when they are set, interfaces on other origins in the
            Agent Card are not used.
        :param input_handler: Function that answers questions from the remote agent within the same call, for example
            by asking the user. It receives an `A2AInputRequest` and the `hook_context` of the current Agent run, and
            returns the answer: a string, a JSON value for a request with a schema, or `None` to cancel the remote
            task. A JSON value returned for a question without a schema is sent as a data part. The handler can be
            async; with the sync `Agent.run()` it then runs on a temporary event loop, so it can't use objects bound
            to another loop. To serialize the tool, it must be an importable function whose module is on Haystack's
            deserialization allowlist. Without a handler, questions go to the LLM. With a handler, the Agent runs
            the calls of all tools that use State one at a time, and the remote task is cancelled after 20 questions
            in one call.
        :param connection_timeout: Seconds allowed for connecting to the remote agent and for loading its Agent Card.
        :param invocation_timeout: Seconds allowed for one exchange with the remote agent, from sending a message
            until the task finishes or asks a question. The remote task is cancelled when the time runs out. Time spent
            in `input_handler` is not counted.
        :param eager_connect: If True, load the Agent Card when the tool is created. If False, load it in `warm_up()`
            or on the first call.
        :raises ValueError: If `name` or `url` is invalid, or a timeout is not positive.
        :raises A2AConnectionError: If `eager_connect` is True and the Agent Card can't be loaded or names no usable
            interface.
        """
        if not _TOOL_NAME.fullmatch(name):
            msg = f"Invalid tool name '{name}': use letters, digits, '_' and '-', at most 64 characters."
            raise ValueError(msg)
        if not is_agent_url(url):
            msg = (
                f"Invalid URL for the A2A agent '{name}': {url}. Use an http or https URL without credentials or a "
                "fragment. Only an Agent Card URL, whose path ends in '.json', can have a query string."
            )
            raise ValueError(msg)
        if not all(math.isfinite(t) and t > 0 for t in (connection_timeout, invocation_timeout)):
            msg = "connection_timeout and invocation_timeout must be positive numbers."
            raise ValueError(msg)

        self.url = url
        self.headers = dict(headers) if headers is not None else None
        self.input_handler = input_handler
        self.connection_timeout = connection_timeout
        self.invocation_timeout = invocation_timeout
        self.eager_connect = eager_connect
        self.state_key = f"a2a_{name.replace('-', '_')}"
        self._user_description = description
        self._card: AgentCard | None = None
        self._card_lock = threading.Lock()

        # Haystack reads the State key into `a2a_state` before each call and writes the returned value back.
        # Reading and writing the same key also makes the Agent run two calls to this tool in one step one after
        # another, so the second sees the first one's result. With an input handler, the tool also needs the State
        # object for the run's hook_context; that makes the Agent run all calls that use State one at a time.
        self._sync_call, self._async_call = (
            (self._call_with_state, self._call_with_state_async)
            if input_handler is not None
            else (self._call, self._call_async)
        )
        super().__init__(
            name=name,
            description=(
                description
                if description is not None
                else f"Sends a message to the remote agent at {url} and returns its reply."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "The message for the remote agent."},
                    "task_id": {
                        "type": "string",
                        "description": (
                            "Only to answer a question the remote agent asked in an earlier call: the task_id given "
                            "with that question. Omit it to start a new request."
                        ),
                    },
                },
                "required": ["message"],
                "additionalProperties": False,
            },
            function=self._sync_call,
            async_function=self._async_call,
            inputs_from_state={self.state_key: "a2a_state"},
            outputs_to_state={self.state_key: {"source": "a2a_state"}},
            outputs_to_string={"source": "reply"},
        )
        if eager_connect:
            self.warm_up()

    def state_schema(self) -> dict[str, Any]:
        """
        Return the State schema entry this tool needs.

        :returns: `{state_key: {"type": dict}}`, to merge into the Agent's `state_schema`.
        """
        return {self.state_key: {"type": dict}}

    def warm_up(self) -> None:
        """
        Load the Agent Card unless it is already loaded.

        :raises A2AConnectionError: If the card can't be loaded or names no usable interface.
        """
        if self._card is None:
            _run_sync(self.warm_up_async())

    async def warm_up_async(self) -> None:
        """
        Load the Agent Card unless it is already loaded.

        :raises A2AConnectionError: If the card can't be loaded or names no usable interface.
        """
        if self._card is not None:
            return
        async with http_client(self.headers, self.connection_timeout, self.connection_timeout) as http:
            await self._ensure_card(http)

    def invoke(self, **kwargs: Any) -> Any:
        """
        Call the remote agent.

        :param kwargs: The tool arguments.
        :returns: The tool result.
        :raises A2AInvocationError: If the remote agent can't be reached or doesn't reply with valid A2A data, or if
            `input_handler` fails.
        """
        try:
            return self._sync_call(**kwargs)
        except A2AInvocationError:
            raise
        except Exception as e:
            raise self._invocation_error(e) from e

    async def invoke_async(self, **kwargs: Any) -> Any:
        """
        Call the remote agent.

        :param kwargs: The tool arguments.
        :returns: The tool result.
        :raises A2AInvocationError: If the remote agent can't be reached or doesn't reply with valid A2A data, or if
            `input_handler` fails.
        """
        try:
            return await self._async_call(**kwargs)
        except A2AInvocationError:
            raise
        except Exception as e:
            raise self._invocation_error(e) from e

    def _invocation_error(self, error: Exception) -> A2AInvocationError:
        # Haystack's own error text lists every call argument, which would include the State value
        return A2AInvocationError(f"Call to the A2A agent '{self.name}' failed: {error}", tool_name=self.name)

    def _call(
        self, message: str, task_id: str | None = None, a2a_state: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return _run_sync(self._execute(message, task_id, a2a_state, None))

    async def _call_async(
        self, message: str, task_id: str | None = None, a2a_state: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return await self._execute(message, task_id, a2a_state, None)

    def _call_with_state(
        self,
        message: str,
        task_id: str | None = None,
        a2a_state: dict[str, Any] | None = None,
        state: State | None = None,
    ) -> dict[str, Any]:
        return _run_sync(self._execute(message, task_id, a2a_state, state))

    async def _call_with_state_async(
        self,
        message: str,
        task_id: str | None = None,
        a2a_state: dict[str, Any] | None = None,
        state: State | None = None,
    ) -> dict[str, Any]:
        return await self._execute(message, task_id, a2a_state, state)

    async def _ensure_card(self, http: httpx.AsyncClient) -> AgentCard:
        if self._card is not None:
            return self._card
        card = await fetch_card(http, self.url, same_origin_only=bool(self.headers), timeout=self.connection_timeout)
        with self._card_lock:
            if self._card is None:
                # The description goes first: readers that see a card without the lock expect it to be set
                if self._user_description is None:
                    self.description = self._describe(card) or self.description
                self._card = card
        return self._card

    @staticmethod
    def _describe(card: AgentCard) -> str:
        lines = [_titled(card.name, card.description)]
        skills = [f"- {skill}" for skill in (_titled(s.name, s.description) for s in card.skills) if skill]
        if skills:
            lines += ["Skills:", *skills]
        return "\n".join(line for line in lines if line)[:_MAX_DESCRIPTION_CHARS]

    async def _execute(self, message: Any, task_id: Any, a2a_state: Any, state: State | None) -> dict[str, Any]:
        # With the State object, the entry is read from it, so an `a2a_state` argument from the LLM can't replace it
        entry = _Entry.parse(state.get(self.state_key) if state is not None else a2a_state)
        # The LLM can send any JSON value for `message` and `task_id`
        if not isinstance(message, str):
            message = json.dumps(message, ensure_ascii=False)
        if task_id == "":
            task_id = None
        if task_id is not None and (not isinstance(task_id, str) or task_id not in entry.tasks):
            return self._result(self._unknown_task_reply(task_id, entry), entry)

        waiting = entry.tasks.get(task_id) if task_id else None
        exchange = Exchange(task_id=task_id, context_id=waiting["context_id"] if waiting else entry.context_id)
        hook_context = (state.data.get("hook_context") or {}) if state is not None else {}

        # No read timeout: each exchange with the agent is bounded by invocation_timeout as a whole
        async with http_client(self.headers, self.connection_timeout, None) as http:
            try:
                card = await self._ensure_card(http)
            except A2AConnectionError as e:
                raise A2AInvocationError(str(e), tool_name=self.name) from e
            extensions = (
                [STRUCTURED_INPUT_URI] if self.input_handler is not None and supports_structured_input(card) else []
            )
            session = create_session(http, card, extensions=extensions, invocation_timeout=self.invocation_timeout)
            outgoing = build_message(message, task_id=task_id, context_id=exchange.context_id)
            try:
                try:
                    reply = await self._converse(session, outgoing, exchange, hook_context)
                except TimeoutError:
                    await self._cancel(session, exchange)
                    reply = f"The remote agent did not finish within {self.invocation_timeout:g} seconds."
                    if exchange.task_id:
                        reply += " The request was cancelled."
                except _HandlerError as e:
                    await self._cancel(session, exchange)
                    self._forget(entry, task_id, exchange)
                    if state is not None and self.state_key in state.schema:
                        state.set(self.state_key, entry.to_dict())
                    msg = f"The input handler of the A2A agent '{self.name}' failed: {e.__cause__}"
                    raise A2AInvocationError(msg, tool_name=self.name) from e.__cause__
                except (TaskNotFoundError, UnsupportedOperationError, InvalidParamsError) as e:
                    if task_id is None or exchange.received:
                        reply = await self._report_failure(session, exchange, e)
                    else:
                        # The waiting task is gone or finished. a2a-sdk 1.1.0 servers reject a message to a finished
                        # task with InvalidParamsError, which a server can also send for a task that still waits, so
                        # the task is cancelled before it is forgotten.
                        if not isinstance(e, TaskNotFoundError):
                            await self._cancel(session, exchange)
                        reply = (
                            f"The request with task_id {json.dumps(task_id)} is no longer open, so the message was "
                            "not delivered. Send the full request again without task_id."
                        )
                except Exception as e:
                    reply = await self._report_failure(session, exchange, e)
            except asyncio.CancelledError:
                # Also reached when the cancellation arrives while a branch above cancels the remote task
                if exchange.task_id and exchange.state not in TERMINAL_STATES:
                    await self._cancel_on_cancellation(card, extensions, exchange.task_id)
                raise

        self._update_entry(entry, task_id, exchange)
        return self._result(reply, entry, current=exchange.task_id)

    async def _report_failure(self, session: Session, exchange: Exchange, error: Exception) -> str:
        """Raise if the remote task doesn't exist yet; otherwise cancel it and describe the failure."""
        if not exchange.received:
            raise A2AInvocationError(self._failure_text(error), tool_name=self.name) from error
        await self._cancel(session, exchange)
        return f"{self._failure_text(error)} The request was cancelled."

    async def _converse(
        self, session: Session, outgoing: Message, exchange: Exchange, hook_context: dict[str, Any]
    ) -> str:
        """Send the message, answer questions with the input handler, and return the reply text for the LLM."""
        await session.send(outgoing, exchange)
        handler = self.input_handler
        questions = 0
        while handler is not None and exchange.state == TaskState.TASK_STATE_INPUT_REQUIRED:
            if questions == _MAX_QUESTIONS:
                await self._cancel(session, exchange)
                return f"The remote agent asked more than {_MAX_QUESTIONS} questions, so the request was cancelled."
            questions += 1
            answer = await self._ask(handler, exchange, hook_context)
            if answer is None:
                await self._cancel(session, exchange)
                return "The user declined to answer the remote agent's question, so the request was cancelled."
            await session.send(answer, exchange)
        return await self._settle(session, exchange)

    @staticmethod
    async def _ask(handler: InputHandler, exchange: Exchange, hook_context: dict[str, Any]) -> Message | None:
        """Ask the input handler and turn its answer into the message for the waiting task."""
        parts = input_request_parts(exchange.status_message)
        request = A2AInputRequest(
            text=parts.text,
            schema=parts.schema,
            validation_error=parts.validation_error,
            task_id=exchange.task_id or "",
            context_id=exchange.context_id,
        )
        try:
            if inspect.iscoroutinefunction(handler) or inspect.iscoroutinefunction(type(handler).__call__):
                answer = await handler(request, hook_context)
            else:
                answer = await asyncio.to_thread(handler, request, hook_context)
                if inspect.isawaitable(answer):
                    answer = await answer
            if answer is None:
                return None
            try:
                if not isinstance(answer, str):
                    # Protobuf accepts NaN and infinity here and fails only when the request is sent
                    json.dumps(answer, allow_nan=False)
                return build_message(
                    answer,
                    task_id=exchange.task_id,
                    context_id=exchange.context_id,
                    structured=parts.schema is not None,
                    request_id=parts.request_id,
                )
            except Exception as e:
                msg = f"input_handler must return a string, a JSON value or None: {e}"
                raise TypeError(msg) from e
        except Exception as e:
            raise _HandlerError from e

    async def _settle(self, session: Session, exchange: Exchange) -> str:
        """Turn the final or waiting state of the task into the reply text, cancelling tasks nobody can continue."""
        status_text = message_text(exchange.status_message)
        if exchange.direct_reply is not None:
            return message_text(exchange.direct_reply) or "The remote agent replied without content."
        if exchange.state == TaskState.TASK_STATE_COMPLETED:
            artifacts = artifacts_text(exchange.artifacts)
            # Some agents repeat an artifact in the final status message
            if status_text in (artifacts, *(artifacts_text([artifact]) for artifact in exchange.artifacts)):
                status_text = ""
            return _join(artifacts, status_text) or "The remote agent completed the request without a reply."
        if exchange.state == TaskState.TASK_STATE_INPUT_REQUIRED:
            parts = input_request_parts(exchange.status_message)
            if parts.schema is None:
                question = parts.text or "The remote agent needs more input."
                hint = (
                    f"({self.name} is waiting for this answer. To answer, call {self.name} again with "
                    f"task_id {json.dumps(exchange.task_id)}.)"
                )
                return _join(artifacts_text(exchange.artifacts), question, hint)
            await self._cancel(session, exchange)
            reply = (
                "The remote agent asked for structured input that can't be given through this tool, "
                "so the request was cancelled."
            )
            return f"{reply} Its question was: {parts.text}" if parts.text else reply
        if exchange.state == TaskState.TASK_STATE_AUTH_REQUIRED:
            await self._cancel(session, exchange)
            return _join(
                "The remote agent needs authentication that this tool can't provide, so the request was cancelled.",
                status_text,
            )
        outcome = {
            TaskState.TASK_STATE_FAILED: "The remote agent failed to complete the request.",
            TaskState.TASK_STATE_REJECTED: "The remote agent rejected the request.",
            TaskState.TASK_STATE_CANCELED: "The request was cancelled.",
        }.get(exchange.state, "The remote agent stopped before the request was finished.")
        return _join(outcome, status_text, artifacts_text(exchange.artifacts))

    async def _cancel(self, session: Session, exchange: Exchange) -> None:
        if exchange.task_id and exchange.state not in TERMINAL_STATES:
            await session.cancel(exchange.task_id)
            exchange.state = TaskState.TASK_STATE_CANCELED

    async def _cancel_on_cancellation(self, card: AgentCard, extensions: list[str], task_id: str) -> None:
        # The call's HTTP client closes when the cancellation propagates, so the cancel request uses its own client
        # and runs as a separate task that a second cancellation can't interrupt
        cancellation = asyncio.ensure_future(cancel_detached(card, self.headers, extensions, task_id))
        _pending_cancellations.add(cancellation)
        cancellation.add_done_callback(_pending_cancellations.discard)
        try:
            await asyncio.shield(cancellation)
        except asyncio.CancelledError:
            pass

    @staticmethod
    def _forget(entry: _Entry, sent_task_id: str | None, exchange: Exchange) -> None:
        for task_id in (sent_task_id, exchange.task_id):
            if task_id:
                entry.tasks.pop(task_id, None)

    def _update_entry(self, entry: _Entry, sent_task_id: str | None, exchange: Exchange) -> None:
        self._forget(entry, sent_task_id, exchange)
        if sent_task_id is None and exchange.context_id:
            entry.context_id = exchange.context_id
        if exchange.state == TaskState.TASK_STATE_INPUT_REQUIRED and exchange.task_id:
            question = input_request_parts(exchange.status_message).text
            entry.tasks[exchange.task_id] = {
                "context_id": exchange.context_id,
                "question": question[:_MAX_QUESTION_CHARS],
            }

    @staticmethod
    def _unknown_task_reply(task_id: Any, entry: _Entry) -> str:
        reply = f"No request with task_id {json.dumps(task_id)} is waiting for an answer, so the message was not sent."
        if entry.tasks:
            return f"{reply} To start a new request, omit task_id."
        return f"{reply} Send the full request again without task_id."

    @staticmethod
    def _waiting_list(entry: _Entry, exclude: str | None = None) -> str:
        # JSON-encoded, so text from the remote agent can't break out of the quotes
        items = []
        for task_id, task in entry.tasks.items():
            if task_id != exclude:
                question = json.dumps(task.get("question") or "a question", ensure_ascii=False)
                items.append(f"task_id {json.dumps(task_id)} asked {question}")
        return f"Waiting for an answer: {'; '.join(items)}." if items else ""

    def _result(self, reply: str, entry: _Entry, current: str | None = None) -> dict[str, Any]:
        reminder = self._waiting_list(entry, exclude=current)
        if reminder:
            reply = f"{reply}\n\n({reminder})"
        return {"reply": reply, "a2a_state": entry.to_dict()}

    @staticmethod
    def _failure_text(error: Exception) -> str:
        return f"The remote agent could not be reached or sent an invalid reply: {error or type(error).__name__}."

    def _to_trace_dict(self) -> dict[str, Any]:
        """Describe the tool for tracing, without headers or the input handler."""
        return {
            "type": generate_qualified_class_name(type(self)),
            "data": {
                "name": self.name,
                "description": self.description,
                "url": self.url,
                "parameters": self.parameters,
            },
        }

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the tool to a dictionary.

        :returns: Dictionary with the tool type and every init parameter.
        """
        return {
            "type": generate_qualified_class_name(type(self)),
            "data": {
                "name": self.name,
                "url": self.url,
                "description": self._user_description,
                "headers": _serialize_headers(self.headers),
                "input_handler": serialize_callable(self.input_handler) if self.input_handler else None,
                "connection_timeout": self.connection_timeout,
                "invocation_timeout": self.invocation_timeout,
                "eager_connect": self.eager_connect,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "A2ATool":
        """
        Deserialize the tool from a dictionary.

        The Agent Card is loaded only if `eager_connect` is True.

        :param data: Dictionary created by `to_dict()`.
        :returns: The tool.
        """
        params = dict(data["data"])
        params["headers"] = _deserialize_headers(params.get("headers"))
        if params.get("input_handler"):
            params["input_handler"] = deserialize_callable(params["input_handler"])
        return cls(**params)


def _join(*texts: str) -> str:
    return "\n\n".join(text for text in texts if text)


def _titled(title: str, text: str) -> str:
    return ": ".join(part for part in (title, text) if part)


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None
