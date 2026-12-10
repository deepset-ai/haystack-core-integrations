# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import ipaddress
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import httpx
from google.protobuf import struct_pb2
from google.protobuf.json_format import MessageToDict, ParseDict
from haystack import logging
from haystack.utils import Secret

from a2a.client import A2ACardResolver, Client, ClientCallContext, ClientConfig, ClientFactory
from a2a.client.service_parameters import ServiceParametersFactory, with_a2a_extensions
from a2a.types import (
    AgentCard,
    Artifact,
    CancelTaskRequest,
    GetTaskRequest,
    Message,
    Part,
    Role,
    SendMessageRequest,
    StreamResponse,
    TaskState,
)
from a2a.utils.constants import TransportProtocol
from a2a.utils.errors import TaskNotCancelableError, TaskNotFoundError

from .errors import A2AConnectionError

logger = logging.getLogger(__name__)

STRUCTURED_INPUT_URI = "https://github.com/a2aproject/experimental-ext-structured-input/tree/main/v1"

# Defined here because a2a-sdk 1.1.0 doesn't export these sets.
TERMINAL_STATES = frozenset(
    {
        TaskState.TASK_STATE_COMPLETED,
        TaskState.TASK_STATE_FAILED,
        TaskState.TASK_STATE_CANCELED,
        TaskState.TASK_STATE_REJECTED,
    }
)
INTERRUPTED_STATES = frozenset({TaskState.TASK_STATE_INPUT_REQUIRED, TaskState.TASK_STATE_AUTH_REQUIRED})

_SUPPORTED_BINDINGS = frozenset({TransportProtocol.JSONRPC.value, TransportProtocol.HTTP_JSON.value})
_MAX_PORT = 65535
_CANCEL_TIMEOUT = 5.0
_POLL_MIN_DELAY = 0.5
_POLL_MAX_DELAY = 5.0


class _Origin(NamedTuple):
    scheme: str
    host: str
    port: int


def origin(url: str) -> _Origin | None:
    """
    Return the origin of an http or https URL, parsed the way httpx sends requests.

    :param url: The URL.
    :returns: Scheme, host and port, or None if the URL is not a usable http or https URL. URLs with credentials are
        not usable, because httpx would replace the configured `Authorization` header with them.
    """
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError, ValueError):
        return None
    if parsed.scheme not in ("http", "https") or not parsed.raw_host or parsed.userinfo:
        return None
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    if not 1 <= port <= _MAX_PORT:
        return None
    host = parsed.raw_host.decode("ascii").lower()
    try:
        host = ipaddress.ip_address(host).compressed
    except ValueError:
        pass
    return _Origin(parsed.scheme, host, port)


def is_agent_url(url: str) -> bool:
    """
    Check that a URL can be configured as the URL of a remote agent.

    :param url: The base URL of an agent, or the full URL of its Agent Card.
    :returns: False if `origin()` rejects the URL, if it has a fragment, or if it has a query string and is not an
        Agent Card URL, whose path ends with `.json`. The Agent Card path can't be appended to such a base URL.
    """
    if origin(url) is None or "#" in url:
        return False
    # httpx reports a bare trailing "?" as an empty query, so the string is checked
    return "?" not in url or httpx.URL(url).path.endswith(".json")


def resolve_headers(headers: dict[str, str | Secret] | None) -> dict[str, str]:
    """
    Resolve `Secret` header values.

    :param headers: Header names mapped to plain strings or `Secret`s.
    :returns: Header names mapped to plain strings. A `Secret` that resolves to nothing becomes an empty string.
    """
    resolved = {}
    for name, value in (headers or {}).items():
        resolved_value = value.resolve_value() if isinstance(value, Secret) else value
        if resolved_value is None:
            logger.warning("Header '{header}' resolved to None and is sent as an empty string.", header=name)
            resolved_value = ""
        resolved[name] = resolved_value
    return resolved


@asynccontextmanager
async def http_client(
    headers: dict[str, str | Secret] | None, connection_timeout: float, read_timeout: float | None
) -> AsyncIterator[httpx.AsyncClient]:
    """
    Open an HTTP client that sends `headers` with every request and never follows redirects.

    :param headers: Headers sent with every request.
    :param connection_timeout: Seconds allowed for connecting.
    :param read_timeout: Seconds allowed between two chunks of a response, or None when the caller bounds the time.
    """
    timeout = httpx.Timeout(read_timeout, connect=connection_timeout)
    async with httpx.AsyncClient(headers=resolve_headers(headers), timeout=timeout, follow_redirects=False) as client:
        yield client


async def fetch_card(http: httpx.AsyncClient, url: str, *, same_origin_only: bool, timeout: float) -> AgentCard:
    """
    Fetch the Agent Card of a remote agent and keep only the interfaces the tool may use.

    `url` is the base URL of the agent, or the full URL of its Agent Card when the URL path ends with `.json`.
    An `https` URL never accepts a plain `http` interface. With `same_origin_only`, interfaces on another
    origin are dropped, so headers configured for `url` are never sent to another host.

    :param http: The HTTP client of the current call.
    :param url: The URL the tool was configured with.
    :param same_origin_only: Whether to drop interfaces on another origin.
    :param timeout: Seconds allowed for the request.
    :returns: A copy of the card with only the usable interfaces.
    :raises A2AConnectionError: If the card can't be fetched or parsed, or no interface is usable.
    """
    base = origin(url)
    if base is None or not is_agent_url(url):
        msg = f"Invalid URL for an A2A agent: {url}"
        raise A2AConnectionError(msg)
    if httpx.URL(url).path.endswith(".json"):
        resolver = A2ACardResolver(http, url, agent_card_path="")
    else:
        resolver = A2ACardResolver(http, url)
    try:
        card = await resolver.get_agent_card(http_kwargs={"timeout": timeout})
    except Exception as e:
        msg = f"Could not load the Agent Card of the A2A agent at {url}: {e}"
        raise A2AConnectionError(msg) from e

    usable = []
    for interface in card.supported_interfaces:
        interface_origin = origin(interface.url)
        if interface_origin is None or interface.protocol_binding not in _SUPPORTED_BINDINGS:
            continue
        if base.scheme == "https" and interface_origin.scheme != "https":
            continue
        if same_origin_only and interface_origin != base:
            continue
        usable.append(interface)
    if not usable:
        reason = " on the same origin, which is required when headers are set" if same_origin_only else ""
        msg = f"The Agent Card of the A2A agent at {url} names no usable interface{reason}."
        raise A2AConnectionError(msg)

    filtered = AgentCard()
    filtered.CopyFrom(card)
    del filtered.supported_interfaces[:]
    filtered.supported_interfaces.extend(usable)
    try:
        # The SDK decides which protocol versions it can talk to; this does no I/O
        _create_client(http, filtered)
    except ValueError as e:
        msg = f"The Agent Card of the A2A agent at {url} names no usable interface: {e}"
        raise A2AConnectionError(msg) from e
    return filtered


def supports_structured_input(card: AgentCard) -> bool:
    """
    Check whether the card declares the Structured Input extension.

    :param card: The Agent Card.
    :returns: True if the extension is declared.
    """
    return any(extension.uri == STRUCTURED_INPUT_URI for extension in card.capabilities.extensions)


def _extension_metadata(part: Part) -> dict[str, Any]:
    if not part.HasField("metadata"):
        return {}
    value = MessageToDict(part.metadata).get(STRUCTURED_INPUT_URI)
    return value if isinstance(value, dict) else {}


def _part_text(part: Part) -> str:
    kind = part.WhichOneof("content")
    if kind == "text":
        return part.text
    if kind == "data":
        return json.dumps(MessageToDict(part.data), ensure_ascii=False)
    if kind == "url":
        return f"[{part.filename or 'file'}: {part.url}]"
    if kind == "raw":
        return f"[{part.filename or 'binary content'} ({part.media_type or 'unknown type'}), not shown]"
    return ""


def message_text(message: Message | None) -> str:
    """
    Return the readable content of a message, without Structured Input parts.

    :param message: The message, or None.
    :returns: The text of the message parts, one part per line.
    """
    if message is None:
        return ""
    texts = (_part_text(part) for part in message.parts if not _extension_metadata(part))
    return "\n".join(text for text in texts if text).strip()


def artifacts_text(artifacts: list[Artifact]) -> str:
    """
    Return the readable content of task artifacts.

    :param artifacts: The artifacts of a task.
    :returns: The text of all artifacts, separated by blank lines.
    """
    texts = ("\n".join(t for t in (_part_text(p) for p in artifact.parts) if t) for artifact in artifacts)
    return "\n\n".join(text for text in texts if text).strip()


@dataclass
class InputRequestParts:
    """What a remote task asks for while it waits for input."""

    text: str
    schema: dict[str, Any] | None = None
    request_id: str | None = None
    validation_error: dict[str, Any] | None = None


def input_request_parts(message: Message | None) -> InputRequestParts:
    """
    Split the status message of a waiting task into its question, schema and validation error.

    :param message: The status message of a task in `TASK_STATE_INPUT_REQUIRED`.
    :returns: The parts of the request.
    """
    request = InputRequestParts(text=message_text(message))
    for part in message.parts if message is not None else []:
        metadata = _extension_metadata(part)
        if part.WhichOneof("content") != "data" or not metadata:
            continue
        value = MessageToDict(part.data)
        if metadata.get("type") == "input_schema" and isinstance(value, dict):
            request.schema = value
            request_id = metadata.get("id")
            request.request_id = request_id if isinstance(request_id, str) else None
        elif metadata.get("type") == "validation_error" and isinstance(value, dict):
            request.validation_error = value
    return request


def build_message(
    content: Any,
    *,
    task_id: str | None,
    context_id: str | None,
    structured: bool = False,
    request_id: str | None = None,
) -> Message:
    """
    Build a user message.

    A string becomes a text part and any other JSON value a data part. With `structured`, the content is always a
    data part, tagged as the response to a Structured Input request.

    :param content: The message content.
    :param task_id: The task the message continues, if any.
    :param context_id: The context of the message, if any.
    :param structured: Whether the message answers a Structured Input request.
    :param request_id: The id of the Structured Input request being answered, if any.
    :returns: The message.
    """
    if isinstance(content, str) and not structured:
        part = Part(text=content)
    else:
        part = Part(data=ParseDict(content, struct_pb2.Value()))
        if structured:
            metadata = {"type": "structured_input"}
            if request_id:
                metadata["id"] = request_id
            part.metadata.update({STRUCTURED_INPUT_URI: metadata})
    message = Message(message_id=str(uuid.uuid4()), role=Role.ROLE_USER, parts=[part])
    if task_id:
        message.task_id = task_id
    if context_id:
        message.context_id = context_id
    return message


@dataclass
class Exchange:
    """The state of a remote task as seen by one call, updated from every event the agent sends."""

    task_id: str | None = None
    context_id: str | None = None
    state: TaskState = TaskState.TASK_STATE_UNSPECIFIED
    status_message: Message | None = None
    artifacts: list[Artifact] = field(default_factory=list)
    direct_reply: Message | None = None
    received: bool = False

    @property
    def settled(self) -> bool:
        """Whether the agent replied directly, or the task reached a final or waiting state."""
        return self.direct_reply is not None or self.state in TERMINAL_STATES | INTERRUPTED_STATES

    def start_turn(self) -> None:
        """Forget the state of the previous turn before sending the next message to the same task."""
        self.state = TaskState.TASK_STATE_UNSPECIFIED
        self.status_message = None
        self.direct_reply = None

    def apply(self, event: StreamResponse) -> None:
        """
        Update the exchange from one event.

        :param event: An event sent by the agent.
        :raises ValueError: If the event is empty.
        """
        kind = event.WhichOneof("payload")
        if kind is None:
            msg = "The agent sent an empty event."
            raise ValueError(msg)
        self.received = True
        if kind == "task":
            task = event.task
            self._set_ids(task.id, task.context_id)
            self.state = task.status.state
            self.status_message = task.status.message if task.status.HasField("message") else None
            self.artifacts = [_copy_artifact(artifact) for artifact in task.artifacts]
        elif kind == "status_update":
            update = event.status_update
            self._set_ids(update.task_id, update.context_id)
            self.state = update.status.state
            self.status_message = update.status.message if update.status.HasField("message") else None
        elif kind == "artifact_update":
            self._set_ids(event.artifact_update.task_id, event.artifact_update.context_id)
            self._apply_artifact(event.artifact_update.artifact, append=event.artifact_update.append)
        elif kind == "message":
            self.direct_reply = event.message
            self._set_ids(event.message.task_id, event.message.context_id)

    def _set_ids(self, task_id: str, context_id: str) -> None:
        self.task_id = task_id or self.task_id
        self.context_id = context_id or self.context_id

    def _apply_artifact(self, artifact: Artifact, *, append: bool) -> None:
        existing = next(
            (a for a in self.artifacts if artifact.artifact_id and a.artifact_id == artifact.artifact_id), None
        )
        if existing is None:
            self.artifacts.append(_copy_artifact(artifact))
            return
        if not append:
            existing.CopyFrom(artifact)
            return
        for part in artifact.parts:
            last = existing.parts[-1] if existing.parts else None
            # Streamed text arrives in chunks: join them so the reply reads as one text
            if last is not None and last.HasField("text") and part.HasField("text"):
                last.text += part.text
            else:
                existing.parts.append(part)


def _copy_artifact(artifact: Artifact) -> Artifact:
    copy = Artifact()
    copy.CopyFrom(artifact)
    return copy


class Session:
    """An A2A client for one tool call, bound to the HTTP client of that call."""

    def __init__(self, client: Client, context: ClientCallContext | None, invocation_timeout: float) -> None:
        self._client = client
        self._context = context
        self._invocation_timeout = invocation_timeout

    async def send(self, message: Message, exchange: Exchange) -> None:
        """
        Send a message and follow the task until the agent replies or the task is final or waiting.

        If the stream ends before that, the task is polled. The whole exchange is bounded by the invocation timeout.

        :param message: The message to send.
        :param exchange: Updated with every event, so the caller knows the task id as soon as the agent sends it.
        :raises TimeoutError: If the exchange takes longer than the invocation timeout.
        """
        exchange.start_turn()
        async with asyncio.timeout(self._invocation_timeout):
            events = self._client.send_message(SendMessageRequest(message=message), context=self._context)
            got_event = False
            try:
                async for event in events:
                    exchange.apply(event)
                    got_event = True
                    if exchange.settled:
                        return
            finally:
                # a2a-sdk 1.1.0 doesn't close the stream when the iteration stops early
                aclose = getattr(events, "aclose", None)
                if aclose is not None:
                    await aclose()
            if not got_event:
                msg = "The agent closed the connection without sending a reply."
                raise ValueError(msg)
            delay = _POLL_MIN_DELAY
            while not exchange.settled and exchange.task_id:
                await asyncio.sleep(delay)
                task = await self._client.get_task(GetTaskRequest(id=exchange.task_id), context=self._context)
                exchange.apply(StreamResponse(task=task))
                delay = min(delay * 2, _POLL_MAX_DELAY)

    async def cancel(self, task_id: str) -> None:
        """
        Ask the agent to cancel a task. Never raises.

        :param task_id: The task to cancel.
        """
        await _cancel(self._client, self._context, task_id)


async def _cancel(client: Client, context: ClientCallContext | None, task_id: str) -> None:
    try:
        await asyncio.wait_for(client.cancel_task(CancelTaskRequest(id=task_id), context=context), _CANCEL_TIMEOUT)
    except (TaskNotCancelableError, TaskNotFoundError):
        pass
    except Exception as e:
        _log_failed_cancel(task_id, e)


def _log_failed_cancel(task_id: str, error: Exception) -> None:
    # A timeout has no text of its own
    reason = str(error) or type(error).__name__
    logger.warning("Could not cancel remote A2A task {task_id}: {error}", task_id=task_id, error=reason)


def _call_context(extensions: list[str]) -> ClientCallContext | None:
    if not extensions:
        return None
    return ClientCallContext(service_parameters=ServiceParametersFactory.create([with_a2a_extensions(extensions)]))


def _create_client(http: httpx.AsyncClient, card: AgentCard) -> Client:
    config = ClientConfig(
        httpx_client=http,
        streaming=True,
        supported_protocol_bindings=[TransportProtocol.JSONRPC, TransportProtocol.HTTP_JSON],
    )
    return ClientFactory(config).create(card)


def create_session(
    http: httpx.AsyncClient, card: AgentCard, *, extensions: list[str], invocation_timeout: float
) -> Session:
    """
    Create an A2A client for one call.

    :param http: The HTTP client of the call. It is owned by the caller and closed by it.
    :param card: The Agent Card, with only the usable interfaces.
    :param extensions: URIs of the A2A extensions to activate.
    :param invocation_timeout: Seconds allowed for one exchange with the agent.
    :returns: The session.
    """
    return Session(_create_client(http, card), _call_context(extensions), invocation_timeout)


async def cancel_detached(
    card: AgentCard, headers: dict[str, str | Secret] | None, extensions: list[str], task_id: str
) -> None:
    """
    Cancel a task with a new HTTP client, for when the caller's client is being closed.

    :param card: The Agent Card, with only the usable interfaces.
    :param headers: Headers sent with the request.
    :param extensions: URIs of the A2A extensions to activate.
    :param task_id: The task to cancel.
    """
    try:
        # No read timeout: the cancel request is bounded as a whole
        async with http_client(headers, _CANCEL_TIMEOUT, None) as http:
            session = create_session(http, card, extensions=extensions, invocation_timeout=_CANCEL_TIMEOUT)
            await session.cancel(task_id)
    except Exception as e:
        _log_failed_cancel(task_id, e)
