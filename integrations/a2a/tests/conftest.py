# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from haystack import component
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage, ToolCall
from haystack.tools import Tool, Toolset

from haystack_integrations.tools.a2a import A2ATool

from .a2a_server import Server, start_server

DONE = ChatMessage.from_assistant("done")

# A scripted LLM reply: a message, or a function that builds it from the conversation so far
Reply = ChatMessage | Callable[[list[ChatMessage]], ChatMessage]


@pytest.fixture
def a2a_server() -> Iterator[Server]:
    server = start_server()
    yield server
    server.stop()


@pytest.fixture
def make_server() -> Iterator[Any]:
    servers: list[Server] = []

    def _make(**kwargs: Any) -> Server:
        server = start_server(**kwargs)
        servers.append(server)
        return server

    yield _make
    for server in servers:
        server.stop()


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def use_async(request) -> bool:
    return request.param


def calls(*items: tuple[str, dict[str, Any]]) -> ChatMessage:
    """An assistant message with one tool call per item, as an LLM would emit them in one step."""
    return ChatMessage.from_assistant(
        tool_calls=[ToolCall(tool_name=name, arguments=args, id=f"call_{i}") for i, (name, args) in enumerate(items)]
    )


@component
class ScriptedChatGenerator:
    """A chat generator that replies with a fixed list of replies."""

    def __init__(self, replies: list[Reply]) -> None:
        self.replies = list(replies)

    @component.output_types(replies=list[ChatMessage])
    def run(self, messages: list[ChatMessage], tools: Any = None, **kwargs: Any) -> dict[str, list[ChatMessage]]:  # noqa: ARG002
        reply = self.replies.pop(0)
        return {"replies": [reply(messages) if callable(reply) else reply]}

    @component.output_types(replies=list[ChatMessage])
    async def run_async(
        self, messages: list[ChatMessage], tools: Any = None, **kwargs: Any
    ) -> dict[str, list[ChatMessage]]:
        return self.run(messages, tools, **kwargs)


def make_agent(tools: list[Tool] | Toolset, *steps: Reply, **kwargs: Any) -> Agent:
    """An Agent whose LLM emits `steps` and then a final answer, with the State key of every A2A tool declared."""
    schema: dict[str, Any] = {}
    for tool in tools:
        if isinstance(tool, A2ATool):
            schema.update(tool.state_schema())
    return Agent(chat_generator=ScriptedChatGenerator([*steps, DONE]), tools=tools, state_schema=schema, **kwargs)


async def run_agent(agent: Agent, *, use_async: bool, messages: list[ChatMessage] | None = None, **kwargs: Any) -> Any:
    """Run the Agent through `run_async`, or through `run` in a worker thread so the test's event loop keeps going."""
    if messages is None:
        messages = [ChatMessage.from_user("start")]
    if use_async:
        return await agent.run_async(messages=messages, **kwargs)
    return await asyncio.to_thread(agent.run, messages=messages, **kwargs)


def tool_results(messages: list[ChatMessage]) -> list[str]:
    return [result.result for message in messages for result in message.tool_call_results]
