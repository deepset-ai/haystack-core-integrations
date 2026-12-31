# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
import time
import uuid
from typing import Any

import pytest
from haystack import component
from haystack.components.agents import Agent
from haystack.components.agents.state import State
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage, ToolCall

from haystack_integrations.hooks.supermemory import SupermemoryCaptureHook, SupermemoryRecallHook
from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore, SupermemoryMemoryStoreError

_SCHEMA = {"namespace": {"type": str}, "session_id": {"type": str}}


def _state(messages: list[ChatMessage], **data: Any) -> State:
    return State(schema=_SCHEMA, data={"messages": messages, **data})


def _memory(text: str, memory_id: str) -> ChatMessage:
    return ChatMessage.from_system(text, meta={"supermemory": {"id": memory_id, "result_type": "memory"}})


@component
class _RecordingChatGenerator:
    def __init__(self) -> None:
        self.received: list[list[ChatMessage]] = []

    @component.output_types(replies=list[ChatMessage])
    def run(self, messages: list[ChatMessage], tools: Any = None, **kwargs: Any) -> dict[str, list[ChatMessage]]:  # noqa: ARG002
        self.received.append(list(messages))
        return {"replies": [ChatMessage.from_assistant("Try a banana with yogurt.")]}

    @component.output_types(replies=list[ChatMessage])
    async def run_async(
        self, messages: list[ChatMessage], tools: Any = None, **kwargs: Any
    ) -> dict[str, list[ChatMessage]]:
        return self.run(messages=messages, tools=tools, **kwargs)


class TestSupermemoryRecallHook:
    @pytest.mark.parametrize(
        ("mode", "expected_query", "include_profile"),
        [("full", "Snack ideas?", True), ("query", "Snack ideas?", False), ("profile", None, False)],
    )
    @pytest.mark.asyncio
    async def test_run_inserts_memories_after_system_prompt(
        self, store, call, mock_store_method, mode, expected_query, include_profile
    ):
        search = mock_store_method("search_memories", [_memory("Sam is allergic to peanuts.", "m1")])
        filters = {"field": "topic", "operator": "==", "value": "food"}
        hook = SupermemoryRecallHook(
            memory_store=store, mode=mode, top_k=3, threshold=0.4, buckets=["diet"], filters=filters, prompt="Memories:"
        )
        state = _state(
            [
                ChatMessage.from_system("You are a coach."),
                ChatMessage.from_user("Hi"),
                ChatMessage.from_assistant("Hello!"),
                ChatMessage.from_user("Snack ideas?"),
            ],
            namespace="sam",
        )

        await call(hook, "run", state)

        search.assert_called_once_with(
            query=expected_query,
            namespace="sam",
            top_k=3,
            search_mode="memories",
            threshold=0.4,
            rerank=None,
            rewrite_query=None,
            include_profile=include_profile,
            buckets=["diet"],
            filters=filters,
        )
        messages = state.get("messages")
        assert [m.text for m in messages] == [
            "You are a coach.",
            "Memories:\n- Sam is allergic to peanuts.",
            "Hi",
            "Hello!",
            "Snack ideas?",
        ]
        assert messages[1].is_from("system")

    @pytest.mark.asyncio
    async def test_run_replaces_memories_from_an_earlier_run(self, store, call, mock_store_method):
        mock_store_method("search_memories", [])
        hook = SupermemoryRecallHook(memory_store=store)
        old = ChatMessage.from_system("Old memories", meta={"supermemory_recall": True})
        state = _state([old, ChatMessage.from_user("Hi")], namespace="sam")

        await call(hook, "run", state)

        assert [m.text for m in state.get("messages")] == ["Hi"]

    @pytest.mark.asyncio
    async def test_query_mode_without_user_message_skips_search(self, store, call, mock_store_method):
        search = mock_store_method("search_memories", [])
        hook = SupermemoryRecallHook(memory_store=store, mode="query")
        reminder = ChatMessage.from_user("Call `save` first.", meta={"system_reminder": True})
        state = _state([ChatMessage.from_system("Prompt"), reminder], namespace="sam")

        await call(hook, "run", state)

        search.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_namespace_raises(self, store, call):
        with pytest.raises(ValueError, match="No namespace in Agent State key 'user_id'"):
            await call(SupermemoryRecallHook(memory_store=store, namespace_key="user_id"), "run", _state([]))

    @pytest.mark.asyncio
    async def test_store_error_is_logged_or_raised(self, store, call, mock_store_method, caplog):
        mock_store_method("search_memories").side_effect = SupermemoryMemoryStoreError("down")
        messages = [ChatMessage.from_user("Hi")]
        state = _state(list(messages), namespace="sam")

        await call(SupermemoryRecallHook(memory_store=store), "run", state)
        assert state.get("messages") == messages
        assert "Recalling memories failed" in caplog.text

        with pytest.raises(SupermemoryMemoryStoreError, match="down"):
            await call(SupermemoryRecallHook(memory_store=store, raise_on_failure=True), "run", state)

    def test_to_dict_from_dict_round_trip(self, store):
        hook = SupermemoryRecallHook(
            memory_store=store,
            mode="query",
            top_k=8,
            search_mode="hybrid",
            threshold=0.3,
            rerank="order",
            rewrite_query=True,
            buckets=["diet"],
            filters={"field": "topic", "operator": "==", "value": "food"},
            namespace_key="user_id",
            prompt="Known facts:",
            raise_on_failure=True,
        )

        data = hook.to_dict()
        assert data == {
            "type": "haystack_integrations.hooks.supermemory.memory_hooks.SupermemoryRecallHook",
            "init_parameters": {
                "memory_store": store.to_dict(),
                "mode": "query",
                "top_k": 8,
                "search_mode": "hybrid",
                "threshold": 0.3,
                "rerank": "order",
                "rewrite_query": True,
                "buckets": ["diet"],
                "filters": {"field": "topic", "operator": "==", "value": "food"},
                "namespace_key": "user_id",
                "prompt": "Known facts:",
                "raise_on_failure": True,
            },
        }
        restored = SupermemoryRecallHook.from_dict(data)
        assert restored.to_dict() == data
        assert isinstance(restored.memory_store, SupermemoryMemoryStore)


class TestSupermemoryCaptureHook:
    @pytest.mark.asyncio
    async def test_run_stores_the_last_turn(self, store, call, mock_store_method):
        add = mock_store_method("add_memories", "doc_1")
        hook = SupermemoryCaptureHook(
            memory_store=store,
            document_id_key="session_id",
            metadata={"source": "agent"},
            metadata_fields=["channel"],
            include_tool_results=True,
        )
        turn = [
            ChatMessage.from_user("Weather in Berlin?"),
            ChatMessage.from_assistant(tool_calls=[ToolCall(tool_name="weather", arguments={})]),
            ChatMessage.from_tool("Sunny", origin=ToolCall(tool_name="weather", arguments={})),
            ChatMessage.from_user("Call `save` first.", meta={"system_reminder": True}),
            ChatMessage.from_assistant("It's sunny."),
        ]
        history = [
            ChatMessage.from_system("Prompt"),
            ChatMessage.from_system("Memories", meta={"supermemory_recall": True}),
            ChatMessage.from_user("Hi"),
            ChatMessage.from_assistant("Hello!"),
        ]
        state = _state(history + turn, namespace="alice", session_id="chat-1")

        await call(hook, "run", state)

        add.assert_called_once_with(
            messages=turn,
            namespace="alice",
            document_id="chat-1",
            metadata={"source": "agent"},
            metadata_fields=["channel"],
            include_tool_results=True,
        )

    @pytest.mark.asyncio
    async def test_run_without_session_key_or_user_message(self, store, call, mock_store_method):
        add = mock_store_method("add_memories", "doc_1")
        hook = SupermemoryCaptureHook(memory_store=store)

        await call(hook, "run", _state([ChatMessage.from_system("Prompt")], namespace="alice"))
        add.assert_not_called()

        await call(hook, "run", _state([ChatMessage.from_user("Hi")], namespace="alice", session_id="chat-1"))
        assert add.call_args.kwargs["document_id"] is None

    @pytest.mark.asyncio
    async def test_missing_namespace_raises(self, store, call):
        with pytest.raises(ValueError, match="No namespace in Agent State key 'namespace'"):
            await call(SupermemoryCaptureHook(memory_store=store), "run", _state([ChatMessage.from_user("Hi")]))

    @pytest.mark.asyncio
    async def test_store_error_is_logged_or_raised(self, store, call, mock_store_method, caplog):
        mock_store_method("add_memories").side_effect = SupermemoryMemoryStoreError("down")
        state = _state([ChatMessage.from_user("Hi")], namespace="alice")

        await call(SupermemoryCaptureHook(memory_store=store), "run", state)
        assert "Saving the conversation failed" in caplog.text

        with pytest.raises(SupermemoryMemoryStoreError, match="down"):
            await call(SupermemoryCaptureHook(memory_store=store, raise_on_failure=True), "run", state)

    def test_to_dict_from_dict_round_trip(self, store):
        hook = SupermemoryCaptureHook(
            memory_store=store,
            namespace_key="user_id",
            document_id_key="session_id",
            metadata={"source": "agent"},
            metadata_fields=["channel"],
            include_tool_results=True,
            raise_on_failure=True,
        )

        data = hook.to_dict()
        assert data["type"] == "haystack_integrations.hooks.supermemory.memory_hooks.SupermemoryCaptureHook"
        restored = SupermemoryCaptureHook.from_dict(data)
        assert restored.to_dict() == data
        assert isinstance(restored.memory_store, SupermemoryMemoryStore)


class TestHooksInAgent:
    @pytest.mark.asyncio
    async def test_agent_recalls_and_captures(self, store, is_async, mock_store_method):
        mock_store_method("search_memories", [_memory("Sam is allergic to peanuts.", "m1")])
        add = mock_store_method("add_memories", "doc_1")
        generator = _RecordingChatGenerator()
        agent = Agent(
            chat_generator=generator,
            system_prompt="You are a running coach.",
            state_schema=_SCHEMA,
            hooks={
                "before_run": [SupermemoryRecallHook(memory_store=store)],
                "after_run": [SupermemoryCaptureHook(memory_store=store, document_id_key="session_id")],
            },
        )
        inputs = {"messages": [ChatMessage.from_user("Snack ideas?")], "namespace": "sam", "session_id": "chat-1"}

        result = await agent.run_async(**inputs) if is_async else agent.run(**inputs)

        sent = generator.received[0]
        assert [m.role.value for m in sent] == ["system", "system", "user"]
        assert sent[1].text.endswith("- Sam is allergic to peanuts.")
        assert result["last_message"].text == "Try a banana with yogurt."
        stored = add.call_args.kwargs
        assert [m.text for m in stored["messages"]] == ["Snack ideas?", "Try a banana with yogurt."]
        assert (stored["namespace"], stored["document_id"]) == ("sam", "chat-1")

    def test_agent_serialization_round_trip(self, store, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        agent = Agent(
            chat_generator=OpenAIChatGenerator(),
            state_schema=_SCHEMA,
            hooks={
                "before_run": [SupermemoryRecallHook(memory_store=store, mode="profile")],
                "after_run": [SupermemoryCaptureHook(memory_store=store)],
            },
        )

        restored = Agent.from_dict(agent.to_dict())

        assert isinstance(restored.hooks["before_run"][0], SupermemoryRecallHook)
        assert restored.hooks["before_run"][0].mode == "profile"
        assert isinstance(restored.hooks["after_run"][0], SupermemoryCaptureHook)

    def test_hooks_reject_other_hook_points(self, store):
        with pytest.raises(ValueError, match="before_llm"):
            Agent(
                chat_generator=_RecordingChatGenerator(),
                hooks={"before_llm": [SupermemoryCaptureHook(memory_store=store)]},
            )


@pytest.mark.skipif(
    not os.environ.get("SUPERMEMORY_API_KEY"),
    reason="Set SUPERMEMORY_API_KEY to run integration tests.",
)
@pytest.mark.integration
class TestHooksIntegration:
    def test_agent_remembers_across_sessions(self):
        store = SupermemoryMemoryStore(dreaming="instant")
        namespace = f"haystack_test_{uuid.uuid4().hex}"
        generator = _RecordingChatGenerator()
        agent = Agent(
            chat_generator=generator,
            state_schema=_SCHEMA,
            hooks={
                "before_run": [SupermemoryRecallHook(memory_store=store, mode="query")],
                "after_run": [SupermemoryCaptureHook(memory_store=store, raise_on_failure=True)],
            },
        )
        try:
            agent.run(messages=[ChatMessage.from_user("I'm Sam and I'm allergic to peanuts.")], namespace=namespace)

            deadline = time.monotonic() + 120
            while time.monotonic() < deadline and not store.search_memories(
                query="allergies", namespace=namespace, search_mode="memories"
            ):
                time.sleep(5)

            agent.run(messages=[ChatMessage.from_user("What allergies do I have?")], namespace=namespace)
            recalled = [m.text or "" for m in generator.received[-1] if m.is_from("system")]
            assert any("peanut" in text.lower() for text in recalled)
        finally:
            store.delete_all_memories(namespace=namespace)
