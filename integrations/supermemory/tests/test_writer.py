# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from haystack.dataclasses import ChatMessage

from haystack_integrations.components.writers.supermemory import SupermemoryMemoryWriter
from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore


class TestSupermemoryMemoryWriter:
    def test_warm_up(self, store, mock_supermemory_class, mock_async_supermemory_class):
        SupermemoryMemoryWriter(memory_store=store).warm_up()
        assert store._client is mock_supermemory_class.return_value
        assert store._async_client is mock_async_supermemory_class.return_value

    @pytest.mark.asyncio
    async def test_run(self, store, call, mock_store_method):
        add = mock_store_method("add_memories", "doc_1")
        writer = SupermemoryMemoryWriter(memory_store=store, metadata_fields=["channel"], include_tool_results=True)
        messages = [ChatMessage.from_user("I'm moving to Berlin.")]

        result = await call(
            writer, "run", messages=messages, namespace="alice", document_id="chat-42", metadata={"topic": "moving"}
        )

        assert result == {"document_id": "doc_1"}
        add.assert_called_once_with(
            messages=messages,
            namespace="alice",
            document_id="chat-42",
            metadata={"topic": "moving"},
            metadata_fields=["channel"],
            include_tool_results=True,
        )

    @pytest.mark.asyncio
    async def test_run_returns_none_when_nothing_stored(self, store, call, mock_store_method):
        mock_store_method("add_memories", None)
        writer = SupermemoryMemoryWriter(memory_store=store)
        assert await call(writer, "run", messages=[], namespace="alice") == {"document_id": None}

    def test_to_dict_from_dict_round_trip(self, monkeypatch, mock_supermemory_client):  # noqa: ARG002
        monkeypatch.setenv("SUPERMEMORY_API_KEY", "test-key")
        store = SupermemoryMemoryStore(dreaming="instant")
        writer = SupermemoryMemoryWriter(memory_store=store, metadata_fields=["channel"], include_tool_results=True)

        data = writer.to_dict()
        assert data == {
            "type": "haystack_integrations.components.writers.supermemory.writer.SupermemoryMemoryWriter",
            "init_parameters": {
                "memory_store": store.to_dict(),
                "metadata_fields": ["channel"],
                "include_tool_results": True,
            },
        }

        restored = SupermemoryMemoryWriter.from_dict(data)
        assert restored.to_dict() == data
        assert isinstance(restored.memory_store, SupermemoryMemoryStore)
