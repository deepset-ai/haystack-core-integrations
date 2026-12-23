# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from haystack.dataclasses import ChatMessage
from haystack.tools import Tool
from haystack.tools.errors import ToolInvocationError

from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore
from haystack_integrations.tools.supermemory import SupermemoryMemoryRetrieverTool


class TestSupermemoryMemoryRetrieverTool:
    def test_init_default(self, store):
        tool = SupermemoryMemoryRetrieverTool(memory_store=store)
        assert isinstance(tool, Tool)
        assert tool.top_k == 5
        assert tool.name == "retrieve_memories"
        assert set(tool.parameters["properties"]) == {"query", "top_k"}
        assert "required" not in tool.parameters
        assert tool.inputs_from_state == {"namespace": "namespace"}

    def test_init_custom(self, store):
        parameters = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
        tool = SupermemoryMemoryRetrieverTool(
            memory_store=store,
            top_k=10,
            name="recall",
            description="Custom description",
            parameters=parameters,
            inputs_from_state={"user_id": "namespace"},
        )
        assert tool.top_k == 10
        assert tool.name == "recall"
        assert tool.description == "Custom description"
        assert tool.parameters == parameters
        assert tool.parameters is not parameters
        assert tool.inputs_from_state == {"user_id": "namespace"}

    @pytest.mark.asyncio
    async def test_invoke_formats_memories_with_ids(self, store, call, mock_store_method):
        search = mock_store_method(
            "search_memories",
            [
                ChatMessage.from_system(
                    "Alice likes tea.", meta={"supermemory": {"id": "m1", "result_type": "memory"}}
                ),
                ChatMessage.from_system(
                    "Alice is a dev.", meta={"supermemory": {"id": "m2", "result_type": "profile_static"}}
                ),
                ChatMessage.from_system(
                    "User: I like tea.", meta={"supermemory": {"id": "c1", "result_type": "chunk"}}
                ),
                ChatMessage.from_system("Summary.", meta={"supermemory": {"id": None, "result_type": "memory"}}),
            ],
        )
        tool = SupermemoryMemoryRetrieverTool(
            memory_store=store,
            top_k=3,
            search_mode="memories",
            threshold=0.2,
            rerank="order",
            include_profile=True,
            buckets=["work"],
            filters={"field": "topic", "operator": "==", "value": "food"},
        )

        result = await call(tool, "invoke", query="Alice", namespace="alice")

        assert result == (
            "- Alice likes tea. (memory id: m1)\n- Alice is a dev. (memory id: m2)\n- User: I like tea.\n- Summary."
        )
        search.assert_called_once_with(
            query="Alice",
            namespace="alice",
            top_k=3,
            search_mode="memories",
            threshold=0.2,
            rerank="order",
            rewrite_query=None,
            include_profile=True,
            buckets=["work"],
            filters={"field": "topic", "operator": "==", "value": "food"},
        )

    @pytest.mark.asyncio
    async def test_invoke_without_query_and_with_top_k(self, store, call, mock_store_method):
        search = mock_store_method("search_memories", [])
        tool = SupermemoryMemoryRetrieverTool(memory_store=store)

        assert await call(tool, "invoke", top_k=8, namespace="alice") == "No memories found."
        search.assert_called_once_with(
            query=None,
            namespace="alice",
            top_k=8,
            search_mode=None,
            threshold=None,
            rerank=None,
            rewrite_query=None,
            include_profile=False,
            buckets=None,
            filters=None,
        )

    @pytest.mark.asyncio
    async def test_invoke_without_namespace_raises(self, store, call):
        tool = SupermemoryMemoryRetrieverTool(memory_store=store)
        with pytest.raises(ToolInvocationError, match="No namespace provided"):
            await call(tool, "invoke", query="Alice")

    def test_to_dict_from_dict_round_trip(self, store):
        tool = SupermemoryMemoryRetrieverTool(
            memory_store=store,
            top_k=10,
            search_mode="hybrid",
            threshold=0.5,
            rerank="aggregate",
            rewrite_query=True,
            include_profile=True,
            buckets=["work"],
            filters={"field": "topic", "operator": "==", "value": "food"},
            name="recall",
            inputs_from_state={"user_id": "namespace"},
        )

        data = tool.to_dict()
        assert data["type"] == "haystack_integrations.tools.supermemory.retriever_tool.SupermemoryMemoryRetrieverTool"
        assert data["data"]["memory_store"] == store.to_dict()

        restored = SupermemoryMemoryRetrieverTool.from_dict(data)
        assert isinstance(restored.memory_store, SupermemoryMemoryStore)
        assert restored.to_dict() == data
