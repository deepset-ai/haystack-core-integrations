# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from haystack.dataclasses import ChatMessage

from haystack_integrations.components.retrievers.supermemory import SupermemoryMemoryRetriever
from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore

_DEFAULT_SEARCH_PARAMS = {
    "search_mode": None,
    "threshold": None,
    "rerank": None,
    "rewrite_query": None,
    "include_profile": False,
    "buckets": None,
}


class TestSupermemoryMemoryRetriever:
    def test_init(self, store):
        retriever = SupermemoryMemoryRetriever(
            memory_store=store, top_k=3, search_mode="memories", threshold=0.4, rerank="order", include_profile=True
        )
        assert retriever.memory_store is store
        assert retriever.top_k == 3
        assert retriever.search_mode == "memories"
        assert retriever.threshold == 0.4
        assert retriever.rerank == "order"
        assert retriever.rewrite_query is None
        assert retriever.include_profile is True

    def test_warm_up(self, store, mock_supermemory_class, mock_async_supermemory_class):
        SupermemoryMemoryRetriever(memory_store=store).warm_up()
        assert store._client is mock_supermemory_class.return_value
        assert store._async_client is mock_async_supermemory_class.return_value

    @pytest.mark.asyncio
    async def test_run(self, store, call, mock_store_method):
        memories = [ChatMessage.from_system("Alice likes tea.")]
        search = mock_store_method("search_memories", memories)
        retriever = SupermemoryMemoryRetriever(memory_store=store, top_k=3)
        filters = {"field": "topic", "operator": "==", "value": "food"}

        result = await call(retriever, "run", query="drinks", namespace="alice", filters=filters)

        assert result == {"memories": memories}
        search.assert_called_once_with(
            query="drinks", namespace="alice", filters=filters, top_k=3, **_DEFAULT_SEARCH_PARAMS
        )

    @pytest.mark.asyncio
    async def test_run_passes_search_options_and_top_k_override(self, store, call, mock_store_method):
        search = mock_store_method("search_memories", [])
        retriever = SupermemoryMemoryRetriever(
            memory_store=store,
            top_k=3,
            search_mode="chunks",
            threshold=0.6,
            rerank="aggregate",
            rewrite_query=True,
            include_profile=True,
            buckets=["work"],
        )

        await call(retriever, "run", query=None, namespace="alice", top_k=10)

        search.assert_called_once_with(
            query=None,
            namespace="alice",
            filters=None,
            top_k=10,
            search_mode="chunks",
            threshold=0.6,
            rerank="aggregate",
            rewrite_query=True,
            include_profile=True,
            buckets=["work"],
        )

    def test_to_dict_from_dict_round_trip(self, monkeypatch, mock_supermemory_client):  # noqa: ARG002
        monkeypatch.setenv("SUPERMEMORY_API_KEY", "test-key")
        store = SupermemoryMemoryStore(search_mode="memories", dreaming="instant")
        retriever = SupermemoryMemoryRetriever(
            memory_store=store,
            top_k=7,
            threshold=0.3,
            rerank="order",
            rewrite_query=False,
            include_profile=True,
            buckets=["work"],
        )

        data = retriever.to_dict()
        assert data == {
            "type": "haystack_integrations.components.retrievers.supermemory.retriever.SupermemoryMemoryRetriever",
            "init_parameters": {
                "memory_store": store.to_dict(),
                "top_k": 7,
                "search_mode": None,
                "threshold": 0.3,
                "rerank": "order",
                "rewrite_query": False,
                "include_profile": True,
                "buckets": ["work"],
            },
        }

        restored = SupermemoryMemoryRetriever.from_dict(data)
        assert restored.to_dict() == data
        assert isinstance(restored.memory_store, SupermemoryMemoryStore)
