# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from operator import attrgetter

import pytest
from haystack.dataclasses import ByteStream, ChatMessage, ToolCall
from haystack.errors import FilterError
from haystack.utils import Secret
from supermemory.types import (
    DeleteDocumentsResult,
    DocumentRef,
    ForgetResult,
    ListResponse,
    ProfileResponse,
    SearchResponse,
)

from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore, SupermemoryMemoryStoreError

_STORE_TYPE = "haystack_integrations.memory_stores.supermemory.memory_store.SupermemoryMemoryStore"


def _search_response(memory_id: str = "mem_1") -> SearchResponse:
    return SearchResponse.model_validate(
        {
            "results": [
                {
                    "id": memory_id,
                    "memory": "Alice prefers concise Python examples.",
                    "metadata": {"topic": "coding"},
                    "similarity": 0.91,
                    "isLatest": True,
                    "isInference": False,
                    "system": {"createdAt": "2026-12-01T10:00:00Z", "updatedAt": "2026-12-02T10:00:00Z"},
                },
                {
                    "id": "chunk_1",
                    "chunk": "User: Please keep the examples short.",
                    "metadata": {},
                    "similarity": 0.62,
                    "isLatest": True,
                    "isInference": False,
                    "system": {"updatedAt": "2026-12-02T10:00:00Z"},
                },
            ],
            "searchTime": 12.5,
        }
    )


def _profile_response() -> ProfileResponse:
    return ProfileResponse.model_validate(
        {
            "profile": {
                "static": [{"id": "mem_1", "memory": "Alice prefers concise Python examples."}],
                "dynamic": [{"id": "mem_2", "memory": "Alice is learning Rust."}],
                "buckets": {},
            }
        }
    )


class TestSupermemoryMemoryStore:
    def test_init_does_not_create_clients(self, monkeypatch, mock_supermemory_class, mock_async_supermemory_class):
        monkeypatch.setenv("SUPERMEMORY_API_KEY", "test-key")
        store = SupermemoryMemoryStore()
        assert store._client is None
        assert store._async_client is None
        mock_supermemory_class.assert_not_called()
        mock_async_supermemory_class.assert_not_called()

    def test_warm_up_creates_clients_once(self, monkeypatch, mock_supermemory_class, mock_async_supermemory_class):
        monkeypatch.setenv("SUPERMEMORY_API_KEY", "test-key")
        store = SupermemoryMemoryStore(base_url="https://memory.example.com")
        store.warm_up()
        store.warm_up()
        for mock_cls in (mock_supermemory_class, mock_async_supermemory_class):
            mock_cls.assert_called_once_with(api_key="test-key", base_url="https://memory.example.com")
        assert store._client is mock_supermemory_class.return_value
        assert store._async_client is mock_async_supermemory_class.return_value

    def test_client_properties_create_clients(self, store, mock_supermemory_client, mock_async_supermemory_client):
        assert store.client is mock_supermemory_client
        assert store.async_client is mock_async_supermemory_client

    def test_warm_up_missing_key_raises(self, monkeypatch):
        monkeypatch.delenv("SUPERMEMORY_API_KEY", raising=False)
        store = SupermemoryMemoryStore()
        with pytest.raises(ValueError, match="None of the following authentication environment variables are set"):
            store.warm_up()

    def test_to_dict(self, store):
        assert store.to_dict() == {
            "type": _STORE_TYPE,
            "init_parameters": {
                "api_key": {"env_vars": ["SUPERMEMORY_API_KEY"], "strict": True, "type": "env_var"},
                "base_url": None,
                "search_mode": "hybrid",
                "dreaming": "dynamic",
            },
        }

    def test_from_dict_round_trip(self, monkeypatch, mock_supermemory_class):
        monkeypatch.setenv("MY_SUPERMEMORY_KEY", "custom-key")
        store = SupermemoryMemoryStore(
            api_key=Secret.from_env_var("MY_SUPERMEMORY_KEY"),
            base_url="https://memory.example.com",
            search_mode="memories",
            dreaming="instant",
        )
        data = store.to_dict()
        restored = SupermemoryMemoryStore.from_dict(data)

        assert restored.to_dict() == data
        assert restored.api_key == Secret.from_env_var("MY_SUPERMEMORY_KEY")
        assert restored.search_mode == "memories"
        assert restored.dreaming == "instant"
        assert restored.client is mock_supermemory_class.return_value
        mock_supermemory_class.assert_called_once_with(api_key="custom-key", base_url="https://memory.example.com")

    @pytest.mark.asyncio
    async def test_add_memories_stores_transcript(self, store, client, call):
        client.add.return_value = DocumentRef(id="doc_1", status="queued")
        messages = [
            ChatMessage.from_system("You are a helpful assistant."),
            ChatMessage.from_user("I'm moving to Berlin."),
            ChatMessage.from_assistant(tool_calls=[ToolCall(tool_name="search", arguments={"q": "Berlin"})]),
            ChatMessage.from_tool("Berlin is in Germany.", origin=ToolCall(tool_name="search", arguments={})),
            ChatMessage.from_user("Call `save` before finishing.", meta={"system_reminder": True}),
            ChatMessage.from_assistant("Congrats on the move!"),
        ]

        document_id = await call(
            store, "add_memories", messages=messages, namespace="alice", document_id="chat-42", metadata={"a": 1}
        )

        assert document_id == "doc_1"
        client.add.assert_called_once_with(
            "alice",
            content="User: I'm moving to Berlin.\n\nAssistant: Congrats on the move!",
            dreaming="dynamic",
            id="chat-42",
            metadata={"a": 1},
        )

    @pytest.mark.asyncio
    async def test_add_memories_with_tool_results_and_metadata_fields(self, store, client, call):
        client.add.return_value = DocumentRef(id="doc_1", status="queued")
        messages = [
            ChatMessage.from_user("Weather in Berlin?", meta={"channel": "web", "usage": {"tokens": 3}}),
            ChatMessage.from_tool("Sunny, 20 C", origin=ToolCall(tool_name="weather", arguments={"city": "Berlin"})),
            ChatMessage.from_assistant("It's sunny.", meta={"channel": "app", "lang": "en"}),
        ]

        await call(
            store,
            "add_memories",
            messages=messages,
            namespace="alice",
            metadata={"lang": "de"},
            metadata_fields=["channel", "lang"],
            include_tool_results=True,
        )

        client.add.assert_called_once_with(
            "alice",
            content="User: Weather in Berlin?\n\nTool (weather): Sunny, 20 C\n\nAssistant: It's sunny.",
            dreaming="dynamic",
            metadata={"channel": "app", "lang": "de"},
        )

    @pytest.mark.asyncio
    async def test_add_memories_without_text_does_not_call_api(self, store, client, call):
        messages = [ChatMessage.from_system("System prompt"), ChatMessage.from_user("")]
        assert await call(store, "add_memories", messages=messages, namespace="alice") is None
        client.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_add_content(self, store, client, call):
        client.add.return_value = DocumentRef(id="doc_url", status="queued")
        url = "https://example.com/article"

        document_id = await call(
            store, "add_content", content=url, namespace="alice", document_id="article-1", metadata={"kind": "link"}
        )

        assert document_id == "doc_url"
        client.add.assert_called_once_with(
            "alice", content=url, dreaming="dynamic", id="article-1", metadata={"kind": "link"}
        )

    @pytest.mark.asyncio
    async def test_add_content_overrides_dreaming(self, store, client, call):
        client.add.return_value = DocumentRef(id="doc_1", status="queued")
        await call(store, "add_content", content="Hi", namespace="alice", dreaming="instant")
        client.add.assert_called_once_with("alice", content="Hi", dreaming="instant")

    @pytest.mark.asyncio
    async def test_add_content_empty_raises(self, store, client, call):
        with pytest.raises(ValueError, match="content must not be empty"):
            await call(store, "add_content", content="  ", namespace="alice")
        client.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_add_file_from_path(self, store, client, call, tmp_path):
        client.documents.upload_file.return_value = DocumentRef(id="doc_pdf", status="queued")
        path = tmp_path / "notes.pdf"
        path.write_bytes(b"%PDF-1.4")

        document_id = await call(store, "add_file", source=str(path), namespace="alice", metadata={"kind": "pdf"})

        assert document_id == "doc_pdf"
        client.documents.upload_file.assert_called_once_with(
            "alice", file=("notes.pdf", b"%PDF-1.4"), dreaming="dynamic", metadata=json.dumps({"kind": "pdf"})
        )

    @pytest.mark.parametrize(
        ("stream", "expected_file"),
        [
            (
                ByteStream(data=b"img", mime_type="image/png", meta={"file_path": "photos/cat.png"}),
                ("cat.png", b"img", "image/png"),
            ),
            (ByteStream(data=b"text", meta={"file_name": "a.txt"}), ("a.txt", b"text")),
            (ByteStream(data=b"text"), ("file", b"text")),
        ],
    )
    @pytest.mark.asyncio
    async def test_add_file_from_byte_stream(self, store, client, call, stream, expected_file):
        client.documents.upload_file.return_value = DocumentRef(id="doc_1", status="queued")
        await call(store, "add_file", source=stream, namespace="alice")
        client.documents.upload_file.assert_called_once_with("alice", file=expected_file, dreaming="dynamic")

    @pytest.mark.asyncio
    async def test_add_file_missing_path_raises(self, store, call, tmp_path):
        with pytest.raises(FileNotFoundError):
            await call(store, "add_file", source=tmp_path / "missing.pdf", namespace="alice")

    @pytest.mark.parametrize(
        ("method", "client_method", "kwargs", "message"),
        [
            ("add_memories", "add", {"messages": [ChatMessage.from_user("Hi")]}, "Failed to add memories"),
            ("add_content", "add", {"content": "Hi"}, "Failed to add content"),
            ("add_file", "documents.upload_file", {"source": ByteStream(data=b"x")}, "Failed to add file"),
            ("list_documents", "list", {}, "Failed to list documents"),
            ("delete_memories", "memories.forget", {"memory_ids": ["m"]}, "Failed to delete memories"),
            ("delete_documents", "documents.delete", {"document_ids": ["d"]}, "Failed to delete documents"),
            ("delete_all_memories", "namespaces.delete", {}, "Failed to delete all memories"),
        ],
    )
    @pytest.mark.asyncio
    async def test_methods_raise_store_error(self, store, client, call, method, client_method, kwargs, message):
        target = attrgetter(client_method)(client)
        target.side_effect = RuntimeError("boom")
        with pytest.raises(SupermemoryMemoryStoreError, match=f"{message}: boom"):
            await call(store, method, namespace="alice", **kwargs)

    @pytest.mark.asyncio
    async def test_search_memories_with_query(self, store, client, call):
        client.search.return_value = _search_response()

        results = await call(store, "search_memories", query="How should examples look?", namespace="alice", top_k=3)

        client.search.assert_called_once_with("alice", query="How should examples look?", limit=3, search_mode="hybrid")
        client.profile.assert_not_called()
        assert [r.text for r in results] == [
            "Alice prefers concise Python examples.",
            "User: Please keep the examples short.",
        ]
        assert all(r.is_from("system") for r in results)
        assert results[0].meta == {
            "topic": "coding",
            "supermemory": {
                "id": "mem_1",
                "result_type": "memory",
                "similarity": 0.91,
                "is_inference": False,
                "created_at": "2026-12-01T10:00:00Z",
                "updated_at": "2026-12-02T10:00:00Z",
            },
        }
        assert results[1].meta["supermemory"]["result_type"] == "chunk"

    @pytest.mark.asyncio
    async def test_search_memories_passes_search_options(self, store, client, call):
        client.search.return_value = SearchResponse.model_validate({"results": [], "searchTime": 1.0})

        await call(
            store,
            "search_memories",
            query="work",
            namespace="alice",
            filters={"field": "meta.topic", "operator": "==", "value": "coding"},
            search_mode="memories",
            threshold=0.5,
            rerank="order",
            rewrite_query=True,
            include={"documents": True},
        )

        client.search.assert_called_once_with(
            "alice",
            query="work",
            limit=5,
            search_mode="memories",
            filter={"field": "topic", "operator": "eq", "value": "coding"},
            threshold=0.5,
            rerank="order",
            rewrite_query=True,
            include={"documents": True},
        )

    def test_search_memories_invalid_filters_raise_filter_error(self, store, mock_supermemory_client):
        with pytest.raises(FilterError):
            store.search_memories(
                query="work", namespace="alice", filters={"field": "topic", "operator": "like", "value": "c%"}
            )
        mock_supermemory_client.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_memories_without_query_returns_profile(self, store, client, call):
        client.profile.return_value = _profile_response()

        results = await call(
            store, "search_memories", namespace="alice", filters={"field": "topic", "operator": "==", "value": "x"}
        )

        client.profile.assert_called_once_with("alice", filter={"field": "topic", "operator": "eq", "value": "x"})
        client.search.assert_not_called()
        assert [(r.text, r.meta["supermemory"]) for r in results] == [
            ("Alice prefers concise Python examples.", {"id": "mem_1", "result_type": "profile_static"}),
            ("Alice is learning Rust.", {"id": "mem_2", "result_type": "profile_dynamic"}),
        ]

    @pytest.mark.asyncio
    async def test_search_memories_include_profile_merges_without_duplicates(self, store, client, call):
        client.profile.return_value = _profile_response()
        client.search.return_value = _search_response()

        results = await call(store, "search_memories", query="examples", namespace="alice", include_profile=True)

        client.profile.assert_called_once_with("alice")
        assert [(r.text, r.meta["supermemory"]["result_type"]) for r in results] == [
            ("Alice prefers concise Python examples.", "profile_static"),
            ("Alice is learning Rust.", "profile_dynamic"),
            ("User: Please keep the examples short.", "chunk"),
        ]

    @pytest.mark.asyncio
    async def test_search_memories_returns_requested_buckets_once(self, store, client, call):
        client.profile.return_value = ProfileResponse.model_validate(
            {
                "profile": {
                    "static": [{"id": "mem_1", "memory": "Alice leads billing."}],
                    "dynamic": [],
                    "buckets": {
                        "work": [
                            {"id": "mem_1", "memory": "Alice leads billing."},
                            {"id": "mem_3", "memory": "Alice uses Go."},
                        ],
                        "tools": [{"id": "mem_3", "memory": "Alice uses Go."}],
                    },
                }
            }
        )

        results = await call(store, "search_memories", namespace="alice", buckets=["work", "tools", "unknown"])

        client.profile.assert_called_once_with("alice", buckets=["work", "tools", "unknown"])
        assert [(r.text, r.meta["supermemory"]) for r in results] == [
            ("Alice leads billing.", {"id": "mem_1", "result_type": "profile_static", "buckets": ["work"]}),
            ("Alice uses Go.", {"id": "mem_3", "result_type": "profile_bucket", "buckets": ["work", "tools"]}),
        ]

    @pytest.mark.asyncio
    async def test_merged_summaries_have_no_id_and_are_all_kept(self, store, client, call):
        client.profile.return_value = ProfileResponse.model_validate(
            {
                "profile": {
                    "static": [{"id": "aggregated_0_17", "memory": "Work summary."}],
                    "dynamic": [{"id": "aggregated_0_17", "memory": "Travel summary."}],
                    "buckets": {},
                }
            }
        )
        client.search.return_value = _search_response(memory_id="aggregated_0_17")

        results = await call(
            store, "search_memories", query="Alice", namespace="alice", rerank="aggregate", include_profile=True
        )

        assert [(r.text, r.meta["supermemory"]["id"]) for r in results] == [
            ("Work summary.", None),
            ("Travel summary.", None),
            ("Alice prefers concise Python examples.", None),
            ("User: Please keep the examples short.", "chunk_1"),
        ]

    @pytest.mark.asyncio
    async def test_list_documents(self, store, client, call):
        client.list.return_value = ListResponse.model_validate(
            {
                "documents": [
                    {
                        "id": "chat-1",
                        "title": "Trip to Berlin",
                        "type": "text",
                        "metadata": {"topic": "travel"},
                        "system": {
                            "status": "done",
                            "dreamingStatus": "done",
                            "createdAt": "2026-12-01T10:00:00Z",
                            "updatedAt": "2026-12-01T10:00:00Z",
                        },
                    }
                ],
                "chunks": [],
                "memories": [],
                "pagination": {"currentPage": 2, "limit": 5, "totalItems": 6, "totalPages": 2},
            }
        )

        documents = await call(
            store,
            "list_documents",
            namespace="alice",
            filters={"field": "topic", "operator": "==", "value": "travel"},
            limit=5,
            page=2,
        )

        client.list.assert_called_once_with(
            "alice", "documents", limit=5, page=2, filter={"field": "topic", "operator": "eq", "value": "travel"}
        )
        assert documents == [
            {
                "id": "chat-1",
                "title": "Trip to Berlin",
                "type": "text",
                "status": "done",
                "created_at": datetime(2026, 12, 1, 10, tzinfo=UTC),
                "metadata": {"topic": "travel"},
            }
        ]

    @pytest.mark.parametrize(
        ("query", "include_profile", "failing", "message"),
        [
            ("tea", False, "search", "Failed to search memories"),
            ("tea", True, "search", "Failed to search memories"),
            (None, False, "profile", "Failed to get the profile"),
        ],
    )
    @pytest.mark.asyncio
    async def test_search_memories_raises_store_error(
        self, store, client, call, query, include_profile, failing, message
    ):
        client.profile.return_value = _profile_response()
        getattr(client, failing).side_effect = RuntimeError("boom")
        with pytest.raises(SupermemoryMemoryStoreError, match=message):
            await call(store, "search_memories", query=query, namespace="alice", include_profile=include_profile)

    @pytest.mark.parametrize(
        ("method", "client_method", "ids_param", "result"),
        [
            (
                "delete_memories",
                "memories.forget",
                "memory_ids",
                ForgetResult.model_validate(
                    {"count": 1, "errors": [{"id": "missing", "error": "Not found"}], "matches": []}
                ),
            ),
            (
                "delete_documents",
                "documents.delete",
                "document_ids",
                DeleteDocumentsResult.model_validate({"count": 1, "errors": [{"id": "missing", "error": "Not found"}]}),
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_delete_by_ids(self, store, client, call, caplog, method, client_method, ids_param, result):
        target = attrgetter(client_method)(client)
        target.return_value = result

        count = await call(store, method, namespace="alice", **{ids_param: ["one", "missing"]})

        assert count == 1
        target.assert_called_once_with("alice", ids=["one", "missing"])
        assert "missing: Not found" in caplog.text

    @pytest.mark.parametrize(
        ("method", "client_method", "ids_param"),
        [
            ("delete_memories", "memories.forget", "memory_ids"),
            ("delete_documents", "documents.delete", "document_ids"),
        ],
    )
    @pytest.mark.asyncio
    async def test_delete_empty_list_does_not_call_api(self, store, client, call, method, client_method, ids_param):
        assert await call(store, method, namespace="alice", **{ids_param: []}) == 0
        target = attrgetter(client_method)(client)
        target.assert_not_called()

    @pytest.mark.asyncio
    async def test_delete_all_memories(self, store, client, call):
        assert await call(store, "delete_all_memories", namespace="alice") is None
        client.namespaces.delete.assert_called_once_with("alice")


def _wait_for(
    fetch: Callable[[], list[ChatMessage]], *, timeout: float = 120, interval: float = 5
) -> list[ChatMessage]:
    deadline = time.monotonic() + timeout
    while True:
        results = fetch()
        if results or time.monotonic() > deadline:
            return results
        time.sleep(interval)


@pytest.mark.skipif(
    not os.environ.get("SUPERMEMORY_API_KEY"),
    reason="Set SUPERMEMORY_API_KEY to run integration tests.",
)
@pytest.mark.integration
class TestSupermemoryMemoryStoreIntegration:
    @pytest.fixture
    def store(self):
        return SupermemoryMemoryStore(dreaming="instant")

    @pytest.fixture
    def namespace(self, store):
        namespace = f"haystack_test_{uuid.uuid4().hex}"
        yield namespace
        store.delete_all_memories(namespace=namespace)

    def test_add_and_search(self, store, namespace):
        document_id = store.add_memories(
            messages=[
                ChatMessage.from_user("I love working with Haystack and Python."),
                ChatMessage.from_assistant("Great, I'll keep my examples in Python."),
            ],
            namespace=namespace,
        )
        assert document_id

        results = _wait_for(lambda: store.search_memories(query="Which language do I like?", namespace=namespace))
        assert any("Python" in (r.text or "") for r in results)

    @pytest.mark.asyncio
    async def test_add_and_search_async(self, store, namespace):
        assert await store.add_content_async(content="My favorite editor is Neovim.", namespace=namespace)

        deadline = time.monotonic() + 120
        results: list[ChatMessage] = []
        while not results and time.monotonic() < deadline:
            results = await store.search_memories_async(
                query="Which editor do I use?", namespace=namespace, include_profile=True, rerank="order"
            )
            if not results:
                await asyncio.sleep(5)
        assert any("Neovim" in (r.text or "") for r in results)

    def test_search_with_filters(self, store, namespace):
        store.add_memories(
            messages=[ChatMessage.from_user("My favorite drink is jasmine tea.")],
            namespace=namespace,
            metadata={"topic": "food", "priority": 1},
        )
        store.add_memories(
            messages=[ChatMessage.from_user("My next trip is to Lisbon in March.")],
            namespace=namespace,
            metadata={"topic": "travel", "priority": 3},
        )

        food = _wait_for(
            lambda: store.search_memories(
                query="What do I like?",
                namespace=namespace,
                filters={"field": "topic", "operator": "==", "value": "food"},
                top_k=10,
            )
        )
        assert food
        assert all(r.meta.get("topic") == "food" for r in food)

        high_priority = _wait_for(
            lambda: store.search_memories(
                query="What are my plans?",
                namespace=namespace,
                filters={
                    "operator": "AND",
                    "conditions": [
                        {"field": "topic", "operator": "in", "value": ["food", "travel"]},
                        {"field": "priority", "operator": ">", "value": 2},
                    ],
                },
                top_k=10,
            )
        )
        assert high_priority
        assert all(r.meta.get("topic") == "travel" for r in high_priority)

    def test_profile_and_delete(self, store, namespace):
        store.add_memories(
            messages=[ChatMessage.from_user("My name is Alice and I work as a backend developer in Berlin.")],
            namespace=namespace,
        )

        profile = _wait_for(lambda: store.search_memories(query=None, namespace=namespace), timeout=180)
        assert profile
        assert all(r.meta["supermemory"]["result_type"].startswith("profile_") for r in profile)

        memories = _wait_for(
            lambda: store.search_memories(query="Where does Alice work?", namespace=namespace, search_mode="memories")
        )
        assert memories
        memory_id = memories[0].meta["supermemory"]["id"]
        assert store.delete_memories(memory_ids=[memory_id], namespace=namespace) == 1

    def test_delete_documents(self, store, namespace):
        store.add_memories(
            messages=[ChatMessage.from_user("My locker code is 4821.")], namespace=namespace, document_id="locker"
        )
        assert _wait_for(lambda: store.search_memories(query="locker code", namespace=namespace, search_mode="chunks"))

        assert [document["id"] for document in store.list_documents(namespace=namespace)] == ["locker"]
        assert store.delete_documents(document_ids=["locker"], namespace=namespace) == 1

        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            remaining = store.search_memories(query="locker code", namespace=namespace)
            if not any("4821" in (r.text or "") for r in remaining):
                break
            time.sleep(5)
        assert not any("4821" in (r.text or "") for r in remaining)
