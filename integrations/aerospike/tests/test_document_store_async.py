# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import math
from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock

import pytest
from aerospike_sdk import DataSet, RecordTooBigError
from haystack import Document, Pipeline
from haystack.components.writers import DocumentWriter
from haystack.dataclasses import ByteStream, SparseEmbedding
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy, FilterPolicy
from haystack.errors import FilterError
from haystack.utils.filters import document_matches_filter

from haystack_integrations.components.retrievers.aerospike import AerospikeEmbeddingRetriever

from ._wire import _query_fields

pytestmark = pytest.mark.integration


@pytest.fixture
async def async_store(live_store):
    try:
        yield live_store
    finally:
        await live_store.close_async()


async def test_native_async_payload_crud_reopen_and_warm_up(async_store):
    store = async_store
    await asyncio.gather(*(store.warm_up_async() for _ in range(12)))
    cluster = store._cluster_async
    assert store._cluster is None
    doc = Document(
        id="full",
        content="payload",
        embedding=[0.123456789012345, 0.6, 0.8],
        score=42.0,
        blob=ByteStream(data=b"\x00\xff", mime_type="binary/custom", meta={"a": [1, True]}),
        meta={"nested": {"date": "2025-02-03T02:00:00+02:00"}, "n": 2**53 + 1},
        sparse_embedding=SparseEmbedding(indices=[2], values=[0.2]),
        multivector_embedding=[[0.1, 0.2]],
    )
    assert await store.write_documents_async([doc]) == 1
    assert await store.count_documents_async() == 1
    assert await store.filter_documents_async() == [doc]
    raw = await store._session_async.get(DataSet.of(store.namespace, store.set_name).id(doc.id))
    assert raw.ttl is None
    assert raw.bins["embedding"].value == pytest.approx([value / math.hypot(*doc.embedding) for value in doc.embedding])
    assert raw.bins["document"]["embedding"] == doc.embedding
    await store.close_async()
    assert await store.filter_documents_async() == [doc]
    assert store._cluster_async is not cluster
    assert store._cluster is None
    with pytest.raises(DuplicateDocumentError):
        await store.write_documents_async([doc])
    assert await store.write_documents_async([doc], policy=DuplicatePolicy.SKIP) == 0
    replacement = Document(id=doc.id)
    assert await store.write_documents_async([replacement], policy=DuplicatePolicy.OVERWRITE) == 1
    raw = await store._session_async.get(DataSet.of(store.namespace, store.set_name).id(doc.id))
    assert "embedding" not in raw.bins and raw.bins["date_fields"] == {}
    assert await store.filter_documents_async() == [replacement]
    await store.delete_documents_async([doc.id, doc.id, "missing"])
    assert await store.count_documents_async() == 0
    assert await store.filter_documents_async() == []
    stats = await store._session_async.info().info_on_all_nodes(f"sets/{store.namespace}/{store.set_name}")
    assert all("tombstones=1:" in result for node in stats.values() for result in node.values())


async def test_live_multinode_discovery_and_top_k(live_cluster_stores):
    sync_store, async_store = live_cluster_stores
    sync_info = (await asyncio.to_thread(sync_store._sync_session)).info()
    try:
        async_info = (await async_store._async_session()).info()
        sync_nodes = await asyncio.to_thread(sync_info.info_on_all_nodes, "build")
        async_nodes = await async_info.info_on_all_nodes("build")
        assert len(sync_nodes) >= 2, f"Sync client reached fewer than two Aerospike nodes: {sync_nodes}"
        assert sync_nodes.keys() == async_nodes.keys(), f"Clients reached different nodes: {sync_nodes}, {async_nodes}"
        assert all(details.get("build") for nodes in (sync_nodes, async_nodes) for details in nodes.values())

        docs = [Document(id=str(i), embedding=[1.0, float(i), 0.0]) for i in range(1, 65)]
        sync_ids = [doc.id for doc in docs[::2]]
        async_ids = [doc.id for doc in docs[1::2]]
        remaining = sync_ids + async_ids
        try:
            assert await asyncio.to_thread(sync_store.write_documents, docs[::2]) == len(sync_ids)
            assert await async_store.write_documents_async(docs[1::2]) == len(async_ids)
            assert await asyncio.to_thread(sync_store.count_documents) == len(docs)
            assert await async_store.count_documents_async() == len(docs)
            assert sorted(await asyncio.to_thread(sync_store.filter_documents), key=lambda doc: int(doc.id)) == docs
            assert sorted(await async_store.filter_documents_async(), key=lambda doc: int(doc.id)) == docs

            sets = await async_info.sets_per_node(async_store.namespace)
            counts = {
                node: next((detail.objects for detail in details if detail.name == async_store.set_name), 0)
                for node, details in sets.items()
            }
            assert sum(counts.values()) == len(docs) and sum(count > 0 for count in counts.values()) >= 2, counts

            sync_retriever = AerospikeEmbeddingRetriever(document_store=sync_store, top_k=5)
            async_retriever = AerospikeEmbeddingRetriever(document_store=async_store, top_k=5)
            query = [1.0, 0.0, 0.0]
            sync_result = await asyncio.to_thread(sync_retriever.run, query_embedding=query)
            async_result = await async_retriever.run_async(query_embedding=query)
            assert [doc.id for doc in sync_result["documents"]] == ["1", "2", "3", "4", "5"]
            assert async_result == sync_result

            await async_store.delete_documents_async(sync_ids)
            remaining = async_ids
            assert await asyncio.to_thread(sync_store.count_documents) == len(async_ids)
            await asyncio.to_thread(sync_store.delete_documents, async_ids)
            remaining = []
            assert await async_store.count_documents_async() == 0
        finally:
            if remaining:
                await asyncio.to_thread(sync_store.delete_documents, remaining)
    finally:
        await async_store.close_async()


@pytest.mark.parametrize("scale", [1e-300, 1e300])
async def test_async_extreme_cosine_vectors(async_store, scale):
    docs = [
        Document(id="same", embedding=[scale, scale, scale]),
        Document(id="axis", embedding=[scale, 0.0, 0.0]),
        Document(id="opposite", embedding=[-scale, -scale, -scale]),
        Document(id="zero", embedding=[0.0, 0.0, 0.0]),
    ]
    original = deepcopy(docs)
    await async_store.write_documents_async(docs)
    result = await async_store._embedding_retrieval_async([scale, scale, scale])
    assert [doc.id for doc in result] == ["same", "axis", "opposite"]
    assert [doc.score for doc in result] == pytest.approx([1.0, 1 / math.sqrt(3), -1.0])
    assert [doc.embedding for doc in result] == [doc.embedding for doc in docs[:3]]
    assert sorted(await async_store.filter_documents_async(), key=lambda doc: doc.id) == sorted(
        original, key=lambda doc: doc.id
    )
    assert docs == original


@pytest.mark.parametrize("logical", ["AND", "OR", "NOT"])
async def test_async_large_filters_and_short_circuit_errors(async_store, logical):
    doc = Document(id="numeric", meta={f"n{i}": i + 1 for i in range(200)}, embedding=[1.0, 0.0, 0.0])
    await async_store.write_documents_async([doc])
    conditions = [{"field": f"n{i}", "operator": ">=" if logical != "OR" else "<", "value": i} for i in range(200)]
    filters = {"operator": logical, "conditions": conditions}
    expected = [doc] if logical == "AND" else []
    assert await async_store.filter_documents_async(filters) == expected
    ranked = await async_store._embedding_retrieval_async([1.0, 0.0, 0.0], filters=filters)
    assert [item.id for item in ranked] == [item.id for item in expected]
    conditions.append({"field": "n0", "operator": ">", "value": "invalid"})
    with pytest.raises(FilterError):
        await async_store.filter_documents_async(filters)
    with pytest.raises(FilterError):
        await async_store._embedding_retrieval_async([1.0, 0.0, 0.0], filters=filters)
    conditions.insert(0, {"field": "n0", "operator": "==", "value": 1 if logical == "OR" else -1})
    assert await async_store.filter_documents_async(filters) == ([] if logical == "AND" else [doc])
    ranked = await async_store._embedding_retrieval_async([1.0, 0.0, 0.0], filters=filters)
    assert [item.id for item in ranked] == ([] if logical == "AND" else ["numeric"])


@pytest.mark.parametrize("policy", [DuplicatePolicy.FAIL, DuplicatePolicy.SKIP, DuplicatePolicy.OVERWRITE])
async def test_async_atomic_races_batches_and_partial_completion(async_store, policy):
    store = async_store
    results = await asyncio.gather(
        *(store.write_documents_async([Document(id="same", content=str(i))], policy=policy) for i in range(24)),
        return_exceptions=True,
    )
    assert await store.count_documents_async() == 1
    assert (await store.filter_documents_async())[0].content in [str(i) for i in range(24)]
    if policy is DuplicatePolicy.FAIL:
        assert sum(isinstance(item, DuplicateDocumentError) for item in results) == 23
        assert results.count(1) == 1
    elif policy is DuplicatePolicy.SKIP:
        assert sum(results) == 1
    else:
        assert results == [1] * 24
    docs = [Document(id=str(i)) for i in range(205)]
    assert await store.write_documents_async(docs, policy=policy) == 205
    assert await store.count_documents_async() == 206
    if policy is DuplicatePolicy.FAIL:
        with pytest.raises(DuplicateDocumentError):
            await store.write_documents_async([Document(id="partial"), docs[0]], policy=policy)
        assert await store.count_documents_async() == 207
    else:
        repeated = [*docs, Document(id="0", content="last")]
        assert await store.write_documents_async(repeated, policy=policy) == (
            206 if policy is DuplicatePolicy.OVERWRITE else 0
        )
        stored = {doc.id: doc for doc in await store.filter_documents_async()}
        assert stored["0"].content == ("last" if policy is DuplicatePolicy.OVERWRITE else None)
    await store.delete_documents_async([doc.id for doc in await store.filter_documents_async()] + ["missing"])
    assert await store.count_documents_async() == 0


async def test_async_real_error_semantics_and_filter_oracle(async_store):
    store = async_store
    docs = [
        Document(id="one", meta={"v": 1, "date": "2025-02-03T00:00Z"}, embedding=[1.0, 0.0, 0.0]),
        Document(id="two", meta={"v": True, "date": "2025-02-03T02:00+02:00"}, embedding=[0.6, 0.8, 0.0]),
        Document(id="missing", meta={"v": {"a": [True, 1]}}),
    ]
    await store.write_documents_async(docs)
    for filters in [
        {"field": "v", "operator": "==", "value": 1},
        {"field": "v", "operator": "==", "value": {"a": [1.0, True]}},
        {"field": "date", "operator": ">=", "value": "2025-02-03"},
        {"field": "v.missing", "operator": "==", "value": None},
        {
            "operator": "OR",
            "conditions": [
                {"field": "id", "operator": "!=", "value": "unseen"},
                {"field": "v", "operator": ">", "value": "invalid"},
            ],
        },
    ]:
        expected = [doc for doc in docs if document_matches_filter(filters=filters, document=doc)]
        assert sorted(await store.filter_documents_async(filters=filters), key=lambda doc: doc.id) == sorted(
            expected, key=lambda doc: doc.id
        )
    for filters in [
        {"field": "date", "operator": ">", "value": "invalid"},
        {"field": "v", "operator": "in", "value": "invalid"},
    ]:
        with pytest.raises(FilterError):
            await store.filter_documents_async(filters=filters)
        with pytest.raises(FilterError):
            await store._embedding_retrieval_async(query_embedding=[1.0, 0.0, 0.0], filters=filters, top_k=1)
    with pytest.raises(DocumentStoreError) as error:
        await store.write_documents_async(
            [Document(id="partial"), Document(id="one", content="x" * (2 * 1024 * 1024))],
            policy=DuplicatePolicy.OVERWRITE,
        )
    assert isinstance(error.value.__cause__, RecordTooBigError)
    state = {doc.id: doc for doc in await store.filter_documents_async()}
    assert state["one"] == docs[0] and "partial" in state
    with pytest.raises(ValueError):
        await store.write_documents_async([Document(id="not-written"), Document(embedding=[1.0])])
    assert await store.count_documents_async() == 4


async def test_native_async_io_heartbeat_cancellation_and_pushdown(live_wire, monkeypatch):
    store, proxy = live_wire
    try:
        await store.warm_up_async()
        for name in ["warm_up", "write_documents", "filter_documents", "count_documents", "_embedding_retrieval"]:
            monkeypatch.setattr(store, name, Mock(side_effect=AssertionError("sync path used")))
        ticks = 0
        running = True

        async def heartbeat():
            nonlocal ticks
            while running:
                ticks += 1
                await asyncio.sleep(0.005)

        proxy.response_delay = 0.05
        beat = asyncio.create_task(heartbeat())
        try:
            await store.write_documents_async(
                [Document(id=str(i), embedding=[1.0, float(i), 0.0], meta={"match": i > 15}) for i in range(20)]
            )
            before = ticks
            result = await store._embedding_retrieval_async(
                query_embedding=[1.0, 0.0, 0.0], filters={"field": "match", "operator": "==", "value": True}, top_k=2
            )
            assert [doc.id for doc in result] == ["16", "17"]
            assert ticks - before >= 5
            assert any(47 in _query_fields(frame) and 46 in _query_fields(frame) for frame in proxy.frames)
            task = asyncio.create_task(store.filter_documents_async())
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            proxy.response_delay = 0
            assert await store.count_documents_async() == 20
            assert len(await store.filter_documents_async()) == 20
        finally:
            running = False
            await beat
    finally:
        await store.close_async()
        # Fixture cleanup deliberately uses the normal sync path.
        monkeypatch.undo()


@pytest.mark.parametrize("policy", [DuplicatePolicy.FAIL, DuplicatePolicy.OVERWRITE])
async def test_async_lost_write_acknowledgement(live_wire, policy):
    store, proxy = live_wire
    try:
        await store.warm_up_async()
        proxy.drop_writes = True
        with pytest.raises(DocumentStoreError) as error:
            await store.write_documents_async([Document(id="ack-lost", content="committed")], policy=policy)
        assert error.value.__cause__ is not None
        assert "in_doubt=True" in str(error.value)
        assert proxy.write_requests == 1
        proxy.drop_writes = False
        assert await store.filter_documents_async() == [Document(id="ack-lost", content="committed")]
    finally:
        proxy.drop_writes = False
        await store.close_async()


@pytest.mark.parametrize("filter_policy", [FilterPolicy.MERGE, FilterPolicy.REPLACE])
async def test_live_pipeline_sync_async_yaml_writer_and_retriever(live_store_factory, filter_policy):
    source, target = live_store_factory(), live_store_factory()
    docs = [
        Document(id="a", embedding=[1.0, 0.0, 0.0], meta={"group": "a", "keep": True}),
        Document(id="b", embedding=[0.6, 0.8, 0.0], meta={"group": "b", "keep": True}),
    ]
    await source.write_documents_async(docs)
    pipeline = Pipeline()
    pipeline.add_component(
        "retriever",
        AerospikeEmbeddingRetriever(
            document_store=source,
            filters={"field": "group", "operator": "==", "value": "a"},
            filter_policy=filter_policy,
        ),
    )
    pipeline.add_component("writer", DocumentWriter(document_store=target, policy=DuplicatePolicy.OVERWRITE))
    pipeline.connect("retriever.documents", "writer.documents")
    payload = pipeline.dumps()
    restored = Pipeline.loads(
        payload,
        allowed_modules=[
            "haystack_integrations.components.retrievers.aerospike.*",
            "haystack_integrations.document_stores.aerospike.*",
        ],
    )
    assert restored.to_dict() == pipeline.to_dict()
    inputs = {
        "retriever": {"query_embedding": [1.0, 0.0, 0.0], "filters": {"field": "keep", "operator": "==", "value": True}}
    }
    expected = 1 if filter_policy is FilterPolicy.MERGE else 2
    try:
        # The SDK correctly rejects its blocking API on an asyncio thread.
        assert (await asyncio.to_thread(restored.run, inputs))["writer"]["documents_written"] == expected
        assert await target.count_documents_async() == expected
        await target.delete_documents_async([doc.id for doc in await target.filter_documents_async()])
        assert (await restored.run_async(inputs))["writer"]["documents_written"] == expected
        state = {doc.id: doc for doc in await target.filter_documents_async()}
        assert sorted(state) == (["a"] if expected == 1 else ["a", "b"])
        assert state["a"] == replace(docs[0], score=1.0)
    finally:
        for name in ["retriever", "writer"]:
            component = restored.get_component(name)
            await asyncio.to_thread(component.close)
            await component.close_async()
        await target.close_async()
        await source.close_async()
