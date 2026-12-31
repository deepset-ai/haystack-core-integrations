# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from aerospike_sdk import DataSet
from haystack import Document, Pipeline
from haystack.dataclasses import ByteStream
from haystack.document_stores.types import FilterPolicy
from haystack.errors import FilterError

from haystack_integrations.components.retrievers.aerospike import AerospikeEmbeddingRetriever

from ._wire import _payload_records, _query_fields


@pytest.mark.integration
def test_live_wire_top_k_pushdown_and_header_count(live_wire):
    store, proxy = live_wire
    frames = proxy.frames
    store.write_documents(
        [Document(id=str(i), embedding=[1.0, float(i), 0.0], meta={"match": i > 15}) for i in range(20)]
    )
    frames.clear()
    proxy.responses.clear()
    result = AerospikeEmbeddingRetriever(document_store=store).run(
        query_embedding=[1.0, 0.0, 0.0], filters={"field": "match", "operator": "==", "value": True}, top_k=2
    )
    assert [doc.id for doc in result["documents"]] == ["16", "17"]
    requests = [_query_fields(frame) for frame in frames]
    ranked = [fields for fields in requests if 47 in fields]
    assert ranked
    assert all(fields[47] == (2).to_bytes(4) for fields in ranked)
    assert all(fields[46].endswith(b"similarity") and 43 in fields for fields in ranked)
    assert _payload_records(proxy.responses) == 2
    # The wire fields and payload count prove the server filters and ranks, returning only Top-K rows.
    frames.clear()
    proxy.responses.clear()
    assert store.count_documents() == 20
    queries = [frame for frame in frames if 7 in _query_fields(frame)]
    assert queries
    assert all(frame[9] & 0x20 for frame in queries)  # INFO1_NOBINDATA
    assert all(int.from_bytes(frame[28:30]) == 0 for frame in queries)
    assert _payload_records(proxy.responses) == 0


@pytest.mark.integration
def test_live_cosine_payload_prefilter_and_ties(live_store):
    retriever = AerospikeEmbeddingRetriever(document_store=live_store)
    assert retriever.run(query_embedding=[1.0, 0.0, 0.0]) == {"documents": []}
    docs = [
        Document(id="best", embedding=[1.0, 0.0, 0.0], meta={"kind": "excluded", "date": "2024-01-01"}),
        Document(
            id="match",
            content="full payload",
            blob=ByteStream(data=b"\x00\xff", mime_type="application/octet-stream", meta={"source": "real"}),
            embedding=[0.6, 0.8, 0.0],
            score=42.0,
            meta={"kind": "included", "date": "2025-02-03T02:00:00+02:00", "deep": {"allow": True}},
        ),
        Document(id="opposite", embedding=[-1.0, 0.0, 0.0], meta={"kind": "included", "date": "2025-02-03"}),
        Document(id="zero", embedding=[0.0, 0.0, 0.0]),
        Document(id="missing"),
    ]
    live_store.write_documents(docs)
    ranked = retriever.run(query_embedding=[1.0, 0.0, 0.0])["documents"]
    assert [doc.id for doc in ranked] == ["best", "match", "opposite"]
    assert [doc.score for doc in ranked] == pytest.approx([1.0, 0.6, -1.0])
    assert ranked[1] == replace(docs[1], score=ranked[1].score)
    assert retriever.run(query_embedding=[1.0, 0.0, 0.0], top_k=1)["documents"][0].id == "best"
    filters = {
        "operator": "AND",
        "conditions": [
            {"operator": "NOT", "conditions": [{"field": "kind", "operator": "==", "value": "excluded"}]},
            {"field": "meta.deep.allow", "operator": "==", "value": True},
            {"field": "date", "operator": ">=", "value": "2025-02-03T00:00:00Z"},
        ],
    }
    assert retriever.run(query_embedding=[1.0, 0.0, 0.0], top_k=1, filters=filters)["documents"] == [ranked[1]]
    assert next(doc for doc in live_store.filter_documents() if doc.id == "match").score == 42.0
    ties = [Document(id=f"tie{i}", embedding=[0.0, 1.0, 0.0], meta={"tie": True}) for i in range(12)]
    live_store.write_documents(ties)
    expected = sorted(ties, key=lambda doc: DataSet.of(live_store.namespace, live_store.set_name).id(doc.id).digest)
    tie_filter = {"field": "tie", "operator": "==", "value": True}
    for _ in range(3):
        result = retriever.run(query_embedding=[1.0, 0.0, 0.0], filters=tie_filter, top_k=5)["documents"]
        assert [doc.id for doc in result] == [doc.id for doc in expected[:5]]
        assert [doc.score for doc in result] == [0.0] * 5


@pytest.mark.integration
def test_live_error_probe_sees_unranked_rows(live_store):
    live_store.write_documents(
        [Document(id="ranked", embedding=[1.0, 0.0, 0.0], meta={"v": 1}), Document(id="no-vector", meta={"v": "bad"})]
    )
    with pytest.raises(FilterError):
        AerospikeEmbeddingRetriever(document_store=live_store).run(
            query_embedding=[1.0, 0.0, 0.0], filters={"field": "v", "operator": ">", "value": 0}, top_k=1
        )


@pytest.mark.integration
@pytest.mark.parametrize("embedding", [[1.0], [0.0, 0.0, 0.0], [float("nan"), 0.0, 1.0], [float("inf"), 0.0, 1.0]])
async def test_live_invalid_queries_sync_async(live_store, embedding):
    retriever = AerospikeEmbeddingRetriever(document_store=live_store)
    with pytest.raises(ValueError):
        retriever.run(query_embedding=embedding)
    with pytest.raises(ValueError):
        await retriever.run_async(query_embedding=embedding)
    assert live_store._cluster is live_store._cluster_async is None


def test_round_trip_and_pipeline_allowlisting(document_store, connections):
    document_store.tls_name = "cluster.example"
    document_store.tls_ca_file = "/certs/ca.pem"
    document_store.tls_client_cert_file = "/certs/client.pem"
    document_store.tls_client_key_file = "/certs/client-key.pem"
    retriever = AerospikeEmbeddingRetriever(
        document_store=document_store,
        filters={"field": "meta.kind", "operator": "==", "value": "article"},
        top_k=7,
        filter_policy="merge",
    )
    data = retriever.to_dict()
    original = deepcopy(data)
    restored = AerospikeEmbeddingRetriever.from_dict(data)
    assert data == original
    assert restored.to_dict() == original
    assert restored.document_store is not document_store
    pipeline = Pipeline()
    pipeline.add_component("retriever", retriever)
    restored_pipeline = Pipeline.loads(
        pipeline.dumps(),
        allowed_modules=[
            "haystack_integrations.components.retrievers.aerospike.*",
            "haystack_integrations.document_stores.aerospike.*",
        ],
    )
    assert restored_pipeline.to_dict() == pipeline.to_dict()
    connections[0].assert_not_called()
    connections[1].assert_not_called()


@pytest.mark.parametrize("limit", [0, -1, 1001, True, 1.5])
async def test_invalid_top_k_is_not_treated_as_a_default(document_store, limit):
    with pytest.raises(ValueError, match="top_k"):
        AerospikeEmbeddingRetriever(document_store=document_store, top_k=limit)
    retriever = AerospikeEmbeddingRetriever(document_store=document_store)
    with pytest.raises(ValueError, match="top_k"):
        retriever.run(query_embedding=[1.0, 0.0, 0.0], top_k=limit)
    with pytest.raises(ValueError, match="top_k"):
        await retriever.run_async(query_embedding=[1.0, 0.0, 0.0], top_k=limit)


def test_invalid_store_filters_and_policy(document_store):
    with pytest.raises(TypeError, match="AerospikeDocumentStore"):
        AerospikeEmbeddingRetriever(document_store=object())
    with pytest.raises(TypeError, match="filters"):
        AerospikeEmbeddingRetriever(document_store=document_store, filters=[])
    with pytest.raises(ValueError):
        AerospikeEmbeddingRetriever(document_store=document_store, filter_policy="invalid")


@pytest.mark.parametrize("policy", [FilterPolicy.REPLACE, FilterPolicy.MERGE])
async def test_run_delegation_is_symmetric(document_store, monkeypatch, policy):
    initial = {"field": "meta.kind", "operator": "==", "value": "article"}
    runtime = {"field": "meta.author", "operator": "==", "value": "Ada"}
    expected = runtime if policy is FilterPolicy.REPLACE else {"operator": "AND", "conditions": [initial, runtime]}
    retriever = AerospikeEmbeddingRetriever(
        document_store=document_store,
        filters=initial,
        top_k=4,
        filter_policy=policy,
    )
    documents = [Document(id="1")]
    sync_retrieval = Mock(return_value=documents)
    async_retrieval = AsyncMock(return_value=documents)
    monkeypatch.setattr(document_store, "_embedding_retrieval", sync_retrieval)
    monkeypatch.setattr(document_store, "_embedding_retrieval_async", async_retrieval)
    assert retriever.run(query_embedding=[1.0, 0.0, 0.0], filters=runtime) == {"documents": documents}
    assert await retriever.run_async(query_embedding=[1.0, 0.0, 0.0], filters=runtime) == {"documents": documents}
    sync_retrieval.assert_called_once_with(query_embedding=[1.0, 0.0, 0.0], filters=expected, top_k=4)
    async_retrieval.assert_awaited_once_with(query_embedding=[1.0, 0.0, 0.0], filters=expected, top_k=4)
    retriever.run(query_embedding=[1.0, 0.0, 0.0], top_k=2)
    await retriever.run_async(query_embedding=[1.0, 0.0, 0.0], top_k=2)
    assert sync_retrieval.call_args.kwargs["top_k"] == 2
    assert async_retrieval.call_args.kwargs["top_k"] == 2


async def test_pipeline_async_warm_up_does_not_create_sync_client(document_store, connections, monkeypatch):
    retriever = AerospikeEmbeddingRetriever(document_store=document_store)
    monkeypatch.setattr(document_store, "_embedding_retrieval_async", AsyncMock(return_value=[]))
    pipeline = Pipeline()
    pipeline.add_component("retriever", retriever)
    result = await pipeline.run_async({"retriever": {"query_embedding": [1.0, 0.0, 0.0]}})
    assert result == {"retriever": {"documents": []}}
    connections[0].assert_not_called()
    connections[1].return_value.connect.assert_awaited_once()
    await retriever.close_async()
    assert document_store._cluster_async is None
    retriever.warm_up()
    connections[0].return_value.connect.assert_called_once()
    retriever.close()
    assert document_store._cluster is None
