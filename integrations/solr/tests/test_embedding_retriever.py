# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock, MagicMock

import pytest
from haystack.dataclasses import Document
from haystack.document_stores.types import DuplicatePolicy, FilterPolicy

from haystack_integrations.components.retrievers.solr import SolrEmbeddingRetriever
from haystack_integrations.document_stores.solr import SolrDocumentStore


@pytest.fixture
def store() -> SolrDocumentStore:
    return SolrDocumentStore(url="http://solr.test/solr", core="unit", auth=None)


class TestInit:
    def test_defaults(self, store):
        retriever = SolrEmbeddingRetriever(document_store=store)
        assert retriever._document_store is store
        assert retriever._filters == {}
        assert retriever._top_k == 10
        assert retriever._filter_policy == FilterPolicy.REPLACE
        assert retriever._raise_on_failure is True

    def test_rejects_wrong_document_store(self):
        with pytest.raises(ValueError, match="must be an instance of SolrDocumentStore"):
            SolrEmbeddingRetriever(document_store="not a store")

    def test_filter_policy_accepts_a_string(self, store):
        assert SolrEmbeddingRetriever(document_store=store, filter_policy="merge")._filter_policy == FilterPolicy.MERGE

    def test_rejects_an_invalid_filter_policy_string(self, store):
        with pytest.raises(ValueError, match="Unknown FilterPolicy"):
            SolrEmbeddingRetriever(document_store=store, filter_policy="invalid")

    def test_rejects_a_non_positive_top_k(self, store):
        with pytest.raises(ValueError, match="top_k must be > 0"):
            SolrEmbeddingRetriever(document_store=store, top_k=0)

    def test_rejects_num_candidates_below_top_k(self, store):
        with pytest.raises(ValueError, match="num_candidates must be >= top_k"):
            SolrEmbeddingRetriever(document_store=store, top_k=10, num_candidates=9)

    def test_accepts_num_candidates_equal_to_top_k(self, store):
        retriever = SolrEmbeddingRetriever(document_store=store, top_k=10, num_candidates=10)
        assert retriever._num_candidates == 10


class TestSerialization:
    def test_num_candidates_round_trip(self, store):
        retriever = SolrEmbeddingRetriever(document_store=store, num_candidates=50)
        data = retriever.to_dict()
        assert data["init_parameters"]["num_candidates"] == 50
        restored = SolrEmbeddingRetriever.from_dict(data)
        assert restored._num_candidates == 50

    def test_to_dict(self, store):
        data = SolrEmbeddingRetriever(document_store=store, top_k=3).to_dict()
        assert (
            data["type"]
            == "haystack_integrations.components.retrievers.solr.embedding_retriever.SolrEmbeddingRetriever"
        )
        assert data["init_parameters"]["top_k"] == 3
        assert data["init_parameters"]["filter_policy"] == "replace"

    def test_round_trip(self, store):
        retriever = SolrEmbeddingRetriever(
            document_store=store,
            filters={"field": "meta.page", "operator": "==", "value": "1"},
            top_k=5,
            filter_policy=FilterPolicy.MERGE,
            raise_on_failure=False,
        )
        restored = SolrEmbeddingRetriever.from_dict(retriever.to_dict())
        assert restored.to_dict() == retriever.to_dict()
        assert restored._filter_policy == FilterPolicy.MERGE
        assert restored._top_k == 5
        assert isinstance(restored._document_store, SolrDocumentStore)

    def test_from_dict_without_filter_policy_defaults_to_replace(self, store):
        data = SolrEmbeddingRetriever(document_store=store).to_dict()
        del data["init_parameters"]["filter_policy"]
        assert SolrEmbeddingRetriever.from_dict(data)._filter_policy == FilterPolicy.REPLACE


class TestRun:
    def test_forwards_init_values(self, store):
        store._embedding_retrieval = MagicMock(return_value=[])
        SolrEmbeddingRetriever(document_store=store, top_k=4).run(query_embedding=[0.1, 0.2])
        args, kwargs = store._embedding_retrieval.call_args
        assert args[0] == [0.1, 0.2]
        assert kwargs == {"filters": {}, "top_k": 4, "num_candidates": None}

    def test_num_candidates_forwards_init_value(self, store):
        store._embedding_retrieval = MagicMock(return_value=[])
        retriever = SolrEmbeddingRetriever(document_store=store, top_k=3, num_candidates=50)
        retriever.run(query_embedding=[0.1, 0.2])
        _, kwargs = store._embedding_retrieval.call_args
        assert kwargs["top_k"] == 3
        assert kwargs["num_candidates"] == 50

    async def test_num_candidates_run_async(self, store):
        store._embedding_retrieval_async = AsyncMock(return_value=[])
        retriever = SolrEmbeddingRetriever(document_store=store, top_k=3, num_candidates=50)
        await retriever.run_async(query_embedding=[0.1, 0.2])
        _, kwargs = store._embedding_retrieval_async.call_args
        assert kwargs["top_k"] == 3
        assert kwargs["num_candidates"] == 50

    def test_runtime_values_win(self, store):
        store._embedding_retrieval = MagicMock(return_value=[])
        SolrEmbeddingRetriever(document_store=store, top_k=4).run(query_embedding=[0.1], top_k=9)
        assert store._embedding_retrieval.call_args.kwargs["top_k"] == 9

    def test_rejects_a_non_positive_runtime_top_k(self, store):
        store._embedding_retrieval = MagicMock(return_value=[])
        with pytest.raises(ValueError, match="top_k must be > 0"):
            SolrEmbeddingRetriever(document_store=store).run(query_embedding=[0.1], top_k=-1)
        store._embedding_retrieval.assert_not_called()

    def test_rejects_a_runtime_top_k_above_num_candidates(self, store):
        store._embedding_retrieval = MagicMock(return_value=[])
        retriever = SolrEmbeddingRetriever(document_store=store, num_candidates=50, raise_on_failure=False)
        with pytest.raises(ValueError, match="num_candidates must be >= top_k"):
            retriever.run(query_embedding=[0.1], top_k=100)
        store._embedding_retrieval.assert_not_called()

    async def test_run_async_rejects_a_runtime_top_k_above_num_candidates(self, store):
        store._embedding_retrieval_async = AsyncMock(return_value=[])
        retriever = SolrEmbeddingRetriever(document_store=store, num_candidates=50, raise_on_failure=False)
        with pytest.raises(ValueError, match="num_candidates must be >= top_k"):
            await retriever.run_async(query_embedding=[0.1], top_k=100)
        store._embedding_retrieval_async.assert_not_called()

    def test_merge_filter_policy(self, store):
        store._embedding_retrieval = MagicMock(return_value=[])
        init_filters = {"field": "meta.a", "operator": "==", "value": 1}
        run_filters = {"field": "meta.b", "operator": "==", "value": 2}
        SolrEmbeddingRetriever(document_store=store, filters=init_filters, filter_policy=FilterPolicy.MERGE).run(
            query_embedding=[0.1], filters=run_filters
        )
        merged = store._embedding_retrieval.call_args.kwargs["filters"]
        assert merged["operator"] == "AND"
        assert init_filters in merged["conditions"]
        assert run_filters in merged["conditions"]

    def test_raises_by_default(self, store):
        store._embedding_retrieval = MagicMock(side_effect=RuntimeError("boom"))
        with pytest.raises(RuntimeError, match="boom"):
            SolrEmbeddingRetriever(document_store=store).run(query_embedding=[0.1])

    def test_swallows_failures_when_asked(self, store, caplog):
        store._embedding_retrieval = MagicMock(side_effect=RuntimeError("boom"))
        retriever = SolrEmbeddingRetriever(document_store=store, raise_on_failure=False)
        assert retriever.run(query_embedding=[0.1]) == {"documents": []}
        assert "boom" in caplog.text

    async def test_run_async(self, store):
        store._embedding_retrieval_async = AsyncMock(return_value=[Document(content="found")])
        result = await SolrEmbeddingRetriever(document_store=store).run_async(query_embedding=[0.1])
        assert result["documents"][0].content == "found"

    async def test_run_async_raises_by_default(self, store):
        store._embedding_retrieval_async = AsyncMock(side_effect=RuntimeError("boom"))
        with pytest.raises(RuntimeError, match="boom"):
            await SolrEmbeddingRetriever(document_store=store).run_async(query_embedding=[0.1])

    async def test_run_async_swallows_failures_when_asked(self, store):
        store._embedding_retrieval_async = AsyncMock(side_effect=RuntimeError("boom"))
        retriever = SolrEmbeddingRetriever(document_store=store, raise_on_failure=False)
        assert await retriever.run_async(query_embedding=[0.1]) == {"documents": []}

    async def test_run_async_merges_filters(self, store):
        store._embedding_retrieval_async = AsyncMock(return_value=[])
        await SolrEmbeddingRetriever(document_store=store, top_k=2).run_async(query_embedding=[0.1], top_k=5)
        assert store._embedding_retrieval_async.call_args.kwargs["top_k"] == 5


class TestClose:
    def test_close_forwards_to_the_store(self, store):
        store.close = MagicMock()
        SolrEmbeddingRetriever(document_store=store).close()
        store.close.assert_called_once()

    async def test_close_async_forwards_to_the_store(self, store):
        store.close_async = AsyncMock()
        await SolrEmbeddingRetriever(document_store=store).close_async()
        store.close_async.assert_awaited_once()


@pytest.mark.integration
class TestEmbeddingRetrieverIntegration:
    @staticmethod
    def _documents() -> list[Document]:
        return [
            Document(id="1", content="near", meta={"group": "a"}, embedding=[1.0, 0.0] + [0.0] * 766),
            Document(id="2", content="far", meta={"group": "b"}, embedding=[0.0, 1.0] + [0.0] * 766),
        ]

    def test_retrieves_the_nearest_vector(self, document_store):
        document_store.write_documents(self._documents(), DuplicatePolicy.OVERWRITE)
        retriever = SolrEmbeddingRetriever(document_store=document_store)
        documents = retriever.run(query_embedding=[1.0, 0.0] + [0.0] * 766)["documents"]
        assert documents[0].id == "1"
        assert documents[0].score is not None

    def test_filters_act_as_a_prefilter(self, document_store):
        """
        A filter that excludes the nearest neighbour must still yield the next best match.

        This is why `{!knn}` is the main query rather than an `fq`: as an `fq` Solr applies no implicit
        graph pre-filter and the search comes back short.
        """
        document_store.write_documents(self._documents(), DuplicatePolicy.OVERWRITE)
        retriever = SolrEmbeddingRetriever(document_store=document_store, top_k=1)
        documents = retriever.run(
            query_embedding=[1.0, 0.0] + [0.0] * 766,
            filters={"field": "meta.group", "operator": "==", "value": "b"},
        )["documents"]
        assert [document.id for document in documents] == ["2"]

    def test_top_k(self, document_store):
        document_store.write_documents(
            [Document(id=str(index), content="x", embedding=[1.0, float(index)] + [0.0] * 766) for index in range(5)],
            DuplicatePolicy.OVERWRITE,
        )
        retriever = SolrEmbeddingRetriever(document_store=document_store, top_k=2)
        assert len(retriever.run(query_embedding=[1.0, 0.0] + [0.0] * 766)["documents"]) == 2

    def test_num_candidates_keeps_top_k_on_real_solr(self, document_store):
        document_store.write_documents(
            [Document(id=str(index), content="x", embedding=[1.0, float(index)] + [0.0] * 766) for index in range(5)],
            DuplicatePolicy.OVERWRITE,
        )
        retriever = SolrEmbeddingRetriever(document_store=document_store, top_k=2, num_candidates=5)
        documents = retriever.run(query_embedding=[1.0, 0.0] + [0.0] * 766)["documents"]
        assert len(documents) == 2
        assert [doc.id for doc in documents] == ["0", "1"]

    async def test_run_async(self, document_store):
        await document_store.write_documents_async(self._documents(), DuplicatePolicy.OVERWRITE)
        retriever = SolrEmbeddingRetriever(document_store=document_store)
        documents = (await retriever.run_async(query_embedding=[1.0, 0.0] + [0.0] * 766))["documents"]
        assert documents[0].id == "1"

    def test_score_threshold_applies_to_solrs_normalized_score(self, document_store):
        document_store.write_documents(self._documents(), DuplicatePolicy.OVERWRITE)
        query = [1.0, 0.0] + [0.0] * 766
        everything = SolrEmbeddingRetriever(document_store=document_store).run(query_embedding=query)["documents"]
        assert [document.score for document in everything] == pytest.approx([1.0, 0.5])
        retriever = SolrEmbeddingRetriever(document_store=document_store, score_threshold=0.75)
        assert [document.id for document in retriever.run(query_embedding=query)["documents"]] == ["1"]


class TestScoreThreshold:
    @staticmethod
    def _docs():
        return [
            Document(content="high", score=0.9),
            Document(content="mid", score=0.5),
            Document(content="low", score=0.2),
        ]

    def test_default_is_none_and_keeps_all_documents(self, store):
        store._embedding_retrieval = MagicMock(return_value=self._docs())
        retriever = SolrEmbeddingRetriever(document_store=store)
        assert retriever._score_threshold is None
        assert [d.content for d in retriever.run(query_embedding=[0.1])["documents"]] == ["high", "mid", "low"]

    def test_init_threshold_drops_documents_below_it(self, store):
        store._embedding_retrieval = MagicMock(return_value=self._docs())
        retriever = SolrEmbeddingRetriever(document_store=store, score_threshold=0.5)
        assert [d.content for d in retriever.run(query_embedding=[0.1])["documents"]] == ["high", "mid"]

    def test_runtime_threshold_overrides_init_threshold(self, store):
        store._embedding_retrieval = MagicMock(return_value=self._docs())
        retriever = SolrEmbeddingRetriever(document_store=store, score_threshold=0.1)
        assert [d.content for d in retriever.run(query_embedding=[0.1], score_threshold=0.8)["documents"]] == ["high"]

    def test_runtime_zero_threshold_overrides_init_threshold(self, store):
        store._embedding_retrieval = MagicMock(return_value=[*self._docs(), Document(content="zero", score=0.0)])
        retriever = SolrEmbeddingRetriever(document_store=store, score_threshold=0.8)
        docs = retriever.run(query_embedding=[0.1], score_threshold=0.0)["documents"]
        assert [d.content for d in docs] == ["high", "mid", "low", "zero"]

    def test_documents_without_score_are_dropped_when_threshold_is_set(self, store):
        store._embedding_retrieval = MagicMock(
            return_value=[Document(content="no score"), Document(content="s", score=0.7)]
        )
        retriever = SolrEmbeddingRetriever(document_store=store, score_threshold=0.5)
        assert [d.content for d in retriever.run(query_embedding=[0.1])["documents"]] == ["s"]

    async def test_run_async_applies_threshold(self, store):
        store._embedding_retrieval_async = AsyncMock(return_value=self._docs())
        retriever = SolrEmbeddingRetriever(document_store=store)
        docs = (await retriever.run_async(query_embedding=[0.1], score_threshold=0.5))["documents"]
        assert [d.content for d in docs] == ["high", "mid"]

    def test_serialization_round_trip(self, store):
        retriever = SolrEmbeddingRetriever(document_store=store, score_threshold=0.42)
        data = retriever.to_dict()
        assert data["init_parameters"]["score_threshold"] == 0.42
        assert SolrEmbeddingRetriever.from_dict(data)._score_threshold == 0.42

    def test_from_dict_without_score_threshold_defaults_to_none(self, store):
        data = SolrEmbeddingRetriever(document_store=store).to_dict()
        del data["init_parameters"]["score_threshold"]
        assert SolrEmbeddingRetriever.from_dict(data)._score_threshold is None
