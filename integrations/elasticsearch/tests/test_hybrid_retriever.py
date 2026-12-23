# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import Any
from unittest.mock import ANY, AsyncMock, Mock, patch

import pytest
from haystack import Document, Pipeline
from haystack.components.embedders import OpenAITextEmbedder
from haystack.components.joiners.document_joiner import JoinMode
from haystack.core.component import component
from haystack.document_stores.types import FilterPolicy

from haystack_integrations.components.retrievers.elasticsearch import ElasticsearchHybridRetriever
from haystack_integrations.document_stores.elasticsearch import ElasticsearchDocumentStore


@component
class MockedTextEmbedder:
    @component.output_types(embedding=list[float])
    def run(self, text: str, param_a: str = "default", param_b: str = "another_default") -> dict[str, Any]:
        return {"embedding": [0.1, 0.2, 0.3], "metadata": {"text": text, "param_a": param_a, "param_b": param_b}}


class TestElasticsearchHybridRetriever:
    @pytest.fixture(autouse=True)
    def openai_api_key(self, monkeypatch):
        # the serde tests build a real OpenAITextEmbedder; haystack-ai 2.x resolves the key at init
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

    @pytest.fixture
    def serialised(self):
        return {
            "type": "haystack_integrations.components.retrievers.elasticsearch.elasticsearch_hybrid_retriever.ElasticsearchHybridRetriever",  # noqa: E501
            "init_parameters": {
                "document_store": {
                    "type": (
                        "haystack_integrations.document_stores.elasticsearch.document_store.ElasticsearchDocumentStore"
                    ),
                    "init_parameters": {
                        "hosts": None,
                        "custom_mapping": None,
                        "index": "default",
                        "api_key": {"type": "env_var", "env_vars": ["ELASTIC_API_KEY"], "strict": False},
                        "api_key_id": {"type": "env_var", "env_vars": ["ELASTIC_API_KEY_ID"], "strict": False},
                        "embedding_similarity_function": "cosine",
                        "sparse_vector_field": None,
                        "ingest_pipeline": None,
                    },
                },
                "embedder": {
                    "type": "haystack.components.embedders.openai_text_embedder.OpenAITextEmbedder",
                    "init_parameters": {
                        "api_key": {"type": "env_var", "env_vars": ["OPENAI_API_KEY"], "strict": True},
                        "model": "text-embedding-3-small",
                        "dimensions": None,
                        "api_base_url": None,
                        "organization": None,
                        "prefix": "",
                        "suffix": "",
                        "timeout": None,
                        "max_retries": None,
                        "http_client_kwargs": None,
                    },
                },
                "filters_bm25": None,
                "fuzziness": "AUTO",
                "top_k_bm25": 10,
                "scale_score": False,
                "filter_policy_bm25": "replace",
                "filters_embedding": None,
                "top_k_embedding": 10,
                "num_candidates": None,
                "filter_policy_embedding": "replace",
                "join_mode": "reciprocal_rank_fusion",
                "weights": None,
                "top_k": None,
                "sort_by_score": True,
            },
        }

    @pytest.fixture
    def mock_embedder(self):
        return MockedTextEmbedder()

    def test_close(self, mock_embedder):
        mock_store = Mock(spec=ElasticsearchDocumentStore)
        retriever = ElasticsearchHybridRetriever(document_store=mock_store, embedder=mock_embedder)

        retriever.close()

        mock_store.close.assert_called_once_with()
        assert retriever.document_store is mock_store

    @pytest.mark.asyncio
    async def test_close_async(self, mock_embedder):
        mock_store = Mock(spec=ElasticsearchDocumentStore)
        mock_store.close_async = AsyncMock()
        retriever = ElasticsearchHybridRetriever(document_store=mock_store, embedder=mock_embedder)

        await retriever.close_async()

        mock_store.close_async.assert_awaited_once_with()
        assert retriever.document_store is mock_store

    @patch("haystack_integrations.document_stores.elasticsearch.document_store.Elasticsearch")
    def test_to_dict(self, _mock_elasticsearch_client, serialised) -> None:
        doc_store = ElasticsearchDocumentStore()
        embedder = OpenAITextEmbedder(model="text-embedding-3-small")
        hybrid_retriever = ElasticsearchHybridRetriever(document_store=doc_store, embedder=embedder)
        result = hybrid_retriever.to_dict()

        # OpenAI defaults vary across Haystack versions
        serialised["init_parameters"]["embedder"]["init_parameters"].update(timeout=ANY, max_retries=ANY)
        assert result == serialised

    @patch("haystack_integrations.document_stores.elasticsearch.document_store.Elasticsearch")
    def test_from_dict(self, _mock_elasticsearch_client, serialised):
        data = deepcopy(serialised)
        deserialized = ElasticsearchHybridRetriever.from_dict(data)
        assert isinstance(deserialized, ElasticsearchHybridRetriever)
        result = deserialized.to_dict()
        assert result == serialised

    @patch("haystack_integrations.document_stores.elasticsearch.document_store.Elasticsearch")
    def test_to_dict_with_extra_args(self, _mock_elasticsearch_client):
        doc_store = ElasticsearchDocumentStore()
        embedder = OpenAITextEmbedder()
        hybrid_retriever = ElasticsearchHybridRetriever(
            document_store=doc_store,
            embedder=embedder,
            bm25_retriever={"filters": {"source": "bm25_init"}},
            embedding_retriever={"num_candidates": 42, "filters": {"source": "embedding_init"}},
        )
        result = hybrid_retriever.to_dict()

        # Check that extra args are preserved
        assert "bm25_retriever" in result["init_parameters"]
        assert "embedding_retriever" in result["init_parameters"]
        assert result["init_parameters"]["bm25_retriever"] == {"filters": {"source": "bm25_init"}}
        assert result["init_parameters"]["embedding_retriever"] == {
            "num_candidates": 42,
            "filters": {"source": "embedding_init"},
        }

    @patch("haystack_integrations.document_stores.elasticsearch.document_store.Elasticsearch")
    def test_from_dict_with_extra_args(self, _mock_elasticsearch_client):
        doc_store = ElasticsearchDocumentStore()
        embedder = OpenAITextEmbedder()
        hybrid_retriever = ElasticsearchHybridRetriever(
            document_store=doc_store,
            embedder=embedder,
            bm25_retriever={"filters": {"source": "bm25_init"}},
            embedding_retriever={"num_candidates": 42, "filters": {"source": "embedding_init"}},
        )
        serialized = hybrid_retriever.to_dict()

        # Deserialize and verify extra args are preserved
        deserialized = ElasticsearchHybridRetriever.from_dict(serialized)
        assert isinstance(deserialized, ElasticsearchHybridRetriever)
        roundtrip = deserialized.to_dict()
        assert roundtrip["init_parameters"]["bm25_retriever"] == {"filters": {"source": "bm25_init"}}
        assert roundtrip["init_parameters"]["embedding_retriever"] == {
            "num_candidates": 42,
            "filters": {"source": "embedding_init"},
        }

    @patch("haystack_integrations.document_stores.elasticsearch.document_store.Elasticsearch")
    def test_to_dict_with_enum_filter_policies(self, _mock_elasticsearch_client):
        doc_store = ElasticsearchDocumentStore()
        embedder = OpenAITextEmbedder()
        hybrid_retriever = ElasticsearchHybridRetriever(
            document_store=doc_store,
            embedder=embedder,
            filter_policy_bm25=FilterPolicy.MERGE,
            filter_policy_embedding=FilterPolicy.MERGE,
        )
        result = hybrid_retriever.to_dict()
        # FilterPolicy enum values must be serialized to plain strings
        assert result["init_parameters"]["filter_policy_bm25"] == "merge"
        assert result["init_parameters"]["filter_policy_embedding"] == "merge"

    @patch("haystack_integrations.document_stores.elasticsearch.document_store.Elasticsearch")
    def test_to_dict_with_enum_join_mode(self, _mock_elasticsearch_client):
        doc_store = ElasticsearchDocumentStore()
        embedder = OpenAITextEmbedder()
        hybrid_retriever = ElasticsearchHybridRetriever(
            document_store=doc_store,
            embedder=embedder,
            join_mode=JoinMode.CONCATENATE,
        )
        result = hybrid_retriever.to_dict()
        # JoinMode enum value must be serialized to a plain string
        assert result["init_parameters"]["join_mode"] == "concatenate"

    def test_run(self, mock_embedder):
        # mocked document store
        mock_store = Mock(spec=ElasticsearchDocumentStore)
        mock_store._bm25_retrieval.return_value = [Document(content="Test doc BM25")]
        mock_store._embedding_retrieval.return_value = [Document(content="Test doc Embedding")]

        # use the mocked embedder
        retriever = ElasticsearchHybridRetriever(document_store=mock_store, embedder=mock_embedder)
        result = retriever.run(query="test query")

        assert len(result) == 1
        assert len(result["documents"]) == 2
        assert any(doc.content == "Test doc BM25" for doc in result["documents"])
        assert any(doc.content == "Test doc Embedding" for doc in result["documents"])

    def test_run_with_extra_arg(self, mock_embedder):
        # mocked document store
        mock_store = Mock(spec=ElasticsearchDocumentStore)
        mock_store._bm25_retrieval.return_value = [Document(content="Test doc BM25")]
        mock_store._embedding_retrieval.return_value = [Document(content="Test doc Embedding")]

        # use the mocked embedder
        retriever = ElasticsearchHybridRetriever(
            document_store=mock_store,
            embedder=mock_embedder,
            bm25_retriever={"filters": {"source": "bm25_init"}},
            embedding_retriever={"num_candidates": 42, "filters": {"source": "embedding_init"}},
        )
        result = retriever.run(query="test query")

        # Verify the retrievers were called with propagated init-time extra args
        mock_store._bm25_retrieval.assert_called_once_with(
            query="test query",
            filters={"source": "bm25_init"},
            top_k=10,
            fuzziness="AUTO",
            scale_score=False,
        )
        mock_store._embedding_retrieval.assert_called_once_with(
            query_embedding=[0.1, 0.2, 0.3],
            filters={"source": "embedding_init"},
            top_k=10,
            num_candidates=42,
        )

        # Verify the results
        assert len(result) == 1
        assert len(result["documents"]) == 2
        assert any(doc.content == "Test doc BM25" for doc in result["documents"])
        assert any(doc.content == "Test doc Embedding" for doc in result["documents"])

    def test_run_with_extra_arg_invalid_param(self, mock_embedder):
        # mocked document store
        mock_store = Mock(spec=ElasticsearchDocumentStore)
        mock_store._bm25_retrieval.return_value = [Document(content="Test doc BM25")]
        mock_store._embedding_retrieval.return_value = [Document(content="Test doc Embedding")]

        with pytest.raises(
            ValueError, match=r"valid extra args are only: 'bm25_retriever' and 'embedding_retriever'\."
        ):
            _ = ElasticsearchHybridRetriever(
                document_store=mock_store,
                embedder=mock_embedder,
                invalid_a={},
                invalid_b={},
            )

    def test_run_with_extra_runtime_params(self, mock_embedder):
        # mocked document store
        mock_store = Mock(spec=ElasticsearchDocumentStore)
        mock_store._bm25_retrieval.return_value = [Document(content="Test doc BM25")]
        mock_store._embedding_retrieval.return_value = [Document(content="Test doc Embedding")]

        # use the mocked embedder
        retriever = ElasticsearchHybridRetriever(document_store=mock_store, embedder=mock_embedder)
        _ = retriever.run(
            query="test query",
            filters_bm25={"key": "value"},
            filters_embedding={"key": "value"},
            top_k_bm25=1,
            top_k_embedding=1,
        )

        mock_store._bm25_retrieval.assert_called_once_with(
            query="test query",
            filters={"key": "value"},
            top_k=1,
            fuzziness="AUTO",
            scale_score=False,
        )
        mock_store._embedding_retrieval.assert_called_once_with(
            query_embedding=[0.1, 0.2, 0.3],
            filters={"key": "value"},
            top_k=1,
            num_candidates=None,
        )

    def test_run_in_pipeline(self, mock_embedder):
        # mocked document store
        pipeline = Pipeline()
        mock_store = Mock(spec=ElasticsearchDocumentStore)
        mock_store._bm25_retrieval.return_value = [Document(content="Test doc BM25")]
        mock_store._embedding_retrieval.return_value = [Document(content="Test doc Embedding")]

        # use the mocked embedder
        retriever = ElasticsearchHybridRetriever(document_store=mock_store, embedder=mock_embedder)
        pipeline.add_component("retriever", retriever)

        # Should not fail
        _ = pipeline.run(data={"retriever": {"query": "test query", "filters_bm25": {"param_a": "default"}}})

        mock_store._bm25_retrieval.assert_called_once_with(
            query="test query",
            filters={"param_a": "default"},
            top_k=10,
            fuzziness="AUTO",
            scale_score=False,
        )
        mock_store._embedding_retrieval.assert_called_once_with(
            query_embedding=[0.1, 0.2, 0.3],
            filters={},
            top_k=10,
            num_candidates=None,
        )
