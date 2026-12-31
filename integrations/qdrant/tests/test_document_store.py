# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import math
from types import SimpleNamespace
from typing import get_args, get_type_hints
from unittest.mock import MagicMock, patch

import pytest
from haystack import Document
from haystack.dataclasses import SparseEmbedding
from haystack.document_stores.errors import DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.testing.document_store import (
    CountDocumentsByFilterTest,
    CountDocumentsTest,
    CountUniqueMetadataByFilterTest,
    DeleteAllTest,
    DeleteByFilterTest,
    DeleteDocumentsTest,
    FilterableDocsFixtureMixin,
    GetMetadataFieldMinMaxTest,
    GetMetadataFieldsInfoTest,
    GetMetadataFieldUniqueValuesTest,
    UpdateByFilterTest,
    WriteDocumentsTest,
    _random_embeddings,
)
from haystack.utils import Secret
from qdrant_client.http import models as rest

from haystack_integrations.document_stores.qdrant.document_store import (
    DENSE_VECTORS_NAME,
    MULTIVECTOR_NAME,
    SPARSE_VECTORS_NAME,
    QdrantDocumentStore,
    QdrantStoreError,
    _build_rrf_query,
    get_batches_from_generator,
)


class TestQdrantDocumentStoreUnit:
    def test_count_documents_by_filter_with_native_filter(
        self, native_filter_case: tuple[list[Document], rest.Filter]
    ) -> None:
        documents, native = native_filter_case
        filter_type = get_type_hints(QdrantDocumentStore.count_documents_by_filter)["filters"]
        assert rest.Filter in get_args(filter_type)

        store = QdrantDocumentStore(location=":memory:", embedding_dim=2, progress_bar=False)
        try:
            store.write_documents(documents)
            assert store.count_documents() == 2
            assert store.count_documents_by_filter(filters=native) == 1
        finally:
            store.close()

    def test_init_is_lazy(self):
        with patch("haystack_integrations.document_stores.qdrant.document_store.qdrant_client") as mocked_qdrant:
            QdrantDocumentStore(location=":memory:", use_sparse_embeddings=True)
            mocked_qdrant.assert_not_called()

    @pytest.mark.parametrize("dimension", [0, -1])
    def test_invalid_multivector_dimension(self, dimension):
        with pytest.raises(ValueError, match="greater than zero"):
            QdrantDocumentStore(multivector_embedding_dim=dimension)

    def test_to_dict(self, monkeypatch):
        monkeypatch.setenv("QDRANT_API_KEY", "test_api_key")
        document_store = QdrantDocumentStore(
            location=":memory:",
            index="test",
            recreate_index=True,
            return_embedding=True,
            multivector_embedding_dim=2,
            api_key=Secret.from_env_var("QDRANT_API_KEY"),
            client_kwargs={"check_compatibility": False},
        )

        expected = {
            "type": "haystack_integrations.document_stores.qdrant.document_store.QdrantDocumentStore",
            "init_parameters": {
                "location": ":memory:",
                "url": None,
                "port": 6333,
                "grpc_port": 6334,
                "prefer_grpc": False,
                "https": None,
                "api_key": {"env_vars": ["QDRANT_API_KEY"], "strict": True, "type": "env_var"},
                "prefix": None,
                "timeout": None,
                "host": None,
                "path": None,
                "index": "test",
                "embedding_dim": 768,
                "on_disk": False,
                "force_disable_check_same_thread": False,
                "use_sparse_embeddings": False,
                "sparse_idf": False,
                "similarity": "cosine",
                "return_embedding": True,
                "progress_bar": True,
                "recreate_index": True,
                "shard_number": None,
                "replication_factor": None,
                "write_consistency_factor": None,
                "on_disk_payload": None,
                "hnsw_config": None,
                "optimizers_config": None,
                "wal_config": None,
                "quantization_config": None,
                "wait_result_from_api": True,
                "metadata": {},
                "write_batch_size": 100,
                "scroll_size": 10000,
                "payload_fields_to_index": None,
                "client_kwargs": {"check_compatibility": False},
                "multivector_embedding_dim": 2,
            },
        }

        assert document_store.to_dict() == expected

    def test_from_dict(self, monkeypatch):
        monkeypatch.setenv("ENV_VAR", "test-key")
        document_store = QdrantDocumentStore.from_dict(
            {
                "type": "haystack_integrations.document_stores.qdrant.document_store.QdrantDocumentStore",
                "init_parameters": {
                    "api_key": {"env_vars": ["ENV_VAR"], "strict": False, "type": "env_var"},
                    "location": ":memory:",
                    "index": "test",
                    "embedding_dim": 768,
                    "multivector_embedding_dim": 2,
                    "on_disk": False,
                    "force_disable_check_same_thread": False,
                    "use_sparse_embeddings": True,
                    "sparse_idf": True,
                    "similarity": "cosine",
                    "return_embedding": False,
                    "progress_bar": True,
                    "recreate_index": True,
                    "shard_number": None,
                    "quantization_config": None,
                    "wait_result_from_api": True,
                    "metadata": {},
                    "write_batch_size": 1000,
                    "scroll_size": 10000,
                    "payload_fields_to_index": None,
                    "client_kwargs": {"check_compatibility": False},
                },
            }
        )

        assert document_store.index == "test"
        assert document_store.force_disable_check_same_thread is False
        assert document_store.use_sparse_embeddings is True
        assert document_store.sparse_idf is True
        assert document_store.on_disk is False
        assert document_store.similarity == "cosine"
        assert document_store.return_embedding is False
        assert document_store.progress_bar
        assert document_store.recreate_index is True
        assert document_store.shard_number is None
        assert document_store.replication_factor is None
        assert document_store.write_consistency_factor is None
        assert document_store.on_disk_payload is None
        assert document_store.hnsw_config is None
        assert document_store.optimizers_config is None
        assert document_store.wal_config is None
        assert document_store.quantization_config is None
        assert document_store.wait_result_from_api
        assert document_store.metadata == {}
        assert document_store.write_batch_size == 1000
        assert document_store.scroll_size == 10000
        assert document_store.api_key == Secret.from_env_var("ENV_VAR", strict=False)
        assert document_store.payload_fields_to_index is None
        assert document_store.client_kwargs == {"check_compatibility": False}
        assert document_store.multivector_embedding_dim == 2
        assert document_store.api_key.resolve_value() == "test-key"

    def test_query_hybrid_search_batch_failure(self):
        document_store = QdrantDocumentStore(location=":memory:", use_sparse_embeddings=True)
        document_store._initialize_client()
        sparse_embedding = SparseEmbedding(indices=[0, 1, 2, 3], values=[0.1, 0.8, 0.05, 0.33])
        embedding = [0.1] * 768

        with patch.object(document_store._client, "query_points", side_effect=Exception("query_points")):
            with pytest.raises(QdrantStoreError):
                document_store._query_hybrid(query_sparse_embedding=sparse_embedding, query_embedding=embedding)

    def test_multivector_query_wraps_backend_error(self):
        store = QdrantDocumentStore(multivector_embedding_dim=2)
        store._client = MagicMock()
        error = RuntimeError("backend failed")
        store._client.query_points.side_effect = error
        with pytest.raises(QdrantStoreError, match="Error querying multivector") as exc:
            store._query_by_multivector_embedding([[1.0, 0.0]])
        assert exc.value.__cause__ is error

    def test_multivector_collection_is_compatible(self):
        store = QdrantDocumentStore(location=":memory:", multivector_embedding_dim=2)
        store._initialize_client()
        info = store._client.get_collection(store.index)

        store._validate_collection_compatibility(store.index, info, rest.Distance.COSINE, 768)

    def test_set_up_collection_with_existing_incompatible_collection(self):
        document_store = QdrantDocumentStore(location=":memory:", use_sparse_embeddings=True)
        document_store._initialize_client()
        # Mock collection info with named vectors but missing DENSE_VECTORS_NAME
        mock_collection_info = MagicMock()
        mock_collection_info.config.params.vectors = {"some_other_vector": MagicMock()}

        with (
            patch.object(document_store._client, "collection_exists", return_value=True),
            patch.object(document_store._client, "get_collection", return_value=mock_collection_info),
        ):
            with pytest.raises(QdrantStoreError, match="created outside of Haystack"):
                document_store._set_up_collection("test_collection", 768, False, "cosine", True, False)

    def test_set_up_collection_use_sparse_embeddings_true_without_named_vectors(self):
        """Test that an error is raised when use_sparse_embeddings is True but collection doesn't have named vectors"""
        document_store = QdrantDocumentStore(location=":memory:", use_sparse_embeddings=True)
        document_store._initialize_client()

        # Mock collection info without named vectors
        mock_collection_info = MagicMock()
        mock_collection_info.config.params.vectors = MagicMock(spec=rest.VectorsConfig)

        with (
            patch.object(document_store._client, "collection_exists", return_value=True),
            patch.object(document_store._client, "get_collection", return_value=mock_collection_info),
        ):
            with pytest.raises(QdrantStoreError, match="without sparse embedding vectors"):
                document_store._set_up_collection("test_collection", 768, False, "cosine", True, False)

    def test_set_up_collection_use_sparse_embeddings_false_with_named_vectors(self):
        """Test that an error is raised when use_sparse_embeddings is False but collection has named vectors"""
        document_store = QdrantDocumentStore(location=":memory:", use_sparse_embeddings=False)
        document_store._initialize_client()
        # Mock collection info with named vectors
        mock_collection_info = MagicMock()
        mock_collection_info.config.params.vectors = {DENSE_VECTORS_NAME: MagicMock()}
        mock_collection_info.config.params.sparse_vectors = {SPARSE_VECTORS_NAME: rest.SparseVectorParams()}

        with (
            patch.object(document_store._client, "collection_exists", return_value=True),
            patch.object(document_store._client, "get_collection", return_value=mock_collection_info),
        ):
            with pytest.raises(QdrantStoreError, match="with sparse embedding vectors"):
                document_store._set_up_collection("test_collection", 768, False, "cosine", False, False)

    def test_set_up_collection_with_distance_mismatch(self):
        document_store = QdrantDocumentStore(location=":memory:", use_sparse_embeddings=False, similarity="cosine")
        document_store._initialize_client()

        # Mock collection info with different distance
        mock_collection_info = MagicMock()
        mock_collection_info.config.params.vectors = MagicMock()
        mock_collection_info.config.params.vectors.distance = rest.Distance.DOT
        mock_collection_info.config.params.vectors.size = 768

        with (
            patch.object(document_store._client, "collection_exists", return_value=True),
            patch.object(document_store._client, "get_collection", return_value=mock_collection_info),
        ):
            with pytest.raises(ValueError, match="different similarity"):
                document_store._set_up_collection("test_collection", 768, False, "cosine", False, False)

    def test_set_up_collection_with_dimension_mismatch(self):
        document_store = QdrantDocumentStore(location=":memory:", use_sparse_embeddings=False, similarity="cosine")
        document_store._initialize_client()
        # Mock collection info with different vector size
        mock_collection_info = MagicMock()
        mock_collection_info.config.params.vectors = MagicMock()
        mock_collection_info.config.params.vectors.distance = rest.Distance.COSINE
        mock_collection_info.config.params.vectors.size = 512

        with (
            patch.object(document_store._client, "collection_exists", return_value=True),
            patch.object(document_store._client, "get_collection", return_value=mock_collection_info),
        ):
            with pytest.raises(ValueError, match="different vector size"):
                document_store._set_up_collection("test_collection", 768, False, "cosine", False, False)

    @pytest.mark.parametrize(
        ("existing_dimension", "requested_dimension", "overrides"),
        [
            pytest.param(None, 2, {}, id="missing"),
            pytest.param(2, None, {}, id="unexpected"),
            pytest.param(3, 2, {}, id="wrong-dimension"),
            pytest.param(2, 2, {"distance": rest.Distance.COSINE}, id="wrong-distance"),
            pytest.param(2, 2, {"multivector_config": None}, id="missing-comparator"),
        ],
    )
    def test_collection_rejects_incompatible_multivector_config(
        self, existing_dimension, requested_dimension, overrides
    ):
        existing_store = QdrantDocumentStore(location=":memory:", multivector_embedding_dim=existing_dimension)
        existing_store._initialize_client()
        info = existing_store._client.get_collection(existing_store.index)
        for field, value in overrides.items():
            setattr(info.config.params.vectors[MULTIVECTOR_NAME], field, value)
        store = QdrantDocumentStore(multivector_embedding_dim=requested_dimension)

        with pytest.raises(QdrantStoreError, match="incompatible multivector"):
            store._validate_collection_compatibility(store.index, info, rest.Distance.COSINE, 768)

    def test_get_distance_known(self):
        document_store = QdrantDocumentStore(location=":memory:")
        assert document_store.get_distance("cosine") == rest.Distance.COSINE
        assert document_store.get_distance("dot_product") == rest.Distance.DOT
        assert document_store.get_distance("l2") == rest.Distance.EUCLID

    def test_get_distance_unknown_raises(self):
        document_store = QdrantDocumentStore(location=":memory:")
        with pytest.raises(QdrantStoreError, match="not supported"):
            document_store.get_distance("unknown")

    def test_validate_filters_accepts_dict_and_native(self):
        QdrantDocumentStore._validate_filters(None)
        QdrantDocumentStore._validate_filters({"operator": "==", "field": "meta.x", "value": 1})
        QdrantDocumentStore._validate_filters(rest.Filter(must=[]))

    def test_validate_filters_rejects_non_dict_non_filter(self):
        with pytest.raises(ValueError, match="must be a dictionary"):
            QdrantDocumentStore._validate_filters("not-a-filter")

    def test_validate_filters_rejects_dict_without_operator(self):
        with pytest.raises(ValueError, match="Invalid filter syntax"):
            QdrantDocumentStore._validate_filters({"field": "meta.x"})

    def test_multivector_query_rejects_invalid_filters(self):
        store = QdrantDocumentStore(location=":memory:", multivector_embedding_dim=2)
        with pytest.raises(ValueError, match="Invalid filter syntax"):
            store._query_by_multivector_embedding([[1.0, 0.0]], filters={"field": "x"})
        assert store._client is None

    def test_check_stop_scrolling(self):
        assert QdrantDocumentStore._check_stop_scrolling(None) is True
        empty_offset = SimpleNamespace(num=0, uuid="")
        assert QdrantDocumentStore._check_stop_scrolling(empty_offset) is True
        non_empty_offset = SimpleNamespace(num=5, uuid="abc")
        assert QdrantDocumentStore._check_stop_scrolling(non_empty_offset) is False

    def test_infer_type_from_value(self):
        assert QdrantDocumentStore._infer_type_from_value(True) == "boolean"
        assert QdrantDocumentStore._infer_type_from_value(1) == "long"
        assert QdrantDocumentStore._infer_type_from_value(1.5) == "float"
        assert QdrantDocumentStore._infer_type_from_value("x") == "keyword"
        assert QdrantDocumentStore._infer_type_from_value([1, 2]) == "keyword"

    def test_process_records_fields_info(self):
        records = [
            SimpleNamespace(payload={"meta": {"category": "A", "score": 0.9, "missing": None}}),
            SimpleNamespace(payload={"meta": {"category": "B"}}),  # category already seen
            SimpleNamespace(payload=None),  # no payload
            SimpleNamespace(payload={"other": "noise"}),  # no meta
        ]
        field_info: dict = {}
        QdrantDocumentStore._process_records_fields_info(records, field_info)
        assert field_info == {"category": {"type": "keyword"}, "score": {"type": "float"}}

    def test_metadata_fields_info_from_schema(self):
        schema = {
            "meta.category": SimpleNamespace(data_type="keyword"),
            "meta.priority": SimpleNamespace(data_type="integer"),
            "meta.unknown": object(),  # no data_type attribute
            "not_meta_prefixed": SimpleNamespace(data_type="keyword"),
        }
        fields = QdrantDocumentStore._metadata_fields_info_from_schema(schema)
        assert fields == {
            "category": {"type": "keyword"},
            "priority": {"type": "integer"},
            "unknown": {"type": "unknown"},
        }

    def test_process_records_min_max(self):
        records = [
            SimpleNamespace(payload={"meta": {"score": 0.5}}),
            SimpleNamespace(payload={"meta": {"score": 0.9}}),
            SimpleNamespace(payload={"meta": {"score": None}}),
            SimpleNamespace(payload={"meta": {"other": 100}}),
            SimpleNamespace(payload=None),
        ]
        min_v, max_v = QdrantDocumentStore._process_records_min_max(records, "score", None, None)
        assert min_v == 0.5
        assert max_v == 0.9

    def test_process_records_count_unique(self):
        records = [
            SimpleNamespace(payload={"meta": {"category": "A", "tags": ["x"]}}),
            SimpleNamespace(payload={"meta": {"category": "B", "tags": ["x"]}}),
            SimpleNamespace(payload={"meta": {"category": "A", "tags": ["y"]}}),
            SimpleNamespace(payload=None),
        ]
        unique: dict = {"category": set(), "tags": set()}
        QdrantDocumentStore._process_records_count_unique(records, ["category", "tags"], unique)
        assert len(unique["category"]) == 2
        assert len(unique["tags"]) == 2

    def test_process_records_count_unique_does_not_merge_different_types(self):
        """Values that are `==` across types (`1 == True`, `1 == 1.0`) must still count as distinct."""
        records = [
            SimpleNamespace(payload={"meta": {"value": 1}}),
            SimpleNamespace(payload={"meta": {"value": True}}),
            SimpleNamespace(payload={"meta": {"value": 1.0}}),
        ]
        unique: dict = {"value": set()}
        QdrantDocumentStore._process_records_count_unique(records, ["value"], unique)
        assert len(unique["value"]) == 3

    def test_unique_metadata_preserves_list_order_and_nested_types(self):
        items = [[1, 2], [2, 1], [True, 2], [1.0, 2]]
        records = [SimpleNamespace(payload={"meta": {"items": item}}) for item in items]
        values: list = []
        QdrantDocumentStore._process_records_unique_values(records, "items", values, set())
        assert values == items

    def test_process_records_unique_values_collects_all(self):
        records = [SimpleNamespace(payload={"meta": {"v": i}}) for i in range(10)]
        values: list = []
        values_set: set = set()
        QdrantDocumentStore._process_records_unique_values(records, "v", values, values_set)
        assert values == list(range(10))

    def test_process_records_unique_values_skips_missing_payload(self):
        records = [SimpleNamespace(payload={"meta": {"v": 1}}), SimpleNamespace(payload=None)]
        values: list = []
        values_set: set = set()
        QdrantDocumentStore._process_records_unique_values(records, "v", values, values_set)
        assert values == [1]

    def test_create_updated_point_from_record_adds_missing_meta(self):
        record = SimpleNamespace(
            id="abc",
            payload={"content": "hello"},
            vector=[0.1, 0.2],
        )
        point = QdrantDocumentStore._create_updated_point_from_record(record, {"status": "published"})
        assert point.payload["meta"] == {"status": "published"}
        assert point.payload["content"] == "hello"
        assert point.vector == [0.1, 0.2]

    def test_create_updated_point_from_record_merges_meta(self):
        record = SimpleNamespace(
            id="abc",
            payload={"content": "hello", "meta": {"category": "A"}},
            vector=None,
        )
        point = QdrantDocumentStore._create_updated_point_from_record(record, {"status": "published"})
        assert point.payload["meta"] == {"category": "A", "status": "published"}
        assert point.vector == {}

    def test_drop_duplicate_documents(self):
        document_store = QdrantDocumentStore(location=":memory:")
        doc1 = Document(id="1", content="a")
        doc2 = Document(id="2", content="b")
        doc1_dup = Document(id="1", content="a")
        result = document_store._drop_duplicate_documents([doc1, doc2, doc1_dup])
        assert [d.id for d in result] == ["1", "2"]

    @pytest.mark.parametrize(("dimension", "embedding"), [(None, [[1.0, 0.0]]), (2, []), (2, [[1.0]])])
    def test_write_rejects_invalid_multivector_embedding(self, dimension, embedding):
        store = QdrantDocumentStore(location=":memory:", multivector_embedding_dim=dimension)
        with pytest.raises(ValueError, match="multivector_embedding_dim"):
            store.write_documents([Document(multivector_embedding=embedding)])
        assert store.count_documents() == 0

    def test_prepare_collection_config_without_sparse(self):
        document_store = QdrantDocumentStore(location=":memory:", use_sparse_embeddings=False)
        vectors_config, sparse_config = document_store._prepare_collection_config(
            embedding_dim=768, distance=rest.Distance.COSINE
        )
        assert isinstance(vectors_config, rest.VectorParams)
        assert sparse_config is None

    def test_prepare_collection_config_with_sparse_and_idf(self):
        document_store = QdrantDocumentStore(location=":memory:", use_sparse_embeddings=True)
        vectors_config, sparse_config = document_store._prepare_collection_config(
            embedding_dim=768, distance=rest.Distance.COSINE, sparse_idf=True
        )
        assert DENSE_VECTORS_NAME in vectors_config
        assert sparse_config[SPARSE_VECTORS_NAME].modifier == rest.Modifier.IDF

    def test_multivector_collection_config(self):
        store = QdrantDocumentStore(multivector_embedding_dim=2)
        vectors, _ = store._prepare_collection_config(3, rest.Distance.COSINE, on_disk=True)
        assert vectors[DENSE_VECTORS_NAME] == rest.VectorParams(size=3, distance=rest.Distance.COSINE, on_disk=True)
        assert vectors[MULTIVECTOR_NAME] == rest.VectorParams(
            size=2,
            distance=rest.Distance.DOT,
            on_disk=True,
            multivector_config=rest.MultiVectorConfig(comparator=rest.MultiVectorComparator.MAX_SIM),
            hnsw_config=rest.HnswConfigDiff(m=0),
        )

    def test_prepare_client_params_does_not_mutate_metadata(self):
        metadata = {"key": "value"}
        document_store = QdrantDocumentStore(location=":memory:", metadata=metadata)
        params = document_store._prepare_client_params()
        params["metadata"]["added"] = "x"
        assert metadata == {"key": "value"}

    def test_prepare_client_params_does_not_mutate_client_kwargs(self):
        client_kwargs = {"grpc_options": {"custom_option": "value"}}
        document_store = QdrantDocumentStore(location=":memory:", client_kwargs=client_kwargs)
        params = document_store._prepare_client_params()
        params["grpc_options"]["grpc.primary_user_agent"] = "qdrant-client"

        assert client_kwargs == {"grpc_options": {"custom_option": "value"}}
        assert document_store.to_dict()["init_parameters"]["client_kwargs"] == client_kwargs

    @pytest.mark.parametrize("port", [6333, 7333])
    def test_client_kwargs_are_forwarded_with_client_kwargs_taking_precedence(self, port):
        document_store = QdrantDocumentStore(
            location=":memory:", port=port, client_kwargs={"check_compatibility": False, "port": 8333}
        )

        with (
            patch("haystack_integrations.document_stores.qdrant.document_store.qdrant_client.QdrantClient") as client,
            patch.object(document_store, "_set_up_collection"),
        ):
            document_store._initialize_client()

        assert client.call_args.kwargs["check_compatibility"] is False
        assert client.call_args.kwargs["port"] == 8333

    def test_get_batches_from_generator(self):
        batches = list(get_batches_from_generator([1, 2, 3, 4, 5], 2))
        assert batches == [(1, 2), (3, 4), (5,)]
        assert list(get_batches_from_generator([], 2)) == []

    @pytest.mark.parametrize(
        ("rrf_k", "rrf_weights", "expected_type"),
        [
            (None, None, rest.FusionQuery),
            (20, None, rest.RrfQuery),
            (None, [2.0, 1.0], rest.RrfQuery),
            (20, [2.0, 1.0], rest.RrfQuery),
        ],
    )
    def test_build_rrf_query(self, rrf_k, rrf_weights, expected_type):
        query = _build_rrf_query(rrf_k=rrf_k, rrf_weights=rrf_weights)
        assert isinstance(query, expected_type)
        if expected_type is rest.RrfQuery:
            if rrf_k is not None:
                assert query.rrf.k == rrf_k
            if rrf_weights is not None:
                assert query.rrf.weights == rrf_weights

    def test_query_by_sparse_raises_when_sparse_disabled(self):
        document_store = QdrantDocumentStore(location=":memory:", use_sparse_embeddings=False)
        sparse_embedding = SparseEmbedding(indices=[0, 1], values=[0.1, 0.2])
        with pytest.raises(QdrantStoreError, match="use_sparse_embeddings=False"):
            document_store._query_by_sparse(query_sparse_embedding=sparse_embedding)

    def test_query_rejects_invalid_multivector_embedding(self):
        store = QdrantDocumentStore(location=":memory:", multivector_embedding_dim=2)
        with pytest.raises(ValueError, match="multivector_embedding_dim"):
            store._query_by_multivector_embedding([[1.0]])
        assert store._client is None

    @pytest.mark.parametrize("top_k", [0, -1])
    def test_multivector_query_rejects_invalid_top_k(self, top_k):
        store = QdrantDocumentStore(location=":memory:", multivector_embedding_dim=2)
        with pytest.raises(ValueError, match="top_k must be greater than zero"):
            store._query_by_multivector_embedding([[1.0, 0.0]], top_k=top_k)
        assert store._client is None

    @pytest.mark.parametrize(
        ("method_name", "args"),
        [
            ("count_documents", ()),
            ("delete_all_documents", (False,)),
            ("delete_all_documents", (True,)),
            ("count_documents_by_filter", ({},)),
            ("get_metadata_fields_info", ()),
            ("get_metadata_field_min_max", ("score",)),
            ("count_unique_metadata_by_filter", ({}, ["category"])),
            ("get_metadata_field_unique_values", ("category",)),
        ],
    )
    def test_operations_raise_on_client_errors(self, method_name, args):
        document_store = QdrantDocumentStore(location=":memory:")
        document_store._initialize_client()
        err = ValueError("boom")
        with (
            patch.object(document_store._client, "count", side_effect=err),
            patch.object(document_store._client, "scroll", side_effect=err),
            patch.object(document_store._client, "get_collection", side_effect=err),
            patch.object(document_store._client, "delete", side_effect=err),
        ):
            with pytest.raises(QdrantStoreError) as exc_info:
                getattr(document_store, method_name)(*args)
            assert exc_info.value.__cause__ is err

    def test_get_metadata_fields_info_includes_unindexed_fields_when_some_are_indexed(self):
        document_store = QdrantDocumentStore(location=":memory:")
        schema = {"meta.category": rest.PayloadIndexInfo(data_type=rest.PayloadSchemaType.TEXT, points=1)}
        client = MagicMock()
        client.get_collection.return_value = SimpleNamespace(payload_schema=schema)
        client.scroll.return_value = (
            [SimpleNamespace(payload={"meta": {"category": "news", "priority": 1}})],
            None,
        )
        document_store._client = client

        fields = document_store.get_metadata_fields_info()

        # "news" would be inferred as "keyword", so "text" proves the indexed type wins.
        assert fields == {"category": {"type": "text"}, "priority": {"type": "long"}}
        client.scroll.assert_called_once()

    def test_close(self):
        document_store = QdrantDocumentStore(location=":memory:")
        mock_client = MagicMock()
        document_store._client = mock_client

        document_store.close()

        mock_client.close.assert_called_once()
        assert document_store._client is None

        document_store.close()
        mock_client.close.assert_called_once()

    def test_close_is_exception_safe(self):
        document_store = QdrantDocumentStore(location=":memory:")
        mock_client = MagicMock()
        mock_client.close.side_effect = RuntimeError("boom")
        document_store._client = mock_client

        document_store.close()

        assert document_store._client is None

    @pytest.mark.parametrize(
        "method_name, query_kwargs, scale_score, expected_score",
        [
            ("_query_by_embedding", {"query_embedding": [0.1] * 768}, True, 0.75),
            ("_query_by_embedding", {"query_embedding": [0.1] * 768}, False, 0.5),
            # sparse vectors are compared with dot product, whatever the dense `similarity` is
            (
                "_query_by_sparse",
                {"query_sparse_embedding": SparseEmbedding(indices=[0], values=[0.1])},
                True,
                pytest.approx(1 / (1 + math.exp(-0.5 / 100))),
            ),
            ("_query_by_sparse", {"query_sparse_embedding": SparseEmbedding(indices=[0], values=[0.1])}, False, 0.5),
        ],
    )
    def test_query_with_group_by_scale_score(self, method_name, query_kwargs, scale_score, expected_score):
        document_store = QdrantDocumentStore(location=":memory:", similarity="cosine", use_sparse_embeddings=True)
        mock_client = MagicMock()
        point = rest.ScoredPoint(id=1, version=0, score=0.5, payload={"id": "1", "content": "doc"})
        mock_client.query_points_groups.return_value.groups = [rest.PointGroup(id="a", hits=[point])]
        document_store._client = mock_client

        result = getattr(document_store, method_name)(**query_kwargs, group_by="meta.group", scale_score=scale_score)

        assert [doc.score for doc in result] == [expected_score]

    def test_query_by_embedding_scale_score_l2_keeps_closer_documents_higher(self):
        document_store = QdrantDocumentStore(location=":memory:", embedding_dim=2, similarity="l2")
        document_store.write_documents(
            [
                Document(id="near", content="near", embedding=[1.0, 0.0]),
                Document(id="mid", content="mid", embedding=[0.0, 1.0]),
                Document(id="far", content="far", embedding=[-1.0, 0.0]),
            ]
        )

        raw = document_store._query_by_embedding(query_embedding=[1.0, 0.0], top_k=3)
        scaled = document_store._query_by_embedding(query_embedding=[1.0, 0.0], top_k=3, scale_score=True)

        assert [doc.id for doc in raw] == [doc.id for doc in scaled] == ["near", "mid", "far"]
        scores = [doc.score for doc in scaled]
        assert scores == sorted(scores, reverse=True)
        assert scores[0] == pytest.approx(1.0)
        assert all(0 < score <= 1 for score in scores)

    @pytest.mark.parametrize("similarity", ["cosine", "dot_product", "l2"])
    def test_query_by_sparse_scale_score_uses_dot_product(self, similarity):
        document_store = QdrantDocumentStore(
            location=":memory:", embedding_dim=2, similarity=similarity, use_sparse_embeddings=True
        )
        document_store.write_documents(
            [
                Document(
                    id="a",
                    content="a",
                    embedding=[1.0, 0.0],
                    sparse_embedding=SparseEmbedding(indices=[0, 1], values=[10.0, 8.0]),
                )
            ]
        )

        result = document_store._query_by_sparse(
            query_sparse_embedding=SparseEmbedding(indices=[0, 1], values=[1.0, 1.0]), top_k=1, scale_score=True
        )

        assert [doc.score for doc in result] == [pytest.approx(1 / (1 + math.exp(-18.0 / 100)))]

    @pytest.mark.parametrize(
        ("group_by", "prefetch_limit", "expected_limit"),
        [(None, 50, 50), ("meta.group", 50, 50), (None, None, 30), ("meta.group", None, None)],
    )
    def test_query_hybrid_sets_prefetch_limit(self, group_by, prefetch_limit, expected_limit):
        document_store = QdrantDocumentStore(location=":memory:", use_sparse_embeddings=True)
        mock_client = MagicMock()
        mock_client.query_points.return_value.points = []
        mock_client.query_points_groups.return_value.groups = []
        document_store._client = mock_client

        document_store._query_hybrid(
            query_embedding=[0.1] * 768,
            query_sparse_embedding=SparseEmbedding(indices=[0], values=[0.1]),
            top_k=15,
            group_by=group_by,
            prefetch_limit=prefetch_limit,
        )

        client_method = mock_client.query_points_groups if group_by else mock_client.query_points
        prefetch_limits = [prefetch.limit for prefetch in client_method.call_args.kwargs["prefetch"]]
        assert prefetch_limits == [expected_limit, expected_limit]

    def test_write_documents_progress_bar_counts_documents(self):
        document_store = QdrantDocumentStore(location=":memory:", write_batch_size=2)
        document_store._client = MagicMock()
        with patch("haystack_integrations.document_stores.qdrant.document_store.tqdm") as mock_tqdm:
            document_store.write_documents(
                [Document(content=str(i)) for i in range(3)], policy=DuplicatePolicy.OVERWRITE
            )

        progress_bar = mock_tqdm.return_value.__enter__.return_value
        assert [c.args[0] for c in progress_bar.update.call_args_list] == [2, 1]


@pytest.mark.integration
class TestQdrantDocumentStore(
    CountDocumentsByFilterTest,
    CountDocumentsTest,
    CountUniqueMetadataByFilterTest,
    DeleteAllTest,
    DeleteByFilterTest,
    DeleteDocumentsTest,
    FilterableDocsFixtureMixin,
    GetMetadataFieldMinMaxTest,
    GetMetadataFieldUniqueValuesTest,
    GetMetadataFieldsInfoTest,
    UpdateByFilterTest,
    WriteDocumentsTest,
):
    @pytest.fixture
    def document_store(self) -> QdrantDocumentStore:
        return QdrantDocumentStore(
            ":memory:",
            recreate_index=True,
            return_embedding=True,
            wait_result_from_api=True,
            use_sparse_embeddings=False,
            progress_bar=False,
        )

    def assert_documents_are_equal(self, received: list[Document], expected: list[Document]):
        """
        Assert that two lists of Documents are equal.
        This is used in every test.
        """

        # Check that the lengths of the lists are the same
        assert len(received) == len(expected)

        # Check that the sets are equal, meaning the content and IDs match regardless of order
        assert {doc.id for doc in received} == {doc.id for doc in expected}

    def test_close_and_reopen(self, document_store: QdrantDocumentStore):
        assert document_store.count_documents() == 0
        assert document_store._client is not None

        document_store.close()

        assert document_store._client is None
        assert document_store.count_documents() == 0
        assert document_store._client is not None

    def test_write_documents(self, document_store: QdrantDocumentStore):
        docs = [Document(id="1")]
        assert document_store.write_documents(docs) == 1
        with pytest.raises(DuplicateDocumentError):
            document_store.write_documents(docs, DuplicatePolicy.FAIL)

    def test_sparse_configuration(self):
        document_store = QdrantDocumentStore(
            ":memory:",
            recreate_index=True,
            use_sparse_embeddings=True,
            sparse_idf=True,
        )
        document_store._initialize_client()

        sparse_config = document_store._client.get_collection("Document").config.params.sparse_vectors

        assert SPARSE_VECTORS_NAME in sparse_config

        # check that the `sparse_idf` parameter takes effect
        assert hasattr(sparse_config[SPARSE_VECTORS_NAME], "modifier")
        assert sparse_config[SPARSE_VECTORS_NAME].modifier == rest.Modifier.IDF

    def test_query_hybrid(self, generate_sparse_embedding):
        document_store = QdrantDocumentStore(location=":memory:", use_sparse_embeddings=True, progress_bar=False)

        docs = []
        for i in range(20):
            docs.append(
                Document(
                    content=f"doc {i}", sparse_embedding=generate_sparse_embedding(), embedding=_random_embeddings(768)
                )
            )

        document_store.write_documents(docs)

        sparse_embedding = SparseEmbedding(indices=[0, 1, 2, 3], values=[0.1, 0.8, 0.05, 0.33])
        embedding = [0.1] * 768

        results: list[Document] = document_store._query_hybrid(
            query_sparse_embedding=sparse_embedding, query_embedding=embedding, top_k=10, return_embedding=True
        )
        assert len(results) == 10

        for document in results:
            assert document.sparse_embedding
            assert document.embedding

    def test_query_hybrid_with_group_by(self, generate_sparse_embedding):
        document_store = QdrantDocumentStore(location=":memory:", use_sparse_embeddings=True, progress_bar=False)

        docs = []
        for i in range(20):
            docs.append(
                Document(
                    content=f"doc {i}",
                    sparse_embedding=generate_sparse_embedding(),
                    embedding=_random_embeddings(768),
                    meta={"group_field": i // 2},
                )
            )

        document_store.write_documents(docs)

        sparse_embedding = SparseEmbedding(indices=[0, 1, 2, 3], values=[0.1, 0.8, 0.05, 0.33])
        embedding = [0.1] * 768

        results: list[Document] = document_store._query_hybrid(
            query_sparse_embedding=sparse_embedding,
            query_embedding=embedding,
            top_k=3,
            return_embedding=True,
            group_by="meta.group_field",
            group_size=2,
        )
        assert len(results) == 6

        for document in results:
            assert document.sparse_embedding
            assert document.embedding

    def test_query_hybrid_prefetch_limit(self):
        # The sparse and dense rankings are reversed, so their top 10 candidates don't overlap
        # and a prefetch limit of 10 caps the fused results at 20.
        document_store = QdrantDocumentStore(
            location=":memory:", embedding_dim=2, use_sparse_embeddings=True, progress_bar=False
        )
        docs = [
            Document(
                content=f"doc {i}",
                sparse_embedding=SparseEmbedding(indices=[0], values=[float(40 - i)]),
                embedding=[float(i + 1), 1.0],
            )
            for i in range(40)
        ]
        document_store.write_documents(docs)

        query_sparse_embedding = SparseEmbedding(indices=[0], values=[1.0])
        query_embedding = [1.0, 0.0]

        results = document_store._query_hybrid(
            query_sparse_embedding=query_sparse_embedding, query_embedding=query_embedding, top_k=30
        )
        assert len(results) == 30

        results = document_store._query_hybrid(
            query_sparse_embedding=query_sparse_embedding, query_embedding=query_embedding, top_k=30, prefetch_limit=10
        )
        assert len(results) == 20

    def test_query_hybrid_fail_without_sparse_embedding(self, document_store):
        sparse_embedding = SparseEmbedding(indices=[0, 1, 2, 3], values=[0.1, 0.8, 0.05, 0.33])
        embedding = [0.1] * 768

        with pytest.raises(QdrantStoreError):
            document_store._query_hybrid(
                query_sparse_embedding=sparse_embedding,
                query_embedding=embedding,
            )

    @pytest.mark.parametrize(
        ("sparse", "dimension", "similarity"),
        [(False, None, "cosine"), (True, None, "dot_product"), (False, 2, "l2"), (True, 2, "cosine")],
    )
    def test_delete_all_documents_index_recreation(self, sparse, dimension, similarity):
        document_store = QdrantDocumentStore(
            location=":memory:",
            use_sparse_embeddings=sparse,
            sparse_idf=sparse,
            multivector_embedding_dim=dimension,
            similarity=similarity,
        )
        document_store._initialize_client()

        docs = [Document(id="1", multivector_embedding=[[1.0, 0.0]] if dimension else None)]
        document_store.write_documents(docs)

        config_before = document_store._client.get_collection(document_store.index)

        document_store.delete_all_documents(recreate_index=True)
        assert document_store.count_documents() == 0

        config_after = document_store._client.get_collection(document_store.index)

        assert config_before.config == config_after.config

        document_store.write_documents(docs)
        assert document_store.count_documents() == 1

    def test_update_by_filter_preserves_vectors(self):
        """Test that update_by_filter preserves document embeddings."""
        document_store = QdrantDocumentStore(location=":memory:", return_embedding=True, multivector_embedding_dim=2)
        docs = [
            Document(
                content="Doc 1",
                meta={"category": "A"},
                embedding=[0.1] * 768,
                multivector_embedding=[[1.0, 0.0]],
            ),
            Document(content="Doc 2", meta={"category": "B"}, embedding=[0.2] * 768),
        ]
        document_store.write_documents(docs)

        # Update metadata
        updated_count = document_store.update_by_filter(
            filters={"field": "meta.category", "operator": "==", "value": "A"}, meta={"status": "published"}
        )
        assert updated_count == 1

        # Verify embedding is preserved
        updated_docs = document_store.filter_documents(
            filters={"field": "meta.status", "operator": "==", "value": "published"}
        )
        assert len(updated_docs) == 1
        assert updated_docs[0].embedding is not None
        assert len(updated_docs[0].embedding) == 768

        assert updated_docs[0].multivector_embedding == [[1.0, 0.0]]

    def test_unique_metadata_ignores_dict_key_order(
        self, document_store: QdrantDocumentStore, documents_with_reordered_metadata: list[Document]
    ) -> None:
        document_store.write_documents(documents_with_reordered_metadata)

        counts = document_store.count_unique_metadata_by_filter(filters={}, metadata_fields=["obj", "items"])
        assert counts == {"obj": 1, "items": 1}
        assert document_store.get_metadata_field_unique_values("obj") == ([{"a": 1, "b": 2}], 1)
        assert document_store.get_metadata_field_unique_values("items") == ([[{"x": 1, "y": 2}]], 1)

    def test_count_unique_metadata_by_filter_with_meta_prefix(self, document_store: QdrantDocumentStore):
        document_store.write_documents(
            [
                Document(content="1", meta={"category": "A", "status": "draft"}),
                Document(content="2", meta={"category": "B", "status": "draft"}),
                Document(content="3", meta={"category": "A"}),
            ]
        )

        result = document_store.count_unique_metadata_by_filter(filters={}, metadata_fields=["meta.category", "status"])

        assert result == {"category": 2, "status": 1}
