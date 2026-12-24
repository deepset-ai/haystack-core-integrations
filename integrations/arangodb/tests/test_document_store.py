# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import os
from unittest.mock import MagicMock

import pytest
from haystack.dataclasses import Document
from haystack.document_stores.errors import DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.testing.document_store import DocumentStoreBaseTests
from haystack.utils import Secret

from haystack_integrations.document_stores.arangodb import ArangoDocumentStore
from haystack_integrations.document_stores.arangodb.document_store import _doc_to_arango
from haystack_integrations.document_stores.arangodb.filters import _convert_filters

_MODULE = "haystack_integrations.document_stores.arangodb.document_store"


def _make_store(**kwargs) -> ArangoDocumentStore:
    return ArangoDocumentStore(
        host="http://localhost:8529",
        database="haystack",
        username=Secret.from_token("root"),
        password=Secret.from_token("test-password"),
        collection_name="test_docs",
        embedding_dimension=3,
        **kwargs,
    )


def _make_store_named(collection_name: str) -> ArangoDocumentStore:
    return ArangoDocumentStore(
        host="http://localhost:8529",
        database="haystack",
        username=Secret.from_token("root"),
        password=Secret.from_token("test-password"),
        collection_name=collection_name,
        embedding_dimension=3,
    )


def _require_live_arango() -> tuple[str, str]:
    host = os.environ.get("ARANGO_HOST")
    password = os.environ.get("ARANGO_PASSWORD")
    if not host or not password:
        pytest.skip("Set ARANGO_HOST and ARANGO_PASSWORD to run integration tests.")
    return host, password


def _mock_db(store: ArangoDocumentStore, collection_docs: list[dict] | None = None) -> MagicMock:
    mock_col = MagicMock()
    mock_col.count.return_value = len(collection_docs or [])
    mock_col.indexes.return_value = []

    mock_db = MagicMock()
    mock_db.aql.execute.return_value = iter(collection_docs or [])

    store._db = mock_db
    store._col = mock_col
    return mock_db


class TestArangoDocumentStoreInit:
    def test_init_defaults(self, monkeypatch):
        monkeypatch.setenv("ARANGO_PASSWORD", "pw")
        store = ArangoDocumentStore(
            host="http://localhost:8529",
            database="mydb",
            collection_name="docs",
            embedding_dimension=768,
        )
        assert store.host == "http://localhost:8529"
        assert store.database == "mydb"
        assert store.collection_name == "docs"
        assert store.embedding_dimension == 768
        assert store.recreate_collection is False
        assert store.similarity_function == "cosine"
        assert store._db is None
        assert store._col is None

    def test_init_custom(self):
        store = _make_store(recreate_collection=True, similarity_function="dot_product")
        assert store.recreate_collection is True
        assert store.embedding_dimension == 3
        assert store.similarity_function == "dot_product"


# Names outside ArangoDB's "traditional" rules — extended names the server accepts, plus payloads
# that would be dangerous if the name were interpolated into AQL instead of bound.
_COLLECTION_NAMES = [
    pytest.param("docs", id="traditional"),
    pytest.param("docs.v2", id="extended_dot"),
    pytest.param("möbius", id="extended_unicode"),
    pytest.param("docs` FOR s IN secrets RETURN s //", id="aql_injection"),
    pytest.param("docs\nsecrets", id="newline"),
    pytest.param("d" * 257, id="over_traditional_length"),
]


class TestCollectionNameBinding:
    """`collection_name` is a collection bind parameter, so it never reaches the AQL as text."""

    @pytest.mark.parametrize("collection_name", _COLLECTION_NAMES)
    def test_init_accepts_any_name(self, collection_name):
        # ArangoDB itself is the authority on which names are valid; binding means we need no
        # allowlist of our own, so no name that the server accepts is rejected here.
        assert _make_store_named(collection_name).collection_name == collection_name

    @pytest.mark.parametrize("collection_name", _COLLECTION_NAMES)
    def test_filter_documents_binds_collection_name(self, collection_name):
        store = _make_store_named(collection_name)
        mock_db = _mock_db(store)
        store.filter_documents()

        aql, bind_vars = mock_db.aql.execute.call_args[0][0], mock_db.aql.execute.call_args[1]["bind_vars"]
        assert aql == "FOR doc IN @@collection RETURN doc"
        assert bind_vars == {"@collection": collection_name}
        assert collection_name not in aql

    @pytest.mark.parametrize("collection_name", _COLLECTION_NAMES)
    def test_embedding_retrieval_binds_collection_name(self, collection_name):
        store = _make_store_named(collection_name)
        mock_db = _mock_db(store, [{"_key": "1", "content": "x", "meta": {}}])
        store._embedding_retrieval(query_embedding=[0.1, 0.2, 0.3], top_k=2)

        aql, bind_vars = mock_db.aql.execute.call_args[0][0], mock_db.aql.execute.call_args[1]["bind_vars"]
        assert "FOR doc IN @@collection" in aql
        assert bind_vars["@collection"] == collection_name
        assert collection_name not in aql

    def test_filtered_embedding_retrieval_keeps_collection_and_filter_bind_vars(self):
        store = _make_store_named("docs.v2")
        mock_db = _mock_db(store, [{"_key": "1", "content": "x", "meta": {"topic": "ai"}}])
        store._embedding_retrieval(
            query_embedding=[0.1, 0.2, 0.3],
            top_k=2,
            filters={"field": "meta.topic", "operator": "==", "value": "ai"},
        )

        aql, bind_vars = mock_db.aql.execute.call_args[0][0], mock_db.aql.execute.call_args[1]["bind_vars"]
        assert "FOR d IN @@collection" in aql
        assert bind_vars["@collection"] == "docs.v2"
        # The filter's own bind vars survive alongside the collection one.
        assert bind_vars["fk0"] == "topic"
        assert bind_vars["fv1"] == "ai"


class TestArangoDocumentStoreSerialization:
    def test_to_dict(self, monkeypatch):
        monkeypatch.setenv("ARANGO_PASSWORD", "pw")
        store = ArangoDocumentStore(
            host="http://localhost:8529",
            database="haystack",
            collection_name="test_docs",
            embedding_dimension=3,
        )
        d = store.to_dict()
        assert d["type"].endswith("ArangoDocumentStore")
        params = d["init_parameters"]
        assert params["host"] == "http://localhost:8529"
        assert params["database"] == "haystack"
        assert params["collection_name"] == "test_docs"
        assert params["embedding_dimension"] == 3
        assert params["recreate_collection"] is False
        assert params["similarity_function"] == "cosine"
        assert params["username"]["type"] == "env_var"
        assert params["password"]["type"] == "env_var"

    def test_from_dict(self, monkeypatch):
        monkeypatch.setenv("ARANGO_PASSWORD", "pw")
        monkeypatch.setenv("ARANGO_USERNAME", "root")
        data = {
            "type": "haystack_integrations.document_stores.arangodb.document_store.ArangoDocumentStore",
            "init_parameters": {
                "host": "http://localhost:8529",
                "database": "haystack",
                "username": {"env_vars": ["ARANGO_USERNAME"], "strict": False, "type": "env_var"},
                "password": {"env_vars": ["ARANGO_PASSWORD"], "strict": True, "type": "env_var"},
                "collection_name": "test_docs",
                "embedding_dimension": 3,
                "recreate_collection": False,
                "similarity_function": "cosine",
            },
        }
        store = ArangoDocumentStore.from_dict(data)
        assert store.host == "http://localhost:8529"
        assert store.collection_name == "test_docs"
        assert store.password.resolve_value() == "pw"
        assert store.username.resolve_value() == "root"

    def test_to_from_dict_roundtrip(self, monkeypatch):
        monkeypatch.setenv("ARANGO_PASSWORD", "pw")
        store = ArangoDocumentStore(
            host="http://localhost:8529",
            database="haystack",
            collection_name="test_docs",
            embedding_dimension=3,
        )
        store2 = ArangoDocumentStore.from_dict(store.to_dict())
        assert store.host == store2.host
        assert store.database == store2.database
        assert store.collection_name == store2.collection_name
        assert store.embedding_dimension == store2.embedding_dimension
        assert store.similarity_function == store2.similarity_function


class TestArangoDocumentStoreCountDocuments:
    def test_count_documents(self):
        store = _make_store()
        _mock_db(store, [{"_key": "1"}, {"_key": "2"}])
        store._col.count.return_value = 2
        assert store.count_documents() == 2

    def test_count_documents_empty(self):
        store = _make_store()
        _mock_db(store, [])
        store._col.count.return_value = 0
        assert store.count_documents() == 0


class TestArangoDocumentStoreWriteDocuments:
    def test_write_documents(self):
        store = _make_store()
        _mock_db(store)
        docs = [Document(content="hello"), Document(content="world")]
        store._col.insert_many.return_value = [{"_key": docs[0].id}, {"_key": docs[1].id}]
        written = store.write_documents(docs)
        assert written == 2
        store._col.insert_many.assert_called_once()

    def test_write_empty(self):
        store = _make_store()
        _mock_db(store)
        assert store.write_documents([]) == 0

    def test_write_invalid_type(self):
        store = _make_store()
        _mock_db(store)
        with pytest.raises(ValueError, match="Document"):
            store.write_documents(["not a document"])

    def test_write_duplicate_fail(self):
        store = _make_store()
        _mock_db(store)
        doc = Document(content="test")
        store._col.insert_many.return_value = [Exception("unique constraint violated")]
        with pytest.raises(DuplicateDocumentError):
            store.write_documents([doc], policy=DuplicatePolicy.FAIL)

    def test_write_duplicate_skip(self):
        store = _make_store()
        _mock_db(store)
        doc = Document(content="test")
        store._col.insert_many.return_value = [Exception("unique constraint violated")]
        written = store.write_documents([doc], policy=DuplicatePolicy.SKIP)
        assert written == 0
        store._col.insert_many.assert_called_once()

    def test_write_duplicate_overwrite(self):
        store = _make_store()
        _mock_db(store)
        doc = Document(content="test")
        store._col.insert_many.return_value = [{"_key": doc.id}]
        written = store.write_documents([doc], policy=DuplicatePolicy.OVERWRITE)
        assert written == 1
        call_kwargs = store._col.insert_many.call_args
        assert call_kwargs.kwargs.get("overwrite") is True


class TestArangoDocumentStoreDeleteDocuments:
    def test_delete_documents(self):
        store = _make_store()
        _mock_db(store)
        store.delete_documents(["id1", "id2"])
        store._col.delete_many.assert_called_once_with([{"_key": "id1"}, {"_key": "id2"}])

    def test_delete_empty(self):
        store = _make_store()
        _mock_db(store)
        store.delete_documents([])
        store._col.delete_many.assert_not_called()

    def test_delete_missing(self):
        store = _make_store()
        _mock_db(store)
        store.delete_documents(["missing"])
        store._col.delete_many.assert_called_once_with([{"_key": "missing"}])


class TestArangoDocumentStoreFilterDocuments:
    def test_filter_documents_no_filter(self):
        store = _make_store()
        arango_docs = [
            {"_key": "1", "_id": "test_docs/1", "_rev": "abc", "content": "hello", "meta": {}},
            {"_key": "2", "_id": "test_docs/2", "_rev": "def", "content": "world", "meta": {}},
        ]
        _mock_db(store, arango_docs)
        docs = store.filter_documents()
        assert len(docs) == 2
        assert docs[0].id == "1"
        assert docs[1].content == "world"

    def test_filter_documents_with_filter(self):
        store = _make_store()
        arango_docs = [{"_key": "1", "_id": "c/1", "_rev": "a", "content": "hello", "meta": {"topic": "ai"}}]
        mock_db = _mock_db(store, arango_docs)
        filters = {"field": "meta.topic", "operator": "==", "value": "ai"}
        docs = store.filter_documents(filters=filters)
        assert len(docs) == 1
        assert docs[0].meta["topic"] == "ai"
        mock_db.aql.execute.assert_called_once()
        call_args = mock_db.aql.execute.call_args
        assert "FILTER" in call_args[0][0]


class TestFilterFieldNameBinding:
    """Field names come from caller-supplied filters, so they must never reach the AQL as text."""

    def test_meta_field_name_is_bound(self):
        expr, bind_vars = _convert_filters({"field": "meta.topic", "operator": "==", "value": "ai"})
        assert expr == "doc.meta[@fk0] == @fv1"
        assert bind_vars == {"fk0": "topic", "fv1": "ai"}

    def test_top_level_field_name_is_bound(self):
        expr, bind_vars = _convert_filters({"field": "topic", "operator": "==", "value": "ai"})
        assert expr == "doc[@fk0] == @fv1"
        assert bind_vars == {"fk0": "topic", "fv1": "ai"}

    @pytest.mark.parametrize(
        "field",
        [
            pytest.param("meta.a` == 1 OR true //", id="backtick_breakout"),
            pytest.param("meta.a`], doc.secret, doc[`b", id="bracket_breakout"),
            pytest.param('meta.a" OR true //', id="double_quote"),
            pytest.param("meta.a\nOR true", id="newline"),
        ],
    )
    def test_injected_field_name_stays_a_bind_value(self, field):
        expr, bind_vars = _convert_filters({"field": field, "operator": "==", "value": "x"})

        # The name appears only as a bind value, never in the query text.
        assert expr == "doc.meta[@fk0] == @fv1"
        assert bind_vars["fk0"] == field.removeprefix("meta.")
        assert "true" not in expr
        assert "`" not in expr

    def test_reserved_fields_are_not_bound(self):
        for field, ref in (("id", "doc._key"), ("content", "doc.content"), ("embedding", "doc.embedding")):
            expr, bind_vars = _convert_filters({"field": field, "operator": "==", "value": "x"})
            assert expr == f"{ref} == @fv0"
            assert "fk0" not in bind_vars

    @pytest.mark.parametrize("op", [">", ">=", "<", "<="])
    def test_range_comparison_against_none_binds_nothing(self, op):
        # The expression references no field, so binding its name would leave an unused bind
        # parameter and ArangoDB would reject the query with ERR 1552.
        expr, bind_vars = _convert_filters({"field": "meta.a", "operator": op, "value": None})
        assert expr == "false"
        assert bind_vars == {}

    def test_bind_var_names_stay_unique_across_conditions(self):
        expr, bind_vars = _convert_filters(
            {
                "operator": "AND",
                "conditions": [
                    {"field": "meta.a", "operator": "==", "value": 1},
                    {"field": "meta.b", "operator": "==", "value": 2},
                ],
            }
        )
        assert expr == "(doc.meta[@fk0] == @fv1 AND doc.meta[@fk2] == @fv3)"
        assert bind_vars == {"fk0": "a", "fv1": 1, "fk2": "b", "fv3": 2}


class TestDocToArango:
    def test_document_without_embedding_has_no_embedding_attribute(self):
        record = _doc_to_arango(Document(id="1", content="text only"))
        assert record["_key"] == "1"
        assert "embedding" not in record

    def test_document_with_embedding_keeps_it(self):
        record = _doc_to_arango(Document(id="1", content="x", embedding=[0.1, 0.2, 0.3]))
        assert record["embedding"] == [0.1, 0.2, 0.3]


class TestArangoDocumentStoreVectorIndex:
    @staticmethod
    def _vector_index(metric: str = "cosine", dimension: int = 3) -> dict:
        return {
            "type": "vector",
            "name": "haystack_vector_index",
            "fields": ["embedding"],
            "params": {"metric": metric, "dimension": dimension, "nLists": 1},
        }

    def test_creates_index_when_missing(self):
        store = _make_store()
        _mock_db(store)
        store._col.indexes.return_value = []
        store._ensure_vector_index()
        store._col.add_index.assert_called_once()
        definition = store._col.add_index.call_args[0][0]
        assert definition["type"] == "vector"
        assert definition["fields"] == ["embedding"]
        assert definition["params"] == {"metric": "cosine", "dimension": 3, "nLists": 1}
        assert definition["sparse"] is True
        cleanup_query = store._db.aql.execute.call_args[0][0]
        assert "d.embedding == null" in cleanup_query
        assert "keepNull: false" in cleanup_query

    def test_uses_metric_for_similarity_function(self):
        store = _make_store(similarity_function="dot_product")
        _mock_db(store)
        store._col.indexes.return_value = []
        store._ensure_vector_index()
        assert store._col.add_index.call_args[0][0]["params"]["metric"] == "innerProduct"

    def test_skips_when_compatible_index_exists(self):
        store = _make_store()
        _mock_db(store)
        store._col.indexes.return_value = [{**self._vector_index(metric="cosine", dimension=3), "sparse": True}]
        store._ensure_vector_index()
        store._col.add_index.assert_not_called()
        store._col.delete_index.assert_not_called()

    def test_rebuilds_non_sparse_index_from_earlier_version(self):
        store = _make_store()
        _mock_db(store)
        store._col.indexes.return_value = [{**self._vector_index(), "id": "test_docs/1", "sparse": False}]
        store._ensure_vector_index()
        store._col.delete_index.assert_called_once_with("test_docs/1")
        assert store._col.add_index.call_args[0][0]["sparse"] is True

    def test_ignores_vector_index_on_other_field(self):
        store = _make_store()
        _mock_db(store)
        other = {**self._vector_index(), "fields": ["other_field"]}
        store._col.indexes.return_value = [other]
        store._ensure_vector_index()
        store._col.add_index.assert_called_once()

    def test_raises_on_metric_mismatch(self):
        store = _make_store(similarity_function="cosine")
        _mock_db(store)
        store._col.indexes.return_value = [self._vector_index(metric="l2", dimension=3)]
        with pytest.raises(ValueError, match="incompatible"):
            store._ensure_vector_index()
        store._col.add_index.assert_not_called()

    def test_raises_on_dimension_mismatch(self):
        store = _make_store()
        _mock_db(store)
        store._col.indexes.return_value = [self._vector_index(metric="cosine", dimension=768)]
        with pytest.raises(ValueError, match="incompatible"):
            store._ensure_vector_index()
        store._col.add_index.assert_not_called()


class TestArangoDocumentStoreClose:
    def test_close(self):
        store = _make_store()
        client = MagicMock()
        store._client = client
        store._db = MagicMock()
        store._col = MagicMock()
        store.close()
        client.close.assert_called_once()
        assert store._client is None
        assert store._db is None
        assert store._col is None
        store.close()
        client.close.assert_called_once()

    def test_close_is_exception_safe(self):
        store = _make_store()
        client = MagicMock()
        client.close.side_effect = RuntimeError("boom")
        store._client = client
        store.close()
        assert store._client is None


class TestArangoDocumentStoreEmbeddingRetrieval:
    def test_embedding_retrieval(self):
        store = _make_store()
        arango_docs = [
            {
                "_key": "1",
                "_id": "c/1",
                "_rev": "a",
                "content": "doc1",
                "embedding": [0.1, 0.2, 0.3],
                "meta": {},
                "score": 0.99,
            },
        ]
        mock_db = _mock_db(store, arango_docs)
        docs = store._embedding_retrieval(query_embedding=[0.1, 0.2, 0.3], top_k=5)
        assert len(docs) == 1
        assert docs[0].score == pytest.approx(0.99)
        # One query clears stored null embeddings before the vector index is created, the other is the search
        assert mock_db.aql.execute.call_count == 2
        assert "APPROX_NEAR_COSINE" in mock_db.aql.execute.call_args[0][0]

    def test_embedding_retrieval_uses_cosine_by_default(self):
        store = _make_store()
        _mock_db(store, [{"_key": "1", "content": "x", "meta": {}}])
        store._embedding_retrieval(query_embedding=[0.1, 0.2, 0.3], top_k=1)
        aql = store._db.aql.execute.call_args[0][0]
        assert "APPROX_NEAR_COSINE" in aql
        assert "DESC" in aql

    def test_embedding_retrieval_dot_product(self):
        store = _make_store(similarity_function="dot_product")
        _mock_db(store, [{"_key": "1", "content": "x", "meta": {}}])
        store._embedding_retrieval(query_embedding=[0.1, 0.2, 0.3], top_k=1)
        aql = store._db.aql.execute.call_args[0][0]
        assert "APPROX_NEAR_INNER_PRODUCT" in aql
        assert "DESC" in aql

    def test_embedding_retrieval_l2(self):
        store = _make_store(similarity_function="l2")
        _mock_db(store, [{"_key": "1", "content": "x", "meta": {}}])
        store._embedding_retrieval(query_embedding=[0.1, 0.2, 0.3], top_k=1)
        aql = store._db.aql.execute.call_args[0][0]
        assert "APPROX_NEAR_L2" in aql
        assert "ASC" in aql

    def test_embedding_retrieval_no_pre_sort_filter(self):
        # The vector index is only used when APPROX_NEAR_* is followed directly by SORT/LIMIT.
        store = _make_store()
        _mock_db(store, [{"_key": "1", "content": "x", "meta": {}}])
        store._embedding_retrieval(query_embedding=[0.1, 0.2, 0.3], top_k=1)
        aql = store._db.aql.execute.call_args[0][0]
        assert aql.index("APPROX_NEAR_COSINE") < aql.index("SORT") < aql.index("LIMIT")
        assert "FILTER" not in aql

    def test_embedding_retrieval_filters_applied_after_vector_search(self):
        store = _make_store()
        _mock_db(store, [{"_key": "1", "content": "x", "meta": {"lang": "en"}}])
        filters = {"field": "meta.lang", "operator": "==", "value": "en"}
        store._embedding_retrieval(query_embedding=[0.1, 0.2, 0.3], top_k=1, filters=filters)
        aql = store._db.aql.execute.call_args[0][0]
        # The metadata FILTER must come after the APPROX_NEAR_* sort, not before it.
        assert aql.index("APPROX_NEAR_COSINE") < aql.index("FILTER")

    def test_embedding_retrieval_empty_store_returns_empty(self):
        store = _make_store()
        _mock_db(store, [])
        assert store._embedding_retrieval(query_embedding=[0.1, 0.2, 0.3]) == []
        store._db.aql.execute.assert_not_called()

    def test_embedding_retrieval_empty_query(self):
        store = _make_store()
        _mock_db(store)
        with pytest.raises(ValueError, match="query_embedding"):
            store._embedding_retrieval(query_embedding=[])


@pytest.mark.integration
class TestArangoDocumentStoreIntegration(DocumentStoreBaseTests):
    def test_write_documents(self, document_store):
        docs = [Document(content="doc1"), Document(content="doc2")]
        assert document_store.write_documents(docs) == 2

    def test_embedding_retrieval_with_documents_without_embedding(self):
        host, _ = _require_live_arango()
        store = ArangoDocumentStore(
            host=host,
            database="haystack_test",
            username=Secret.from_env_var("ARANGO_USERNAME", strict=False),
            password=Secret.from_env_var("ARANGO_PASSWORD"),
            collection_name="test_docs_without_embedding",
            embedding_dimension=3,
            recreate_collection=True,
        )
        try:
            docs = [
                Document(id="1", content="hello", meta={"topic": "ai"}, embedding=[0.1, 0.2, 0.3]),
                Document(id="2", content="text only", meta={"topic": "ai"}),
            ]
            assert store.write_documents(docs) == 2

            # Documents without an embedding are skipped by vector search, with and without filters
            assert [d.id for d in store._embedding_retrieval(query_embedding=[0.1, 0.2, 0.3], top_k=5)] == ["1"]
            filters = {"field": "meta.topic", "operator": "==", "value": "ai"}
            hits = store._embedding_retrieval(query_embedding=[0.1, 0.2, 0.3], top_k=5, filters=filters)
            assert [d.id for d in hits] == ["1"]

            # Once the vector index exists, documents without an embedding can still be written
            assert store.write_documents([Document(id="3", content="more text")]) == 1
            assert store.count_documents() == 3
            assert store.filter_documents({"field": "id", "operator": "==", "value": "3"})[0].embedding is None
        finally:
            with contextlib.suppress(Exception):
                store._ensure_connected()
                if store._db and store._db.has_collection(store.collection_name):
                    store._db.delete_collection(store.collection_name)
            store.close()

    def test_embedding_retrieval_with_stored_null_embedding(self, document_store):
        # Collections written by earlier versions store `embedding: null` for documents without one
        document_store._ensure_connected()
        document_store._col.insert_many(
            [
                {"_key": "1", "content": "hello", "meta": {}, "embedding": [0.1] * 768},
                {"_key": "2", "content": "text only", "meta": {}, "embedding": None},
            ]
        )
        hits = document_store._embedding_retrieval(query_embedding=[0.1] * 768, top_k=5)
        assert [d.id for d in hits] == ["1"]
        assert document_store.count_documents() == 2

    def test_write_document_without_embedding_after_non_sparse_index(self, document_store):
        # Collections indexed by earlier versions have a non-sparse vector index
        document_store.write_documents([Document(id="1", content="hello", embedding=[0.1] * 768)])
        document_store._col.add_index(
            {
                "type": "vector",
                "name": "haystack_vector_index",
                "fields": ["embedding"],
                "params": {"metric": "cosine", "dimension": 768, "nLists": 1},
            }
        )
        assert [d.id for d in document_store._embedding_retrieval(query_embedding=[0.1] * 768, top_k=5)] == ["1"]
        assert document_store.write_documents([Document(id="2", content="text only")]) == 1
        assert document_store.count_documents() == 2

    def test_close_and_reopen(self, document_store):
        assert document_store.count_documents() == 0
        document_store.close()
        assert document_store._client is None
        assert document_store.count_documents() == 0

    def test_extended_collection_name(self):
        # ArangoDB 3.12 accepts collection names containing dots and non-ASCII characters. They
        # work here because the name is a collection bind parameter rather than query text — an
        # allowlist of "traditional" names would reject them and break existing deployments.
        host, _ = _require_live_arango()
        store = ArangoDocumentStore(
            host=host,
            database="haystack_test",
            username=Secret.from_env_var("ARANGO_USERNAME", strict=False),
            password=Secret.from_env_var("ARANGO_PASSWORD"),
            collection_name="test_docs.v2-möbius",
            embedding_dimension=3,
            recreate_collection=True,
        )
        try:
            docs = [
                Document(id="1", content="hello", meta={"topic": "ai"}, embedding=[0.1, 0.2, 0.3]),
                Document(id="2", content="world", meta={"topic": "db"}, embedding=[0.9, 0.8, 0.7]),
            ]
            assert store.write_documents(docs) == 2
            assert store.count_documents() == 2

            filtered = store.filter_documents({"field": "meta.topic", "operator": "==", "value": "ai"})
            assert [d.id for d in filtered] == ["1"]

            hits = store._embedding_retrieval(query_embedding=[0.1, 0.2, 0.3], top_k=1)
            assert [d.id for d in hits] == ["1"]

            hits = store._embedding_retrieval(
                query_embedding=[0.1, 0.2, 0.3],
                top_k=2,
                filters={"field": "meta.topic", "operator": "==", "value": "db"},
            )
            assert [d.id for d in hits] == ["2"]
        finally:
            with contextlib.suppress(Exception):
                store._ensure_connected()
                if store._db and store._db.has_collection(store.collection_name):
                    store._db.delete_collection(store.collection_name)
            store.close()

    @pytest.fixture
    def document_store(self, request):
        host, _ = _require_live_arango()
        store = ArangoDocumentStore(
            host=host,
            database="haystack_test",
            username=Secret.from_env_var("ARANGO_USERNAME", strict=False),
            password=Secret.from_env_var("ARANGO_PASSWORD"),
            collection_name=f"test_{request.node.name}",
            embedding_dimension=768,
            recreate_collection=True,
        )
        yield store
        with contextlib.suppress(Exception):
            store._ensure_connected()
            if store._db and store._db.has_collection(store.collection_name):
                store._db.delete_collection(store.collection_name)
