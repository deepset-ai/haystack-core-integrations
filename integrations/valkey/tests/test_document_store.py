# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: S110

import json
import struct
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from glide_shared.commands.server_modules.ft_options.ft_create_options import DistanceMetricType
from glide_shared.commands.server_modules.ft_options.ft_search_options import FtSearchOptions
from haystack.dataclasses import Document
from haystack.dataclasses.byte_stream import ByteStream
from haystack.document_stores.types import DuplicatePolicy
from haystack.errors import FilterError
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
    create_filterable_docs,
)
from haystack.utils import Secret

from haystack_integrations.document_stores.valkey import ValkeyDocumentStore
from haystack_integrations.document_stores.valkey import document_store as ds_module
from haystack_integrations.document_stores.valkey.document_store import ValkeyDocumentStoreError


def _filterable_docs_embedding_dim_3() -> list[Document]:
    """Filterable docs with 3-dim embeddings for Valkey (store uses embedding_dim=3)."""
    docs = create_filterable_docs()
    return [
        replace(
            d,
            embedding=d.embedding[:3] if d.embedding and len(d.embedding) >= 3 else [0.0, 0.0, 0.0],
        )
        for d in docs
    ]


@pytest.mark.integration
class TestValkeyDocumentStore(
    CountDocumentsTest,
    WriteDocumentsTest,
    DeleteAllTest,
    DeleteByFilterTest,
    DeleteDocumentsTest,
    FilterableDocsFixtureMixin,
    UpdateByFilterTest,
    CountDocumentsByFilterTest,
    CountUniqueMetadataByFilterTest,
    GetMetadataFieldsInfoTest,
    GetMetadataFieldMinMaxTest,
    GetMetadataFieldUniqueValuesTest,
):
    @pytest.fixture
    def document_store(self):
        store = ValkeyDocumentStore(
            index_name="test_haystack_document",
            embedding_dim=3,
            metadata_fields={
                "category": str,
                "priority": int,
                "status": str,
                "score": int,
                "timestamp": int,
                "quality": str,
                "year": int,
                "featured": int,  # for base-class test_update_by_filter_advanced_filters (meta.featured)
                "rating": float,  # for GetMetadataFieldMinMaxTest (float field)
                "age": int,  # for GetMetadataFieldMinMaxTest meta_prefix test
                # for base-class UpdateByFilterTest.filterable_docs and filter tests:
                "name": str,
                "page": str,
                "chapter": str,
                "number": int,
                "date": str,
                "updated": int,  # bool from update_by_filter tests
                "extra_field": str,
            },
        )
        yield store
        try:
            store._client.flushdb()
            store.close()
        except Exception:
            pass

    @pytest.fixture
    def filterable_docs(self) -> list[Document]:
        """Filterable docs with 3-dim embeddings (Valkey store uses embedding_dim=3)."""
        return _filterable_docs_embedding_dim_3()

    def test_close_and_reopen(self, document_store):
        assert document_store.count_documents() == 0
        assert document_store._client is not None

        document_store.close()
        assert document_store._client is None

        assert document_store.count_documents() == 0
        assert document_store._client is not None

    def test_write_documents(self, document_store):
        """Test default write_documents() behavior (OVERWRITE by default)."""
        docs = [Document(id="1", content="test doc 1")]
        assert document_store.write_documents(docs) == 1
        # Valkey overwrites by default
        assert document_store.write_documents(docs) == 1
        assert document_store.count_documents() == 1

    def test_get_metadata_fields_info_empty_collection(self, document_store):
        """Valkey pre-configures metadata fields at init, so they're always present even when empty."""
        pytest.skip("Valkey metadata fields are pre-configured at init, not discovered from documents")

    def test_write_documents_duplicate_fail(self, document_store):
        """Valkey only supports OVERWRITE policy, skip FAIL test."""
        pytest.skip("Valkey only supports DuplicatePolicy.OVERWRITE")

    def test_write_documents_duplicate_skip(self, document_store):
        """Valkey only supports OVERWRITE policy, skip SKIP test."""
        pytest.skip("Valkey only supports DuplicatePolicy.OVERWRITE")

    def test_search_by_embedding_no_limit(self, document_store):
        docs = [
            Document(
                id="search1",
                content="similar content",
                embedding=[0.1, 0.2, 0.3],
                meta={"category": "test", "priority": 1},
                blob=ByteStream(data=b"binary_data", mime_type="application/octet-stream"),
                score=0.95,
            ),
            Document(
                id="search2",
                content="different content",
                embedding=[0.9, 0.8, 0.7],
                meta={"category": "other", "priority": 2},
                score=0.85,
            ),
            Document(
                id="search3",
                content="another content",
                embedding=[0.2, 0.3, 0.4],
                meta={"category": "test", "priority": 3},
            ),
            Document(id="search4", content="another content", meta={"category": "test", "priority": 3}),
        ]

        document_store.write_documents(docs)

        # Verify documents are written
        assert document_store.count_documents() == 4

        # Search with embedding similar to first document
        query_embedding = [0.1, 0.2, 0.3]
        results = document_store._embedding_retrieval(query_embedding, limit=100)

        assert len(results) == 4, f"Expected 2 results, got {len(results)}"
        assert results[0].id == "search1"  # Most similar should be first
        assert results[3].id == "search4"  # Document without embedding should be last

    def test_search_by_embedding_with_limit(self, document_store):
        docs = [
            Document(
                id="search1",
                content="similar content",
                embedding=[0.1, 0.2, 0.3],
                meta={"category": "test", "priority": 1},
                blob=ByteStream(data=b"binary_data", mime_type="application/octet-stream"),
                score=0.95,
            ),
            Document(
                id="search2",
                content="different content",
                embedding=[0.9, 0.8, 0.7],
                meta={"category": "other", "priority": 2},
                score=0.85,
            ),
            Document(
                id="search3",
                content="another content",
                embedding=[0.2, 0.3, 0.4],
                meta={"category": "test", "priority": 3},
            ),
            Document(id="search4", content="another content", meta={"category": "test", "priority": 3}),
        ]

        document_store.write_documents(docs)

        # Verify documents are written
        assert document_store.count_documents() == 4

        # Search with embedding similar to first document
        query_embedding = [0.1, 0.2, 0.3]
        results = document_store._embedding_retrieval(query_embedding, limit=2)

        assert len(results) == 2, f"Expected 2 results, got {len(results)}"
        assert results[0].id == "search1"  # Most similar should be first
        assert results[1].id == "search3"  # Document without embedding should be last

    def test_search_by_embedding_with_category_filter(self, document_store):
        docs = [
            Document(
                id="search1",
                content="similar content",
                embedding=[0.1, 0.2, 0.3],
                meta={"category": "test", "priority": 1},
                blob=ByteStream(data=b"binary_data", mime_type="application/octet-stream"),
                score=0.95,
            ),
            Document(
                id="search2",
                content="different content",
                embedding=[0.9, 0.8, 0.7],
                meta={"category": "other", "priority": 2},
                score=0.85,
            ),
            Document(
                id="search3",
                content="another content",
                embedding=[0.2, 0.3, 0.4],
                meta={"category": "test2", "priority": 3},
            ),
            Document(id="search4", content="another content", meta={"category": "test3", "priority": 3}),
        ]

        document_store.write_documents(docs)

        # Verify documents are written
        assert document_store.count_documents() == 4

        # Search with embedding similar to first document
        query_embedding = [0.1, 0.2, 0.3]
        filters = {"operator": "AND", "conditions": [{"field": "meta.category", "operator": "==", "value": "test"}]}
        results = document_store._embedding_retrieval(query_embedding, filters, limit=2)

        assert len(results) == 1, f"Expected 1 result, got {len(results)}"
        assert results[0].id == "search1"  # Most similar should be first

    def test_search_by_embedding_with_numeric_filter(self, document_store):
        docs = [
            Document(id="n1", content="doc 1", embedding=[0.1, 0.2, 0.3], meta={"priority": 1, "score": 0.8}),
            Document(id="n2", content="doc 2", embedding=[0.2, 0.3, 0.4], meta={"priority": 5, "score": 0.9}),
            Document(id="n3", content="doc 3", embedding=[0.3, 0.4, 0.5], meta={"priority": 10, "score": 0.7}),
        ]
        document_store.write_documents(docs)

        query_embedding = [0.1, 0.2, 0.3]
        filters = {"operator": "AND", "conditions": [{"field": "meta.priority", "operator": ">=", "value": 5}]}
        results = document_store._embedding_retrieval(query_embedding, filters, limit=10)

        assert len(results) == 2
        assert {doc.id for doc in results} == {"n2", "n3"}
        # Results should be ordered by similarity to query
        assert results[0].id == "n2"  # Closer to query embedding

    def test_search_by_embedding_with_or_filter(self, document_store):
        docs = [
            Document(
                id="o1", content="doc 1", embedding=[0.1, 0.2, 0.3], meta={"status": "active", "category": "news"}
            ),
            Document(
                id="o2", content="doc 2", embedding=[0.2, 0.3, 0.4], meta={"status": "pending", "category": "sports"}
            ),
            Document(
                id="o3", content="doc 3", embedding=[0.9, 0.8, 0.7], meta={"status": "inactive", "category": "news"}
            ),
        ]
        document_store.write_documents(docs)

        query_embedding = [0.1, 0.2, 0.3]
        filters = {
            "operator": "OR",
            "conditions": [
                {"field": "meta.status", "operator": "==", "value": "active"},
                {"field": "meta.category", "operator": "==", "value": "sports"},
            ],
        }
        results = document_store._embedding_retrieval(query_embedding, filters, limit=10)

        assert len(results) == 2
        assert {doc.id for doc in results} == {"o1", "o2"}
        # Results should be ordered by similarity
        assert results[0].id == "o1"  # Closer to query embedding

    def test_search_by_embedding_with_in_filter(self, document_store):
        docs = [
            Document(id="i1", content="doc 1", embedding=[0.1, 0.2, 0.3], meta={"status": "active"}),
            Document(id="i2", content="doc 2", embedding=[0.2, 0.3, 0.4], meta={"status": "pending"}),
            Document(id="i3", content="doc 3", embedding=[0.3, 0.4, 0.5], meta={"status": "inactive"}),
            Document(id="i4", content="doc 4", embedding=[0.9, 0.8, 0.7], meta={"status": "archived"}),
        ]
        document_store.write_documents(docs)

        query_embedding = [0.1, 0.2, 0.3]
        filters = {
            "operator": "AND",
            "conditions": [{"field": "meta.status", "operator": "in", "value": ["active", "pending"]}],
        }
        results = document_store._embedding_retrieval(query_embedding, filters, limit=10)

        assert len(results) == 2
        assert {doc.id for doc in results} == {"i1", "i2"}
        # Results should be ordered by similarity
        assert results[0].id == "i1"  # Closest to query

    def test_search_by_embedding_with_complex_nested_filter(self, document_store):
        docs = [
            Document(
                id="c1",
                content="doc 1",
                embedding=[0.1, 0.2, 0.3],
                meta={"category": "news", "priority": 1, "status": "active"},
            ),
            Document(
                id="c2",
                content="doc 2",
                embedding=[0.2, 0.3, 0.4],
                meta={"category": "news", "priority": 5, "status": "pending"},
            ),
            Document(
                id="c3",
                content="doc 3",
                embedding=[0.3, 0.4, 0.5],
                meta={"category": "sports", "priority": 3, "status": "active"},
            ),
            Document(
                id="c4",
                content="doc 4",
                embedding=[0.9, 0.8, 0.7],
                meta={"category": "sports", "priority": 8, "status": "inactive"},
            ),
        ]
        document_store.write_documents(docs)

        query_embedding = [0.1, 0.2, 0.3]
        filters = {
            "operator": "AND",
            "conditions": [
                {"field": "meta.category", "operator": "==", "value": "news"},
                {
                    "operator": "OR",
                    "conditions": [
                        {"field": "meta.priority", "operator": ">", "value": 3},
                        {"field": "meta.status", "operator": "==", "value": "active"},
                    ],
                },
            ],
        }
        results = document_store._embedding_retrieval(query_embedding, filters, limit=10)

        assert len(results) == 2
        assert {doc.id for doc in results} == {"c1", "c2"}
        # Results should be ordered by similarity
        assert results[0].id == "c1"  # Closest to query

    def test_search_by_embedding_with_not_equal_filter(self, document_store):
        docs = [
            Document(id="ne1", content="doc 1", embedding=[0.1, 0.2, 0.3], meta={"category": "news"}),
            Document(id="ne2", content="doc 2", embedding=[0.2, 0.3, 0.4], meta={"category": "sports"}),
            Document(id="ne3", content="doc 3", embedding=[0.3, 0.4, 0.5], meta={"category": "spam"}),
        ]
        document_store.write_documents(docs)

        query_embedding = [0.1, 0.2, 0.3]
        filters = {"operator": "AND", "conditions": [{"field": "meta.category", "operator": "!=", "value": "spam"}]}
        results = document_store._embedding_retrieval(query_embedding, filters, limit=10)

        assert len(results) == 2
        assert {doc.id for doc in results} == {"ne1", "ne2"}
        # Results should be ordered by similarity
        assert results[0].id == "ne1"  # Closest to query

    @pytest.mark.parametrize("value", ["sports|news", "back\\slash"], ids=["pipe", "backslash"])
    def test_filter_documents_matches_tag_values_with_pipe_or_backslash(self, document_store, value):
        docs = [
            Document(id="t1", content="doc 1", embedding=[0.1, 0.2, 0.3], meta={"category": value}),
            Document(id="t2", content="doc 2", embedding=[0.2, 0.3, 0.4], meta={"category": "sports"}),
            Document(id="t3", content="doc 3", embedding=[0.3, 0.4, 0.5], meta={"category": "news"}),
        ]
        document_store.write_documents(docs)

        def ids(operator, filter_value):
            filters = {"field": "meta.category", "operator": operator, "value": filter_value}
            return sorted(doc.id for doc in document_store.filter_documents(filters))

        assert ids("==", value) == ["t1"]
        assert ids("!=", value) == ["t2", "t3"]
        assert ids("in", [value]) == ["t1"]
        assert ids("not in", [value]) == ["t2", "t3"]

    def test_search_by_embedding_with_range_filter(self, document_store):
        docs = [
            Document(id="r1", content="doc 1", embedding=[0.1, 0.2, 0.3], meta={"timestamp": 100, "priority": 1}),
            Document(id="r2", content="doc 2", embedding=[0.2, 0.3, 0.4], meta={"timestamp": 800, "priority": 5}),
            Document(id="r3", content="doc 3", embedding=[0.3, 0.4, 0.5], meta={"timestamp": 900, "priority": 10}),
            Document(id="r4", content="doc 4", embedding=[0.9, 0.8, 0.7], meta={"timestamp": 300, "priority": 2}),
        ]
        document_store.write_documents(docs)

        query_embedding = [0.1, 0.2, 0.3]
        filters = {
            "operator": "AND",
            "conditions": [
                {"field": "meta.timestamp", "operator": ">=", "value": 700},
                {"field": "meta.priority", "operator": "<=", "value": 8},
            ],
        }
        results = document_store._embedding_retrieval(query_embedding, filters, limit=10)

        assert len(results) == 1
        assert {doc.id for doc in results} == {"r2"}
        # Results should be ordered by similarity
        assert results[0].id == "r2"  # Only r2 matches: timestamp=800>=700 AND priority=5<=8

    def test_search_by_embedding_no_filter_matches(self, document_store):
        docs = [
            Document(id="nm1", content="doc 1", embedding=[0.1, 0.2, 0.3], meta={"category": "news"}),
            Document(id="nm2", content="doc 2", embedding=[0.2, 0.3, 0.4], meta={"category": "sports"}),
        ]
        document_store.write_documents(docs)

        query_embedding = [0.1, 0.2, 0.3]
        filters = {
            "operator": "AND",
            "conditions": [{"field": "meta.category", "operator": "==", "value": "nonexistent"}],
        }
        results = document_store._embedding_retrieval(query_embedding, filters, limit=10)

        assert len(results) == 0

    def test_filter_documents_by_category(self, document_store):
        docs = [
            Document(id="f1", content="doc 1", meta={"category": "news", "priority": 1}),
            Document(id="f2", content="doc 2", meta={"category": "sports", "priority": 2}),
            Document(id="f3", content="doc 3", meta={"category": "news", "priority": 3}),
        ]
        document_store.write_documents(docs)

        filters = {"operator": "AND", "conditions": [{"field": "meta.category", "operator": "==", "value": "news"}]}
        results = document_store.filter_documents(filters)

        assert len(results) == 2
        assert {doc.id for doc in results} == {"f1", "f3"}

    def test_filter_documents_by_numeric_range(self, document_store):
        docs = [
            Document(id="n1", content="doc 1", meta={"priority": 1, "score": 0.8}),
            Document(id="n2", content="doc 2", meta={"priority": 5, "score": 0.9}),
            Document(id="n3", content="doc 3", meta={"priority": 10, "score": 0.7}),
        ]
        document_store.write_documents(docs)

        filters = {
            "operator": "AND",
            "conditions": [
                {"field": "meta.priority", "operator": ">=", "value": 5},
                {"field": "meta.score", "operator": ">=", "value": 0.8},
            ],
        }
        results = document_store.filter_documents(filters)

        assert len(results) == 1
        assert results[0].id == "n2"

    def test_filter_documents_with_or_condition(self, document_store):
        docs = [
            Document(id="o1", content="doc 1", meta={"status": "active", "category": "news"}),
            Document(id="o2", content="doc 2", meta={"status": "pending", "category": "sports"}),
            Document(id="o3", content="doc 3", meta={"status": "inactive", "category": "news"}),
        ]
        document_store.write_documents(docs)

        filters = {
            "operator": "OR",
            "conditions": [
                {"field": "meta.status", "operator": "==", "value": "active"},
                {"field": "meta.category", "operator": "==", "value": "sports"},
            ],
        }
        results = document_store.filter_documents(filters)

        assert len(results) == 2
        assert {doc.id for doc in results} == {"o1", "o2"}

    def test_filter_documents_with_in_operator(self, document_store):
        docs = [
            Document(id="i1", content="doc 1", meta={"status": "active"}),
            Document(id="i2", content="doc 2", meta={"status": "pending"}),
            Document(id="i3", content="doc 3", meta={"status": "inactive"}),
            Document(id="i4", content="doc 4", meta={"status": "archived"}),
        ]
        document_store.write_documents(docs)

        filters = {
            "operator": "AND",
            "conditions": [{"field": "meta.status", "operator": "in", "value": ["active", "pending"]}],
        }
        results = document_store.filter_documents(filters)

        assert len(results) == 2
        assert {doc.id for doc in results} == {"i1", "i2"}

    def test_filter_documents_with_not_equal(self, document_store):
        docs = [
            Document(id="ne1", content="doc 1", meta={"category": "news"}),
            Document(id="ne2", content="doc 2", meta={"category": "sports"}),
            Document(id="ne3", content="doc 3", meta={"category": "spam"}),
        ]
        document_store.write_documents(docs)

        filters = {"operator": "AND", "conditions": [{"field": "meta.category", "operator": "!=", "value": "spam"}]}
        results = document_store.filter_documents(filters)

        assert len(results) == 2
        assert {doc.id for doc in results} == {"ne1", "ne2"}

    def test_filter_documents_no_matches(self, document_store):
        docs = [
            Document(id="nm1", content="doc 1", meta={"category": "news"}),
            Document(id="nm2", content="doc 2", meta={"category": "sports"}),
        ]
        document_store.write_documents(docs)

        filters = {
            "operator": "AND",
            "conditions": [{"field": "meta.category", "operator": "==", "value": "nonexistent"}],
        }
        results = document_store.filter_documents(filters)

        assert len(results) == 0

    def test_filter_documents_no_filters(self, document_store):
        docs = [
            Document(id="nf1", content="doc 1", meta={"category": "news"}),
            Document(id="nf2", content="doc 2", meta={"category": "sports"}),
        ]
        document_store.write_documents(docs)

        results = document_store.filter_documents(None)

        assert len(results) == 2
        assert {doc.id for doc in results} == {"nf1", "nf2"}

    def test_filter_documents_returns_every_document_past_the_knn_limit(self, document_store):
        # Documents without an embedding all share the same dummy vector, so a KNN-based listing
        # returned only part of them, and raised once the store held more than 10000 documents.
        total = 10_001
        for start in range(0, total, 500):
            document_store.write_documents(
                [
                    Document(id=str(i), content=f"doc {i}", meta={"category": "even" if i % 2 == 0 else "odd"})
                    for i in range(start, min(start + 500, total))
                ]
            )

        assert len(document_store.filter_documents()) == total

        even = document_store.filter_documents({"field": "meta.category", "operator": "==", "value": "even"})
        assert len(even) == 5001
        assert all(doc.score is None for doc in even)

    def test_filter_documents_raises_when_the_server_caps_the_results(self, document_store):
        # Lower the server-wide cap so the test doesn't need 100000 documents; restored in `finally`.
        client = document_store._get_connection()
        config = ValkeyDocumentStore._NONVECTOR_RESULTS_CAP_CONFIG
        original = client.config_get([config])[config.encode()]
        document_store.write_documents(
            [Document(id=str(i), content=f"doc {i}", meta={"category": "news"}) for i in range(20)]
            + [Document(id="s", content="sports doc", meta={"category": "sports"})]
        )
        client.config_set({config: "10"})
        try:
            with pytest.raises(ValkeyDocumentStoreError, match="may be incomplete"):
                document_store.filter_documents({"field": "meta.category", "operator": "==", "value": "news"})
            sports = document_store.filter_documents({"field": "meta.category", "operator": "==", "value": "sports"})
            assert [doc.id for doc in sports] == ["s"]
        finally:
            client.config_set({config: original})

    def test_filter_documents_complex_nested(self, document_store):
        docs = [
            Document(id="c1", content="doc 1", meta={"category": "news", "priority": 1, "status": "active"}),
            Document(id="c2", content="doc 2", meta={"category": "news", "priority": 5, "status": "pending"}),
            Document(id="c3", content="doc 3", meta={"category": "sports", "priority": 3, "status": "active"}),
            Document(id="c4", content="doc 4", meta={"category": "sports", "priority": 8, "status": "inactive"}),
        ]
        document_store.write_documents(docs)

        filters = {
            "operator": "AND",
            "conditions": [
                {"field": "meta.category", "operator": "==", "value": "news"},
                {
                    "operator": "OR",
                    "conditions": [
                        {"field": "meta.priority", "operator": ">", "value": 3},
                        {"field": "meta.status", "operator": "==", "value": "active"},
                    ],
                },
            ],
        }
        results = document_store.filter_documents(filters)

        assert len(results) == 2
        assert {doc.id for doc in results} == {"c1", "c2"}

    def test_similarity_scores_are_set_correctly(self, document_store):
        """Test that similarity scores are properly computed and set for all returned documents."""
        docs = [
            Document(id="sim1", content="identical vector", embedding=[1.0, 0.0, 0.0]),
            Document(id="sim2", content="similar vector", embedding=[0.9, 0.1, 0.0]),
            Document(id="sim3", content="different vector", embedding=[0.0, 1.0, 0.0]),
            Document(id="sim4", content="opposite vector", embedding=[-1.0, 0.0, 0.0]),
        ]

        document_store.write_documents(docs)

        # Search with query identical to first document
        query_embedding = [1.0, 0.0, 0.0]
        results = document_store._embedding_retrieval(query_embedding, limit=10)

        # All documents should have similarity scores set
        assert len(results) == 4
        for doc in results:
            assert doc.score is not None, f"Document {doc.id} has no similarity score"
            assert isinstance(doc.score, float), f"Document {doc.id} score is not a float: {type(doc.score)}"

        # Results should be ordered by similarity (highest first for cosine similarity)
        assert results[0].id == "sim1"  # Identical vector should have highest score
        assert results[1].id == "sim2"  # Similar vector should be second

        # Verify scores are properly computed (not just dummy values)
        scores = [doc.score for doc in results]
        assert len(set(scores)) > 1, "All similarity scores are identical, suggesting they're not properly computed"

        # Verify all results are sorted by similarity score (lower is better for distance metrics)
        for i in range(len(results) - 1):
            assert results[i].score <= results[i + 1].score, (
                f"Results not sorted by score: {results[i].score} > {results[i + 1].score} at positions {i} and {i + 1}"
            )

        # The identical vector should have the lowest (best) similarity score
        assert results[0].score <= results[1].score, (
            f"Expected identical vector to have best score, got {results[0].score} vs {results[1].score}"
        )

    def test_filter_by_meta_score(self, document_store):
        """Test filtering by user-provided meta.score values."""
        docs = [
            Document(id="ms1", content="doc 1", embedding=[0.1, 0.2, 0.3], meta={"score": 0.9, "category": "high"}),
            Document(id="ms2", content="doc 2", embedding=[0.2, 0.3, 0.4], meta={"score": 0.5, "category": "medium"}),
            Document(id="ms3", content="doc 3", embedding=[0.3, 0.4, 0.5], meta={"score": 0.2, "category": "low"}),
            Document(id="ms4", content="doc 4", embedding=[0.4, 0.5, 0.6], meta={"score": 0.8, "category": "high"}),
        ]
        document_store.write_documents(docs)

        # Filter by meta.score >= 0.7
        filters = {"operator": "AND", "conditions": [{"field": "meta.score", "operator": ">=", "value": 0.7}]}
        results = document_store.filter_documents(filters)

        assert len(results) == 2
        assert {doc.id for doc in results} == {"ms1", "ms4"}

        # Verify meta.score values are preserved
        for doc in results:
            assert "score" in doc.meta
            assert doc.meta["score"] >= 0.7

    def test_search_with_meta_score_filter(self, document_store):
        """Test vector search combined with meta.score filtering."""
        docs = [
            Document(
                id="sms1", content="doc 1", embedding=[1.0, 0.0, 0.0], meta={"score": 0.9, "quality": "excellent"}
            ),
            Document(id="sms2", content="doc 2", embedding=[0.9, 0.1, 0.0], meta={"score": 0.3, "quality": "poor"}),
            Document(id="sms3", content="doc 3", embedding=[0.8, 0.2, 0.0], meta={"score": 0.8, "quality": "good"}),
            Document(
                id="sms4", content="doc 4", embedding=[0.0, 1.0, 0.0], meta={"score": 0.95, "quality": "excellent"}
            ),
        ]
        document_store.write_documents(docs)

        # Search with query similar to first document, but filter by meta.score
        query_embedding = [1.0, 0.0, 0.0]
        filters = {"operator": "AND", "conditions": [{"field": "meta.score", "operator": ">=", "value": 0.7}]}
        results = document_store._embedding_retrieval(query_embedding, filters, limit=10)

        # Should return documents with meta.score >= 0.7, ordered by vector similarity
        assert len(results) == 3
        result_ids = [doc.id for doc in results]
        assert set(result_ids) == {"sms1", "sms3", "sms4"}

        # Verify ordering by vector similarity (sms1 should be first as it's most similar)
        assert results[0].id == "sms1"

        # Verify both similarity scores and meta scores are preserved
        for doc in results:
            assert doc.score is not None  # Vector similarity score
            assert "score" in doc.meta  # User metadata score
            assert doc.meta["score"] >= 0.7

    def test_count_documents_by_filter(self, document_store):
        """Test counting documents that match a filter."""
        docs = [
            Document(id="cbf1", content="doc 1", embedding=[0.1, 0.2, 0.3], meta={"category": "a", "priority": 1}),
            Document(id="cbf2", content="doc 2", embedding=[0.2, 0.3, 0.4], meta={"category": "b", "priority": 2}),
            Document(id="cbf3", content="doc 3", embedding=[0.3, 0.4, 0.5], meta={"category": "a", "priority": 3}),
        ]
        document_store.write_documents(docs)

        filters_a = {"operator": "AND", "conditions": [{"field": "meta.category", "operator": "==", "value": "a"}]}
        assert document_store.count_documents_by_filter(filters_a) == 2
        filters_b = {"operator": "AND", "conditions": [{"field": "meta.category", "operator": "==", "value": "b"}]}
        assert document_store.count_documents_by_filter(filters_b) == 1
        filters_none = {"operator": "AND", "conditions": [{"field": "meta.category", "operator": "==", "value": "z"}]}
        assert document_store.count_documents_by_filter(filters_none) == 0

    def test_count_unique_metadata_by_filter(self, document_store):
        """Test counting unique values per metadata field for documents matching a filter."""
        docs = [
            Document(id="cumb1", content="doc 1", embedding=[0.1, 0.2, 0.3], meta={"category": "tech", "priority": 1}),
            Document(id="cumb2", content="doc 2", embedding=[0.2, 0.3, 0.4], meta={"category": "tech", "priority": 2}),
            Document(id="cumb3", content="doc 3", embedding=[0.3, 0.4, 0.5], meta={"category": "news", "priority": 2}),
        ]
        document_store.write_documents(docs)

        filters = {"operator": "AND", "conditions": [{"field": "meta.priority", "operator": ">=", "value": 1}]}
        counts = document_store.count_unique_metadata_by_filter(filters, metadata_fields=["category", "priority"])
        assert counts["category"] == 2
        assert counts["priority"] == 2

    def test_count_unique_metadata_by_filter_empty_result(self, document_store):
        """Test count_unique_metadata_by_filter when filter matches no documents."""
        docs = [
            Document(id="cumb_e1", content="doc 1", embedding=[0.1, 0.2, 0.3], meta={"category": "x"}),
        ]
        document_store.write_documents(docs)
        filters = {"operator": "AND", "conditions": [{"field": "meta.category", "operator": "==", "value": "y"}]}
        counts = document_store.count_unique_metadata_by_filter(filters, metadata_fields=["category"])
        assert counts["category"] == 0

    def test_get_metadata_fields_info(self, document_store):
        """Test get_metadata_fields_info returns configured field names and types."""
        info = document_store.get_metadata_fields_info()
        assert "category" in info
        assert info["category"]["type"] == "keyword"
        assert "priority" in info
        assert info["priority"]["type"] == "long"
        assert "status" in info
        assert "score" in info
        assert "timestamp" in info
        assert "quality" in info

    def test_get_metadata_field_min_max(self, document_store):
        """Test get_metadata_field_min_max for a numeric field."""
        docs = [
            Document(id="gmm1", content="doc 1", embedding=[0.1, 0.2, 0.3], meta={"priority": 10, "category": "a"}),
            Document(id="gmm2", content="doc 2", embedding=[0.2, 0.3, 0.4], meta={"priority": 5, "category": "b"}),
            Document(id="gmm3", content="doc 3", embedding=[0.3, 0.4, 0.5], meta={"priority": 20, "category": "c"}),
        ]
        document_store.write_documents(docs)
        result = document_store.get_metadata_field_min_max("priority")
        assert result["min"] == 5
        assert result["max"] == 20

    def test_get_metadata_field_min_max_empty_store(self, document_store):
        """Test get_metadata_field_min_max when store has no documents."""
        result = document_store.get_metadata_field_min_max("priority")
        assert result["min"] is None
        assert result["max"] is None

    def test_get_metadata_field_min_max_non_numeric_raises(self, document_store):
        """Test get_metadata_field_min_max raises for tag (non-numeric) field."""
        with pytest.raises(ValueError, match="not a numeric metadata field"):
            document_store.get_metadata_field_min_max("category")

    def test_get_metadata_field_min_max_unknown_field_raises(self, document_store):
        """Test get_metadata_field_min_max raises for unconfigured field."""
        with pytest.raises(ValueError, match="not configured for filtering"):
            document_store.get_metadata_field_min_max("unknown_field")

    def test_count_unique_metadata_by_filter_invalid_field_raises(self, document_store):
        """Test count_unique_metadata_by_filter raises for unconfigured field."""
        document_store.write_documents(
            [Document(id="x", content="doc", embedding=[0.1, 0.2, 0.3], meta={"category": "a"})]
        )
        filters = {"operator": "AND", "conditions": [{"field": "meta.category", "operator": "==", "value": "a"}]}
        with pytest.raises(ValueError, match="not configured for filtering"):
            document_store.count_unique_metadata_by_filter(filters, metadata_fields=["unknown_field"])


class TestValkeyDocumentStoreStaticMethods:
    """Test static methods that were refactored from instance methods."""

    def test_parse_metric_valid_metrics(self):
        """Test _parse_metric static method with valid metrics."""
        assert ValkeyDocumentStore._parse_metric("l2") == DistanceMetricType.L2
        assert ValkeyDocumentStore._parse_metric("cosine") == DistanceMetricType.COSINE
        assert ValkeyDocumentStore._parse_metric("ip") == DistanceMetricType.IP

    def test_parse_metric_invalid_metric(self):
        """Test _parse_metric static method with invalid metric."""
        with pytest.raises(ValueError, match="Unsupported metric: invalid"):
            ValkeyDocumentStore._parse_metric("invalid")

    def test_build_filter_query_and_options_without_filters(self):
        query, options = ValkeyDocumentStore._build_filter_query_and_options(None, 42, supported_fields={})

        assert "KNN" not in query
        assert query == ValkeyDocumentStore._MATCH_ALL_QUERY
        assert options.limit.count == 42
        assert not options.params

    def test_build_filter_query_and_options_with_filters(self):
        query, options = ValkeyDocumentStore._build_filter_query_and_options(
            {"field": "meta.category", "operator": "==", "value": "news"},
            7,
            supported_fields={"meta_category": "tag"},
        )

        assert "KNN" not in query
        assert "@meta_category:{news}" in query
        assert options.limit.count == 7

    def test_to_float32_bytes(self):
        """Test _to_float32_bytes static method."""
        vec = [1.0, 2.5, -3.7]
        result = ValkeyDocumentStore._to_float32_bytes(vec)

        # Verify it's bytes
        assert isinstance(result, bytes)

        # Verify correct length (4 bytes per float)
        assert len(result) == len(vec) * 4

        # Verify correct values by unpacking
        unpacked = [struct.unpack("<f", result[i : i + 4])[0] for i in range(0, len(result), 4)]
        assert unpacked == pytest.approx(vec, rel=1e-6)

    def test_verify_node_list_valid(self):
        """Test _verify_node_list static method with valid node list."""
        # Should not raise any exception
        ValkeyDocumentStore._verify_node_list([("localhost", 6379)])
        ValkeyDocumentStore._verify_node_list([("host1", 6379), ("host2", 6380)])

    def test_verify_node_list_empty(self):
        """Test _verify_node_list static method with empty node list."""
        with pytest.raises(Exception, match="Node list is empty"):
            ValkeyDocumentStore._verify_node_list([])

        with pytest.raises(Exception, match="Node list is empty"):
            ValkeyDocumentStore._verify_node_list(None)

    def test_build_credentials_with_username_and_password(self):
        """Test _build_credentials static method with both username and password."""
        creds = ValkeyDocumentStore._build_credentials(Secret.from_token("user"), Secret.from_token("pass"))
        assert creds is not None
        assert creds.username == "user"
        assert creds.password == "pass"

    def test_build_credentials_with_username_only(self):
        """Test _build_credentials static method with username only."""
        # ServerCredentials requires password, so username-only should return None
        creds = ValkeyDocumentStore._build_credentials(Secret.from_token("user"), None)
        assert creds is None

    def test_build_credentials_with_password_only(self):
        """Test _build_credentials static method with password only."""
        creds = ValkeyDocumentStore._build_credentials(None, Secret.from_token("pass"))
        assert creds is not None
        # Username should default to None (ServerCredentials will use "default")
        assert creds.password == "pass"

    def test_build_credentials_with_neither(self):
        """Test _build_credentials static method with neither username nor password."""
        creds = ValkeyDocumentStore._build_credentials(None, None)
        assert creds is None

    def test_validate_documents_valid(self):
        """Test _validate_documents static method with valid documents."""
        docs = [
            Document(id="1", content="test"),
            Document(id="2", content="test2"),
        ]
        # Should not raise any exception
        ValkeyDocumentStore._validate_documents(docs)

    def test_validate_documents_invalid_type(self):
        """Test _validate_documents static method with invalid document type."""
        with pytest.raises(ValueError, match="expects a list of Documents"):
            ValkeyDocumentStore._validate_documents([Document(id="1", content="test"), "not_a_document"])

    def test_validate_policy_valid(self):
        """Test _validate_policy static method with valid policies."""
        # Should not raise any exception, but may log warnings
        ValkeyDocumentStore._validate_policy(DuplicatePolicy.NONE)
        ValkeyDocumentStore._validate_policy(DuplicatePolicy.OVERWRITE)

    def test_build_search_query_and_options_basic(self):
        """Test _build_search_query_and_options static method with basic parameters."""
        embedding = [0.1, 0.2, 0.3]
        filters = None
        limit = 10
        with_embedding = True
        supported_fields = {"meta_category": "tag", "meta_priority": "numeric"}

        query, options = ValkeyDocumentStore._build_search_query_and_options(
            embedding, filters, limit, with_embedding=with_embedding, supported_fields=supported_fields
        )

        assert isinstance(query, str)
        assert isinstance(options, FtSearchOptions)
        assert "KNN 10" in query
        assert "query_vector" in query
        assert "query_vector" in options.params
        assert any(field.to_args() == ["__vector_score"] for field in options.return_fields)

    def test_build_search_query_and_options_with_filters(self):
        """Test _build_search_query_and_options static method with filters."""
        embedding = [0.1, 0.2, 0.3]
        filters = {"operator": "AND", "conditions": [{"field": "meta.category", "operator": "==", "value": "news"}]}
        limit = 5
        with_embedding = False
        supported_fields = {"meta_category": "tag", "meta_priority": "numeric"}

        query, options = ValkeyDocumentStore._build_search_query_and_options(
            embedding, filters, limit, with_embedding=with_embedding, supported_fields=supported_fields
        )

        assert "meta_category:{news}" in query
        assert "KNN 5" in query
        # Should not include vector field when with_embedding=False
        vector_fields = [
            field for field in options.return_fields if hasattr(field, "alias") and field.alias == "vector"
        ]
        assert len(vector_fields) == 0

    def test_build_search_query_and_options_with_embedding_return(self):
        """Test _build_search_query_and_options static method with embedding return."""
        embedding = [0.1, 0.2, 0.3]
        filters = None
        limit = 10
        supported_fields = {"meta_category": "tag", "meta_priority": "numeric"}

        _, options = ValkeyDocumentStore._build_search_query_and_options(
            embedding, filters, limit, with_embedding=True, supported_fields=supported_fields
        )

        # Should have vector field when with_embedding=True
        vector_fields = [
            field for field in options.return_fields if hasattr(field, "alias") and field.alias == "vector"
        ]
        assert len(vector_fields) == 1, "Should have exactly one vector field when with_embedding=True"

        # Should have more return fields when with_embedding=True vs False
        _, options_no_embed = ValkeyDocumentStore._build_search_query_and_options(
            embedding, filters, limit, with_embedding=False, supported_fields=supported_fields
        )

        vector_fields = [
            field for field in options_no_embed.return_fields if hasattr(field, "alias") and field.alias == "vector"
        ]
        assert len(vector_fields) == 0, "Should have no vector field with_embedding=False"

    def test_parse_documents_from_ft_empty_results(self):
        """Test _parse_documents_from_ft static method with empty results."""
        raw_results = [0, {}]  # Empty results format
        with_embedding = True

        docs = ValkeyDocumentStore._parse_documents_from_ft(raw_results, with_embedding=with_embedding)
        assert docs == []

    def test_parse_documents_from_ft_no_results(self):
        """Test _parse_documents_from_ft static method with no results."""
        raw_results = None
        with_embedding = True

        docs = ValkeyDocumentStore._parse_documents_from_ft(raw_results, with_embedding=with_embedding)
        assert docs == []

    def test_parse_documents_from_ft_with_embeddings(self):
        """Test _parse_documents_from_ft correctly parses embeddings when with_embedding=True."""
        raw_results = [
            2,
            {
                b"doc:1": {
                    b"payload": b'{"id": "1", "content": "test doc 1"}',
                    b"vector": b"[0.1, 0.2, 0.3]",
                    b"__vector_score": b"0.95",
                },
                b"doc:2": {
                    b"payload": b'{"id": "2", "content": "test doc 2"}',
                    b"vector": b"[0.4, 0.5, 0.6]",
                    b"__vector_score": b"0.85",
                },
            },
        ]

        docs = ValkeyDocumentStore._parse_documents_from_ft(raw_results, with_embedding=True)

        assert len(docs) == 2
        assert docs[0].id == "1"
        assert docs[0].content == "test doc 1"
        assert docs[0].embedding == [0.1, 0.2, 0.3]
        assert docs[0].score == 0.95
        assert docs[1].id == "2"
        assert docs[1].embedding == [0.4, 0.5, 0.6]
        assert docs[1].score == 0.85

    def test_parse_documents_from_ft_without_embeddings(self):
        """Test _parse_documents_from_ft excludes embeddings when with_embedding=False."""
        raw_results = [
            2,
            {
                b"doc:1": {
                    b"payload": b'{"id": "1", "content": "test doc 1"}',
                    b"vector": b"[0.1, 0.2, 0.3]",
                    b"__vector_score": b"0.95",
                },
                b"doc:2": {
                    b"payload": b'{"id": "2", "content": "test doc 2"}',
                    b"vector": b"[0.4, 0.5, 0.6]",
                    b"__vector_score": b"0.85",
                },
            },
        ]

        docs = ValkeyDocumentStore._parse_documents_from_ft(raw_results, with_embedding=False)

        assert len(docs) == 2
        assert docs[0].id == "1"
        assert docs[0].embedding is None
        assert docs[0].score == 0.95
        assert docs[1].id == "2"
        assert docs[1].embedding is None
        assert docs[1].score == 0.85

    def test_parse_documents_from_ft_filters_dummy_vectors(self):
        """Test _parse_documents_from_ft filters out dummy vectors."""
        raw_results = [
            1,
            {
                b"doc:1": {
                    b"payload": b'{"id": "1", "content": "test doc without embedding"}',
                    b"vector": b"[-10.0, -10.0, -10.0]",
                    b"__vector_score": b"0.5",
                },
            },
        ]

        docs = ValkeyDocumentStore._parse_documents_from_ft(raw_results, with_embedding=True)

        assert len(docs) == 1
        assert docs[0].id == "1"
        assert docs[0].embedding is None
        assert docs[0].score == 0.5

    def test_parse_documents_from_ft_missing_payload(self):
        """Test _parse_documents_from_ft skips documents without payload."""
        raw_results = [
            2,
            {
                b"doc:1": {
                    b"payload": b'{"id": "1", "content": "test doc 1"}',
                    b"__vector_score": b"0.95",
                },
                b"doc:2": {
                    b"vector": b"[0.4, 0.5, 0.6]",
                    b"__vector_score": b"0.85",
                },
            },
        ]

        docs = ValkeyDocumentStore._parse_documents_from_ft(raw_results, with_embedding=True)

        assert len(docs) == 1
        assert docs[0].id == "1"

    def test_parse_documents_from_ft_missing_score(self):
        """Test _parse_documents_from_ft handles missing similarity score."""
        raw_results = [
            1,
            {
                b"doc:1": {
                    b"payload": b'{"id": "1", "content": "test doc 1"}',
                    b"vector": b"[0.1, 0.2, 0.3]",
                },
            },
        ]

        docs = ValkeyDocumentStore._parse_documents_from_ft(raw_results, with_embedding=True)

        assert len(docs) == 1
        assert docs[0].id == "1"
        assert docs[0].score is None

    def test_class_constants_accessible(self):
        """Test that class constants are accessible and have correct values."""
        assert ValkeyDocumentStore._DUMMY_VALUE == -10.0
        assert "l2" in ValkeyDocumentStore._METRIC_MAP
        assert "cosine" in ValkeyDocumentStore._METRIC_MAP
        assert "ip" in ValkeyDocumentStore._METRIC_MAP
        assert ValkeyDocumentStore._METRIC_MAP["cosine"] == DistanceMetricType.COSINE

    def test_dummy_vector_consistency(self):
        """Test that dummy vector uses the class constant consistently."""
        store = ValkeyDocumentStore(embedding_dim=5)
        expected_dummy = [ValkeyDocumentStore._DUMMY_VALUE] * 5
        assert store._dummy_vector == expected_dummy

    def test_static_methods_dont_need_instance(self):
        """Test that static methods can be called without creating an instance."""
        # These should all work without instantiating ValkeyDocumentStore
        ValkeyDocumentStore._parse_metric("cosine")
        ValkeyDocumentStore._to_float32_bytes([1.0, 2.0])
        ValkeyDocumentStore._verify_node_list([("localhost", 6379)])
        ValkeyDocumentStore._build_credentials(Secret.from_token("user"), Secret.from_token("pass"))
        ValkeyDocumentStore._validate_documents([Document(id="1", content="test")])
        ValkeyDocumentStore._validate_policy(DuplicatePolicy.NONE)

    @pytest.mark.parametrize(
        "metadata_fields, expected_error",
        [
            ("not_a_dict", r"metadata_fields must be a dictionary"),
            ({"": str}, r"Field name must be a non-empty string"),
            ({"category": list}, r"Unsupported field type"),
        ],
    )
    def test_validate_and_normalize_metadata_fields_rejects_invalid_inputs(self, metadata_fields, expected_error):
        with pytest.raises(ValueError, match=expected_error):
            ValkeyDocumentStore._validate_and_normalize_metadata_fields(metadata_fields)

    def test_validate_policy_logs_warning_for_unsupported_policy(self, caplog):
        ValkeyDocumentStore._validate_policy(DuplicatePolicy.SKIP)
        assert "only supports `DuplicatePolicy.OVERWRITE`" in caplog.text


class TestValkeyDocumentStoreConverters:
    def test_to_dict(self):
        document_store = ValkeyDocumentStore(
            nodes_list=[{"host": "localhost", "port": 6379}],
            cluster_mode=False,
            username=Secret.from_env_var("TEST_USER", strict=False),
            password=Secret.from_env_var("TEST_PASS", strict=False),
            request_timeout=30,
            index_name="test_index",
            distance_metric="cosine",
            embedding_dim=512,
        )

        result = document_store.to_dict()

        assert result["type"] == "haystack_integrations.document_stores.valkey.document_store.ValkeyDocumentStore"
        assert result["init_parameters"]["nodes_list"] == [{"host": "localhost", "port": 6379}]
        assert result["init_parameters"]["cluster_mode"] is False
        assert result["init_parameters"]["request_timeout"] == 30
        assert result["init_parameters"]["index_name"] == "test_index"
        assert result["init_parameters"]["distance_metric"] == "cosine"
        assert result["init_parameters"]["embedding_dim"] == 512

    def test_to_dict_with_metadata_fields(self):
        document_store = ValkeyDocumentStore(
            nodes_list=[{"host": "localhost", "port": 6379}],
            index_name="test_index",
            embedding_dim=512,
            metadata_fields={"category": str, "priority": int},
        )

        result = document_store.to_dict()

        assert result["init_parameters"]["metadata_fields"] == {"category": str, "priority": int}

    def test_from_dict(self):
        data = {
            "type": "haystack_integrations.document_stores.valkey.document_store.ValkeyDocumentStore",
            "init_parameters": {
                "nodes_list": [{"host": "localhost", "port": 6379}],
                "cluster_mode": True,
                "username": {"type": "env_var", "env_vars": ["TEST_USER"], "strict": False},
                "password": {"type": "env_var", "env_vars": ["TEST_PASS"], "strict": False},
                "request_timeout": 60,
                "index_name": "custom_index",
                "distance_metric": "l2",
                "embedding_dim": 768,
            },
        }

        document_store = ValkeyDocumentStore.from_dict(data)

        assert document_store._nodes_list == [{"host": "localhost", "port": 6379}]
        assert document_store._cluster_mode is True
        assert document_store._request_timeout == 60
        assert document_store._index_name == "custom_index"
        assert document_store._distance_metric.name.lower() == "l2"
        assert document_store._embedding_dim == 768

    def test_from_dict_with_metadata_fields(self):
        data = {
            "type": "haystack_integrations.document_stores.valkey.document_store.ValkeyDocumentStore",
            "init_parameters": {
                "nodes_list": [{"host": "localhost", "port": 6379}],
                "index_name": "custom_index",
                "embedding_dim": 768,
                "metadata_fields": {"status": str, "count": int},
            },
        }

        document_store = ValkeyDocumentStore.from_dict(data)

        assert document_store._metadata_fields == {"meta_status": "tag", "meta_count": "numeric"}

    def test_to_dict_from_dict_roundtrip_with_metadata_fields(self):
        original = ValkeyDocumentStore(
            nodes_list=[{"host": "localhost", "port": 6379}],
            index_name="test_index",
            embedding_dim=256,
            metadata_fields={"category": str, "priority": int, "score": int},
        )

        serialized = original.to_dict()
        restored = ValkeyDocumentStore.from_dict(serialized)

        assert restored._metadata_fields == original._metadata_fields
        assert restored._metadata_fields == {
            "meta_category": "tag",
            "meta_priority": "numeric",
            "meta_score": "numeric",
        }


def test_prepare_document_dict_validates_tag_field_type():
    """Test that tag fields reject non-string values."""
    store = ValkeyDocumentStore(
        index_name="test_validation",
        embedding_dim=3,
        metadata_fields={"category": str},
    )
    doc = Document(content="test", embedding=[0.1, 0.2, 0.3], meta={"category": 123})

    with pytest.raises(ValueError, match="Field 'category' expects string value but got int"):
        store._prepare_document_dict(doc)


def test_prepare_document_dict_omits_non_numeric_value_from_index():
    """Test that a non-numeric value for a numeric field is omitted from the index but kept in the payload."""
    store = ValkeyDocumentStore(
        index_name="test_validation",
        embedding_dim=3,
        metadata_fields={"priority": int},
    )
    doc = Document(content="test", embedding=[0.1, 0.2, 0.3], meta={"priority": "high"})

    doc_dict = store._prepare_document_dict(doc)

    assert doc_dict["meta_priority"] is None
    assert doc_dict["payload"]["meta"]["priority"] == "high"


@pytest.fixture
def unit_store():
    return ValkeyDocumentStore(
        index_name="unit_test",
        embedding_dim=3,
        metadata_fields={"category": str, "priority": int},
    )


class TestValkeyDocumentStoreErrorPaths:
    @pytest.mark.asyncio
    async def test_write_documents_async_returns_count_across_multiple_batches(self):
        store = ValkeyDocumentStore(index_name="async_success", embedding_dim=3, batch_size=2)
        documents = [Document(id=f"doc-{i}", content=f"document {i}", embedding=[0.1, 0.2, 0.3]) for i in range(5)]
        seen_keys = []

        async def fake_set(_client, key, _path, _value):
            seen_keys.append(key)
            return "OK"

        with (
            patch.object(store, "_get_connection_async", AsyncMock(return_value=MagicMock())),
            patch.object(store, "_create_index_async", AsyncMock()),
            patch.object(ds_module.glide_json, "set", fake_set),
        ):
            written_count = await store.write_documents_async(documents)

        assert written_count == len(documents)
        assert seen_keys == [f"async_success:{doc.id}" for doc in documents]

    @pytest.mark.asyncio
    async def test_write_documents_async_reports_partial_success_in_failing_batch(self):
        store = ValkeyDocumentStore(index_name="async_failure", embedding_dim=3, batch_size=2)
        documents = [Document(id=f"doc-{i}", content=f"document {i}", embedding=[0.1, 0.2, 0.3]) for i in range(6)]
        seen_keys = []
        failing_key = f"async_failure:{documents[2].id}"

        async def fake_set(_client, key, _path, _value):
            seen_keys.append(key)
            if key == failing_key:
                msg = "write failed"
                raise RuntimeError(msg)
            return "OK"

        with (
            patch.object(store, "_get_connection_async", AsyncMock(return_value=MagicMock())),
            patch.object(store, "_create_index_async", AsyncMock()),
            patch.object(ds_module.glide_json, "set", fake_set),
            pytest.raises(ValkeyDocumentStoreError) as exc_info,
        ):
            await store.write_documents_async(documents)

        assert "3 document(s) were written" in str(exc_info.value)
        assert documents[2].id in str(exc_info.value)
        assert seen_keys == [f"async_failure:{doc.id}" for doc in documents[:4]]

    @pytest.mark.asyncio
    async def test_write_documents_async_reports_multiple_failures_in_same_batch(self):
        store = ValkeyDocumentStore(index_name="async_multiple_failures", embedding_dim=3, batch_size=3)
        documents = [Document(id=f"doc-{i}", content=f"document {i}", embedding=[0.1, 0.2, 0.3]) for i in range(7)]
        seen_keys = []
        failing_keys = {
            f"async_multiple_failures:{documents[3].id}",
            f"async_multiple_failures:{documents[4].id}",
        }
        first_failure = RuntimeError("first write failed")
        second_failure = RuntimeError("write failed")

        async def fake_set(_client, key, _path, _value):
            seen_keys.append(key)
            if key == f"async_multiple_failures:{documents[3].id}":
                raise first_failure
            if key in failing_keys:
                raise second_failure
            return "OK"

        with (
            patch.object(store, "_get_connection_async", AsyncMock(return_value=MagicMock())),
            patch.object(store, "_create_index_async", AsyncMock()),
            patch.object(ds_module.glide_json, "set", fake_set),
            pytest.raises(ValkeyDocumentStoreError) as exc_info,
        ):
            await store.write_documents_async(documents)

        error = exc_info.value
        assert documents[3].id in str(error)
        assert documents[4].id in str(error)
        assert "4 document(s) were written" in str(error)
        assert error.__cause__ is first_failure
        assert seen_keys == [f"async_multiple_failures:{doc.id}" for doc in documents[:6]]

    @pytest.mark.asyncio
    async def test_write_documents_async_reports_successful_sibling_in_first_batch(self):
        store = ValkeyDocumentStore(index_name="async_first_batch_failure", embedding_dim=3, batch_size=2)
        documents = [Document(id=f"doc-{i}", content=f"document {i}", embedding=[0.1, 0.2, 0.3]) for i in range(2)]
        failing_key = f"async_first_batch_failure:{documents[0].id}"

        async def fake_set(_client, key, _path, _value):
            if key == failing_key:
                msg = "write failed"
                raise RuntimeError(msg)
            return "OK"

        with (
            patch.object(store, "_get_connection_async", AsyncMock(return_value=MagicMock())),
            patch.object(store, "_create_index_async", AsyncMock()),
            patch.object(ds_module.glide_json, "set", fake_set),
            pytest.raises(ValkeyDocumentStoreError) as exc_info,
        ):
            await store.write_documents_async(documents)

        assert "1 document(s) were written" in str(exc_info.value)
        assert documents[0].id in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_write_documents_async_wraps_document_preparation_errors(self):
        store = ValkeyDocumentStore(
            index_name="async_prepare_failure", embedding_dim=3, batch_size=2, metadata_fields={"category": str}
        )
        documents = [
            Document(id="doc-0", content="document 0", embedding=[0.1, 0.2, 0.3], meta={"category": "news"}),
            Document(id="doc-1", content="document 1", embedding=[0.1, 0.2, 0.3], meta={"category": 123}),
        ]
        seen_keys = []

        async def fake_set(_client, key, _path, _value):
            seen_keys.append(key)
            return "OK"

        with (
            patch.object(store, "_get_connection_async", AsyncMock(return_value=MagicMock())),
            patch.object(store, "_create_index_async", AsyncMock()),
            patch.object(ds_module.glide_json, "set", fake_set),
            pytest.raises(ValkeyDocumentStoreError) as exc_info,
        ):
            await store.write_documents_async(documents)

        assert "1 document(s) were written" in str(exc_info.value)
        assert documents[1].id in str(exc_info.value)
        assert seen_keys == [f"async_prepare_failure:{documents[0].id}"]

    @pytest.mark.parametrize("cluster_mode", [False, True])
    def test_get_connection_wraps_create_errors(self, unit_store, cluster_mode):
        unit_store._cluster_mode = cluster_mode
        target = "SyncGlideClusterClient" if cluster_mode else "SyncGlideClient"
        with patch.object(ds_module, target) as mock_cls:
            mock_cls.create.side_effect = RuntimeError("connect failed")
            with pytest.raises(ValkeyDocumentStoreError, match="Failed to connect to Valkey"):
                unit_store._get_connection()

    def test_close(self, unit_store):
        mock_client = MagicMock()
        unit_store._client = mock_client
        unit_store.close()
        mock_client.close.assert_called_once()
        assert unit_store._client is None

        unit_store.close()
        mock_client.close.assert_called_once()

    def test_close_is_exception_safe(self, unit_store):
        unit_store._client = MagicMock()
        unit_store._client.close.side_effect = RuntimeError("close boom")
        unit_store.close()
        assert unit_store._client is None

    def test_count_documents_returns_zero_when_no_index(self, unit_store):
        unit_store._client = MagicMock()
        with patch.object(unit_store, "_has_index", return_value=False):
            assert unit_store.count_documents() == 0

    def test_embedding_retrieval_returns_empty_when_no_index(self, unit_store, caplog):
        unit_store._client = MagicMock()
        with patch.object(unit_store, "_has_index", return_value=False):
            assert unit_store._embedding_retrieval([0.1, 0.2, 0.3]) == []
        assert "does not exist" in caplog.text

    def test_embedding_retrieval_returns_empty_for_nonpositive_limit(self, unit_store):
        unit_store._client = MagicMock()
        with patch.object(unit_store, "_has_index", return_value=True):
            assert unit_store._embedding_retrieval([0.1, 0.2, 0.3], limit=0) == []
            assert unit_store._embedding_retrieval([0.1, 0.2, 0.3], limit=-1) == []

    def test_embedding_retrieval_reraises_filter_error(self, unit_store):
        unit_store._client = MagicMock()
        with patch.object(unit_store, "_has_index", return_value=True):
            bad_filters = {
                "operator": "AND",
                "conditions": [{"field": "meta.unknown", "operator": "==", "value": "x"}],
            }
            with pytest.raises(FilterError):
                unit_store._embedding_retrieval([0.1, 0.2, 0.3], filters=bad_filters, limit=5)

    @staticmethod
    def _ft_search_result(*docs):
        return [
            len(docs),
            {
                f"unit_test:{doc['id']}".encode(): {
                    b"payload": json.dumps(doc).encode(),
                    b"vector": json.dumps([-10.0, -10.0, -10.0]).encode(),
                }
                for doc in docs
            },
        ]

    def test_filter_documents_runs_a_filter_only_search(self, unit_store):
        unit_store._client = MagicMock()
        filters = {"field": "meta.category", "operator": "==", "value": "news"}
        with (
            patch.object(unit_store, "count_documents", return_value=2),
            patch.object(ds_module, "sync_ft") as mock_ft,
        ):
            mock_ft.search.return_value = self._ft_search_result(
                {"id": "a", "content": "doc a", "meta": {"category": "news"}, "score": 0.5},
            )
            documents = unit_store.filter_documents(filters)

        _, index_name, query, options = mock_ft.search.call_args.args
        assert index_name == "unit_test"
        assert "KNN" not in query
        assert "@meta_category:{news}" in query
        assert options.limit.count == 2
        assert [(doc.id, doc.score, doc.embedding) for doc in documents] == [("a", None, None)]

    def test_filter_documents_skips_the_search_when_the_store_is_empty(self, unit_store):
        unit_store._client = MagicMock()
        with (
            patch.object(unit_store, "count_documents", return_value=0),
            patch.object(ds_module, "sync_ft") as mock_ft,
        ):
            assert unit_store.filter_documents() == []
        mock_ft.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_filter_documents_async_runs_a_filter_only_search(self, unit_store):
        search = AsyncMock(
            return_value=self._ft_search_result({"id": "a", "content": "doc a", "meta": {}, "score": 0.5})
        )
        with (
            patch.object(unit_store, "count_documents_async", AsyncMock(return_value=3)),
            patch.object(unit_store, "_get_connection_async", AsyncMock(return_value=MagicMock())),
            patch.object(ds_module.ft, "search", search),
        ):
            documents = await unit_store.filter_documents_async()

        _, index_name, query, options = search.call_args.args
        assert index_name == "unit_test"
        assert query == ValkeyDocumentStore._MATCH_ALL_QUERY
        assert options.limit.count == 3
        assert [(doc.id, doc.score) for doc in documents] == [("a", None)]

    @pytest.mark.asyncio
    async def test_filter_documents_async_skips_the_search_when_the_store_is_empty(self, unit_store):
        search = AsyncMock()
        with (
            patch.object(unit_store, "count_documents_async", AsyncMock(return_value=0)),
            patch.object(ds_module.ft, "search", search),
        ):
            assert await unit_store.filter_documents_async() == []
        search.assert_not_called()

    @pytest.mark.parametrize(
        "config, expected",
        [
            ({b"search.max-nonvector-search-results-fetched": b"500"}, 500),
            ({b"search.max-nonvector-search-results-fetched": b"0"}, None),  # 0 disables the cap
            ({}, None),  # Valkey Search < 1.2.0 has no cap
            (None, 100_000),  # CONFIG GET failed: assume the default
        ],
    )
    def test_parse_nonvector_results_cap(self, config, expected):
        assert ValkeyDocumentStore._parse_nonvector_results_cap(config) == expected

    def test_filter_documents_raises_when_the_results_reach_the_server_cap(self, unit_store):
        unit_store._client = MagicMock()
        unit_store._client.config_get.return_value = {b"search.max-nonvector-search-results-fetched": b"1"}
        with (
            patch.object(unit_store, "count_documents", return_value=5),
            patch.object(ds_module, "sync_ft") as mock_ft,
        ):
            mock_ft.search.return_value = self._ft_search_result({"id": "a", "content": "doc a", "meta": {}})
            with pytest.raises(ValkeyDocumentStoreError, match="may be incomplete"):
                unit_store.filter_documents()

    @pytest.mark.asyncio
    async def test_filter_documents_async_raises_when_the_results_reach_the_server_cap(self, unit_store):
        client = MagicMock()
        client.config_get = AsyncMock(return_value={b"search.max-nonvector-search-results-fetched": b"1"})
        search = AsyncMock(return_value=self._ft_search_result({"id": "a", "content": "doc a", "meta": {}}))
        with (
            patch.object(unit_store, "count_documents_async", AsyncMock(return_value=5)),
            patch.object(unit_store, "_get_connection_async", AsyncMock(return_value=client)),
            patch.object(ds_module.ft, "search", search),
        ):
            with pytest.raises(ValkeyDocumentStoreError, match="may be incomplete"):
                await unit_store.filter_documents_async()

    def test_write_documents_empty_list_returns_zero(self, unit_store, caplog):
        assert unit_store.write_documents([]) == 0
        assert "empty list" in caplog.text

    def test_delete_all_documents_without_index_is_noop(self, unit_store):
        unit_store._client = MagicMock()
        with (
            patch.object(unit_store, "_has_index", return_value=False),
            patch.object(ds_module, "sync_ft") as mock_ft,
        ):
            unit_store.delete_all_documents()
            mock_ft.dropindex.assert_not_called()

    def test_create_index_wraps_non_ok_response(self, unit_store):
        unit_store._client = MagicMock()
        with (
            patch.object(unit_store, "_has_index", return_value=False),
            patch.object(ds_module, "sync_ft") as mock_ft,
        ):
            mock_ft.create.return_value = b"ERR"
            with pytest.raises(ValkeyDocumentStoreError, match="Error creating collection"):
                unit_store._create_index()

    @pytest.mark.parametrize(
        "method_name, args, expected_msg",
        [
            (
                "filter_documents",
                ({"field": "meta.category", "operator": "==", "value": "x"},),
                "Error filtering documents",
            ),
            (
                "delete_by_filter",
                ({"field": "meta.category", "operator": "==", "value": "x"},),
                "Failed to delete documents by filter",
            ),
            (
                "update_by_filter",
                ({"field": "meta.category", "operator": "==", "value": "x"}, {"status": "new"}),
                "Failed to update documents by filter",
            ),
            (
                "count_documents_by_filter",
                ({"field": "meta.category", "operator": "==", "value": "x"},),
                "Failed to count documents by filter",
            ),
            (
                "count_unique_metadata_by_filter",
                ({"field": "meta.category", "operator": "==", "value": "x"}, ["category"]),
                "Failed to count unique metadata by filter",
            ),
            ("get_metadata_field_min_max", ("priority",), "Failed to get min/max for field"),
            ("get_metadata_field_unique_values", ("category",), "Failed to get unique values for field"),
        ],
    )
    def test_filter_dependent_methods_wrap_internal_errors(self, unit_store, method_name, args, expected_msg):
        with patch.object(unit_store, "count_documents", side_effect=RuntimeError("boom")):
            method = getattr(unit_store, method_name)
            with pytest.raises(ValkeyDocumentStoreError, match=expected_msg):
                method(*args)
