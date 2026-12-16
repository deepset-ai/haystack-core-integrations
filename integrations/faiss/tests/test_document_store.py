# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from haystack.dataclasses import Document
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.errors import FilterError
from haystack.testing.document_store import (
    CountDocumentsByFilterTest,
    CountDocumentsTest,
    CountUniqueMetadataByFilterTest,
    DeleteAllTest,
    DeleteByFilterTest,
    DeleteDocumentsTest,
    FilterDocumentsTest,
    GetMetadataFieldMinMaxTest,
    GetMetadataFieldsInfoTest,
    GetMetadataFieldUniqueValuesTest,
    UpdateByFilterTest,
)

from haystack_integrations.document_stores.faiss import FAISSDocumentStore


class TestFAISSDocumentStoreUnit:
    def test_create_new_index_with_invalid_factory_raises(self):
        with pytest.raises(DocumentStoreError, match="Could not create FAISS index"):
            FAISSDocumentStore(index_string="NotARealIndex", embedding_dim=3)

    def test_get_index_or_raise_when_index_is_none(self):
        ds = FAISSDocumentStore(embedding_dim=3)
        ds.index = None
        with pytest.raises(DocumentStoreError, match="FAISS index has not been initialized"):
            ds._get_index_or_raise()

    @pytest.mark.parametrize(
        "bad_input",
        [
            "a string",
            b"some bytes",
            123,
            [Document(content="ok"), "not a document"],
        ],
    )
    def test_write_documents_rejects_invalid_input(self, bad_input):
        ds = FAISSDocumentStore(embedding_dim=3)
        with pytest.raises(ValueError, match="iterable of objects of type Document"):
            ds.write_documents(bad_input)

    @pytest.mark.parametrize("policy", [DuplicatePolicy.FAIL, DuplicatePolicy.NONE])
    def test_write_documents_fail_policy_raises_on_duplicate(self, policy):
        ds = FAISSDocumentStore(embedding_dim=3)
        ds.write_documents([Document(id="dup", content="first")])
        with pytest.raises(DuplicateDocumentError, match="already exists"):
            ds.write_documents([Document(id="dup", content="second")], policy=policy)

        assert ds.filter_documents()[0].content == "first"

    @pytest.mark.parametrize("policy", [DuplicatePolicy.FAIL, DuplicatePolicy.NONE])
    def test_write_documents_fail_policy_raises_on_duplicate_in_same_batch(self, policy):
        ds = FAISSDocumentStore(embedding_dim=2)
        docs = [
            Document(id="a", content="old", embedding=[0.0, 0.0]),
            Document(id="a", content="new", embedding=[0.1, 0.1]),
        ]
        with pytest.raises(DuplicateDocumentError, match="already exists"):
            ds.write_documents(docs, policy=policy)

        # The check runs before anything is written, so a failed batch leaves the store untouched
        assert ds.count_documents() == 0
        assert ds.index.ntotal == 0

    def test_write_documents_overwrite_duplicate_in_same_batch_leaves_no_orphan_vector(self):
        ds = FAISSDocumentStore(embedding_dim=2)
        docs = [
            Document(id="a", content="old", embedding=[0.0, 0.0]),
            Document(id="a", content="new", embedding=[0.1, 0.1]),
            Document(id="b", content="b", embedding=[5.0, 5.0]),
        ]
        ds.write_documents(docs, policy=DuplicatePolicy.OVERWRITE)

        assert ds.count_documents() == 2
        assert ds.index.ntotal == 2
        results = ds.search([0.0, 0.0], top_k=2)
        assert [doc.id for doc in results] == ["a", "b"]
        assert results[0].content == "new"

    @pytest.mark.parametrize(
        "change",
        [
            pytest.param(lambda ds: ds.delete_documents(["m", "a", "missing"]), id="delete_documents"),
            pytest.param(
                lambda ds: ds.write_documents(
                    [
                        Document(id="c", content="c", embedding=[1.0, 1.0]),
                        Document(id="m", content="m2"),
                        Document(id="b", content="b2", embedding=[0.5, 0.5]),
                    ],
                    policy=DuplicatePolicy.OVERWRITE,
                ),
                id="write_documents_overwrite",
            ),
        ],
    )
    def test_index_without_remove_ids_raises_and_leaves_store_unchanged(self, change):
        # HNSW indexes don't implement remove_ids. "m" has no embedding, so it has no vector to remove.
        ds = FAISSDocumentStore(embedding_dim=2, index_string="HNSW32")
        ds.write_documents(
            [
                Document(id="a", content="a", embedding=[1.0, 0.0]),
                Document(id="b", content="b", embedding=[0.0, 1.0]),
                Document(id="m", content="m"),
            ]
        )

        with pytest.raises(DocumentStoreError, match="Could not remove embeddings"):
            change(ds)

        assert {doc.id: doc.content for doc in ds.filter_documents()} == {"a": "a", "b": "b", "m": "m"}
        assert ds.index.ntotal == 2
        assert [doc.id for doc in ds.search([1.0, 0.0], top_k=2)] == ["a", "b"]

    @pytest.mark.parametrize("index_string", ["Flat", "HNSW32"])
    def test_write_documents_overwrite_repeated_new_id_in_batch(self, index_string):
        # The earlier copy's vector is not in the index yet, so nothing has to be removed from it,
        # and the later copy is stored after the documents written before it
        ds = FAISSDocumentStore(embedding_dim=2, index_string=index_string)
        ds.write_documents([Document(id="b", content="b", embedding=[5.0, 5.0])])
        docs = [
            Document(id="a", content="old", embedding=[0.0, 0.0]),
            Document(id="c", content="c", embedding=[9.0, 9.0]),
            Document(id="a", content="new", embedding=[0.1, 0.1]),
        ]
        ds.write_documents(docs, policy=DuplicatePolicy.OVERWRITE)

        assert [doc.id for doc in ds.filter_documents()] == ["b", "c", "a"]
        assert ds.index.ntotal == 3
        results = ds.search([0.0, 0.0], top_k=2)
        assert [(doc.id, doc.content) for doc in results] == [("a", "new"), ("b", "b")]

    def test_delete_and_overwrite_remove_old_vectors_on_flat_index(self):
        ds = FAISSDocumentStore(embedding_dim=2, index_string="Flat")
        ds.write_documents(
            [
                Document(id="a", content="a", embedding=[1.0, 0.0]),
                Document(id="b", content="b", embedding=[0.0, 1.0]),
            ]
        )

        ds.delete_documents(["a", "missing"])
        ds.write_documents([Document(id="b", content="b2", embedding=[1.0, 0.0])], policy=DuplicatePolicy.OVERWRITE)

        assert ds.index.ntotal == 1
        assert [(doc.id, doc.content) for doc in ds.search([1.0, 0.0], top_k=2)] == [("b", "b2")]

    @pytest.mark.parametrize(
        ("filters", "error_match"),
        [
            ({"operator": "OR"}, "Missing 'conditions' for OR operator"),
            ({"operator": "AND"}, "Missing 'conditions' for AND operator"),
            ({"operator": "NOT"}, "Missing 'conditions' for NOT operator"),
            ({"operator": "==", "field": 42, "value": "x"}, "'field' in filter condition must be a string"),
        ],
    )
    def test_check_condition_invalid_structure_raises_filter_error(self, filters, error_match):
        ds = FAISSDocumentStore(embedding_dim=3)
        ds.write_documents([Document(content="test", meta={"category": "A"})])
        with pytest.raises(FilterError, match=error_match):
            ds.filter_documents(filters=filters)

    def test_search_with_filters_finds_match_outside_first_candidates(self):
        # The only matching document is the farthest one, outside the first `top_k * 10` neighbours.
        ds = FAISSDocumentStore(embedding_dim=2)
        docs = [Document(id=f"en{i}", embedding=[1.0, i / 100], meta={"lang": "en"}) for i in range(30)]
        docs.append(Document(id="de", embedding=[-1.0, 0.0], meta={"lang": "de"}))
        ds.write_documents(docs)

        results = ds.search([1.0, 0.0], top_k=1, filters={"field": "meta.lang", "operator": "==", "value": "de"})

        assert [doc.id for doc in results] == ["de"]

    @pytest.fixture
    def nested_meta_store(self):
        ds = FAISSDocumentStore(embedding_dim=3)
        ds.write_documents(
            [
                Document(
                    id="ana", content="ana", meta={"author": {"team": "search", "level": 3, "info": {"city": "Berlin"}}}
                ),
                Document(id="bo", content="bo", meta={"author": {"team": "infra", "level": 1}}),
                Document(id="empty", content="empty", meta={"author": {}}),
                Document(id="none", content="none", meta={"author": None}),
                Document(id="string", content="string", meta={"author": "carla"}),
                Document(id="list", content="list", meta={"author": [{"team": "search"}]}),
                Document(id="missing", content="missing", meta={"other": 1}),
            ]
        )
        return ds

    @pytest.mark.parametrize(
        ("filters", "expected_ids"),
        [
            ({"field": "meta.author.team", "operator": "==", "value": "search"}, {"ana"}),
            (
                {"field": "meta.author.team", "operator": "!=", "value": "search"},
                {"bo", "empty", "none", "string", "list", "missing"},
            ),
            ({"field": "meta.author.team", "operator": "in", "value": ["search", "infra"]}, {"ana", "bo"}),
            (
                {"field": "meta.author.team", "operator": "not in", "value": ["search", "infra"]},
                {"empty", "none", "string", "list", "missing"},
            ),
            ({"field": "meta.author.level", "operator": ">", "value": 2}, {"ana"}),
            ({"field": "meta.author.info.city", "operator": "==", "value": "Berlin"}, {"ana"}),
            (
                {"field": "meta.author.team", "operator": "==", "value": None},
                {"empty", "none", "string", "list", "missing"},
            ),
            (
                {
                    "operator": "AND",
                    "conditions": [
                        {"field": "meta.author.team", "operator": "==", "value": "infra"},
                        {"field": "meta.author.level", "operator": "<", "value": 2},
                    ],
                },
                {"bo"},
            ),
        ],
    )
    def test_filter_documents_resolves_nested_meta_fields(self, nested_meta_store, filters, expected_ids):
        results = nested_meta_store.filter_documents(filters=filters)
        assert {doc.id for doc in results} == expected_ids

    def test_delete_by_filter_on_nested_meta_field_deletes_only_matches(self, nested_meta_store):
        deleted = nested_meta_store.delete_by_filter(
            filters={"field": "meta.author.team", "operator": "!=", "value": "search"}
        )

        assert deleted == 6
        assert [doc.id for doc in nested_meta_store.filter_documents()] == ["ana"]


@pytest.mark.integration
class TestFAISSDocumentStore(
    CountDocumentsTest,
    DeleteDocumentsTest,
    FilterDocumentsTest,
    UpdateByFilterTest,
    DeleteAllTest,
    DeleteByFilterTest,
    CountDocumentsByFilterTest,
    CountUniqueMetadataByFilterTest,
    GetMetadataFieldsInfoTest,
    GetMetadataFieldMinMaxTest,
    GetMetadataFieldUniqueValuesTest,
):
    @pytest.fixture
    def document_store(self, tmp_path):
        return FAISSDocumentStore(index_path=str(tmp_path / "test_index"))

    def test_write_documents(self, document_store):
        doc = Document(content="test")
        document_store.write_documents([doc])
        assert document_store.count_documents() == 1
        assert document_store.filter_documents()[0].id == doc.id

    def test_persistence(self, tmp_path):
        path = tmp_path / "persistent_index"
        ds = FAISSDocumentStore(index_path=str(path), embedding_dim=3)

        doc = Document(content="test persistence", embedding=[0.1, 0.2, 0.3])
        ds.write_documents([doc])
        ds.save(path)

        # Load in new instance
        ds_loaded = FAISSDocumentStore(index_path=str(path), embedding_dim=3)
        assert ds_loaded.count_documents() == 1
        assert ds_loaded.filter_documents()[0].content == "test persistence"
        assert ds_loaded.filter_documents()[0].embedding == [0.1, 0.2, 0.3]

    def test_persistence_no_embeddings(self, tmp_path):
        path = tmp_path / "persistent_index_no_embed"
        ds = FAISSDocumentStore(index_path=str(path), embedding_dim=3)

        doc = Document(content="test no embedding")
        ds.write_documents([doc])
        ds.save(path)

        # Load in new instance
        ds_loaded = FAISSDocumentStore(index_path=str(path), embedding_dim=3)
        assert ds_loaded.count_documents() == 1
        assert ds_loaded.filter_documents()[0].content == "test no embedding"
        assert ds_loaded.filter_documents()[0].embedding is None

    def test_load_missing_files(self, tmp_path):
        path = tmp_path / "missing_index"
        ds = FAISSDocumentStore(index_path=str(path), embedding_dim=3)
        with pytest.raises(ValueError, match="File not found"):
            ds.load(path)

    def test_search_with_and_without_filters(self, document_store):
        # Setup documents with missing/varied embeddings to test edge cases
        doc1 = Document(content="test1", embedding=[0.1, 0.2, 0.3], meta={"category": "A"})
        doc2 = Document(content="test2", embedding=[0.4, 0.5, 0.6], meta={"category": "B"})
        doc3 = Document(content="test3", meta={"category": "A"})  # No embedding

        # document_store from fixture uses default embedding_dim=768, so we must recreate
        ds = FAISSDocumentStore(index_path=document_store.index_path, embedding_dim=3)
        ds.write_documents([doc1, doc2, doc3])

        # Test search based on query embedding
        results = ds.search(query_embedding=[0.1, 0.2, 0.3], top_k=2)
        assert len(results) == 2
        assert results[0].content == "test1"  # Closest match

        # Test search with filter
        results_filtered = ds.search(
            query_embedding=[0.1, 0.2, 0.3], top_k=2, filters={"field": "meta.category", "operator": "==", "value": "B"}
        )
        assert len(results_filtered) == 1
        assert results_filtered[0].content == "test2"

    def test_to_dict_from_dict(self):
        ds = FAISSDocumentStore(index_path="test_index", index_string="Flat", embedding_dim=128)
        data = ds.to_dict()
        assert data["type"] == "haystack_integrations.document_stores.faiss.document_store.FAISSDocumentStore"
        assert data["init_parameters"]["index_path"] == "test_index"
        assert data["init_parameters"]["index_string"] == "Flat"
        assert data["init_parameters"]["embedding_dim"] == 128

        ds_loaded = FAISSDocumentStore.from_dict(data)
        assert ds_loaded.index_path == "test_index"
        assert ds_loaded.index_string == "Flat"
        assert ds_loaded.embedding_dim == 128

    def test_not_filter_with_empty_conditions_raises_filter_error(self, document_store):
        document_store.write_documents([Document(content="test", meta={"category": "A"})])
        with pytest.raises(FilterError, match="NOT operator expects at least one condition"):
            document_store.filter_documents(filters={"operator": "NOT", "conditions": []})

    # get_metadata_field_unique_values behavior (search term, pagination, meta-prefix handling, non-string
    # type preservation, filter restriction) is covered by the inherited GetMetadataFieldUniqueValuesTest mixin.

    def test_unique_metadata_with_list_and_dict_values(self, document_store):
        document_store.write_documents(
            [
                Document(content="a", meta={"tags": ["x", "y"], "info": {"k": 1}}),
                Document(content="b", meta={"tags": ["x", "y"], "info": {"k": 1}}),
                Document(content="c", meta={"tags": ["z"], "info": {"k": True}}),
            ]
        )

        values, total = document_store.get_metadata_field_unique_values("meta.tags")
        assert total == 2
        assert values == [["x", "y"], ["z"]]

        counts = document_store.count_unique_metadata_by_filter(filters={}, metadata_fields=["tags", "meta.info"])
        assert counts == {"tags": 2, "meta.info": 2}


@pytest.mark.parametrize("index_string", ["Flat", "HNSW32"])
def test_search_scores_higher_for_closer_documents(index_string):
    store = FAISSDocumentStore(embedding_dim=4, index_string=index_string)
    store.write_documents(
        [
            Document(id="near", content="near", embedding=[1.0, 0.0, 0.0, 0.0]),
            Document(id="far", content="far", embedding=[0.0, 0.0, 0.0, 5.0]),
        ]
    )
    results = store.search([1.0, 0.0, 0.0, 0.0], top_k=2)
    assert [doc.id for doc in results] == ["near", "far"]
    assert results[0].score > results[1].score
    assert all(0.0 < doc.score <= 1.0 for doc in results)
