# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import random
from unittest.mock import MagicMock, patch

import pytest
from haystack.dataclasses.document import Document
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.testing.document_store import (
    CountDocumentsByFilterTest,
    CountUniqueMetadataByFilterTest,
    DocumentStoreBaseExtendedTests,
    GetMetadataFieldMinMaxTest,
    GetMetadataFieldsInfoTest,
    GetMetadataFieldUniqueValuesTest,
)
from opensearchpy.exceptions import RequestError, TransportError

from haystack_integrations.document_stores.opensearch import OpenSearchDocumentStore
from haystack_integrations.document_stores.opensearch.document_store import DEFAULT_MAX_CHUNK_BYTES
from tests.test_document_store_common import OpenSearchDocumentStoreTestMixin


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_to_dict(_mock_opensearch_client):
    document_store = OpenSearchDocumentStore(hosts="some hosts", multivector_embedding_dim=2)
    res = document_store.to_dict()
    assert res == {
        "type": "haystack_integrations.document_stores.opensearch.document_store.OpenSearchDocumentStore",
        "init_parameters": {
            "embedding_dim": 768,
            "hosts": "some hosts",
            "index": "default",
            "mappings": {
                "dynamic_templates": [
                    {"strings": {"mapping": {"type": "keyword"}, "match_mapping_type": "string"}},
                    {"integers": {"match_mapping_type": "long", "mapping": {"type": "long", "coerce": False}}},
                ],
                "properties": {
                    "content": {"type": "text"},
                    "multivector_embedding": {"type": "object", "enabled": False},
                    "embedding": {"dimension": 768, "index": True, "type": "knn_vector"},
                },
            },
            "max_chunk_bytes": DEFAULT_MAX_CHUNK_BYTES,
            "method": None,
            "settings": {"index.knn": True},
            "return_embedding": False,
            "create_index": True,
            "http_auth": [
                {"type": "env_var", "env_vars": ["OPENSEARCH_USERNAME"], "strict": False},
                {"type": "env_var", "env_vars": ["OPENSEARCH_PASSWORD"], "strict": False},
            ],
            "use_ssl": None,
            "verify_certs": None,
            "timeout": None,
            "nested_fields": None,
            "multivector_embedding_dim": 2,
        },
    }


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_to_dict_with_http_auth_str(_mock_opensearch_client):
    """
    Verify that plain strings secrets are not serialized.
    """
    document_store = OpenSearchDocumentStore(hosts="some hosts", http_auth=("admin", "admin"))
    res = document_store.to_dict()
    assert res["init_parameters"]["http_auth"] is None


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_from_dict(_mock_opensearch_client):
    data = {
        "type": "haystack_integrations.document_stores.opensearch.document_store.OpenSearchDocumentStore",
        "init_parameters": {
            "hosts": "some hosts",
            "index": "default",
            "max_chunk_bytes": 1000,
            "embedding_dim": 1536,
            "multivector_embedding_dim": 2,
            "create_index": False,
            "return_embedding": True,
            "aws_service": "es",
            "http_auth": ("admin", "admin"),
            "use_ssl": True,
            "verify_certs": True,
            "timeout": 60,
        },
    }
    document_store = OpenSearchDocumentStore.from_dict(data)
    assert document_store._hosts == "some hosts"
    assert document_store._index == "default"
    assert document_store._max_chunk_bytes == 1000
    assert document_store._embedding_dim == 1536
    assert document_store._multivector_embedding_dim == 2
    assert document_store._method is None
    assert document_store._mappings == {
        "properties": {
            "embedding": {"type": "knn_vector", "index": True, "dimension": 1536},
            "multivector_embedding": {"type": "object", "enabled": False},
            "content": {"type": "text"},
        },
        "dynamic_templates": [
            {
                "strings": {
                    "match_mapping_type": "string",
                    "mapping": {"type": "keyword"},
                }
            },
            {"integers": {"match_mapping_type": "long", "mapping": {"type": "long", "coerce": False}}},
        ],
    }
    assert document_store._settings == {"index.knn": True}
    assert document_store._return_embedding is True
    assert document_store._create_index is False
    assert document_store._http_auth == ("admin", "admin")
    assert document_store._use_ssl is True
    assert document_store._verify_certs is True
    assert document_store._timeout == 60


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_from_dict_with_http_auth_str(_mock_opensearch_client):
    """
    Verify that serialized plain strings secrets can be properly deserialized.
    """
    data = {
        "type": "haystack_integrations.document_stores.opensearch.document_store.OpenSearchDocumentStore",
        "init_parameters": {
            "hosts": "some hosts",
            "index": "default",
            "http_auth": ("admin", "admin"),
        },
    }
    document_store = OpenSearchDocumentStore.from_dict(data)
    assert document_store._http_auth == ("admin", "admin")


@pytest.mark.parametrize("kwargs", [{}, {"efficient_filtering": True}, {"efficient_filtering": False}])
def test_prepare_embedding_search_request_filter_placement(kwargs):
    """Filters go inside the `knn` clause by default, and in `bool.filter` only with `efficient_filtering=False`."""
    store = OpenSearchDocumentStore(hosts="some fake host")
    body = store._prepare_embedding_search_request(
        query_embedding=[0.1, 0.2],
        filters={"field": "meta.lang", "operator": "==", "value": "en"},
        top_k=3,
        custom_query=None,
        **kwargs,
    )
    bool_query = body["query"]["bool"]
    knn_query = bool_query["must"][0]["knn"]["embedding"]
    if kwargs.get("efficient_filtering", True):
        assert "filter" in knn_query
        assert "filter" not in bool_query
    else:
        assert "filter" not in knn_query
        assert "filter" in bool_query


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_resolve_http_auth_with_secrets(_mock_opensearch_client, monkeypatch):
    monkeypatch.setenv("OPENSEARCH_USERNAME", "admin")
    monkeypatch.setenv("OPENSEARCH_PASSWORD", "secret")
    store = OpenSearchDocumentStore(hosts="testhost")
    assert store._resolve_http_auth() == ["admin", "secret"]


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_resolve_http_auth_with_no_secrets(_mock_opensearch_client, monkeypatch):
    monkeypatch.delenv("OPENSEARCH_USERNAME", raising=False)
    monkeypatch.delenv("OPENSEARCH_PASSWORD", raising=False)
    store = OpenSearchDocumentStore(hosts="testhost")
    assert store._resolve_http_auth() is None


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_resolve_http_auth_with_partial_secrets(_mock_opensearch_client, monkeypatch):
    monkeypatch.setenv("OPENSEARCH_USERNAME", "admin")
    monkeypatch.delenv("OPENSEARCH_PASSWORD", raising=False)
    store = OpenSearchDocumentStore(hosts="testhost")
    with pytest.raises(DocumentStoreError, match="http_auth requires both username and password"):
        store._resolve_http_auth()


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_resolve_http_auth_with_plain_strings(_mock_opensearch_client):
    store = OpenSearchDocumentStore(hosts="testhost", http_auth=("admin", "admin"))
    assert store._resolve_http_auth() == ("admin", "admin")


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_init_is_lazy(_mock_opensearch_client):
    OpenSearchDocumentStore(hosts="testhost")
    _mock_opensearch_client.assert_not_called()


def test_init_invalid_multivector_embedding_dim():
    with pytest.raises(ValueError, match="multivector_embedding_dim must be greater than zero"):
        OpenSearchDocumentStore(multivector_embedding_dim=0)


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_get_default_mappings(_mock_opensearch_client):
    store = OpenSearchDocumentStore(hosts="testhost", embedding_dim=1536, method={"name": "hnsw"})
    assert "multivector_embedding" not in store._mappings["properties"]
    assert store._mappings["properties"]["embedding"] == {
        "type": "knn_vector",
        "index": True,
        "dimension": 1536,
        "method": {"name": "hnsw"},
    }


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_create_index_with_multivector_embedding_dim(mock_client):
    store = OpenSearchDocumentStore(multivector_embedding_dim=2, create_index=False)
    indices = mock_client.return_value.indices
    indices.exists.return_value = False

    store.create_index(index="documents")

    request = indices.create.call_args.kwargs
    assert request["index"] == "documents"
    assert request["body"]["mappings"]["properties"]["multivector_embedding"] == {"type": "object", "enabled": False}


def test_create_index_rejects_disabled_source_for_multivectors():
    store = OpenSearchDocumentStore(multivector_embedding_dim=2)
    mappings = {**store._mappings, "_source": {"enabled": False}}

    with pytest.raises(ValueError, match="requires the original document data"):
        store.create_index(mappings=mappings)


@pytest.mark.parametrize("multivector_embedding_dim", [None, 3])
def test_write_documents_requires_matching_multivector_embedding_dim(multivector_embedding_dim):
    store = OpenSearchDocumentStore(multivector_embedding_dim=multivector_embedding_dim)
    store._client = MagicMock()
    document = Document(multivector_embedding=[[1.0, 0.0]])

    with pytest.raises(ValueError, match="multivector_embedding_dim"):
        store.write_documents([document])


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
@patch("haystack_integrations.document_stores.opensearch.document_store.bulk")
def test_routing_extracted_from_metadata(mock_bulk, _mock_opensearch_client):
    """Test routing extraction from document metadata"""
    mock_bulk.return_value = (2, [])
    _mock_opensearch_client.return_value.indices.exists.return_value = False

    store = OpenSearchDocumentStore(hosts="testhost", http_auth=("admin", "admin"))

    docs = [
        Document(id="1", content="Doc", meta={"_routing": "user_a", "other": "data"}),
        Document(id="2", content="Doc"),
    ]
    store.write_documents(docs)

    actions = list(mock_bulk.call_args.kwargs["actions"])

    # Routing should be at action level, not in _source
    assert actions[0]["_routing"] == "user_a"
    assert "_routing" not in actions[0]["_source"].get("meta", {})

    # Other metadata should be preserved
    assert actions[0]["_source"]["other"] == "data"

    # Second doc has no routing
    assert "_routing" not in actions[1]
    assert "_routing" not in actions[1]["_source"].get("meta", {})


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
@patch("haystack_integrations.document_stores.opensearch.document_store.bulk")
def test_routing_in_delete(mock_bulk, _mock_opensearch_client):
    """Test routing parameter in delete operations"""
    mock_bulk.return_value = (2, [])
    _mock_opensearch_client.return_value.indices.exists.return_value = False

    store = OpenSearchDocumentStore(hosts="testhost", http_auth=("admin", "admin"))

    routing_map = {"1": "user_a", "2": "user_b"}
    store.delete_documents(["1", "2", "3"], routing=routing_map)

    actions = list(mock_bulk.call_args.kwargs["actions"])

    assert actions[0]["_routing"] == "user_a"
    assert actions[1]["_routing"] == "user_b"
    assert "_routing" not in actions[2]


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_bm25_retrieval_retries_with_fuzziness_zero_on_too_many_clauses(_mock_opensearch_client, caplog):
    store = OpenSearchDocumentStore(hosts="testhost")
    store._client = MagicMock()

    too_many_clauses_error = TransportError(
        500, "search_phase_execution_exception", "too_many_clauses: maxClauseCount is set to 1024"
    )
    store._client.search.side_effect = [
        too_many_clauses_error,
        {"hits": {"hits": []}},
    ]

    results = store._bm25_retrieval("a very long query", fuzziness="AUTO")

    assert results == []
    assert store._client.search.call_count == 2
    # Verify the retry used fuzziness=0
    second_call_body = store._client.search.call_args_list[1].kwargs["body"]
    assert second_call_body["query"]["bool"]["must"][0]["multi_match"]["fuzziness"] == 0
    assert "Retrying with fuzziness=0" in caplog.text


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_bm25_retrieval_no_retry_when_fuzziness_already_zero(_mock_opensearch_client):
    store = OpenSearchDocumentStore(hosts="testhost")
    store._client = MagicMock()

    too_many_clauses_error = TransportError(
        500, "search_phase_execution_exception", "too_many_clauses: maxClauseCount is set to 1024"
    )
    store._client.search.side_effect = too_many_clauses_error

    with pytest.raises(TransportError):
        store._bm25_retrieval("a very long query", fuzziness=0)

    assert store._client.search.call_count == 1


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_bm25_retrieval_no_retry_with_custom_query(_mock_opensearch_client):
    store = OpenSearchDocumentStore(hosts="testhost")
    store._client = MagicMock()

    too_many_clauses_error = TransportError(
        500, "search_phase_execution_exception", "too_many_clauses: maxClauseCount is set to 1024"
    )
    store._client.search.side_effect = too_many_clauses_error

    custom_query = {"query": {"match": {"content": "$query"}}}
    with pytest.raises(TransportError):
        store._bm25_retrieval("a very long query", fuzziness="AUTO", custom_query=custom_query)

    assert store._client.search.call_count == 1


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_bm25_retrieval_reraises_other_transport_errors(_mock_opensearch_client):
    store = OpenSearchDocumentStore(hosts="testhost")
    store._client = MagicMock()

    other_error = TransportError(500, "parsing_exception", {"error": {"reason": "some other error"}})
    store._client.search.side_effect = other_error

    with pytest.raises(TransportError):
        store._bm25_retrieval("some query", fuzziness="AUTO")

    assert store._client.search.call_count == 1


@pytest.mark.parametrize("scale_score, expected_score", [(False, 8.0), (True, pytest.approx(0.7310585786300049))])
def test_bm25_retrieval_scale_score(scale_score, expected_score):
    store = OpenSearchDocumentStore(hosts="testhost")
    store._client = MagicMock()
    store._client.search.return_value = {"hits": {"hits": [{"_source": {"id": "1", "content": "doc"}, "_score": 8.0}]}}

    results = store._bm25_retrieval("doc", scale_score=scale_score)

    assert results[0].score == expected_score


def test_embedding_retrieval_excludes_embeddings_from_source_by_default():
    store = OpenSearchDocumentStore(multivector_embedding_dim=2)
    store._client = MagicMock()
    store._client.search.return_value = {"hits": {"hits": []}}

    store._embedding_retrieval(query_embedding=[1.0, 0.0])

    body = store._client.search.call_args.kwargs["body"]
    assert body["_source"]["excludes"] == ["embedding", "multivector_embedding"]


@pytest.mark.parametrize("query_embedding", [[], [[1.0, 0.0], [1.0]]])
def test_prepare_multivector_search_request_invalid_embedding(query_embedding):
    store = OpenSearchDocumentStore(multivector_embedding_dim=2)
    with pytest.raises(ValueError, match="non-empty and match multivector_embedding_dim"):
        store._prepare_multivector_search_request(query_embedding, filters=None, top_k=1)


def test_prepare_multivector_search_request_invalid_top_k():
    store = OpenSearchDocumentStore(multivector_embedding_dim=2)
    with pytest.raises(ValueError, match="top_k"):
        store._prepare_multivector_search_request([[1.0, 0.0]], filters=None, top_k=0)


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_get_metadata_field_unique_values_no_search_term_uses_match_all_query(_mock_opensearch_client):
    """Composite aggregation terms sources don't support `include`/`exclude`, so with no search_term
    the request body must use a plain `match_all` query and no `include` clause on the terms source."""
    store = OpenSearchDocumentStore(hosts="testhost")
    store._client = MagicMock()
    store._client.search.return_value = {"aggregations": {"unique_values": {"buckets": []}}}

    store.get_metadata_field_unique_values("category", search_term=None, size=10)

    body = store._client.search.call_args.kwargs["body"]
    assert body["query"] == {"match_all": {}}
    terms_source = body["aggs"]["unique_values"]["composite"]["sources"][0]["category"]["terms"]
    assert "include" not in terms_source
    assert terms_source["field"] == "category"


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_get_metadata_field_unique_values_search_term_filters_on_field_value_not_content(_mock_opensearch_client):
    store = OpenSearchDocumentStore(hosts="testhost")
    store._client = MagicMock()
    store._client.search.return_value = {"aggregations": {"unique_values": {"buckets": []}}}

    store.get_metadata_field_unique_values("category", search_term="needle", size=10)

    body = store._client.search.call_args.kwargs["body"]
    # Composite aggregation terms sources don't support `include`/`exclude`, so the substring match
    # against the aggregated field's own value is applied as a query-level doc-value script filter instead.
    terms_source = body["aggs"]["unique_values"]["composite"]["sources"][0]["category"]["terms"]
    assert "include" not in terms_source
    script = body["query"]["script"]["script"]
    assert script["params"] == {"field": "category", "term": "needle"}
    assert "contains(params.term)" in script["source"]


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_get_metadata_field_unique_values_search_term_is_lowercased_for_case_insensitivity(_mock_opensearch_client):
    store = OpenSearchDocumentStore(hosts="testhost")
    store._client = MagicMock()
    store._client.search.return_value = {"aggregations": {"unique_values": {"buckets": []}}}

    store.get_metadata_field_unique_values("category", search_term="NeEdLe", size=10)

    body = store._client.search.call_args.kwargs["body"]
    script = body["query"]["script"]["script"]
    assert script["params"]["term"] == "needle"
    assert "toLowerCase().contains(params.term)" in script["source"]


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_get_metadata_field_unique_values_search_term_with_regex_metacharacters(_mock_opensearch_client):
    """search_term is matched as a literal substring (via a doc-value script), so regex metacharacters
    in the term must be passed through as-is, not treated as a regex pattern."""
    store = OpenSearchDocumentStore(hosts="testhost")
    store._client = MagicMock()
    store._client.search.return_value = {"aggregations": {"unique_values": {"buckets": []}}}

    store.get_metadata_field_unique_values("category", search_term="a.b*c", size=10)

    body = store._client.search.call_args.kwargs["body"]
    assert body["query"]["script"]["script"]["params"]["term"] == "a.b*c"


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_to_dict_with_nested_fields(_mock_opensearch_client):
    document_store = OpenSearchDocumentStore(hosts="some hosts", nested_fields=["attributes", "tags"])
    res = document_store.to_dict()
    assert res["init_parameters"]["nested_fields"] == ["attributes", "tags"]
    props = res["init_parameters"]["mappings"]["properties"]
    assert props["attributes"] == {"type": "nested"}
    assert props["tags"] == {"type": "nested"}


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_from_dict_with_nested_fields(_mock_opensearch_client):
    data = {
        "type": "haystack_integrations.document_stores.opensearch.document_store.OpenSearchDocumentStore",
        "init_parameters": {
            "hosts": "some hosts",
            "index": "default",
            "nested_fields": ["attributes"],
            "http_auth": ("admin", "admin"),
        },
    }
    document_store = OpenSearchDocumentStore.from_dict(data)
    assert document_store._nested_fields == ["attributes"]
    assert document_store._resolved_nested_fields == {"attributes"}


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_detect_nested_fields_from_documents(_mock_opensearch_client):
    docs = [
        Document(
            content="doc1",
            meta={
                "attributes": [{"color": "red"}, {"color": "blue"}],
                "tags": [{"name": "sale"}],
                "status": "active",
                "scores": [1, 2, 3],
            },
        ),
        Document(content="doc2", meta={"other_nested": [{"key": "val"}]}),
        Document(content="doc3"),
    ]
    result = OpenSearchDocumentStore._detect_nested_fields_from_documents(docs)
    assert result == {"attributes", "tags", "other_nested"}


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_detect_nested_fields_empty_list(_mock_opensearch_client):
    docs = [Document(content="doc1", meta={"items": []})]
    result = OpenSearchDocumentStore._detect_nested_fields_from_documents(docs)
    assert result == set()


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_extract_nested_fields_from_mapping(_mock_opensearch_client):
    mapping_properties = {
        "attributes": {"type": "nested"},
        "tags": {"type": "nested"},
        "content": {"type": "text"},
        "embedding": {"type": "knn_vector", "dimension": 768},
        "status": {"type": "keyword"},
    }
    result = OpenSearchDocumentStore._extract_nested_fields_from_mapping(mapping_properties)
    assert result == {"attributes", "tags"}


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_extract_nested_fields_from_mapping_none_nested(_mock_opensearch_client):
    mapping_properties = {
        "content": {"type": "text"},
        "status": {"type": "keyword"},
    }
    result = OpenSearchDocumentStore._extract_nested_fields_from_mapping(mapping_properties)
    assert result == set()


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_get_default_mappings_with_nested_fields(_mock_opensearch_client):
    store = OpenSearchDocumentStore(hosts="testhost", nested_fields=["attributes", "tags"])
    props = store._mappings["properties"]
    assert props["attributes"] == {"type": "nested"}
    assert props["tags"] == {"type": "nested"}
    assert props["content"] == {"type": "text"}
    assert "embedding" in props


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_get_default_mappings_with_wildcard(_mock_opensearch_client):
    store = OpenSearchDocumentStore(hosts="testhost", nested_fields="*")
    props = store._mappings["properties"]
    for val in props.values():
        assert val.get("type") != "nested"


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_populate_nested_fields_from_mapping(_mock_opensearch_client):
    store = OpenSearchDocumentStore(hosts="testhost", nested_fields=["attributes"])
    assert store._resolved_nested_fields == {"attributes"}

    mapping_properties = {
        "attributes": {"type": "nested"},
        "tags": {"type": "nested"},
        "content": {"type": "text"},
    }
    store._populate_nested_fields_from_mapping(mapping_properties)
    assert store._resolved_nested_fields == {"attributes", "tags"}


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_resolved_nested_fields_with_wildcard(_mock_opensearch_client):
    store = OpenSearchDocumentStore(hosts="testhost", nested_fields="*")
    assert store._resolved_nested_fields == set()
    assert store._nested_fields == "*"


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
@patch("haystack_integrations.document_stores.opensearch.document_store.bulk")
def test_wildcard_nested_fields_detected_on_write(mock_bulk, _mock_opensearch_client):
    mock_bulk.return_value = (2, [])
    store = OpenSearchDocumentStore(hosts="testhost", nested_fields="*")
    store._client = MagicMock()

    docs = [
        Document(
            content="doc1",
            meta={
                "refs": [{"law": "bgb", "section": "1"}],
                "tags": [{"name": "important"}],
                "status": "active",
            },
        ),
        Document(content="doc2", meta={"refs": [{"law": "stgb"}]}),
    ]

    store.write_documents(docs)

    assert "refs" in store._resolved_nested_fields
    assert "tags" in store._resolved_nested_fields
    assert "status" not in store._resolved_nested_fields
    # put_mapping should have been called for each detected nested field
    assert store._client.indices.put_mapping.call_count == 2


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
@patch("haystack_integrations.document_stores.opensearch.document_store.bulk")
def test_wildcard_nested_fields_incremental_detection(mock_bulk, _mock_opensearch_client):
    mock_bulk.return_value = (1, [])
    store = OpenSearchDocumentStore(hosts="testhost", nested_fields="*")
    store._client = MagicMock()

    # First batch: detects "refs"
    store.write_documents([Document(content="d1", meta={"refs": [{"law": "bgb"}]})])
    assert store._resolved_nested_fields == {"refs"}
    assert store._client.indices.put_mapping.call_count == 1

    # Second batch: detects "tags" (refs already known)
    store.write_documents([Document(content="d2", meta={"refs": [{"law": "stgb"}], "tags": [{"name": "x"}]})])
    assert store._resolved_nested_fields == {"refs", "tags"}
    assert store._client.indices.put_mapping.call_count == 2  # only one additional call for "tags"


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
@patch("haystack_integrations.document_stores.opensearch.document_store.bulk")
def test_explicit_nested_fields_no_detection_on_write(mock_bulk, _mock_opensearch_client):
    mock_bulk.return_value = (1, [])
    store = OpenSearchDocumentStore(hosts="testhost", nested_fields=["refs"])
    store._client = MagicMock()

    store.write_documents([Document(content="d1", meta={"tags": [{"name": "x"}]})])

    # "tags" should NOT be added because we used explicit nested_fields, not wildcard
    assert "tags" not in store._resolved_nested_fields
    assert store._resolved_nested_fields == {"refs"}
    store._client.indices.put_mapping.assert_not_called()


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_ensure_index_exists_direct_index(_mock_opensearch_client):
    """When an index exists and is referenced directly, mappings are loaded without error."""
    store = OpenSearchDocumentStore(hosts="testhost", index="my-index", http_auth=("a", "b"))
    mock_client = MagicMock()
    store._client = mock_client
    mock_client.indices.exists.return_value = True
    mock_client.indices.get_mapping.return_value = {
        "my-index": {"mappings": {"properties": {"content": {"type": "text"}}}}
    }

    store._ensure_index_exists()

    mock_client.indices.exists.assert_called_once_with(index="my-index")
    mock_client.indices.get_mapping.assert_called_once_with(index="my-index")
    mock_client.indices.create.assert_not_called()


def test_ensure_index_exists_rejects_missing_multivector_mapping():
    store = OpenSearchDocumentStore(index="existing", multivector_embedding_dim=2)
    store._client = MagicMock()
    store._client.indices.get_mapping.return_value = {"existing": {"mappings": {"properties": {}}}}

    with pytest.raises(ValueError, match="not configured for multivector embeddings"):
        store._ensure_index_exists()


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_ensure_index_exists_with_alias(_mock_opensearch_client):
    """When self._index is an alias, get_mapping keys the response by the real index name.

    Before the fix this raised KeyError because mapping[self._index] was used directly.
    """
    store = OpenSearchDocumentStore(hosts="testhost", index="my-alias", http_auth=("a", "b"))
    mock_client = MagicMock()
    store._client = mock_client
    mock_client.indices.exists.return_value = True
    mock_client.indices.get_mapping.return_value = {
        "my-real-index-v1": {"mappings": {"properties": {"content": {"type": "text"}}}}
    }

    store._ensure_index_exists()  # must not raise KeyError

    mock_client.indices.get_mapping.assert_called_once_with(index="my-alias")
    mock_client.indices.create.assert_not_called()


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_ensure_index_exists_creates_index_when_not_exists(_mock_opensearch_client):
    """When the index does not exist and create_index=True, the index is created."""
    store = OpenSearchDocumentStore(hosts="testhost", index="new-index", http_auth=("a", "b"))
    mock_client = MagicMock()
    store._client = mock_client
    mock_client.indices.exists.return_value = False

    store._ensure_index_exists()

    mock_client.indices.create.assert_called_once()
    mock_client.indices.get_mapping.assert_not_called()


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_ensure_index_exists_no_create_when_disabled(_mock_opensearch_client):
    """When the index does not exist and create_index=False, no index is created."""
    store = OpenSearchDocumentStore(hosts="testhost", index="new-index", create_index=False, http_auth=("a", "b"))
    mock_client = MagicMock()
    store._client = mock_client
    mock_client.indices.exists.return_value = False

    store._ensure_index_exists()

    mock_client.indices.create.assert_not_called()
    mock_client.indices.get_mapping.assert_not_called()


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_delete_all_documents_recreate_raises_for_alias(_mock_opensearch_client):
    """delete_all_documents(recreate_index=True) raises DocumentStoreError when self._index is an alias."""
    store = OpenSearchDocumentStore(hosts="testhost", index="my-alias", http_auth=("a", "b"))
    mock_client = MagicMock()
    store._client = mock_client
    # indices.get() returns a key that differs from self._index — signals an alias
    mock_client.indices.get.return_value = {"my-real-index-v1": {"mappings": {}, "settings": {"index": {}}}}

    with pytest.raises(DocumentStoreError, match="is an alias"):
        store.delete_all_documents(recreate_index=True)

    mock_client.indices.delete.assert_not_called()
    mock_client.indices.create.assert_not_called()


@patch("haystack_integrations.document_stores.opensearch.document_store.OpenSearch")
def test_delete_all_documents_recreate_works_for_concrete_index(_mock_opensearch_client):
    """delete_all_documents(recreate_index=True) proceeds normally when self._index is a concrete index."""
    store = OpenSearchDocumentStore(hosts="testhost", index="my-index", http_auth=("a", "b"))
    mock_client = MagicMock()
    store._client = mock_client
    mock_client.indices.get.return_value = {"my-index": {"mappings": {}, "settings": {"index": {}}}}

    store.delete_all_documents(recreate_index=True)

    mock_client.indices.delete.assert_called_once_with(index="my-index")
    mock_client.indices.create.assert_called_once()


def test_close():
    store = OpenSearchDocumentStore(hosts="testhost", http_auth=("a", "b"))
    mock_client = MagicMock()
    store._client = mock_client

    store.close()

    mock_client.close.assert_called_once()
    assert store._client is None

    store.close()
    mock_client.close.assert_called_once()


def test_close_is_exception_safe():
    store = OpenSearchDocumentStore(hosts="testhost", http_auth=("a", "b"))
    mock_client = MagicMock()
    mock_client.close.side_effect = RuntimeError("boom")
    store._client = mock_client

    store.close()

    assert store._client is None


@pytest.mark.integration
class TestDocumentStore(
    OpenSearchDocumentStoreTestMixin,
    CountDocumentsByFilterTest,
    CountUniqueMetadataByFilterTest,
    DocumentStoreBaseExtendedTests,
    GetMetadataFieldsInfoTest,
    GetMetadataFieldMinMaxTest,
    GetMetadataFieldUniqueValuesTest,
):
    """
    Common test cases will be provided by `DocumentStoreBaseExtendedTests` but you can add more to this class.
    """

    @pytest.fixture
    def document_store(self, document_store):
        """Override base class fixture to provide OpenSearch document store."""
        yield document_store

    def test_close_and_reopen(self, document_store: OpenSearchDocumentStore):
        assert document_store.count_documents() == 0
        assert document_store._client is not None

        document_store.close()
        assert document_store._client is None

        assert document_store.count_documents() == 0
        assert document_store._client is not None

    @pytest.mark.parametrize("policy", [DuplicatePolicy.FAIL, DuplicatePolicy.OVERWRITE], ids=["fail", "overwrite"])
    def test_write_documents_float_in_integer_field(self, document_store: OpenSearchDocumentStore, policy):
        document_store.write_documents([Document(id="4", meta={"rating": 4})], refresh=True)

        with pytest.raises(DocumentStoreError, match=r"4\.5 cannot be converted to Long without data loss"):
            document_store.write_documents([Document(id="4.5", meta={"rating": 4.5})], policy=policy, refresh=True)

        assert [doc.id for doc in document_store.filter_documents()] == ["4"]

    def test_write_documents_numeric_string_in_integer_field(self, document_store: OpenSearchDocumentStore):
        document_store.write_documents([Document(id="int", meta={"rating": 4})], refresh=True)

        with pytest.raises(DocumentStoreError, match="Long value passed as String"):
            document_store.write_documents([Document(id="str", meta={"rating": "4"})], refresh=True)

        assert [doc.id for doc in document_store.filter_documents()] == ["int"]

    def test_filters_on_float_field_with_integers(self, document_store: OpenSearchDocumentStore):
        document_store.write_documents([Document(id=str(r), meta={"rating": r}) for r in (4.5, 4, 5)], refresh=True)

        documents = document_store.filter_documents({"field": "meta.rating", "operator": ">", "value": 4})
        assert {doc.id for doc in documents} == {"4.5", "5"}

        filters = {"field": "meta.rating", "operator": "<=", "value": 4}
        assert document_store.delete_by_filter(filters, refresh=True) == 1
        assert {doc.id for doc in document_store.filter_documents()} == {"4.5", "5"}

    def test_update_by_filter_float_in_integer_field(self, document_store: OpenSearchDocumentStore):
        document_store.write_documents([Document(id="4", meta={"rating": 4})], refresh=True)

        filters = {"field": "meta.rating", "operator": "==", "value": 4}
        with pytest.raises(DocumentStoreError, match=r"4\.5 cannot be converted to Long without data loss"):
            document_store.update_by_filter(filters, meta={"rating": 4.5}, refresh=True)

        assert [doc.meta["rating"] for doc in document_store.filter_documents()] == [4]

    def test_write_documents(self, document_store: OpenSearchDocumentStore):
        docs = [Document(id="1")]
        assert document_store.write_documents(docs) == 1
        with pytest.raises(DuplicateDocumentError):
            document_store.write_documents(docs, DuplicatePolicy.FAIL)

    def test_write_documents_readonly(self, document_store_readonly: OpenSearchDocumentStore):
        docs = [Document(id="1")]
        with pytest.raises(DocumentStoreError, match="index_not_found_exception"):
            document_store_readonly.write_documents(docs)

    def test_create_index(self, document_store_readonly: OpenSearchDocumentStore):
        document_store_readonly.create_index()
        assert document_store_readonly._client.indices.exists(index=document_store_readonly._index)

    def test_bm25_retrieval(self, document_store: OpenSearchDocumentStore, test_documents: list[Document]):
        document_store.write_documents(test_documents)
        res = document_store._bm25_retrieval("functional", top_k=3)

        assert len(res) == 3
        assert "functional" in res[0].content
        assert "functional" in res[1].content
        assert "functional" in res[2].content

    def test_bm25_retrieval_pagination(self, document_store: OpenSearchDocumentStore, test_documents: list[Document]):
        """
        Test that handling of pagination works as expected, when the matching documents are > 10.
        """
        document_store.write_documents(test_documents)
        res = document_store._bm25_retrieval("programming", top_k=11)

        assert len(res) == 11
        assert all("programming" in doc.content for doc in res)

    def test_bm25_retrieval_all_terms_must_match(
        self, document_store: OpenSearchDocumentStore, test_documents: list[Document]
    ):
        document_store.write_documents(test_documents)
        res = document_store._bm25_retrieval("functional Haskell", top_k=3, all_terms_must_match=True)

        assert len(res) == 1
        assert "Haskell is a functional programming language" in res[0].content

    def test_bm25_retrieval_all_terms_must_match_false(
        self, document_store: OpenSearchDocumentStore, test_documents: list[Document]
    ):
        document_store.write_documents(test_documents)
        res = document_store._bm25_retrieval("functional Haskell", top_k=10, all_terms_must_match=False)

        assert len(res) == 5
        assert all("functional" in doc.content for doc in res)

    def test_bm25_retrieval_with_fuzziness(
        self, document_store: OpenSearchDocumentStore, test_documents: list[Document]
    ):
        document_store.write_documents(test_documents)

        query_with_typo = "functinal"
        # Query without fuzziness to search for the exact match
        res = document_store._bm25_retrieval(query_with_typo, top_k=3, fuzziness="0")
        # Nothing is found as the query contains a typo
        assert res == []

        # Query with fuzziness with the same query
        res = document_store._bm25_retrieval(query_with_typo, top_k=3, fuzziness="1")
        assert len(res) == 3
        assert "functional" in res[0].content
        assert "functional" in res[1].content
        assert "functional" in res[2].content

    def test_bm25_retrieval_with_fuzziness_overflow(self, document_store: OpenSearchDocumentStore, caplog):
        """
        Test that a long query with fuzziness="AUTO" that exceeds OpenSearch's maxClauseCount
        is automatically retried with fuzziness=0 instead of raising an error.
        """
        # Build an index vocabulary of similar 5-character words. With fuzziness="AUTO",
        # 5-char words get edit distance 1, so each query term fuzzy-matches many similar
        # indexed terms, causing clause expansion beyond the default maxClauseCount (1024).
        # With fuzziness=0, each term produces exactly 1 clause, staying well under the limit.
        words = [f"foo{chr(97 + i)}{chr(97 + j)}" for i in range(20) for j in range(26)]  # 520 words

        chunk_size = 52
        docs = [
            Document(content=" ".join(words[i : i + chunk_size]), id=str(idx))
            for idx, i in enumerate(range(0, len(words), chunk_size))
        ]
        document_store.write_documents(docs)

        # Query with a subset of words. With fuzziness="AUTO", each 5-char term expands
        # to match ~45 similar indexed terms, pushing total clauses well above 1024.
        long_query = " ".join(words[:100])

        # This should not raise: the too_many_clauses error is caught and retried with fuzziness=0
        res = document_store._bm25_retrieval(long_query, top_k=3, fuzziness="AUTO")
        assert isinstance(res, list)
        assert "Retrying with fuzziness=0" in caplog.text

    def test_bm25_retrieval_with_filters(self, document_store: OpenSearchDocumentStore, test_documents: list[Document]):
        document_store.write_documents(test_documents)
        res = document_store._bm25_retrieval(
            "programming",
            top_k=10,
            filters={"field": "language_type", "operator": "==", "value": "functional"},
        )
        assert len(res) == 5
        retrieved_ids = sorted([doc.id for doc in res])
        assert retrieved_ids == ["1", "2", "3", "4", "5"]

    def test_bm25_retrieval_with_custom_query(
        self, document_store: OpenSearchDocumentStore, test_documents: list[Document]
    ):
        document_store.write_documents(test_documents)

        custom_query = {
            "query": {
                "function_score": {
                    "query": {"bool": {"must": {"match": {"content": "$query"}}, "filter": "$filters"}},
                    "field_value_factor": {"field": "likes", "factor": 0.1, "modifier": "log1p", "missing": 0},
                }
            }
        }

        res = document_store._bm25_retrieval(
            "functional",
            top_k=3,
            custom_query=custom_query,
            filters={"field": "language_type", "operator": "==", "value": "functional"},
        )
        assert len(res) == 3
        assert "1" == res[0].id
        assert "2" == res[1].id
        assert "3" == res[2].id

    def test_bm25_retrieval_with_custom_query_empty_filters(
        self, document_store: OpenSearchDocumentStore, test_documents: list[Document]
    ):
        document_store.write_documents(test_documents)

        custom_query = {
            "query": {
                "function_score": {
                    "query": {"bool": {"must": {"match": {"content": "$query"}}, "filter": "$filters"}},
                    "field_value_factor": {"field": "likes", "factor": 0.1, "modifier": "log1p", "missing": 0},
                }
            }
        }

        res = document_store._bm25_retrieval(
            "functional",
            top_k=3,
            custom_query=custom_query,
        )
        assert len(res) == 3
        assert "1" == res[0].id
        assert "2" == res[1].id
        assert "3" == res[2].id

    def test_embedding_retrieval(self, document_store_embedding_dim_4_no_emb_returned: OpenSearchDocumentStore):
        docs = [
            Document(content="Most similar document", embedding=[1.0, 1.0, 1.0, 1.0]),
            Document(content="2nd best document", embedding=[0.8, 0.8, 0.8, 1.0]),
            Document(content="Not very similar document", embedding=[0.0, 0.8, 0.3, 0.9]),
        ]
        document_store_embedding_dim_4_no_emb_returned.write_documents(docs)
        results = document_store_embedding_dim_4_no_emb_returned._embedding_retrieval(
            query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=2, filters={}
        )
        assert len(results) == 2
        assert results[0].content == "Most similar document"
        assert results[1].content == "2nd best document"

    def test_multivector_retrieval(self, opensearch_store):
        store = opensearch_store(multivector_embedding_dim=2, return_embedding=True)
        documents = [
            Document(id="a", multivector_embedding=[[1.0, 0.0], [0.0, 1.0]]),
            Document(id="b", multivector_embedding=[[0.5, 0.0]]),
            Document(id="missing"),
        ]
        store.write_documents(documents)
        result = store._multivector_retrieval([[1.0, 0.0], [0.0, 1.0]])
        assert [doc.id for doc in result] == ["a", "b"]
        assert [doc.score for doc in result] == pytest.approx([4.0, 2.5])
        assert result[0].multivector_embedding == documents[0].multivector_embedding

    def test_embedding_retrieval_with_filters(
        self, document_store_embedding_dim_4_no_emb_returned: OpenSearchDocumentStore
    ):
        docs = [
            Document(content="Most similar document", embedding=[1.0, 1.0, 1.0, 1.0]),
            Document(content="2nd best document", embedding=[0.8, 0.8, 0.8, 1.0]),
            Document(
                content="Not very similar document with meta field",
                embedding=[0.0, 0.8, 0.3, 0.9],
                meta={"meta_field": "custom_value"},
            ),
        ]
        document_store_embedding_dim_4_no_emb_returned.write_documents(docs)

        filters = {"field": "meta_field", "operator": "==", "value": "custom_value"}
        # with top_k=1, the matching document is only found if the filter is applied during the kNN search
        results = document_store_embedding_dim_4_no_emb_returned._embedding_retrieval(
            query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=1, filters=filters
        )
        assert len(results) == 1
        assert results[0].content == "Not very similar document with meta field"

    def test_embedding_retrieval_with_filters_efficient_filtering(
        self, document_store_embedding_dim_4_no_emb_returned_faiss: OpenSearchDocumentStore
    ):
        docs = [
            Document(content="Most similar document", embedding=[1.0, 1.0, 1.0, 1.0]),
            Document(content="2nd best document", embedding=[0.8, 0.8, 0.8, 1.0]),
            Document(
                content="Not very similar document with meta field",
                embedding=[0.0, 0.8, 0.3, 0.9],
                meta={"meta_field": "custom_value"},
            ),
        ]
        document_store_embedding_dim_4_no_emb_returned_faiss.write_documents(docs)

        filters = {"field": "meta_field", "operator": "==", "value": "custom_value"}
        results = document_store_embedding_dim_4_no_emb_returned_faiss._embedding_retrieval(
            query_embedding=[0.1, 0.1, 0.1, 0.1],
            top_k=1,
            filters=filters,
            efficient_filtering=True,
        )
        assert len(results) == 1
        assert results[0].content == "Not very similar document with meta field"

    def test_embedding_retrieval_pagination(
        self, document_store_embedding_dim_4_no_emb_returned: OpenSearchDocumentStore
    ):
        """
        Test that handling of pagination works as expected, when the matching documents are > 10.
        """

        docs = [
            Document(content=f"Document {i}", embedding=[random.random() for _ in range(4)])  # noqa: S311
            for i in range(20)
        ]

        document_store_embedding_dim_4_no_emb_returned.write_documents(docs)
        results = document_store_embedding_dim_4_no_emb_returned._embedding_retrieval(
            query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=11, filters={}
        )
        assert len(results) == 11

    def test_embedding_retrieval_with_custom_query(
        self, document_store_embedding_dim_4_no_emb_returned: OpenSearchDocumentStore
    ):
        docs = [
            Document(content="Most similar document", embedding=[1.0, 1.0, 1.0, 1.0]),
            Document(content="2nd best document", embedding=[0.8, 0.8, 0.8, 1.0]),
            Document(
                content="Not very similar document with meta field",
                embedding=[0.0, 0.8, 0.3, 0.9],
                meta={"meta_field": "custom_value"},
            ),
        ]
        document_store_embedding_dim_4_no_emb_returned.write_documents(docs)

        custom_query = {
            "query": {
                "bool": {"must": [{"knn": {"embedding": {"vector": "$query_embedding", "k": 3}}}], "filter": "$filters"}
            }
        }

        filters = {"field": "meta_field", "operator": "==", "value": "custom_value"}
        results = document_store_embedding_dim_4_no_emb_returned._embedding_retrieval(
            query_embedding=[0.1, 0.1, 0.1, 0.1], top_k=1, filters=filters, custom_query=custom_query
        )
        assert len(results) == 1
        assert results[0].content == "Not very similar document with meta field"

    def test_embedding_retrieval_query_documents_different_embedding_sizes(
        self, document_store_embedding_dim_4_no_emb_returned: OpenSearchDocumentStore
    ):
        """
        Test that the retrieval fails if the query embedding and the documents have different embedding sizes.
        """
        docs = [Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4])]
        document_store_embedding_dim_4_no_emb_returned.write_documents(docs)

        with pytest.raises(RequestError):
            document_store_embedding_dim_4_no_emb_returned._embedding_retrieval(query_embedding=[0.1, 0.1])

    def test_write_documents_different_embedding_sizes_fail(
        self, document_store_embedding_dim_4_no_emb_returned: OpenSearchDocumentStore
    ):
        """
        Test that write_documents fails if the documents have different embedding sizes.
        """
        docs = [
            Document(content="Hello world", embedding=[0.1, 0.2, 0.3, 0.4]),
            Document(content="Hello world", embedding=[0.1, 0.2]),
        ]

        with pytest.raises(DocumentStoreError):
            document_store_embedding_dim_4_no_emb_returned.write_documents(docs)

    @patch("haystack_integrations.document_stores.opensearch.document_store.bulk")
    def test_write_documents_with_badly_formatted_bulk_errors(self, mock_bulk, document_store):
        error = {"some_key": "some_value"}
        mock_bulk.return_value = ([], [error])

        with pytest.raises(DocumentStoreError) as e:
            document_store.write_documents([Document(content="Hello world")])
            e.match(f"{error}")

    @patch("haystack_integrations.document_stores.opensearch.document_store.bulk")
    def test_write_documents_max_chunk_bytes(self, mock_bulk, document_store):
        mock_bulk.return_value = (1, [])
        document_store.write_documents([Document(content="Hello world")])

        assert mock_bulk.call_args.kwargs["max_chunk_bytes"] == DEFAULT_MAX_CHUNK_BYTES

    @pytest.mark.parametrize("return_embedding", [False, True])
    def test_embedding_retrieval_respects_return_embedding(self, opensearch_store, return_embedding):
        store = opensearch_store(embedding_dim=2, multivector_embedding_dim=2, return_embedding=return_embedding)
        document = Document(embedding=[1.0, 0.0], multivector_embedding=[[1.0, 0.0], [0.0, 1.0]])
        store.write_documents([document])

        (result,) = store._embedding_retrieval(query_embedding=[1.0, 0.0])

        assert result.id == document.id
        assert result.embedding == (document.embedding if return_embedding else None)
        assert result.multivector_embedding == (document.multivector_embedding if return_embedding else None)

    def test_embedding_retrieval_but_dont_return_embeddings_for_bm25_retrieval(
        self, document_store_embedding_dim_4_no_emb_returned: OpenSearchDocumentStore
    ):
        docs = [
            Document(content="Most similar document", embedding=[1.0, 1.0, 1.0, 1.0]),
            Document(content="2nd best document", embedding=[0.8, 0.8, 0.8, 1.0]),
            Document(content="Not very similar document", embedding=[0.0, 0.8, 0.3, 0.9]),
        ]
        document_store_embedding_dim_4_no_emb_returned.write_documents(docs)
        results = document_store_embedding_dim_4_no_emb_returned._bm25_retrieval("document", top_k=2)
        assert len(results) == 2
        assert results[0].embedding is None

    def test_filter_documents_no_embedding_returned(
        self, document_store_embedding_dim_4_no_emb_returned: OpenSearchDocumentStore
    ):
        docs = [
            Document(content="Most similar document", embedding=[1.0, 1.0, 1.0, 1.0]),
            Document(content="2nd best document", embedding=[0.8, 0.8, 0.8, 1.0]),
            Document(content="Not very similar document", embedding=[0.0, 0.8, 0.3, 0.9]),
        ]
        document_store_embedding_dim_4_no_emb_returned.write_documents(docs)
        results = document_store_embedding_dim_4_no_emb_returned.filter_documents()

        assert len(results) == 3
        assert results[0].embedding is None
        assert results[1].embedding is None
        assert results[2].embedding is None

    def test_delete_all_documents_index_recreation(self, document_store: OpenSearchDocumentStore):
        # populate the index with some documents
        docs = [Document(id="1", content="A first document"), Document(id="2", content="Second document")]
        document_store.write_documents(docs)

        # capture index structure before deletion
        assert document_store._client is not None
        index_info_before = document_store._client.indices.get(index=document_store._index)
        mappings_before = index_info_before[document_store._index]["mappings"]
        settings_before = index_info_before[document_store._index]["settings"]

        # delete all documents
        document_store.delete_all_documents(recreate_index=True)
        assert document_store.count_documents() == 0

        # verify index structure is preserved
        index_info_after = document_store._client.indices.get(index=document_store._index)
        mappings_after = index_info_after[document_store._index]["mappings"]
        settings_after = index_info_after[document_store._index]["settings"]

        assert mappings_after == mappings_before, "delete_all_documents should preserve index mappings"

        settings_after["index"].pop("uuid", None)
        settings_after["index"].pop("creation_date", None)
        settings_before["index"].pop("uuid", None)
        settings_before["index"].pop("creation_date", None)
        assert settings_after == settings_before, "delete_all_documents should preserve index settings"

        new_doc = Document(id="4", content="New document after delete all")
        document_store.write_documents([new_doc])
        assert document_store.count_documents() == 1

        results = document_store.filter_documents()
        assert len(results) == 1
        assert results[0].content == "New document after delete all"

    def test_get_metadata_field_unique_values_pagination_beyond_total(self, document_store: OpenSearchDocumentStore):
        """
        Edge case not covered by the shared GetMetadataFieldUniqueValuesTest mixin's pagination test:
        requesting a page starting beyond the total count must return an empty page with the correct total.
        """
        docs = [
            Document(content="Doc 1", meta={"category": "A"}),
            Document(content="Doc 2", meta={"category": "B"}),
            Document(content="Doc 3", meta={"category": "C"}),
        ]
        document_store.write_documents(docs)

        unique_values_beyond, total_beyond = document_store.get_metadata_field_unique_values(
            metadata_field="meta.category", search_term=None, from_=10, size=10
        )
        assert len(unique_values_beyond) == 0
        assert total_beyond == 3

    def test_get_metadata_field_unique_values_distinct_types(self, document_store: OpenSearchDocumentStore):
        """
        Override: the base mixin test stores int, float, str and bool under the *same* metadata field
        name and expects all four back as distinct values. OpenSearch's dynamic field mapping fixes a
        field's type from the first document written to it, so that scenario raises a
        mapper_parsing_exception here instead.

        This adapts the same intent - int, float, str and bool must come back as distinct, unmangled
        types via get_metadata_field_unique_values() - using one field per type instead of one shared
        field, which is what OpenSearch can actually support.
        """
        docs = [
            Document(content="Doc 1", meta={"priority_int": 1}),
            Document(content="Doc 2", meta={"priority_str": "1"}),
            Document(content="Doc 3", meta={"priority_float": 1.0}),
            Document(content="Doc 4", meta={"priority_bool": True}),
        ]
        document_store.write_documents(docs)

        int_values, int_count = document_store.get_metadata_field_unique_values(metadata_field="priority_int")
        str_values, str_count = document_store.get_metadata_field_unique_values(metadata_field="priority_str")
        float_values, float_count = document_store.get_metadata_field_unique_values(metadata_field="priority_float")
        bool_values, bool_count = document_store.get_metadata_field_unique_values(metadata_field="priority_bool")

        assert (int_count, str_count, float_count, bool_count) == (1, 1, 1, 1)
        assert int_values == [1] and type(int_values[0]) is int
        assert str_values == ["1"] and type(str_values[0]) is str
        assert float_values == [1.0] and type(float_values[0]) is float
        assert bool_values == [True] and type(bool_values[0]) is bool

    def test_write_with_routing(self, document_store: OpenSearchDocumentStore):
        """Test writing documents with routing metadata"""
        docs = [
            Document(id="1", content="User A doc", meta={"_routing": "user_a", "category": "test"}),
            Document(id="2", content="User B doc", meta={"_routing": "user_b"}),
            Document(id="3", content="No routing"),
        ]

        written = document_store.write_documents(docs)
        assert written == 3
        assert document_store.count_documents() == 3

        # Verify _routing not stored in metadata
        retrieved = document_store.filter_documents()
        retrieved_by_id = {doc.id: doc for doc in retrieved}

        # Check _routing is not stored for any document
        for doc in retrieved:
            assert "_routing" not in doc.meta

        assert retrieved_by_id["1"].meta["category"] == "test"

        assert retrieved_by_id["2"].meta == {}

        assert retrieved_by_id["3"].meta == {}

    def test_delete_with_routing(self, document_store: OpenSearchDocumentStore):
        """Test deleting documents with routing"""
        docs = [
            Document(id="1", content="Doc 1", meta={"_routing": "user_a"}),
            Document(id="2", content="Doc 2", meta={"_routing": "user_b"}),
            Document(id="3", content="Doc 3"),
        ]
        document_store.write_documents(docs)

        routing_map = {"1": "user_a", "2": "user_b"}
        document_store.delete_documents(["1", "2"], routing=routing_map)

        assert document_store.count_documents() == 1

    def test_metadata_search_fuzzy_mode(self, document_store: OpenSearchDocumentStore):
        """Test metadata search in fuzzy mode."""
        docs = [
            Document(content="Python programming", meta={"category": "Python", "status": "active", "priority": 1}),
            Document(content="Java programming", meta={"category": "Java", "status": "active", "priority": 2}),
            Document(content="Python scripting", meta={"category": "Python", "status": "inactive", "priority": 3}),
            Document(
                content="JavaScript development", meta={"category": "JavaScript", "status": "active", "priority": 1}
            ),
        ]
        document_store.write_documents(docs, refresh=True)

        # Search for "Python" in category field
        result = document_store._metadata_search(
            query="Python",
            fields=["category"],
            mode="fuzzy",
            top_k=10,
        )

        assert isinstance(result, list)
        assert len(result) >= 2  # At least 2 documents with category "Python"
        assert all(isinstance(row, dict) for row in result)
        assert all("category" in row for row in result)
        # Verify all results contain "Python" in category (fuzzy match might include variations)
        categories = [row.get("category", "").lower() for row in result]
        assert any("python" in cat for cat in categories)

    def test_metadata_search_strict_mode(self, document_store: OpenSearchDocumentStore):
        """Test metadata search in strict mode."""
        docs = [
            Document(content="Python programming", meta={"category": "Python", "status": "active", "priority": 1}),
            Document(content="Java programming", meta={"category": "Java", "status": "active", "priority": 2}),
            Document(content="Python scripting", meta={"category": "Python", "status": "inactive", "priority": 3}),
        ]
        document_store.write_documents(docs, refresh=True)

        # Search for "Python" in category field with strict mode
        result = document_store._metadata_search(
            query="Python",
            fields=["category"],
            mode="strict",
            top_k=10,
        )

        assert isinstance(result, list)
        assert len(result) == 1  # At least 1 document with category "Python" due to metadat deduplication
        assert all(isinstance(row, dict) for row in result)
        assert all("category" in row for row in result)

    def test_metadata_search_multiple_fields(self, document_store: OpenSearchDocumentStore):
        """Test metadata search across multiple fields."""
        docs = [
            Document(content="Doc 1", meta={"category": "Python", "status": "active", "priority": 1}),
            Document(content="Doc 2", meta={"category": "Java", "status": "active", "priority": 2}),
            Document(content="Doc 3", meta={"category": "Python", "status": "inactive", "priority": 3}),
        ]
        document_store.write_documents(docs, refresh=True)

        # Search for "active" across both category and status fields
        result = document_store._metadata_search(
            query="active",
            fields=["category", "status"],
            mode="fuzzy",
            top_k=10,
        )

        assert isinstance(result, list)
        assert len(result) > 0
        assert all(isinstance(row, dict) for row in result)
        # Results should only contain the specified fields
        for row in result:
            assert all(key in ["category", "status"] for key in row.keys())

    def test_metadata_search_comma_separated_query(self, document_store: OpenSearchDocumentStore):
        """Test metadata search with comma-separated query parts."""
        docs = [
            Document(content="Doc 1", meta={"category": "Python", "status": "active", "priority": 1}),
            Document(content="Doc 2", meta={"category": "Java", "status": "active", "priority": 2}),
            Document(content="Doc 3", meta={"category": "Python", "status": "inactive", "priority": 3}),
        ]
        document_store.write_documents(docs, refresh=True)

        # Search for "Python, active" - should match documents with both
        result = document_store._metadata_search(
            query="Python, active",
            fields=["category", "status"],
            mode="fuzzy",
            top_k=10,
        )

        assert isinstance(result, list)
        assert len(result) > 0
        assert all(isinstance(row, dict) for row in result)

    def test_metadata_search_top_k(self, document_store: OpenSearchDocumentStore):
        """Test metadata search respects top_k parameter."""
        docs = [Document(content=f"Doc {i}", meta={"category": "Python", "index": i}) for i in range(15)]
        document_store.write_documents(docs, refresh=True)

        # Request top 5 results
        result = document_store._metadata_search(
            query="Python",
            fields=["category"],
            mode="fuzzy",
            top_k=5,
        )

        assert isinstance(result, list)
        assert len(result) <= 5

    def test_metadata_search_with_filters(self, document_store: OpenSearchDocumentStore):
        """Test metadata search with additional filters."""
        docs = [
            Document(content="Doc 1", meta={"category": "Python", "status": "active", "priority": 1}),
            Document(content="Doc 2", meta={"category": "Python", "status": "inactive", "priority": 2}),
            Document(content="Doc 3", meta={"category": "Java", "status": "active", "priority": 1}),
        ]
        document_store.write_documents(docs, refresh=True)

        # Search with filter for priority == 1
        filters = {"field": "priority", "operator": "==", "value": 1}
        result = document_store._metadata_search(
            query="Python",
            fields=["category"],
            mode="fuzzy",
            top_k=10,
            filters=filters,
        )

        assert isinstance(result, list)
        # Should only return documents with priority == 1
        assert len(result) >= 1

    def test_metadata_search_empty_fields(self, document_store: OpenSearchDocumentStore):
        """Test metadata search with empty fields list returns empty result."""
        docs = [
            Document(content="Doc 1", meta={"category": "Python"}),
        ]
        document_store.write_documents(docs, refresh=True)

        result = document_store._metadata_search(
            query="Python",
            fields=[],
            mode="fuzzy",
            top_k=10,
        )

        assert isinstance(result, list)
        assert len(result) == 0

    def test_metadata_search_deduplication(self, document_store: OpenSearchDocumentStore):
        """Test that metadata search deduplicates results."""
        docs = [
            Document(content="Doc 1", meta={"category": "Python", "status": "active"}),
            Document(content="Doc 2", meta={"category": "Python", "status": "active"}),
        ]
        document_store.write_documents(docs, refresh=True)

        result = document_store._metadata_search(
            query="Python",
            fields=["category", "status"],
            mode="fuzzy",
            top_k=10,
        )

        assert isinstance(result, list)
        # Check for deduplication - same metadata should appear only once
        seen = []
        for row in result:
            row_tuple = tuple(sorted(row.items()))
            assert row_tuple not in seen, "Duplicate metadata found"
            seen.append(row_tuple)

    def test_query_sql(self, document_store: OpenSearchDocumentStore):
        docs = [
            Document(content="Python programming", meta={"category": "A", "status": "active", "priority": 1}),
            Document(content="Java programming", meta={"category": "B", "status": "active", "priority": 2}),
            Document(content="Python scripting", meta={"category": "A", "status": "inactive", "priority": 3}),
            Document(content="JavaScript development", meta={"category": "C", "status": "active", "priority": 1}),
        ]
        document_store.write_documents(docs, refresh=True)

        # SQL query returns raw JSON response from OpenSearch SQL API
        sql_query = (
            f"SELECT content, category, status, priority FROM {document_store._index} "  # noqa: S608
            f"WHERE category = 'A' ORDER BY priority"
        )
        result = document_store._query_sql(sql_query)

        # Verify raw JSON response structure
        assert isinstance(result, dict)
        assert "schema" in result
        assert "datarows" in result
        assert "size" in result
        assert "status" in result
        assert [entry["name"] for entry in result["schema"]] == ["content", "category", "status", "priority"]
        assert len(result["datarows"]) == 2  # Two documents with category A

        categories = [row[1] for row in result["datarows"]]
        assert all(category == "A" for category in categories)

        # error handling for invalid SQL query
        invalid_query = "SELECT * FROM non_existent_index"
        with pytest.raises(DocumentStoreError, match="Failed to execute SQL query"):
            document_store._query_sql(invalid_query)

    def test_explicit_nested_fields_filter(self, document_store_nested: OpenSearchDocumentStore):
        """Filtering on explicitly declared nested fields returns correct documents."""
        docs = [
            Document(
                content="doc about bgb 1a",
                meta={"refs": [{"law": "bgb", "section": "1", "paragraph": "a"}], "status": "active"},
            ),
            Document(
                content="doc about bgb 2",
                meta={"refs": [{"law": "bgb", "section": "2"}], "status": "active"},
            ),
            Document(
                content="doc about stgb",
                meta={"refs": [{"law": "stgb", "section": "1"}], "status": "active"},
            ),
        ]
        document_store_nested.write_documents(docs)

        # Filter for refs.law == bgb
        results = document_store_nested.filter_documents(
            filters={"field": "meta.refs.law", "operator": "==", "value": "bgb"}
        )
        assert len(results) == 2
        assert all("bgb" in str(doc.meta["refs"]) for doc in results)

    def test_explicit_nested_fields_combined_filter(self, document_store_nested: OpenSearchDocumentStore):
        """AND filter across sub-fields of the same nested path matches within the same array element."""
        docs = [
            Document(
                content="bgb section 1",
                meta={"refs": [{"law": "bgb", "section": "1"}, {"law": "stgb", "section": "2"}]},
            ),
            Document(
                content="bgb section 2",
                meta={"refs": [{"law": "bgb", "section": "2"}]},
            ),
            Document(
                content="stgb section 1",
                meta={"refs": [{"law": "stgb", "section": "1"}]},
            ),
        ]
        document_store_nested.write_documents(docs)

        # Filter: refs.law == bgb AND refs.section == 1 (must match within same nested object)
        results = document_store_nested.filter_documents(
            filters={
                "operator": "AND",
                "conditions": [
                    {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                    {"field": "meta.refs.section", "operator": "==", "value": "1"},
                ],
            }
        )
        assert len(results) == 1
        assert results[0].content == "bgb section 1"

    def test_explicit_nested_fields_mixed_nested_and_flat(self, document_store_nested: OpenSearchDocumentStore):
        """Filtering on both nested and flat fields works correctly."""
        docs = [
            Document(content="d1", meta={"refs": [{"law": "bgb"}], "status": "active"}),
            Document(content="d2", meta={"refs": [{"law": "bgb"}], "status": "inactive"}),
            Document(content="d3", meta={"refs": [{"law": "stgb"}], "status": "active"}),
        ]
        document_store_nested.write_documents(docs)

        results = document_store_nested.filter_documents(
            filters={
                "operator": "AND",
                "conditions": [
                    {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                    {"field": "meta.status", "operator": "==", "value": "active"},
                ],
            }
        )
        assert len(results) == 1
        assert results[0].content == "d1"

    def test_wildcard_nested_fields_auto_detection(self, document_store_wildcard_nested: OpenSearchDocumentStore):
        """With nested_fields=['*'], writing docs with list[dict] metadata auto-detects and maps nested fields."""
        assert document_store_wildcard_nested._resolved_nested_fields == set()

        docs = [
            Document(content="d1", meta={"refs": [{"law": "bgb", "section": "1"}], "status": "active"}),
            Document(content="d2", meta={"refs": [{"law": "stgb"}], "tags": [{"name": "important"}]}),
        ]
        document_store_wildcard_nested.write_documents(docs)

        # After writing, nested fields should be detected
        assert "refs" in document_store_wildcard_nested._resolved_nested_fields
        assert "tags" in document_store_wildcard_nested._resolved_nested_fields
        assert "status" not in document_store_wildcard_nested._resolved_nested_fields

    def test_wildcard_nested_fields_filter(self, document_store_wildcard_nested: OpenSearchDocumentStore):
        """With wildcard auto-detection, nested filtering works correctly."""
        docs = [
            Document(content="bgb section 1", meta={"refs": [{"law": "bgb", "section": "1"}]}),
            Document(content="bgb section 2", meta={"refs": [{"law": "bgb", "section": "2"}]}),
            Document(content="stgb section 1", meta={"refs": [{"law": "stgb", "section": "1"}]}),
        ]
        document_store_wildcard_nested.write_documents(docs)

        # Nested AND filter on refs.law + refs.section
        results = document_store_wildcard_nested.filter_documents(
            filters={
                "operator": "AND",
                "conditions": [
                    {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                    {"field": "meta.refs.section", "operator": "==", "value": "1"},
                ],
            }
        )
        assert len(results) == 1
        assert results[0].content == "bgb section 1"

    def test_wildcard_nested_fields_incremental_detection(
        self, document_store_wildcard_nested: OpenSearchDocumentStore
    ):
        """A second write batch discovers new nested fields not seen in the first batch."""
        # First batch: only refs
        document_store_wildcard_nested.write_documents([Document(content="d1", meta={"refs": [{"law": "bgb"}]})])
        assert "refs" in document_store_wildcard_nested._resolved_nested_fields
        assert "tags" not in document_store_wildcard_nested._resolved_nested_fields

        # Second batch: introduces tags
        document_store_wildcard_nested.write_documents([Document(content="d2", meta={"tags": [{"name": "sale"}]})])
        assert "tags" in document_store_wildcard_nested._resolved_nested_fields

        # Both nested fields are now filterable
        results = document_store_wildcard_nested.filter_documents(
            filters={"field": "meta.refs.law", "operator": "==", "value": "bgb"}
        )
        assert len(results) == 1
        assert results[0].content == "d1"

        results = document_store_wildcard_nested.filter_documents(
            filters={"field": "meta.tags.name", "operator": "==", "value": "sale"}
        )
        assert len(results) == 1
        assert results[0].content == "d2"

    def test_nested_fields_or_filter(self, document_store_nested: OpenSearchDocumentStore):
        """OR filter on nested sub-fields works correctly."""
        docs = [
            Document(content="bgb doc", meta={"refs": [{"law": "bgb"}]}),
            Document(content="stgb doc", meta={"refs": [{"law": "stgb"}]}),
            Document(content="other doc", meta={"refs": [{"law": "zpo"}]}),
        ]
        document_store_nested.write_documents(docs)

        results = document_store_nested.filter_documents(
            filters={
                "operator": "OR",
                "conditions": [
                    {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                    {"field": "meta.refs.law", "operator": "==", "value": "stgb"},
                ],
            }
        )
        assert len(results) == 2
        contents = sorted([r.content for r in results])
        assert contents == ["bgb doc", "stgb doc"]

    def test_nested_fields_not_filter(self, document_store_nested: OpenSearchDocumentStore):
        """NOT filter on nested sub-fields excludes matching documents."""
        docs = [
            Document(
                content="bgb section 1",
                meta={"refs": [{"law": "bgb", "section": "1"}]},
            ),
            Document(
                content="bgb section 2",
                meta={"refs": [{"law": "bgb", "section": "2"}]},
            ),
            Document(
                content="stgb section 1",
                meta={"refs": [{"law": "stgb", "section": "1"}]},
            ),
        ]
        document_store_nested.write_documents(docs)

        # NOT (refs.law == bgb AND refs.section == 1) — only the first doc has both in the same nested object
        results = document_store_nested.filter_documents(
            filters={
                "operator": "NOT",
                "conditions": [
                    {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                    {"field": "meta.refs.section", "operator": "==", "value": "1"},
                ],
            }
        )
        assert len(results) == 2
        contents = sorted([r.content for r in results])
        assert contents == ["bgb section 2", "stgb section 1"]

    def test_nested_fields_different_paths_filter(self, document_store_nested: OpenSearchDocumentStore):
        """AND filter across different nested paths works correctly."""
        docs = [
            Document(
                content="both",
                meta={"refs": [{"law": "bgb"}], "tags": [{"name": "important"}]},
            ),
            Document(
                content="refs only",
                meta={"refs": [{"law": "bgb"}], "tags": [{"name": "unimportant"}]},
            ),
            Document(
                content="tags only",
                meta={"refs": [{"law": "stgb"}], "tags": [{"name": "important"}]},
            ),
        ]
        document_store_nested.write_documents(docs)

        results = document_store_nested.filter_documents(
            filters={
                "operator": "AND",
                "conditions": [
                    {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                    {"field": "meta.tags.name", "operator": "==", "value": "important"},
                ],
            }
        )
        assert len(results) == 1
        assert results[0].content == "both"

    def test_document_store_with_alias(self, document_store: OpenSearchDocumentStore):
        """Initializing the document store with an alias instead of a concrete index name must not raise KeyError."""
        alias_name = f"alias_for_{document_store._index}"
        client = document_store._client
        client.indices.put_alias(index=document_store._index, name=alias_name)
        try:
            alias_store = OpenSearchDocumentStore(
                hosts=["https://localhost:9200"],
                http_auth=("admin", "SecureHaystack!2026"),
                verify_certs=False,
                index=alias_name,
                embedding_dim=768,
            )
            alias_store._ensure_initialized()

            docs = [Document(content="doc via alias")]
            assert alias_store.write_documents(docs) == 1
            results = alias_store.filter_documents()
            assert len(results) == 1
            assert results[0].content == "doc via alias"
        finally:
            client.indices.delete_alias(index=document_store._index, name=alias_name)

    def test_delete_all_documents_with_alias(self, document_store: OpenSearchDocumentStore):
        """delete_all_documents(recreate_index=True) raises DocumentStoreError when self._index is an alias."""
        alias_name = f"alias_del_{document_store._index}"
        client = document_store._client
        client.indices.put_alias(index=document_store._index, name=alias_name)
        try:
            alias_store = OpenSearchDocumentStore(
                hosts=["https://localhost:9200"],
                http_auth=("admin", "SecureHaystack!2026"),
                verify_certs=False,
                index=alias_name,
                embedding_dim=768,
            )
            alias_store._ensure_initialized()

            with pytest.raises(DocumentStoreError, match="is an alias"):
                alias_store.delete_all_documents(recreate_index=True)
        finally:
            client.indices.delete_alias(index=document_store._index, name=alias_name)

    def test_delete_all_documents_no_recreate_with_alias(self, document_store: OpenSearchDocumentStore):
        """delete_all_documents(recreate_index=False) removes all documents when self._index is an alias."""
        alias_name = f"alias_del_norecr_{document_store._index}"
        client = document_store._client
        client.indices.put_alias(index=document_store._index, name=alias_name)
        try:
            alias_store = OpenSearchDocumentStore(
                hosts=["https://localhost:9200"],
                http_auth=("admin", "SecureHaystack!2026"),
                verify_certs=False,
                index=alias_name,
                embedding_dim=768,
            )
            alias_store._ensure_initialized()
            alias_store.write_documents([Document(content="a"), Document(content="b")])
            assert alias_store.count_documents() == 2

            alias_store.delete_all_documents(recreate_index=False)

            assert alias_store.count_documents() == 0
            assert alias_store.write_documents([Document(content="after delete")]) == 1
        finally:
            client.indices.delete_alias(index=document_store._index, name=alias_name)

    def test_count_unique_metadata_by_filter_with_alias(self, document_store: OpenSearchDocumentStore):
        """count_unique_metadata_by_filter reads the mapping via alias without KeyError."""
        alias_name = f"alias_cnt_{document_store._index}"
        client = document_store._client
        client.indices.put_alias(index=document_store._index, name=alias_name)
        try:
            alias_store = OpenSearchDocumentStore(
                hosts=["https://localhost:9200"],
                http_auth=("admin", "SecureHaystack!2026"),
                verify_certs=False,
                index=alias_name,
                embedding_dim=768,
            )
            alias_store._ensure_initialized()
            alias_store.write_documents(
                [
                    Document(content="a", meta={"category": "X"}),
                    Document(content="b", meta={"category": "X"}),
                    Document(content="c", meta={"category": "Y"}),
                ]
            )

            result = alias_store.count_unique_metadata_by_filter(
                filters={"field": "meta.category", "operator": "in", "value": ["X", "Y"]},
                metadata_fields=["category"],
            )
            assert result == {"category": 2}
        finally:
            client.indices.delete_alias(index=document_store._index, name=alias_name)

    def test_get_metadata_fields_info_with_alias(self, opensearch_store):
        """get_metadata_fields_info reads the mapping via alias without KeyError."""
        document_store = opensearch_store(multivector_embedding_dim=2)
        alias_name = f"alias_mfi_{document_store._index}"
        client = document_store._client
        client.indices.put_alias(index=document_store._index, name=alias_name)
        try:
            alias_store = OpenSearchDocumentStore(
                hosts=["https://localhost:9200"],
                http_auth=("admin", "SecureHaystack!2026"),
                verify_certs=False,
                index=alias_name,
                embedding_dim=768,
            )
            alias_store._ensure_initialized()
            alias_store.write_documents([Document(content="doc", meta={"category": "A", "count": 1})])

            fields_info = alias_store.get_metadata_fields_info()
            assert "multivector_embedding" not in fields_info
            assert "category" in fields_info
            assert fields_info["category"]["type"] == "keyword"
            assert "count" in fields_info
        finally:
            client.indices.delete_alias(index=document_store._index, name=alias_name)

    @pytest.mark.parametrize(
        "filters, expected_prices",
        [
            pytest.param(
                {
                    "operator": "AND",
                    "conditions": [
                        {"field": "meta.price", "operator": ">", "value": 5},
                        {"field": "meta.price", "operator": ">", "value": 1},
                    ],
                },
                [6],
                id="and_same_operator",
            ),
            pytest.param(
                {
                    "operator": "AND",
                    "conditions": [
                        {"field": "meta.price", "operator": "<", "value": 3},
                        {"field": "meta.price", "operator": "<=", "value": 5},
                    ],
                },
                [0, 1, 2],
                id="and_same_side",
            ),
            pytest.param(
                {
                    "operator": "NOT",
                    "conditions": [
                        {"field": "meta.price", "operator": "<=", "value": 1},
                        {"field": "meta.price", "operator": "<=", "value": 5},
                    ],
                },
                [2, 3, 4, 5, 6],
                id="not_same_operator",
            ),
        ],
    )
    def test_filter_documents_same_field_ranges_keep_every_bound(
        self, document_store: OpenSearchDocumentStore, filters, expected_prices
    ):
        document_store.write_documents([Document(content=f"doc {price}", meta={"price": price}) for price in range(7)])

        result = document_store.filter_documents(filters=filters)

        assert sorted(doc.meta["price"] for doc in result) == expected_prices

    @pytest.mark.parametrize(
        ("operator", "value", "expected"),
        [
            ("==", "A Foo Document", ["A Foo Document"]),
            ("!=", "A Foo Document", ["Another Bar Text", "Document about Foo, a guide"]),
            ("in", ["A Foo Document", "missing text"], ["A Foo Document"]),
            ("not in", ["A Foo Document"], ["Another Bar Text", "Document about Foo, a guide"]),
            ("in", [], []),
            ("not in", [], ["A Foo Document", "Another Bar Text", "Document about Foo, a guide"]),
            # Documented limitation: a phrase inside a longer content also matches
            ("==", "Foo Document", ["A Foo Document"]),
        ],
        ids=["eq", "ne", "in", "not_in", "in_empty", "not_in_empty", "eq_partial_phrase"],
    )
    def test_filter_documents_on_multi_word_content(
        self, document_store: OpenSearchDocumentStore, operator, value, expected
    ):
        # `content` is an analyzed text field, so a term query would never match a value of more than one word.
        # The last document has the same words as "A Foo Document" in another order, so it must not match it.
        document_store.write_documents(
            [
                Document(content="A Foo Document"),
                Document(content="Another Bar Text"),
                Document(content="Document about Foo, a guide"),
            ]
        )

        result = document_store.filter_documents(filters={"field": "content", "operator": operator, "value": value})

        assert sorted(doc.content for doc in result) == expected

    def test_delete_by_filter_content_in_empty_list_deletes_nothing(self, document_store: OpenSearchDocumentStore):
        document_store.write_documents([Document(content="A Foo Document"), Document(content="Another Bar Text")])

        deleted = document_store.delete_by_filter(
            filters={"field": "content", "operator": "in", "value": []}, refresh=True
        )

        assert deleted == 0
        assert document_store.count_documents() == 2

    def test_filter_documents_same_field_date_ranges_keep_every_bound(self, document_store: OpenSearchDocumentStore):
        # the shape FilterPolicy.MERGE produces from init filters and runtime filters on the same field
        document_store.write_documents(
            [
                Document(content="march", meta={"date": "2021-03-01"}),
                Document(content="september", meta={"date": "2021-09-01"}),
            ]
        )
        filters = {
            "operator": "AND",
            "conditions": [
                {"field": "meta.date", "operator": ">=", "value": "2021-06-01"},
                {"field": "meta.date", "operator": ">=", "value": "2021-01-01"},
            ],
        }

        result = document_store.filter_documents(filters=filters)

        assert [doc.meta["date"] for doc in result] == ["2021-09-01"]

    @pytest.mark.parametrize("key", ["file-name", "x = 1; ctx.op = 'delete'; //"])
    def test_update_by_filter_treats_meta_keys_as_data(self, document_store: OpenSearchDocumentStore, key: str):
        # Keys that aren't valid Painless identifiers must neither break the update script nor be executed by it.
        docs = [
            Document(content="a", meta={"tenant": "t1"}),
            Document(content="b", meta={"tenant": "t1"}),
            Document(content="c", meta={"tenant": "t2"}),
        ]
        document_store.write_documents(docs)

        updated = document_store.update_by_filter(
            filters={"field": "meta.tenant", "operator": "==", "value": "t1"}, meta={key: "v"}, refresh=True
        )

        assert updated == 2
        assert document_store.count_documents() == 3
        result = document_store.filter_documents(filters={"field": "meta.tenant", "operator": "==", "value": "t1"})
        assert [doc.meta[key] for doc in result] == ["v", "v"]
