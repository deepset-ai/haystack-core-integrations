# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import base64
import importlib.metadata
import logging
import os
from collections.abc import Generator
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import weaviate
from dateutil import parser
from haystack.dataclasses.byte_stream import ByteStream
from haystack.dataclasses.document import Document
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types.policy import DuplicatePolicy
from haystack.testing.document_store import (
    CountDocumentsByFilterTest,
    CountUniqueMetadataByFilterTest,
    DocumentStoreBaseExtendedTests,
    GetMetadataFieldMinMaxTest,
    GetMetadataFieldsInfoTest,
    GetMetadataFieldUniqueValuesTest,
    create_filterable_docs,
)
from haystack.utils.auth import Secret
from haystack.utils.filters import document_matches_filter
from numpy import array as np_array
from numpy import array_equal as np_array_equal
from numpy import float32 as np_float32
from weaviate.classes.query import TargetVectors
from weaviate.collections.classes.data import DataObject
from weaviate.config import AdditionalConfig, ConnectionConfig, Proxies, Timeout
from weaviate.connect import ConnectionParams, ProtocolParams
from weaviate.embedded import (
    DEFAULT_BINARY_PATH,
    DEFAULT_GRPC_PORT,
    DEFAULT_PERSISTENCE_DATA_PATH,
    DEFAULT_PORT,
    EmbeddedOptions,
)

from haystack_integrations.document_stores.weaviate.auth import AuthApiKey
from haystack_integrations.document_stores.weaviate.document_store import (
    DOCUMENT_COLLECTION_PROPERTIES,
    WeaviateDocumentStore,
    _integration_header_value,
)


@pytest.mark.parametrize("embedding", [None, [1.0, 0.0]])
@pytest.mark.parametrize("multivector", [None, [[1.0, 0.0], [0.0, 1.0]]])
def test_document_vector_mapping(embedding, multivector):
    store = WeaviateDocumentStore()
    doc = Document(id="1", content="test", embedding=embedding, multivector_embedding=multivector)
    original = doc.to_dict()
    vectors = store._document_vectors(doc)
    expected = {}
    if embedding is not None:
        expected["default"] = embedding
    if multivector is not None:
        expected["multi_vector"] = multivector
    assert vectors == (expected or None)
    properties = store._to_data_object(doc)
    assert "embedding" not in properties
    assert "multivector_embedding" not in properties
    assert store._to_document(DataObject(properties=properties, vector=vectors)) == doc
    assert doc.to_dict() == original


@pytest.mark.parametrize("hybrid", [False, True])
def test_multivector_query_error_propagates(hybrid):
    store = WeaviateDocumentStore()
    store._collection = MagicMock()
    query = store._collection.query
    method = query.hybrid if hybrid else query.near_vector
    method.side_effect = weaviate.exceptions.WeaviateQueryError("failure", "gRPC")
    with pytest.raises(weaviate.exceptions.WeaviateQueryError, match="failure"):
        if hybrid:
            store._hybrid_retrieval("text", query_multivector_embedding=[[1.0]])
        else:
            store._multivector_embedding_retrieval([[1.0]])


@pytest.mark.parametrize("weights", [None, {"default": 0.2, "multi_vector": 0.8}])
def test_combined_hybrid_vectors(weights):
    vector, target = WeaviateDocumentStore._prepare_hybrid_vectors([1.0], [[0.0]], weights)
    assert vector == {"default": [1.0], "multi_vector": [[0.0]]}
    assert target == TargetVectors.relative_score(weights or {"default": 0.5, "multi_vector": 0.5})


@pytest.mark.parametrize("weights", [{}, {"wrong": 1.0}])
def test_invalid_combined_hybrid_weights(weights):
    with pytest.raises(ValueError, match="vector_weights"):
        WeaviateDocumentStore._prepare_hybrid_vectors([1.0], [[0.0]], weights)


@pytest.mark.integration
@pytest.mark.parametrize("policy", [DuplicatePolicy.OVERWRITE, DuplicatePolicy.FAIL])
def test_multivector_write_roundtrip(multivector_document_store, policy):
    store = multivector_document_store
    docs = [
        Document(
            id="both", content="both vectors", embedding=[1.0, 0.0], multivector_embedding=[[1.0, 0.0], [0.0, 1.0]]
        ),
        Document(id="multi", content="token vectors", multivector_embedding=[[0.0, 1.0]]),
        Document(id="dense", content="dense vector", embedding=[1.0, 0.0]),
    ]
    assert store.write_documents(docs, policy=policy) == 3
    assert sorted(store.filter_documents(), key=lambda doc: doc.id) == sorted(docs, key=lambda doc: doc.id)
    if policy == DuplicatePolicy.OVERWRITE:
        changed = replace(docs[0], multivector_embedding=[[0.0, 1.0]])
        store.write_documents([changed], policy=policy)
        assert store.filter_documents({"field": "content", "operator": "==", "value": "both vectors"}) == [changed]


@patch("haystack_integrations.document_stores.weaviate.document_store.weaviate.WeaviateClient")
def test_init_is_lazy(_mock_client):
    WeaviateDocumentStore()
    _mock_client.assert_not_called()


def test_client_raises_without_auth_for_cloud_url():
    ds = WeaviateDocumentStore(url="something.weaviate.cloud")
    with pytest.raises(ValueError, match="Auth credentials are required"):
        ds.client  # noqa: B018


@pytest.mark.asyncio
async def test_async_client_raises_without_auth_for_cloud_url():
    ds = WeaviateDocumentStore(url="something.weaviate.cloud")
    with pytest.raises(ValueError, match="Auth credentials are required"):
        await ds.async_client


@patch("haystack_integrations.document_stores.weaviate.document_store.weaviate.connect_to_weaviate_cloud")
def test_client_connects_to_weaviate_cloud(mock_connect, monkeypatch):
    monkeypatch.setenv("WEAVIATE_API_KEY", "my_api_key")
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    mock_connect.return_value = mock_client

    ds = WeaviateDocumentStore(
        url="rAnD0m.something.weaviate.cloud",
        auth_client_secret=AuthApiKey(),
        additional_headers={"X-HuggingFace-Api-Key": "k"},
    )
    assert ds.client is mock_client

    mock_connect.assert_called_once()
    _args, kwargs = mock_connect.call_args
    assert kwargs["headers"] == {
        "X-HuggingFace-Api-Key": "k",
        "X-Weaviate-Client-Integration": _integration_header_value(),
    }


@pytest.mark.asyncio
@patch("haystack_integrations.document_stores.weaviate.document_store.weaviate.use_async_with_weaviate_cloud")
async def test_async_client_connects_to_weaviate_cloud(mock_connect, monkeypatch):
    monkeypatch.setenv("WEAVIATE_API_KEY", "my_api_key")
    mock_client = MagicMock()

    async def connect() -> None:
        return None

    async def exists(_name: str) -> bool:
        return True

    mock_client.connect = connect
    mock_client.collections.exists = exists
    mock_connect.return_value = mock_client

    ds = WeaviateDocumentStore(
        url="rAnD0m.something.weaviate.cloud",
        auth_client_secret=AuthApiKey(),
        additional_headers={"X-HuggingFace-Api-Key": "k"},
    )
    assert await ds.async_client is mock_client

    mock_connect.assert_called_once()
    _args, kwargs = mock_connect.call_args
    assert kwargs["headers"] == {
        "X-HuggingFace-Api-Key": "k",
        "X-Weaviate-Client-Integration": _integration_header_value(),
    }


@patch("haystack_integrations.document_stores.weaviate.document_store.weaviate.WeaviateClient")
def test_client_sends_integration_header(mock_weaviate_client_class):
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    mock_weaviate_client_class.return_value = mock_client

    ds = WeaviateDocumentStore(url="http://localhost:8080")
    ds.client  # noqa: B018

    headers = mock_weaviate_client_class.call_args.kwargs["additional_headers"]
    assert headers["X-Weaviate-Client-Integration"].startswith("haystack-python/")


@pytest.mark.asyncio
@patch("haystack_integrations.document_stores.weaviate.document_store.weaviate.WeaviateAsyncClient")
async def test_async_client_sends_integration_header(mock_weaviate_async_client_class):
    mock_client = MagicMock()

    async def connect() -> None:
        return None

    async def exists(_name: str) -> bool:
        return True

    mock_client.connect = connect
    mock_client.collections.exists = exists
    mock_weaviate_async_client_class.return_value = mock_client

    ds = WeaviateDocumentStore(url="http://localhost:8080")
    await ds.async_client

    headers = mock_weaviate_async_client_class.call_args.kwargs["additional_headers"]
    assert headers["X-Weaviate-Client-Integration"].startswith("haystack-python/")


@pytest.mark.parametrize("header_name", ["X-Weaviate-Client-Integration", "x-weaviate-client-integration"])
@patch("haystack_integrations.document_stores.weaviate.document_store.weaviate.WeaviateClient")
def test_user_supplied_integration_header_wins(mock_weaviate_client_class, header_name):
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    mock_weaviate_client_class.return_value = mock_client

    ds = WeaviateDocumentStore(url="http://localhost:8080", additional_headers={header_name: "custom/1.0"})
    ds.client  # noqa: B018

    headers = mock_weaviate_client_class.call_args.kwargs["additional_headers"]
    assert headers == {header_name: "custom/1.0"}


def test_integration_header_value_falls_back_to_unknown_version(monkeypatch):
    def raise_package_not_found(_package_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError

    monkeypatch.setattr(importlib.metadata, "version", raise_package_not_found)

    assert _integration_header_value() == "haystack-python/unknown"


def test_integration_header_is_not_serialized():
    assert WeaviateDocumentStore().to_dict()["init_parameters"]["additional_headers"] is None

    ds = WeaviateDocumentStore(additional_headers={"X-HuggingFace-Api-Key": "k"})
    assert ds.to_dict()["init_parameters"]["additional_headers"] == {"X-HuggingFace-Api-Key": "k"}


@patch("haystack_integrations.document_stores.weaviate.document_store.weaviate.WeaviateClient")
def test_client_grpc_host_defaults_to_url_host(mock_weaviate_client_class):
    """Without `grpc_host` the connection params must stay exactly the ones `ConnectionParams.from_url`
    builds, so existing deployments keep pointing gRPC at the host parsed from `url`."""
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    mock_weaviate_client_class.return_value = mock_client

    ds = WeaviateDocumentStore(url="https://weaviate.example.com", grpc_port=50052, grpc_secure=True)
    assert ds.client is mock_client

    _args, kwargs = mock_weaviate_client_class.call_args
    assert kwargs["connection_params"] == ConnectionParams.from_url(
        url="https://weaviate.example.com", grpc_port=50052, grpc_secure=True
    )


@patch("haystack_integrations.document_stores.weaviate.document_store.weaviate.WeaviateClient")
def test_client_uses_separate_grpc_host(mock_weaviate_client_class):
    """A Weaviate deployment can publish REST and gRPC on different hosts, typically behind an ingress
    that terminates TLS for both on port 443. `ConnectionParams` rejects that shape unless the gRPC host
    differs from the REST one, so `grpc_host` is the only way to express it."""
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    mock_weaviate_client_class.return_value = mock_client

    ds = WeaviateDocumentStore(
        url="https://weaviate.example.com",
        grpc_host="weaviate.grpc.example.com",
        grpc_port=443,
        grpc_secure=True,
    )
    assert ds.client is mock_client

    _args, kwargs = mock_weaviate_client_class.call_args
    connection_params = kwargs["connection_params"]
    assert connection_params.http == ProtocolParams(host="weaviate.example.com", port=443, secure=True)
    assert connection_params.grpc == ProtocolParams(host="weaviate.grpc.example.com", port=443, secure=True)


@pytest.mark.asyncio
@patch("haystack_integrations.document_stores.weaviate.document_store.weaviate.WeaviateAsyncClient")
async def test_async_client_grpc_host_defaults_to_url_host(mock_weaviate_async_client_class):
    mock_client = MagicMock()
    mock_client.connect = AsyncMock()
    mock_client.collections.exists = AsyncMock(return_value=True)
    mock_weaviate_async_client_class.return_value = mock_client

    ds = WeaviateDocumentStore(url="https://weaviate.example.com", grpc_port=50052, grpc_secure=True)
    assert await ds.async_client is mock_client

    _args, kwargs = mock_weaviate_async_client_class.call_args
    assert kwargs["connection_params"] == ConnectionParams.from_url(
        url="https://weaviate.example.com", grpc_port=50052, grpc_secure=True
    )


@pytest.mark.asyncio
@patch("haystack_integrations.document_stores.weaviate.document_store.weaviate.WeaviateAsyncClient")
async def test_async_client_uses_separate_grpc_host(mock_weaviate_async_client_class):
    mock_client = MagicMock()
    mock_client.connect = AsyncMock()
    mock_client.collections.exists = AsyncMock(return_value=True)
    mock_weaviate_async_client_class.return_value = mock_client

    ds = WeaviateDocumentStore(
        url="https://weaviate.example.com",
        grpc_host="weaviate.grpc.example.com",
        grpc_port=443,
        grpc_secure=True,
    )
    assert await ds.async_client is mock_client

    _args, kwargs = mock_weaviate_async_client_class.call_args
    connection_params = kwargs["connection_params"]
    assert connection_params.http == ProtocolParams(host="weaviate.example.com", port=443, secure=True)
    assert connection_params.grpc == ProtocolParams(host="weaviate.grpc.example.com", port=443, secure=True)


@pytest.mark.parametrize("grpc_secure", [False, True])
@pytest.mark.parametrize(
    "url",
    ["http://localhost:8080", "http://weaviate.example.com", "https://weaviate.example.com", "https://h.example:9443"],
)
def test_connection_params_with_grpc_host_derives_http_params_like_from_url(url, grpc_secure):
    """`grpc_host` cannot go through `ConnectionParams.from_url`, so the HTTP side is derived by hand.
    That derivation must keep matching `from_url` and leave the gRPC port alone."""
    expected = ConnectionParams.from_url(url=url, grpc_port=50051, grpc_secure=grpc_secure)

    connection_params = WeaviateDocumentStore(
        url=url,
        grpc_host="weaviate.grpc.example.com",
        grpc_port=50051,
        grpc_secure=grpc_secure,
    )._connection_params()

    assert connection_params.http == expected.http
    assert connection_params.grpc == ProtocolParams(host="weaviate.grpc.example.com", port=50051, secure=grpc_secure)


def test_grpc_secure_is_not_inherited_from_the_url_scheme():
    """`from_url` upgrades the gRPC channel to TLS for an `https` url because both protocols then share
    a host. A separate `grpc_host` is a separate endpoint that terminates TLS on its own, so there
    `grpc_secure` is taken at face value, because otherwise an https REST ingress in front of a
    plaintext internal gRPC service could not be configured at all."""
    url = "https://weaviate.example.com"

    inherited = WeaviateDocumentStore(url=url, grpc_secure=False)._connection_params()
    assert inherited.grpc.secure is True

    independent = WeaviateDocumentStore(url=url, grpc_host="weaviate-grpc.internal", grpc_secure=False)
    connection_params = independent._connection_params()
    assert connection_params.http.secure is True
    assert connection_params.grpc == ProtocolParams(host="weaviate-grpc.internal", port=50051, secure=False)


def test_connection_params_ignore_grpc_host_when_it_cannot_apply():
    """`grpc_host` only means something next to a `url`, and an empty value means unset just as it does
    for `url` itself. Without a `url` the client falls back to `embedded_options`, so there are no
    connection params at all."""
    assert WeaviateDocumentStore(grpc_host="weaviate.grpc.example.com")._connection_params() is None

    expected = ConnectionParams.from_url(url="http://localhost:8080", grpc_port=50051)
    assert WeaviateDocumentStore(url="http://localhost:8080", grpc_host="")._connection_params() == expected


@pytest.mark.parametrize(
    ("url", "warns"),
    [
        (None, True),
        ("https://rAnD0mD1g1t5.something.weaviate.cloud", True),
        ("https://my-cluster.weaviate.network", True),
        ("https://weaviate.example.com", False),
    ],
)
def test_init_warns_when_grpc_host_is_ignored(caplog, url, warns):
    with caplog.at_level(logging.WARNING):
        WeaviateDocumentStore(url=url, grpc_host="weaviate.grpc.example.com")
    assert ("`grpc_host` is ignored" in caplog.text) is warns


@pytest.mark.parametrize(
    ("url", "error"),
    [("weaviate.example.com", "Unsupported scheme"), ("http://", "Could not parse a host")],
)
def test_connection_params_with_grpc_host_rejects_unusable_url(url, error):
    ds = WeaviateDocumentStore(url=url, grpc_host="weaviate.grpc.example.com")
    with pytest.raises(ValueError, match=error):
        ds._connection_params()


def test_to_data_object_with_sparse_embedding_logs_warning(caplog):
    doc = Document(content="test doc")
    doc_dict = doc.to_dict()
    doc_dict["sparse_embedding"] = {"indices": [0, 1], "values": [0.1, 0.2]}
    with patch.object(Document, "to_dict", return_value=doc_dict), caplog.at_level(logging.WARNING):
        data = WeaviateDocumentStore._to_data_object(doc)
    assert "sparse_embedding" not in data
    assert "sparse_embedding" in caplog.text


def test_embedding_retrieval_raises_when_distance_and_certainty_both_set():
    ds = WeaviateDocumentStore()
    with pytest.raises(ValueError, match="Can't use 'distance' and 'certainty'"):
        ds._embedding_retrieval(query_embedding=[0.1], distance=0.5, certainty=0.5)


def test_handle_failed_objects_raises_document_store_error():
    failed_obj = MagicMock()
    failed_obj.object_.properties = {"_original_id": "doc-1"}
    failed_obj.message = "boom"
    with pytest.raises(DocumentStoreError, match=r"doc-1.*boom"):
        WeaviateDocumentStore._handle_failed_objects([failed_obj])


def test_to_document_handles_vector_variants():
    data_no_vec = DataObject(properties={"_original_id": "1", "content": "x", "score": None}, vector=None)
    assert WeaviateDocumentStore._to_document(data_no_vec).embedding is None

    data_list_vec = DataObject(properties={"_original_id": "2", "content": "y", "score": None}, vector=[0.1, 0.2])
    assert WeaviateDocumentStore._to_document(data_list_vec).embedding == [0.1, 0.2]


@pytest.mark.parametrize(
    ("date", "expected"),
    [
        (parser.isoparse("2024-03-10T10:00:00+05:00"), "2024-03-10T10:00:00+05:00"),
        (parser.isoparse("9999-12-31T23:59:59-05:00"), "9999-12-31T23:59:59-05:00"),
        (parser.isoparse("2024-03-10T10:00:00Z"), "2024-03-10T10:00:00Z"),
        (parser.isoparse("2024-03-10T10:00:00.25Z"), "2024-03-10T10:00:00.250000Z"),
        # The Weaviate client returns this datetime without a timezone for dates in year 0
        (parser.isoparse("0001-01-01T00:00:00"), "0001-01-01T00:00:00Z"),
    ],
)
def test_to_document_formats_dates(date, expected):
    data = DataObject(properties={"_original_id": "1", "when": date}, vector=None)
    assert WeaviateDocumentStore._to_document(data).meta["when"] == expected


def test_delete_by_filter_wraps_errors():
    ds = WeaviateDocumentStore()
    collection = MagicMock()
    ds._collection = collection
    filters = {"field": "meta.x", "operator": "==", "value": 1}

    collection.data.delete_many.side_effect = weaviate.exceptions.WeaviateQueryError("bad", "GRPC")
    with pytest.raises(DocumentStoreError, match="bad"):
        ds.delete_by_filter(filters)

    collection.data.delete_many.side_effect = RuntimeError("boom")
    with pytest.raises(DocumentStoreError, match="boom"):
        ds.delete_by_filter(filters)


def test_update_by_filter_wraps_errors():
    ds = WeaviateDocumentStore()
    collection = MagicMock()
    ds._collection = collection
    filters = {"field": "meta.x", "operator": "==", "value": 1}

    with pytest.raises(ValueError, match="Meta must be a dictionary"):
        ds.update_by_filter(filters, meta="not-a-dict")  # type: ignore[arg-type]

    obj = MagicMock(uuid="u", properties={"_original_id": "doc-1"}, vector=None)
    collection.config.get.return_value.properties = [MagicMock(name="content")]
    collection.query.fetch_objects.return_value = MagicMock(objects=[obj])
    collection.data.replace.side_effect = RuntimeError("replace failed")
    with pytest.raises(DocumentStoreError, match="doc-1"):
        ds.update_by_filter(filters, {"category": "new"})


@pytest.mark.asyncio
async def test_write_documents_async_with_skip_and_fail_policies():
    ds = WeaviateDocumentStore()
    collection = MagicMock()
    collection.data.exists = AsyncMock(return_value=True)
    dup_error = weaviate.exceptions.UnexpectedStatusCodeError.__new__(weaviate.exceptions.UnexpectedStatusCodeError)
    collection.data.insert = AsyncMock(side_effect=dup_error)

    async def _get_collection():
        return collection

    with patch.object(
        WeaviateDocumentStore, "async_collection", new_callable=lambda: property(lambda _self: _get_collection())
    ):
        doc = Document(content="x")

        assert await ds.write_documents_async([doc], policy=DuplicatePolicy.SKIP) == 0
        collection.data.insert.assert_not_called()

        collection.data.exists = AsyncMock(return_value=False)
        with pytest.raises(DuplicateDocumentError, match=doc.id):
            await ds.write_documents_async([doc], policy=DuplicatePolicy.FAIL)

        with pytest.raises(ValueError, match="Expected a Document"):
            await ds.write_documents_async(["not-a-doc"], policy=DuplicatePolicy.FAIL)  # type: ignore[list-item]


def test_close():
    document_store = WeaviateDocumentStore()
    mock_client = MagicMock()
    document_store._client = mock_client
    document_store._collection = MagicMock()

    document_store.close()

    mock_client.close.assert_called_once()
    assert document_store._client is None
    assert document_store._collection is None

    document_store.close()
    mock_client.close.assert_called_once()


def test_close_is_exception_safe():
    document_store = WeaviateDocumentStore()
    mock_client = MagicMock()
    mock_client.close.side_effect = RuntimeError("boom")
    document_store._client = mock_client
    document_store._collection = MagicMock()

    document_store.close()

    assert document_store._client is None
    assert document_store._collection is None


class TestWeaviateDocumentStoreSerde:
    """Unit tests that need no running Weaviate: serialization and document conversion."""

    @patch("haystack_integrations.document_stores.weaviate.document_store.weaviate.WeaviateClient")
    def test_connection(self, mock_weaviate_client_class, monkeypatch):
        mock_client = MagicMock()
        mock_client.collections.exists.return_value = False
        mock_weaviate_client_class.return_value = mock_client
        monkeypatch.setenv("WEAVIATE_API_KEY", "my_api_key")
        ds = WeaviateDocumentStore(
            collection_settings={"class": "My_collection"},
            auth_client_secret=AuthApiKey(),
            additional_headers={"X-HuggingFace-Api-Key": "MY_HUGGINGFACE_KEY"},
            embedded_options=EmbeddedOptions(
                persistence_data_path=DEFAULT_PERSISTENCE_DATA_PATH,
                binary_path=DEFAULT_BINARY_PATH,
                version="1.23.7",
                hostname="127.0.0.1",
            ),
            additional_config=AdditionalConfig(
                proxies={"http": "http://proxy:1234"}, trust_env=False, timeout=(10, 60)
            ),
        )

        # Trigger the actual database connection by accessing the `client` property so we
        # can assert the setup was good
        ds.client  # noqa: B018

        # Verify client is created with correct parameters
        mock_weaviate_client_class.assert_called_once_with(
            auth_client_secret=AuthApiKey().resolve_value(),
            connection_params=None,
            additional_headers={
                "X-HuggingFace-Api-Key": "MY_HUGGINGFACE_KEY",
                "X-Weaviate-Client-Integration": _integration_header_value(),
            },
            embedded_options=EmbeddedOptions(
                persistence_data_path=DEFAULT_PERSISTENCE_DATA_PATH,
                binary_path=DEFAULT_BINARY_PATH,
                version="1.23.7",
                hostname="127.0.0.1",
            ),
            skip_init_checks=False,
            additional_config=AdditionalConfig(
                proxies={"http": "http://proxy:1234"}, trust_env=False, timeout=(10, 60)
            ),
        )

        # Verify collection is created
        mock_client.collections.exists.assert_called_once_with("My_collection")
        mock_client.collections.create_from_dict.assert_called_once_with(
            {"class": "My_collection", "properties": DOCUMENT_COLLECTION_PROPERTIES, "vectorizer": "none"}
        )

    @pytest.mark.asyncio
    @patch("haystack_integrations.document_stores.weaviate.document_store.weaviate.WeaviateAsyncClient")
    async def test_connection_async(self, mock_weaviate_async_client_class):
        mock_client = MagicMock()
        mock_client.connect = AsyncMock()
        mock_client.collections.exists = AsyncMock(return_value=False)
        mock_client.collections.create_from_dict = AsyncMock()
        mock_weaviate_async_client_class.return_value = mock_client
        ds = WeaviateDocumentStore(url="http://localhost:8080", collection_settings={"class": "My_collection"})

        await ds.async_client

        mock_client.collections.exists.assert_awaited_once_with("My_collection")
        mock_client.collections.create_from_dict.assert_awaited_once_with(
            {"class": "My_collection", "properties": DOCUMENT_COLLECTION_PROPERTIES, "vectorizer": "none"}
        )

    @pytest.mark.parametrize(
        "vector_settings",
        [
            {"vectorizer": "text2vec-openai"},
            {"vectorIndexType": "flat"},
            {"vectorIndexConfig": {"distance": "dot"}},
            {"vectorConfig": {"default": {"vectorizer": {"none": {}}, "vectorIndexType": "hnsw"}}},
        ],
    )
    def test_settings_for_new_collection_keeps_explicit_vector_settings(self, vector_settings):
        document_store = WeaviateDocumentStore(collection_settings={"class": "My_collection", **vector_settings})
        assert document_store._settings_for_new_collection() == {
            "class": "My_collection",
            "properties": DOCUMENT_COLLECTION_PROPERTIES,
            **vector_settings,
        }

    @patch("haystack_integrations.document_stores.weaviate.document_store.weaviate")
    def test_to_dict(self, _mock_weaviate, monkeypatch):
        monkeypatch.setenv("WEAVIATE_API_KEY", "my_api_key")
        document_store = WeaviateDocumentStore(
            url="http://localhost:8080",
            auth_client_secret=AuthApiKey(),
            additional_headers={"X-HuggingFace-Api-Key": "MY_HUGGINGFACE_KEY"},
            embedded_options=EmbeddedOptions(
                persistence_data_path=DEFAULT_PERSISTENCE_DATA_PATH,
                binary_path=DEFAULT_BINARY_PATH,
                version="1.23.0",
                hostname="127.0.0.1",
            ),
            additional_config=AdditionalConfig(
                connection=ConnectionConfig(),
                timeout=(30, 90),
                trust_env=False,
                proxies={"http": "http://proxy:1234"},
            ),
        )
        assert document_store.to_dict() == {
            "type": "haystack_integrations.document_stores.weaviate.document_store.WeaviateDocumentStore",
            "init_parameters": {
                "url": "http://localhost:8080",
                "grpc_host": None,
                "grpc_port": 50051,
                "grpc_secure": False,
                "collection_settings": {
                    "class": "Default",
                    "invertedIndexConfig": {"indexNullState": True},
                    "properties": [
                        {"name": "_original_id", "dataType": ["text"]},
                        {"name": "content", "dataType": ["text"]},
                        {"name": "blob_data", "dataType": ["blob"]},
                        {"name": "blob_mime_type", "dataType": ["text"]},
                        {"name": "score", "dataType": ["number"]},
                    ],
                },
                "auth_client_secret": {
                    "type": "api_key",
                    "init_parameters": {
                        "api_key": {"env_vars": ["WEAVIATE_API_KEY"], "strict": True, "type": "env_var"}
                    },
                },
                "additional_headers": {"X-HuggingFace-Api-Key": "MY_HUGGINGFACE_KEY"},
                "embedded_options": {
                    "persistence_data_path": DEFAULT_PERSISTENCE_DATA_PATH,
                    "binary_path": DEFAULT_BINARY_PATH,
                    "version": "1.23.0",
                    "port": DEFAULT_PORT,
                    "hostname": "127.0.0.1",
                    "additional_env_vars": None,
                    "grpc_port": DEFAULT_GRPC_PORT,
                },
                "additional_config": {
                    "connection": {
                        "session_pool_connections": 20,
                        "session_pool_maxsize": 100,
                        "session_pool_max_retries": 3,
                        "session_pool_timeout": 5,
                    },
                    "grpc_config": None,
                    "proxies": {"http": "http://proxy:1234", "https": None, "grpc": None},
                    "timeout": [30, 90],
                    "trust_env": False,
                },
            },
        }

    @patch("haystack_integrations.document_stores.weaviate.document_store.weaviate")
    def test_to_dict_and_from_dict_preserves_grpc_settings(self, _mock_weaviate):
        """`grpc_host`/`grpc_port`/`grpc_secure` configure the gRPC connection and must
        survive a to_dict/from_dict round-trip; otherwise a reloaded store
        silently falls back to the default gRPC host/port/security."""
        document_store = WeaviateDocumentStore(
            url="http://localhost:8080",
            grpc_host="weaviate.grpc.example.com",
            grpc_port=50052,
            grpc_secure=True,
        )

        serialized = document_store.to_dict()
        assert serialized["init_parameters"]["grpc_host"] == "weaviate.grpc.example.com"
        assert serialized["init_parameters"]["grpc_port"] == 50052
        assert serialized["init_parameters"]["grpc_secure"] is True

        restored = WeaviateDocumentStore.from_dict(serialized)
        assert restored._grpc_host == "weaviate.grpc.example.com"
        assert restored._grpc_port == 50052
        assert restored._grpc_secure is True

    @patch("haystack_integrations.document_stores.weaviate.document_store.weaviate")
    def test_from_dict(self, _mock_weaviate, monkeypatch):
        monkeypatch.setenv("WEAVIATE_API_KEY", "my_api_key")
        document_store = WeaviateDocumentStore.from_dict(
            {
                "type": "haystack_integrations.document_stores.weaviate.document_store.WeaviateDocumentStore",
                "init_parameters": {
                    "url": "http://localhost:8080",
                    "collection_settings": None,
                    "auth_client_secret": {
                        "type": "api_key",
                        "init_parameters": {
                            "api_key": {"env_vars": ["WEAVIATE_API_KEY"], "strict": True, "type": "env_var"}
                        },
                    },
                    "additional_headers": {"X-HuggingFace-Api-Key": "MY_HUGGINGFACE_KEY"},
                    "embedded_options": {
                        "persistence_data_path": DEFAULT_PERSISTENCE_DATA_PATH,
                        "binary_path": DEFAULT_BINARY_PATH,
                        "version": "1.23.0",
                        "port": DEFAULT_PORT,
                        "hostname": "127.0.0.1",
                        "additional_env_vars": None,
                        "grpc_port": DEFAULT_GRPC_PORT,
                    },
                    "additional_config": {
                        "connection": {
                            "session_pool_connections": 20,
                            "session_pool_maxsize": 20,
                            "session_pool_timeout": 5,
                        },
                        "proxies": {"http": "http://proxy:1234"},
                        "timeout": [10, 60],
                        "trust_env": False,
                    },
                },
            }
        )

        assert document_store._url == "http://localhost:8080"
        assert document_store._collection_settings == {
            "class": "Default",
            "invertedIndexConfig": {"indexNullState": True},
            "properties": [
                {"name": "_original_id", "dataType": ["text"]},
                {"name": "content", "dataType": ["text"]},
                {"name": "blob_data", "dataType": ["blob"]},
                {"name": "blob_mime_type", "dataType": ["text"]},
                {"name": "score", "dataType": ["number"]},
            ],
        }
        assert document_store._auth_client_secret == AuthApiKey()
        assert document_store._additional_config.timeout == Timeout(query=10, insert=60)
        assert document_store._additional_config.proxies == Proxies(http="http://proxy:1234", https=None, grpc=None)
        assert not document_store._additional_config.trust_env
        assert document_store._additional_headers == {"X-HuggingFace-Api-Key": "MY_HUGGINGFACE_KEY"}
        assert document_store._embedded_options.persistence_data_path == DEFAULT_PERSISTENCE_DATA_PATH
        assert document_store._embedded_options.binary_path == DEFAULT_BINARY_PATH
        assert document_store._embedded_options.version == "1.23.0"
        assert document_store._embedded_options.port == DEFAULT_PORT
        assert document_store._embedded_options.hostname == "127.0.0.1"
        assert document_store._embedded_options.additional_env_vars is None
        assert document_store._embedded_options.grpc_port == DEFAULT_GRPC_PORT
        assert document_store._additional_config.connection.session_pool_connections == 20
        assert document_store._additional_config.connection.session_pool_maxsize == 20
        assert document_store._additional_config.connection.session_pool_timeout == 5

    def test_to_data_object(self, test_files_path):
        doc = Document(content="test doc")
        data = WeaviateDocumentStore._to_data_object(doc)
        assert data == {
            "_original_id": doc.id,
            "content": doc.content,
            "score": None,
        }

        image = ByteStream.from_file_path(test_files_path / "robot1.jpg", mime_type="image/jpeg")
        doc = Document(
            content="test doc",
            blob=image,
            embedding=[1, 2, 3],
            meta={"key": "value"},
        )
        data = WeaviateDocumentStore._to_data_object(doc)
        assert data == {
            "_original_id": doc.id,
            "content": doc.content,
            "blob_data": base64.b64encode(image.data).decode(),
            "blob_mime_type": "image/jpeg",
            "score": None,
            "key": "value",
        }

    def test_to_document(self, test_files_path):
        image = ByteStream.from_file_path(test_files_path / "robot1.jpg", mime_type="image/jpeg")
        data = DataObject(
            properties={
                "_original_id": "123",
                "content": "some content",
                "blob_data": base64.b64encode(image.data).decode(),
                "blob_mime_type": "image/jpeg",
                "score": None,
                "key": "value",
            },
            vector={"default": [1, 2, 3]},
        )

        doc = WeaviateDocumentStore._to_document(data)
        assert doc.id == "123"
        assert doc.content == "some content"
        assert doc.blob == image
        assert doc.embedding == [1, 2, 3]
        assert doc.score is None
        assert doc.meta == {"key": "value"}

    def test_schema_class_name_conversion_preserves_pascal_case(self):
        collection_settings = {"class": "CaseDocument"}
        doc_score = WeaviateDocumentStore(
            url="http://localhost:8080",
            collection_settings=collection_settings,
        )
        assert doc_score._collection_settings["class"] == "CaseDocument"

        collection_settings = {"class": "lower_case_name"}
        doc_score = WeaviateDocumentStore(
            url="http://localhost:8080",
            collection_settings=collection_settings,
        )
        assert doc_score._collection_settings["class"] == "Lower_case_name"


@pytest.mark.integration
class TestWeaviateDocumentStore(
    DocumentStoreBaseExtendedTests,
    CountDocumentsByFilterTest,
    CountUniqueMetadataByFilterTest,
    GetMetadataFieldsInfoTest,
    GetMetadataFieldMinMaxTest,
    GetMetadataFieldUniqueValuesTest,
):
    @pytest.fixture
    def document_store(self, request) -> Generator[WeaviateDocumentStore, None, None]:
        # Use a different index for each test so we can run them in parallel
        collection_settings = {
            "class": f"{request.node.name}",
            "invertedIndexConfig": {"indexNullState": True},
            "properties": [
                *DOCUMENT_COLLECTION_PROPERTIES,
                {"name": "number", "dataType": ["int"]},
                {"name": "date", "dataType": ["date"]},
                {"name": "category", "dataType": ["text"]},
                {"name": "status", "dataType": ["text"]},
            ],
        }
        store = WeaviateDocumentStore(
            url="http://localhost:8080",
            collection_settings=collection_settings,
        )
        yield store
        store.client.collections.delete(collection_settings["class"])
        store.close()

    @pytest.fixture
    def filterable_docs(self) -> list[Document]:
        """
        This fixture has been copied from haystack/testing/document_store.py and modified to
        use a different date format.
        Weaviate forces RFC 3339 date strings.
        The original fixture uses ISO 8601 date strings.
        """
        documents = create_filterable_docs()
        for i in range(len(documents)):
            if date := documents[i].meta.get("date"):
                documents[i].meta["date"] = f"{date}Z"
        return documents

    def assert_documents_are_equal(self, received: list[Document], expected: list[Document]):
        assert len(received) == len(expected)
        received = sorted(received, key=lambda doc: doc.id)
        expected = sorted(expected, key=lambda doc: doc.id)
        for received_doc, expected_doc in zip(received, expected, strict=True):
            received_doc_dict = received_doc.to_dict(flatten=False)
            expected_doc_dict = expected_doc.to_dict(flatten=False)

            # Weaviate stores embeddings with lower precision floats so we handle that here.
            assert np_array_equal(
                np_array(received_doc_dict.pop("embedding", None), dtype=np_float32),
                np_array(expected_doc_dict.pop("embedding", None), dtype=np_float32),
                equal_nan=True,
            )

            received_meta = received_doc_dict.pop("meta", None)
            expected_meta = expected_doc_dict.pop("meta", None)

            assert received_doc_dict == expected_doc_dict

            # If a meta field is not set in a saved document, it will be None when retrieved
            # from Weaviate so we need to handle that.
            meta_keys = set(received_meta.keys()).union(set(expected_meta.keys()))
            for key in meta_keys:
                assert received_meta.get(key) == expected_meta.get(key)

    def test_close_and_reopen(self, document_store: WeaviateDocumentStore) -> None:
        # Initialise client and collection
        assert document_store.client is not None
        assert document_store.collection is not None

        document_store.close()

        assert document_store._client is None
        assert document_store._collection is None

        # Initialise client and collection, then test it stills works after reopening
        assert document_store.client is not None
        assert document_store.collection is not None

        assert document_store.count_documents() == 0

    def test_separate_grpc_host(self, request):
        # `localhost` and `127.0.0.1` are different host strings for the same container, which is enough to
        # exercise the `grpc_host` path; writes and filters go over gRPC, so they prove the channel works.
        collection_settings = {"class": request.node.name, "invertedIndexConfig": {"indexNullState": True}}
        store = WeaviateDocumentStore(
            url="http://localhost:8080", grpc_host="127.0.0.1", collection_settings=collection_settings
        )
        try:
            assert store._connection_params().grpc.host == "127.0.0.1"
            assert store.write_documents([Document(content="hello grpc")]) == 1
            assert [doc.content for doc in store.filter_documents()] == ["hello grpc"]
        finally:
            store.client.collections.delete(collection_settings["class"])
            store.close()

    def test_write_documents(self, document_store):
        """
        Test write_documents() with default policy overwrites existing documents.
        """
        doc = Document(content="test doc")
        assert document_store.write_documents([doc]) == 1
        assert document_store.count_documents() == 1

        doc = replace(doc, content="test doc 2")
        assert document_store.write_documents([doc]) == 1
        assert document_store.count_documents() == 1

    def test_write_documents_with_blob_data(self, document_store, test_files_path):
        image = ByteStream.from_file_path(test_files_path / "robot1.jpg", mime_type="image/jpeg")
        doc = Document(content="test doc", blob=image)
        assert document_store.write_documents([doc]) == 1

    def test_filter_documents_with_blob_data(self, document_store, test_files_path):
        image = ByteStream.from_file_path(test_files_path / "robot1.jpg", mime_type="image/jpeg")
        doc = Document(content="test doc", blob=image)
        assert document_store.write_documents([doc]) == 1

        docs = document_store.filter_documents()

        assert len(docs) == 1
        assert docs[0].blob == image

    def test_comparison_greater_than_with_iso_date(self, document_store, filterable_docs):
        """
        This test has been copied from haystack/testing/document_store.py and modified to
        use a different date format.
        Same reason as the filterable_docs fixture.
        Weaviate forces RFC 3339 date strings and the filterable_docs use ISO 8601 date strings.
        """
        document_store.write_documents(filterable_docs)
        result = document_store.filter_documents(
            {"field": "meta.date", "operator": ">", "value": "1972-12-11T19:54:58"}
        )
        self.assert_documents_are_equal(
            result,
            [
                d
                for d in filterable_docs
                if d.meta.get("date") is not None
                and parser.isoparse(d.meta["date"]) > parser.isoparse("1972-12-11T19:54:58Z")
            ],
        )

    def test_comparison_greater_than_equal_with_iso_date(self, document_store, filterable_docs):
        """
        This test has been copied from haystack/testing/document_store.py and modified to
        use a different date format.
        Same reason as the filterable_docs fixture.
        Weaviate forces RFC 3339 date strings and the filterable_docs use ISO 8601 date strings.
        """
        document_store.write_documents(filterable_docs)
        result = document_store.filter_documents(
            {"field": "meta.date", "operator": ">=", "value": "1969-07-21T20:17:40"}
        )
        self.assert_documents_are_equal(
            result,
            [
                d
                for d in filterable_docs
                if d.meta.get("date") is not None
                and parser.isoparse(d.meta["date"]) >= parser.isoparse("1969-07-21T20:17:40Z")
            ],
        )

    def test_dates_with_timezone_offsets(self, document_store):
        docs = [
            Document(content="A", meta={"date": "2024-03-10T10:00:00+05:00"}),  # 05:00 UTC
            Document(content="B", meta={"date": "2024-03-10T07:00:00Z"}),
        ]
        document_store.write_documents(docs)
        self.assert_documents_are_equal(document_store.filter_documents(), docs)

        # Not parametrized: the fixture names the collection after the test, and brackets aren't valid there
        for operator, expected in [(">", docs[1:]), (">=", docs), ("<", []), ("<=", docs[:1]), ("==", docs[:1])]:
            filters = {"field": "meta.date", "operator": operator, "value": "2024-03-10T10:00:00+05:00"}
            self.assert_documents_are_equal(document_store.filter_documents(filters), expected)

    def test_dates_can_be_written_back(self, document_store):
        docs = [
            Document(content="fraction", meta={"date": "2024-03-10T10:00:00.250000-03:30"}),
            Document(content="year 0", meta={"date": "0000-01-01T00:00:00Z"}),
        ]
        document_store.write_documents(docs)
        read = document_store.filter_documents()
        assert {d.content: d.meta["date"] for d in read} == {
            "fraction": "2024-03-10T10:00:00.250000-03:30",
            "year 0": "0001-01-01T00:00:00Z",
        }

        document_store.write_documents(read, policy=DuplicatePolicy.OVERWRITE)
        self.assert_documents_are_equal(document_store.filter_documents(), read)

    def test_comparison_less_than_with_iso_date(self, document_store, filterable_docs):
        """
        This test has been copied from haystack/testing/document_store.py and modified to
        use a different date format.
        Same reason as the filterable_docs fixture.
        Weaviate forces RFC 3339 date strings and the filterable_docs use ISO 8601 date strings.
        """
        document_store.write_documents(filterable_docs)
        result = document_store.filter_documents(
            {"field": "meta.date", "operator": "<", "value": "1969-07-21T20:17:40"}
        )
        self.assert_documents_are_equal(
            result,
            [
                d
                for d in filterable_docs
                if d.meta.get("date") is not None
                and parser.isoparse(d.meta["date"]) < parser.isoparse("1969-07-21T20:17:40Z")
            ],
        )

    def test_comparison_less_than_equal_with_iso_date(self, document_store, filterable_docs):
        """
        This test has been copied from haystack/testing/document_store.py and modified to
        use a different date format.
        Same reason as the filterable_docs fixture.
        Weaviate forces RFC 3339 date strings and the filterable_docs use ISO 8601 date strings.
        """
        document_store.write_documents(filterable_docs)
        result = document_store.filter_documents(
            {"field": "meta.date", "operator": "<=", "value": "1969-07-21T20:17:40"}
        )
        self.assert_documents_are_equal(
            result,
            [
                d
                for d in filterable_docs
                if d.meta.get("date") is not None
                and parser.isoparse(d.meta["date"]) <= parser.isoparse("1969-07-21T20:17:40Z")
            ],
        )

    def test_nested_not_operator(self, document_store, filterable_docs):
        """NOT(NOT(x)) must select the same Documents as x, matching `document_matches_filter`."""
        document_store.write_documents(filterable_docs)
        inner = {"field": "meta.number", "operator": "==", "value": 100}
        nested_not = {"operator": "NOT", "conditions": [{"operator": "NOT", "conditions": [inner]}]}

        result = document_store.filter_documents(nested_not)

        self.assert_documents_are_equal(result, [d for d in filterable_docs if d.meta.get("number") == 100])

    def test_not_operator_over_range_includes_documents_without_the_field(self, document_store, filterable_docs):
        """NOT(x > v) must also select Documents without x, matching `document_matches_filter`."""
        document_store.write_documents(filterable_docs)
        # Not parametrized: the fixture names the collection after the test, and brackets aren't valid there
        for operator in [">", ">=", "<", "<="]:
            filters = {"operator": "NOT", "conditions": [{"field": "meta.number", "operator": operator, "value": 0}]}

            result = document_store.filter_documents(filters)

            expected = [d for d in filterable_docs if document_matches_filter(filters, d)]
            assert any("number" not in d.meta for d in expected)
            self.assert_documents_are_equal(result, expected)

    def test_not_operator_over_contains(self, document_store, filterable_docs):
        """`contains` has no inverted counterpart, so negating it used to raise a bare KeyError."""
        document_store.write_documents(filterable_docs)
        filters = {"operator": "NOT", "conditions": [{"field": "meta.name", "operator": "contains", "value": "name_0"}]}

        result = document_store.filter_documents(filters)

        self.assert_documents_are_equal(
            result, [d for d in filterable_docs if "name_0" not in (d.meta.get("name") or "")]
        )

    def test_split_overlap_preserved(self, document_store):
        """Split overlap meta is written and read back correctly."""
        overlap = [
            {"range": [3.0, 13.0], "doc_id": "34326b7e6be489cb4c031152fc378cb50479ca5fcc3861e7e61dfb2e4e4e968b"},
            {"range": [0.0, 13.0], "doc_id": "780f791c09d499c0bf01f87bce047b45c44224d36c79f0c9d8c1405a3197fc1a"},
        ]
        doc = Document(
            id="6edd24e8b01f3cd6e4b71fef7d57b52f17664e14db5ab01b8ef429f97add3620",
            content="an eighth test. ",
            meta={
                "_split_overlap": overlap,
                "page_number": 1.0,
                "split_id": 33.0,
                "split_idx_start": 159.0,
                "source_id": "fdbde6d217f04d3dd60c01f36541794f3153a61f13b4ca669655f4c5610c1664",
            },
        )
        document_store.write_documents([doc])
        written_doc = document_store.filter_documents()[0]
        assert "_split_overlap" in written_doc.meta
        written_overlap = written_doc.meta["_split_overlap"]
        assert len(written_overlap) == 2
        assert written_overlap[0]["doc_id"] == overlap[0]["doc_id"]
        assert list(written_overlap[0]["range"]) == [3, 13]
        assert written_overlap[1]["doc_id"] == overlap[1]["doc_id"]
        assert list(written_overlap[1]["range"]) == [0, 13]

    def test_bm25_retrieval(self, document_store):
        document_store.write_documents(
            [
                Document(content="Haskell is a functional programming language"),
                Document(content="Lisp is a functional programming language"),
                Document(content="Exilir is a functional programming language"),
                Document(content="F# is a functional programming language"),
                Document(content="C# is a functional programming language"),
                Document(content="C++ is an object oriented programming language"),
                Document(content="Dart is an object oriented programming language"),
                Document(content="Go is an object oriented programming language"),
                Document(content="Python is a object oriented programming language"),
                Document(content="Ruby is a object oriented programming language"),
                Document(content="PHP is a object oriented programming language"),
            ]
        )
        result = document_store._bm25_retrieval("functional Haskell")
        assert len(result) == 5
        assert "functional" in result[0].content
        assert result[0].score > 0.0
        assert "functional" in result[1].content
        assert result[1].score > 0.0
        assert "functional" in result[2].content
        assert result[2].score > 0.0
        assert "functional" in result[3].content
        assert result[3].score > 0.0
        assert "functional" in result[4].content
        assert result[4].score > 0.0

    def test_bm25_retrieval_with_filters(self, document_store):
        document_store.write_documents(
            [
                Document(content="Haskell is a functional programming language"),
                Document(content="Lisp is a functional programming language"),
                Document(content="Exilir is a functional programming language"),
                Document(content="F# is a functional programming language"),
                Document(content="C# is a functional programming language"),
                Document(content="C++ is an object oriented programming language"),
                Document(content="Dart is an object oriented programming language"),
                Document(content="Go is an object oriented programming language"),
                Document(content="Python is a object oriented programming language"),
                Document(content="Ruby is a object oriented programming language"),
                Document(content="PHP is a object oriented programming language"),
            ]
        )
        filters = {"field": "content", "operator": "==", "value": "Haskell"}
        result = document_store._bm25_retrieval("functional Haskell", filters=filters)
        assert len(result) == 1
        assert "Haskell is a functional programming language" == result[0].content
        assert result[0].score > 0.0

    def test_bm25_retrieval_with_topk(self, document_store):
        document_store.write_documents(
            [
                Document(content="Haskell is a functional programming language"),
                Document(content="Lisp is a functional programming language"),
                Document(content="Exilir is a functional programming language"),
                Document(content="F# is a functional programming language"),
                Document(content="C# is a functional programming language"),
                Document(content="C++ is an object oriented programming language"),
                Document(content="Dart is an object oriented programming language"),
                Document(content="Go is an object oriented programming language"),
                Document(content="Python is a object oriented programming language"),
                Document(content="Ruby is a object oriented programming language"),
                Document(content="PHP is a object oriented programming language"),
            ]
        )
        result = document_store._bm25_retrieval("functional Haskell", top_k=3)
        assert len(result) == 3
        assert "functional" in result[0].content
        assert result[0].score > 0.0
        assert "functional" in result[1].content
        assert result[1].score > 0.0
        assert "functional" in result[2].content
        assert result[2].score > 0.0

    def test_embedding_retrieval(self, document_store):
        document_store.write_documents(
            [
                Document(
                    content="Yet another document",
                    embedding=[0.00001, 0.00001, 0.00001, 0.00002],
                ),
                Document(content="The document", embedding=[1.0, 1.0, 1.0, 1.0]),
                Document(content="Another document", embedding=[0.8, 0.8, 0.8, 1.0]),
            ]
        )
        result = document_store._embedding_retrieval(query_embedding=[1.0, 1.0, 1.0, 1.0])
        assert len(result) == 3
        assert "The document" == result[0].content
        assert result[0].score > 0.0
        assert "Another document" == result[1].content
        assert result[1].score > 0.0
        assert "Yet another document" == result[2].content
        assert result[2].score > 0.0

    def test_embedding_retrieval_with_filters(self, document_store):
        document_store.write_documents(
            [
                Document(
                    content="Yet another document",
                    embedding=[0.00001, 0.00001, 0.00001, 0.00002],
                ),
                Document(content="The document I want", embedding=[1.0, 1.0, 1.0, 1.0]),
                Document(content="Another document", embedding=[0.8, 0.8, 0.8, 1.0]),
            ]
        )
        filters = {"field": "content", "operator": "==", "value": "The document I want"}
        result = document_store._embedding_retrieval(query_embedding=[1.0, 1.0, 1.0, 1.0], filters=filters)
        assert len(result) == 1
        assert "The document I want" == result[0].content
        assert result[0].score > 0.0

    def test_embedding_retrieval_with_topk(self, document_store):
        docs = [
            Document(content="The document", embedding=[1.0, 1.0, 1.0, 1.0]),
            Document(content="Another document", embedding=[0.8, 0.8, 0.8, 1.0]),
            Document(content="Yet another document", embedding=[0.00001, 0.00001, 0.00001, 0.00002]),
        ]
        document_store.write_documents(docs)
        results = document_store._embedding_retrieval(query_embedding=[1.0, 1.0, 1.0, 1.0], top_k=2)
        assert len(results) == 2
        assert results[0].content == "The document"
        assert results[0].score > 0.0
        assert results[1].content == "Another document"
        assert results[1].score > 0.0

    def test_embedding_retrieval_with_distance(self, document_store):
        docs = [
            Document(content="The document", embedding=[1.0, 1.0, 1.0, 1.0]),
            Document(content="Another document", embedding=[0.8, 0.8, 0.8, 1.0]),
            Document(content="Yet another document", embedding=[0.00001, 0.00001, 0.00001, 0.00002]),
        ]
        document_store.write_documents(docs)
        results = document_store._embedding_retrieval(query_embedding=[1.0, 1.0, 1.0, 1.0], distance=0.0)
        assert len(results) == 1
        assert results[0].content == "The document"
        assert results[0].score > 0.0

    def test_embedding_retrieval_with_certainty(self, document_store):
        docs = [
            Document(content="The document", embedding=[1.0, 1.0, 1.0, 1.0]),
            Document(content="Another document", embedding=[0.8, 0.8, 0.8, 1.0]),
            Document(content="Yet another document", embedding=[0.00001, 0.00001, 0.00001, 0.00002]),
        ]
        document_store.write_documents(docs)
        results = document_store._embedding_retrieval(query_embedding=[0.8, 0.8, 0.8, 1.0], certainty=1.0)
        assert len(results) == 1
        assert results[0].content == "Another document"
        assert results[0].score > 0.0

    def test_embedding_retrieval_with_distance_and_certainty(self, document_store):
        with pytest.raises(ValueError):
            document_store._embedding_retrieval(query_embedding=[], distance=0.1, certainty=0.1)

    def test_hybrid_retrieval(self, document_store):
        document_store.write_documents(
            [
                Document(content="Haskell is a functional programming language", embedding=[1.0, 0.8, 0.2, 0.1]),
                Document(content="Lisp is a functional programming language", embedding=[0.9, 0.7, 0.3, 0.2]),
                Document(content="Exilir is a functional programming language", embedding=[0.8, 0.6, 0.4, 0.3]),
                Document(content="F# is a functional programming language", embedding=[0.7, 0.5, 0.5, 0.4]),
                Document(content="C# is a functional programming language", embedding=[0.6, 0.4, 0.6, 0.5]),
                Document(content="C++ is an object oriented programming language", embedding=[0.1, 0.2, 0.8, 0.9]),
                Document(content="Dart is an object oriented programming language", embedding=[0.2, 0.3, 0.7, 0.8]),
                Document(content="Go is an object oriented programming language", embedding=[0.3, 0.4, 0.6, 0.7]),
                Document(content="Python is a object oriented programming language", embedding=[0.4, 0.5, 0.5, 0.6]),
                Document(content="Ruby is a object oriented programming language", embedding=[0.5, 0.6, 0.4, 0.5]),
                Document(content="PHP is a object oriented programming language", embedding=[0.6, 0.7, 0.3, 0.4]),
            ]
        )
        result = document_store._hybrid_retrieval("functional Haskell", query_embedding=[1.0, 0.8, 0.2, 0.1])
        assert len(result) > 0
        # Should find documents containing "functional" and similar to the embedding
        assert result[0].content == "Haskell is a functional programming language"
        assert result[0].score > 0.0

    def test_hybrid_retrieval_with_filters(self, document_store):
        document_store.write_documents(
            [
                Document(content="Haskell is a functional programming language", embedding=[1.0, 0.8, 0.2, 0.1]),
                Document(content="Lisp is a functional programming language", embedding=[0.9, 0.7, 0.3, 0.2]),
                Document(content="C++ is an object oriented programming language", embedding=[0.1, 0.2, 0.8, 0.9]),
            ]
        )
        filters = {"field": "content", "operator": "==", "value": "Haskell is a functional programming language"}
        result = document_store._hybrid_retrieval("functional", query_embedding=[1.0, 0.8, 0.2, 0.1], filters=filters)
        assert len(result) == 1
        assert result[0].content == "Haskell is a functional programming language"
        assert result[0].score > 0.0

    def test_hybrid_retrieval_with_topk(self, document_store):
        document_store.write_documents(
            [
                Document(content="Haskell is a functional programming language", embedding=[1.0, 0.8, 0.2, 0.1]),
                Document(content="Lisp is a functional programming language", embedding=[0.9, 0.7, 0.3, 0.2]),
                Document(content="Exilir is a functional programming language", embedding=[0.8, 0.6, 0.4, 0.3]),
                Document(content="F# is a functional programming language", embedding=[0.7, 0.5, 0.5, 0.4]),
                Document(content="C# is a functional programming language", embedding=[0.6, 0.4, 0.6, 0.5]),
            ]
        )
        result = document_store._hybrid_retrieval("functional", query_embedding=[1.0, 0.8, 0.2, 0.1], top_k=3)
        assert len(result) == 3
        assert all("functional" in doc.content for doc in result)
        assert all(doc.score is not None and doc.score > 0.0 for doc in result)

    def test_hybrid_retrieval_with_alpha(self, document_store):
        document_store.write_documents(
            [
                Document(content="Haskell is a functional programming language", embedding=[1.0, 0.8, 0.2, 0.1]),
                Document(content="Lisp is a functional programming language", embedding=[0.9, 0.7, 0.3, 0.2]),
                Document(content="C++ is an object oriented programming language", embedding=[0.1, 0.2, 0.8, 0.9]),
            ]
        )
        # Test with alpha=0.0 (pure BM25)
        result_bm25 = document_store._hybrid_retrieval("functional", query_embedding=[1.0, 0.8, 0.2, 0.1], alpha=0.0)
        assert len(result_bm25) > 0
        assert result_bm25[0].score > 0.0

        # Test with alpha=1.0 (pure vector search)
        result_vector = document_store._hybrid_retrieval("functional", query_embedding=[1.0, 0.8, 0.2, 0.1], alpha=1.0)
        assert len(result_vector) > 0
        assert result_vector[0].score > 0.0

        # Test with alpha=0.5 (balanced hybrid)
        result_hybrid = document_store._hybrid_retrieval("functional", query_embedding=[1.0, 0.8, 0.2, 0.1], alpha=0.5)
        assert len(result_hybrid) > 0
        assert result_hybrid[0].score > 0.0

    def test_hybrid_retrieval_with_max_vector_distance(self, document_store):
        document_store.write_documents(
            [
                Document(content="Haskell is a functional programming language", embedding=[1.0, 0.8, 0.2, 0.1]),
                Document(content="Lisp is a functional programming language", embedding=[0.9, 0.7, 0.3, 0.2]),
                Document(content="C++ is an object oriented programming language", embedding=[0.1, 0.2, 0.8, 0.9]),
            ]
        )
        # Use a restrictive max_vector_distance to limit results
        result = document_store._hybrid_retrieval(
            "functional", query_embedding=[1.0, 0.8, 0.2, 0.1], max_vector_distance=0.5
        )
        assert len(result) >= 1  # Should find at least the closest match
        assert all(doc.score is not None and doc.score > 0.0 for doc in result)

    def test_hybrid_retrieval_empty_query(self, document_store):
        document_store.write_documents(
            [
                Document(content="Test document", embedding=[1.0, 0.8, 0.2, 0.1]),
            ]
        )
        # Test with empty query string
        result = document_store._hybrid_retrieval("", query_embedding=[1.0, 0.8, 0.2, 0.1])
        assert len(result) >= 0  # Should handle empty query gracefully

    def test_hybrid_retrieval_combined_parameters(self, document_store):
        document_store.write_documents(
            [
                Document(content="Haskell is a functional programming language", embedding=[1.0, 0.8, 0.2, 0.1]),
                Document(content="Lisp is a functional programming language", embedding=[0.9, 0.7, 0.3, 0.2]),
                Document(content="Exilir is a functional programming language", embedding=[0.8, 0.6, 0.4, 0.3]),
                Document(content="C++ is an object oriented programming language", embedding=[0.1, 0.2, 0.8, 0.9]),
            ]
        )
        # Test combining multiple parameters
        result = document_store._hybrid_retrieval(
            "functional", query_embedding=[1.0, 0.8, 0.2, 0.1], top_k=2, alpha=0.7, max_vector_distance=0.8
        )
        assert len(result) <= 2  # Should respect top_k limit
        assert all(doc.score is not None and doc.score > 0.0 for doc in result)

    def test_filter_documents_below_default_limit(self, document_store):
        docs = []
        for index in range(9998):
            docs.append(Document(content="This is some content", meta={"index": index}))
        document_store.write_documents(docs)
        result = document_store.filter_documents(
            {"field": "content", "operator": "==", "value": "This is some content"}
        )

        assert len(result) == 9998

    def test_filter_documents_over_default_limit(self, document_store):
        docs = []
        for index in range(10000):
            docs.append(Document(content="This is some content", meta={"index": index}))
        document_store.write_documents(docs)
        with pytest.raises(DocumentStoreError):
            document_store.filter_documents({"field": "content", "operator": "==", "value": "This is some content"})

    @pytest.mark.skipif(
        not os.environ.get("WEAVIATE_API_KEY", None) and not os.environ.get("WEAVIATE_CLOUD_CLUSTER_URL", None),
        reason="Both WEAVIATE_API_KEY and WEAVIATE_CLOUD_CLUSTER_URL are not set. Skipping test.",
    )
    def test_connect_to_weaviate_cloud(self):
        document_store = WeaviateDocumentStore(
            url=os.environ.get("WEAVIATE_CLOUD_CLUSTER_URL"),
            auth_client_secret=AuthApiKey(api_key=Secret.from_env_var("WEAVIATE_API_KEY")),
        )
        assert document_store.client

    def test_connect_to_local(self):
        document_store = WeaviateDocumentStore(
            url="http://localhost:8080",
        )
        assert document_store.client

    def test_connect_to_embedded(self):
        document_store = WeaviateDocumentStore(embedded_options=EmbeddedOptions())
        assert document_store.client

    def test_delete_all_documents_recreate(self, document_store):
        docs = [Document(content="test doc 1"), Document(content="test doc 2")]
        assert document_store.write_documents(docs) == 2
        assert document_store.count_documents() == 2

        cls = document_store._collection_settings["class"]
        collection = document_store.client.collections.get(cls)
        previous_config = collection.config.get().to_dict()

        document_store.delete_all_documents(recreate_index=True)
        assert document_store.count_documents() == 0

        new_config = document_store.client.collections.get(cls).config.get().to_dict()
        assert previous_config == new_config

    def test_delete_all_documents_batch_size(self, document_store):
        docs = [Document(content=str(i)) for i in range(0, 5)]
        assert document_store.write_documents(docs) == 5
        document_store.delete_all_documents(batch_size=2)
        assert document_store.count_documents() == 0

    def test_delete_all_documents_excessive_batch_size(self, document_store, caplog):
        """Test that the deletion is not complete if the batch size exceeds the QUERY_MAXIMUM_RESULTS."""
        # assume QUERY_MAXIMUM_RESULTS == 10000 with standard deployment
        docs = [Document(content=str(i)) for i in range(0, 10005)]
        assert document_store.write_documents(docs) == 10005
        with caplog.at_level(logging.WARNING):
            document_store.delete_all_documents(batch_size=20000)
        assert document_store.count_documents() == 5
        assert "Not all documents have been deleted." in caplog.text

    def test_update_by_filter_with_pagination(self, document_store, monkeypatch):
        # Reduce DEFAULT_QUERY_LIMIT to test pagination without creating 10000+ documents
        monkeypatch.setattr("haystack_integrations.document_stores.weaviate.document_store.DEFAULT_QUERY_LIMIT", 100)

        docs = []
        for index in range(250):
            docs.append(
                Document(content="This is some content", meta={"index": index, "status": "draft", "category": "test"})
            )
        document_store.write_documents(docs)

        # update all documents should trigger pagination (3 pages)
        updated_count = document_store.update_by_filter(
            filters={"field": "category", "operator": "==", "value": "test"},
            meta={"status": "published"},
        )
        assert updated_count == 250

        # verify updates were correct
        published_docs = document_store.filter_documents(
            filters={"field": "status", "operator": "==", "value": "published"}
        )
        assert len(published_docs) == 250
        for doc in published_docs:
            assert doc.meta["category"] == "test"
            assert doc.meta["status"] == "published"
            assert "index" in doc.meta
            assert 0 <= doc.meta["index"] < 250

    def test_get_metadata_fields_info(self, document_store):
        fields_info = document_store.get_metadata_fields_info()

        # Verify special fields are excluded
        assert "_original_id" not in fields_info
        assert "content" not in fields_info
        assert "blob_data" not in fields_info
        assert "blob_mime_type" not in fields_info
        assert "score" not in fields_info

        assert "number" in fields_info
        assert fields_info["number"]["type"] == "int"
        assert "date" in fields_info
        assert fields_info["date"]["type"] == "date"
        assert "category" in fields_info
        assert fields_info["category"]["type"] == "text"
        assert "status" in fields_info
        assert fields_info["status"]["type"] == "text"

    def test_get_metadata_field_min_max_unsupported_type(self, document_store):
        with pytest.raises(ValueError, match="doesn't support min/max aggregation"):
            document_store.get_metadata_field_min_max("category")

    def test_get_metadata_field_min_max_field_not_found(self, document_store):
        with pytest.raises(ValueError, match="not found in collection schema"):
            document_store.get_metadata_field_min_max("nonexistent_field")

    def test_count_unique_metadata_by_filter_with_meta_prefix(self, document_store):
        docs = [
            Document(content="Doc 1", meta={"category": "TypeA"}),
            Document(content="Doc 2", meta={"category": "TypeB"}),
        ]
        document_store.write_documents(docs)

        result = document_store.count_unique_metadata_by_filter(
            filters={"field": "meta.category", "operator": "in", "value": ["TypeA", "TypeB"]},
            metadata_fields=["meta.category"],
        )
        assert result["category"] == 2

    def test_count_unique_metadata_by_filter_no_matches(self, document_store):
        docs = [
            Document(content="Doc 1", meta={"category": "TypeA"}),
        ]
        document_store.write_documents(docs)

        result = document_store.count_unique_metadata_by_filter(
            filters={"field": "meta.category", "operator": "==", "value": "NonExistent"},
            metadata_fields=["category"],
        )
        assert result["category"] == 0

    def test_count_unique_metadata_by_filter_field_not_found(self, document_store):
        with pytest.raises(ValueError, match="Fields not found in collection schema"):
            document_store.count_unique_metadata_by_filter(
                filters={"field": "meta.category", "operator": "==", "value": "TypeA"},
                metadata_fields=["nonexistent_field"],
            )

    def test_count_unique_metadata_by_filter_more_than_100_values(self, document_store):
        document_store.write_documents([Document(content=f"Doc {i}", meta={"category": f"c{i}"}) for i in range(150)])
        result = document_store.count_unique_metadata_by_filter(filters={}, metadata_fields=["category"])
        assert result == {"category": 150}

    def test_get_metadata_field_unique_values_more_than_100_values(self, document_store):
        document_store.write_documents([Document(content="Doc", meta={"tags": [f"t{i}" for i in range(150)]})])
        _, total_count = document_store.get_metadata_field_unique_values(metadata_field="tags")
        assert total_count == 150

    # --- Overrides of mixin tests to account for Weaviate-specific behaviour ---

    def test_get_metadata_field_unique_values_preserves_type(self, document_store):
        """
        Override: weaviate-client has no wire-protocol field for a scalar int - google.protobuf.Struct's
        Value type only has `number_value` (a double), so a metadata int is indistinguishable from a
        float by the time it reaches Weaviate. GroupByAggregate consequently always returns numeric
        group keys as float, regardless of the field's declared schema type.
        """
        docs = [
            Document(content="Doc 1", meta={"priority": 1}),
            Document(content="Doc 2", meta={"priority": 2}),
            Document(content="Doc 3", meta={"priority": 1}),
        ]
        document_store.write_documents(docs)

        values, total_count = document_store.get_metadata_field_unique_values(metadata_field="priority")

        assert set(values) == {1, 2}
        assert all(isinstance(value, float) for value in values)  # not int - see docstring
        assert total_count == 2

    def test_get_metadata_field_unique_values_distinct_types(self, document_store):
        """
        Override: the base mixin test stores int, float, str and bool under the *same* metadata field
        name and expects all four back as distinct values. Weaviate's collection schema fields are
        strongly single-typed, so a field can't simultaneously hold int/str/float/bool values.

        This adapts the same intent - int, float, str and bool must come back as distinct, unmangled
        types via get_metadata_field_unique_values() - using one field per type instead of one shared
        field, which is what Weaviate can actually support.
        """
        docs = [
            Document(content="Doc 1", meta={"priority_int": 1}),
            Document(content="Doc 2", meta={"priority_str": "1"}),
            Document(content="Doc 3", meta={"priority_float": 1.5}),
            Document(content="Doc 4", meta={"priority_bool": True}),
        ]
        document_store.write_documents(docs)

        int_values, int_count = document_store.get_metadata_field_unique_values(metadata_field="priority_int")
        str_values, str_count = document_store.get_metadata_field_unique_values(metadata_field="priority_str")
        float_values, float_count = document_store.get_metadata_field_unique_values(metadata_field="priority_float")
        bool_values, bool_count = document_store.get_metadata_field_unique_values(metadata_field="priority_bool")

        assert (int_count, str_count, float_count, bool_count) == (1, 1, 1, 1)
        # int type fidelity isn't asserted here: GroupByAggregate returns numeric group keys as float
        # regardless of the field's declared schema type, the same known gap covered by
        # test_get_metadata_field_unique_values_preserves_type - not specific to field-sharing.
        assert int_values == [1]
        assert str_values == ["1"] and type(str_values[0]) is str
        assert float_values == [1.5] and type(float_values[0]) is float
        assert bool_values == [True] and type(bool_values[0]) is bool

    def test_count_documents_by_filter_simple(self, document_store):
        docs = [
            Document(content="Doc 1", meta={"category": "TypeA"}),
            Document(content="Doc 2", meta={"category": "TypeB"}),
            Document(content="Doc 3", meta={"category": "TypeA"}),
            Document(content="Doc 4", meta={"category": "TypeA"}),
        ]
        document_store.write_documents(docs)
        assert document_store.count_documents() == 4

        count = document_store.count_documents_by_filter(
            filters={"field": "meta.category", "operator": "==", "value": "TypeA"}
        )
        assert count == 3

        count = document_store.count_documents_by_filter(
            filters={"field": "meta.category", "operator": "==", "value": "TypeB"}
        )
        assert count == 1

        count = document_store.count_documents_by_filter(
            filters={"field": "meta.category", "operator": "==", "value": "TypeC"}
        )
        assert count == 0

    def test_count_documents_by_filter_compound(self, document_store):
        """Test count_documents_by_filter() with AND filter."""
        docs = [
            Document(content="Doc 1", meta={"category": "TypeA", "status": "active"}),
            Document(content="Doc 2", meta={"category": "TypeB", "status": "active"}),
            Document(content="Doc 3", meta={"category": "TypeA", "status": "inactive"}),
            Document(content="Doc 4", meta={"category": "TypeA", "status": "active"}),
        ]
        document_store.write_documents(docs)

        count = document_store.count_documents_by_filter(  # type:ignore[attr-defined]
            filters={
                "operator": "AND",
                "conditions": [
                    {"field": "meta.category", "operator": "==", "value": "TypeA"},
                    {"field": "meta.status", "operator": "==", "value": "active"},
                ],
            }
        )
        assert count == 2

    def test_count_documents_by_filter_empty_collection(self, document_store):
        """Test count_documents_by_filter() on an empty store."""
        assert document_store.count_documents() == 0

        count = document_store.count_documents_by_filter(  # type:ignore[attr-defined]
            filters={"field": "meta.category", "operator": "==", "value": "TypeA"}
        )
        assert count == 0

    def test_count_unique_metadata_by_filter_with_filter(self, document_store):
        docs = [
            Document(content="Doc 1", meta={"category": "TypeA", "status": "draft"}),
            Document(content="Doc 2", meta={"category": "TypeB", "status": "published"}),
            Document(content="Doc 3", meta={"category": "TypeA", "status": "draft"}),
            Document(content="Doc 4", meta={"category": "TypeC", "status": "published"}),
            Document(content="Doc 5", meta={"category": "TypeA", "status": "archived"}),
        ]
        document_store.write_documents(docs)

        result = document_store.count_unique_metadata_by_filter(
            filters={"field": "meta.category", "operator": "==", "value": "TypeA"}, metadata_fields=["status"]
        )
        assert result["status"] == 2

    def test_count_unique_metadata_by_filter_with_multiple_filters(self, document_store):
        """Test counting with multiple filters"""
        docs = [
            Document(content="Doc 1", meta={"category": "TypeA", "year": 2023}),
            Document(content="Doc 2", meta={"category": "TypeA", "year": 2024}),
            Document(content="Doc 3", meta={"category": "TypeB", "year": 2023}),
            Document(content="Doc 4", meta={"category": "TypeB", "year": 2024}),
        ]
        document_store.write_documents(docs)
        count = document_store.count_documents_by_filter(  # type:ignore[attr-defined]
            filters={
                "operator": "AND",
                "conditions": [
                    {"field": "meta.category", "operator": "==", "value": "TypeB"},
                    {"field": "meta.year", "operator": "==", "value": 2023},
                ],
            }
        )
        assert count == 1

    @staticmethod
    def test_get_metadata_field_min_max_empty_collection(document_store):
        # Weaviate requires fields to be declared in the schema before querying them.
        # The mixin uses "priority" which is not in the pre-defined schema, so we use
        # "number" which IS declared in the fixture's collection_settings.
        assert document_store.count_documents() == 0
        result = document_store.get_metadata_field_min_max("number")
        assert result["min"] is None
        assert result["max"] is None

    @staticmethod
    def test_get_metadata_fields_info_empty_collection(document_store):
        # Weaviate collections always carry a fixed schema regardless of whether any
        # documents have been written.  The fixture pre-declares "number", "date",
        # "category" and "status", so get_metadata_fields_info() will return those
        # even on an empty collection instead of the empty dict the generic mixin expects.
        assert document_store.count_documents() == 0
        fields_info = document_store.get_metadata_fields_info()
        assert set(fields_info.keys()) == {"number", "date", "category", "status"}

    @staticmethod
    def test_count_unique_metadata_by_filter_all_documents(document_store):
        # The generic mixin passes filters={} (empty dict) to mean "no filter".
        # Weaviate's convert_filters() does not accept an empty dict; a filter that
        # explicitly selects all documents must be used instead.
        docs = [
            Document(content="Doc 1", meta={"category": "A", "status": "active", "priority": 1}),
            Document(content="Doc 2", meta={"category": "B", "status": "active", "priority": 2}),
            Document(content="Doc 3", meta={"category": "A", "status": "inactive", "priority": 1}),
            Document(content="Doc 4", meta={"category": "A", "status": "active", "priority": 3}),
            Document(content="Doc 5", meta={"category": "C", "status": "active", "priority": 2}),
        ]
        document_store.write_documents(docs)
        assert document_store.count_documents() == 5

        counts = document_store.count_unique_metadata_by_filter(
            filters={"field": "meta.priority", "operator": ">=", "value": 1},
            metadata_fields=["category", "status", "priority"],
        )
        assert counts["category"] == 3
        assert counts["status"] == 2
        assert counts["priority"] == 3
