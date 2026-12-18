# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import base64
import datetime as dt
import importlib.metadata
import json
from contextlib import suppress
from dataclasses import asdict
from typing import Any, NoReturn
from urllib.parse import urlparse

import weaviate
from haystack import logging
from haystack.core.serialization import default_from_dict, default_to_dict
from haystack.dataclasses.document import Document
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types.policy import DuplicatePolicy
from haystack.utils.misc import _normalize_metadata_field_name
from weaviate.classes.query import TargetVectors
from weaviate.collections.classes.aggregate import (
    GroupByAggregate,
    Metrics,
    _MetricsDate,
    _MetricsInteger,
    _MetricsNumber,
)
from weaviate.collections.classes.batch import ErrorObject
from weaviate.collections.classes.grpc import TargetVectorJoinType
from weaviate.collections.classes.internal import Object
from weaviate.collections.collection import Collection, CollectionAsync
from weaviate.collections.iterator import _ObjectAIterator, _ObjectIterator
from weaviate.config import AdditionalConfig
from weaviate.embedded import EmbeddedOptions
from weaviate.types import VECTORS
from weaviate.util import generate_uuid5

from ._filters import convert_filters, validate_filters
from .auth import AuthCredentials

logger = logging.getLogger(__name__)

_DENSE_VECTOR = "default"
_MULTIVECTOR = "multi_vector"

# Weaviate tracks which framework integrations talk to it through this header, so that adoption of
# weaviate-haystack shows up in Weaviate's own telemetry. See https://github.com/weaviate/weaviate/pull/10535.
_INTEGRATION_HEADER = "X-Weaviate-Client-Integration"
_INTEGRATION_NAME = "haystack-python"
_PACKAGE_NAME = "weaviate-haystack"


def _integration_header_value() -> str:
    """
    Builds the value of the Weaviate client integration header.

    :returns:
        A `<name>/<version>` string. The version falls back to `unknown` when the package metadata is
        unavailable, for example when running from a source checkout that was never installed.
    """
    try:
        version = importlib.metadata.version(_PACKAGE_NAME)
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return f"{_INTEGRATION_NAME}/{version}"


# This is the default collection properties for Weaviate.
# It's a list of properties that will be created on the collection.
# These are extremely similar to the Document dataclass, but with a few differences:
# - `id` is renamed to `_original_id` as the `id` field is reserved by Weaviate.
# - `blob` is split into `blob_data` and `blob_mime_type` as it's more efficient to store them separately.
# Blob meta is missing as it's not usually serialized when saving a Document as we rely on the Document own meta.
#
# Also the Document `meta` fields are omitted as we can't make assumptions on the structure of the meta field.
# We recommend the user to create a proper collection with the correct meta properties for their use case.
# We mostly rely on these defaults for testing purposes using Weaviate automatic schema generation, but that's not
# recommended for production use.
DOCUMENT_COLLECTION_PROPERTIES = [
    {"name": "_original_id", "dataType": ["text"]},
    {"name": "content", "dataType": ["text"]},
    {"name": "blob_data", "dataType": ["blob"]},
    {"name": "blob_mime_type", "dataType": ["text"]},
    {"name": "score", "dataType": ["number"]},
]

# This is the default limit used when querying documents with WeaviateDocumentStore.
#
# We picked this as QUERY_MAXIMUM_RESULTS defaults to 10000, trying to get that many
# documents at once will fail, even if the query is paginated.
# This value will ensure we get the most documents possible without hitting that limit, it would
# still fail if the user lowers the QUERY_MAXIMUM_RESULTS environment variable for their Weaviate instance.
#
# See WeaviateDocumentStore._query_with_filters() for more information.
DEFAULT_QUERY_LIMIT = 9999


class WeaviateDocumentStore:
    """
    A WeaviateDocumentStore instance you can use with Weaviate Cloud Services or self-hosted instances.

    Usage example with Weaviate Cloud Services:
    ```python
    import os
    from haystack_integrations.document_stores.weaviate.auth import AuthApiKey
    from haystack_integrations.document_stores.weaviate.document_store import (
        WeaviateDocumentStore,
    )

    os.environ["WEAVIATE_API_KEY"] = "MY_API_KEY"

    document_store = WeaviateDocumentStore(
        url="rAnD0mD1g1t5.something.weaviate.cloud",
        auth_client_secret=AuthApiKey(),
    )
    ```

    Usage example with self-hosted Weaviate:
    ```python
    from haystack_integrations.document_stores.weaviate.document_store import (
        WeaviateDocumentStore,
    )

    document_store = WeaviateDocumentStore(url="http://localhost:8080")
    ```

    Usage example with REST and gRPC served on different hosts:
    ```python
    from haystack_integrations.document_stores.weaviate.document_store import (
        WeaviateDocumentStore,
    )

    document_store = WeaviateDocumentStore(
        url="https://weaviate.example.com",
        grpc_host="weaviate.grpc.example.com",
        grpc_port=443,
        grpc_secure=True,
    )
    ```
    """

    def __init__(
        self,
        *,
        url: str | None = None,
        collection_settings: dict[str, Any] | None = None,
        auth_client_secret: AuthCredentials | None = None,
        additional_headers: dict | None = None,
        embedded_options: EmbeddedOptions | None = None,
        additional_config: AdditionalConfig | None = None,
        grpc_host: str | None = None,
        grpc_port: int = 50051,
        grpc_secure: bool = False,
    ) -> None:
        """
        Create a new instance of WeaviateDocumentStore and connects to the Weaviate instance.

        :param url:
            The URL to the weaviate instance.
        :param collection_settings:
            The collection settings to use. If `None`, it will use a collection named `default` with the following
            properties:
            - _original_id: text
            - content: text
            - blob_data: blob
            - blob_mime_type: text
            - score: number
            The Document `meta` fields are omitted in the default collection settings as we can't make assumptions
            on the structure of the meta field.
            We heavily recommend to create a custom collection with the correct meta properties
            for your use case.
            Another option is relying on the automatic schema generation, but that's not recommended for
            production use.
            See the official [Weaviate documentation](https://weaviate.io/developers/weaviate/manage-data/collections)
            for more information on collections and their properties.
            Named-vector collections use `default` for dense embeddings and `multi_vector` for multivectors, with a
            [multivector HNSW index](https://docs.weaviate.io/weaviate/tutorials/multi-vector-embeddings).
        :param auth_client_secret:
            Authentication credentials. Can be one of the following types depending on the authentication mode:
            - `AuthBearerToken` to use existing access and (optionally, but recommended) refresh tokens
            - `AuthClientPassword` to use username and password for oidc Resource Owner Password flow
            - `AuthClientCredentials` to use a client secret for oidc client credential flow
            - `AuthApiKey` to use an API key
        :param additional_headers:
            Additional headers to include in the requests. Can be used to set OpenAI/HuggingFace keys.
            OpenAI/HuggingFace key looks like this:
            ```
            {"X-OpenAI-Api-Key": "<THE-KEY>"}, {"X-HuggingFace-Api-Key": "<THE-KEY>"}
            ```
            Every connection also carries `X-Weaviate-Client-Integration: haystack-python/<version>`, which
            identifies this integration in Weaviate's telemetry. Supplying that header here, in any casing,
            overrides it.
        :param embedded_options:
            If set, create an embedded Weaviate cluster inside the client. For a full list of options see
            `weaviate.embedded.EmbeddedOptions`.
        :param additional_config:
            Additional and advanced configuration options for weaviate.
        :param grpc_host:
            The host serving the gRPC API, when it differs from the one in `url`. If `None`, the gRPC
            connection reuses the host parsed from `url`. Only used for custom, local or Docker
            deployments: it is ignored, with a warning, when `url` is not set and for Weaviate Cloud URLs,
            which `weaviate.connect_to_weaviate_cloud` configures on its own.
            Setting it also changes how `grpc_secure` is interpreted, see below.
        :param grpc_port:
            The port to use for the gRPC connection.
        :param grpc_secure:
            Whether to use a secure channel for the underlying gRPC API. Without `grpc_host` an `https`
            `url` implies a secure gRPC channel even when this is `False`, because both protocols then
            share a host. With `grpc_host` set, the two endpoints are independent and this flag alone
            decides whether the gRPC channel uses TLS.
        """
        self._url = url
        self._auth_client_secret = auth_client_secret
        self._additional_headers = additional_headers
        self._embedded_options = embedded_options
        self._additional_config = additional_config
        self._grpc_host = grpc_host
        self._grpc_port = grpc_port
        self._grpc_secure = grpc_secure
        if grpc_host and (not url or url.endswith((".weaviate.network", ".weaviate.cloud"))):
            logger.warning(
                "`grpc_host` is ignored when `url` is not set or points to Weaviate Cloud. Got grpc_host={grpc_host}.",
                grpc_host=grpc_host,
            )
        self._client: weaviate.WeaviateClient | None = None
        self._async_client: weaviate.WeaviateAsyncClient | None = None
        self._collection: weaviate.Collection | None = None
        self._async_collection: weaviate.AsyncCollection | None = None
        # Store the connection settings dictionary
        self._collection_settings = collection_settings or {
            "class": "Default",
            "invertedIndexConfig": {"indexNullState": True},
            "properties": DOCUMENT_COLLECTION_PROPERTIES,
        }
        self._clean_connection_settings()

    def _clean_connection_settings(self) -> None:
        # Set the class if not set
        _class_name = self._collection_settings.get("class", "Default")
        _class_name = _class_name[0].upper() + _class_name[1:]
        self._collection_settings["class"] = _class_name
        # Set the properties if they're not set
        self._collection_settings["properties"] = self._collection_settings.get(
            "properties", DOCUMENT_COLLECTION_PROPERTIES
        )

    def _settings_for_new_collection(self) -> dict[str, Any]:
        """
        Returns the settings used to create the collection when it doesn't exist yet.

        Weaviate 1.40+ only creates a vector index when the collection asks for one, so documents with embeddings
        can't be written to a collection created from settings without any vector configuration. In that case
        we set `vectorizer` to `none`, which is enough for Weaviate to create the index and matches how the
        store works, as the embeddings come from Haystack. Naming an index type instead would override the
        server's default one and fail on servers that don't allow it.
        """
        vector_keys = ("vectorizer", "vectorIndexType", "vectorIndexConfig", "vectorConfig")
        if any(key in self._collection_settings for key in vector_keys):
            return self._collection_settings
        return {**self._collection_settings, "vectorizer": "none"}

    def _connection_params(self) -> weaviate.connect.base.ConnectionParams | None:
        """
        Build the connection parameters for a custom, local or Docker deployment.

        Returns `None` if no `url` is set, so that the client falls back to `embedded_options`.

        :raises ValueError:
            If `url` has a scheme other than `http` or `https`, or no host can be parsed from it.
        """
        if not self._url:
            return None

        if not self._grpc_host:
            # `from_url` derives the gRPC host from `url`, which is what we want here.
            return weaviate.connect.base.ConnectionParams.from_url(
                url=self._url, grpc_port=self._grpc_port, grpc_secure=self._grpc_secure
            )

        # `from_url` cannot express a separate gRPC host: it reuses the host from `url` for gRPC, and
        # `ConnectionParams` then refuses that pair when the two ports also match. That is exactly the
        # ingress setup `grpc_host` exists for, with REST and gRPC both published on 443, so the HTTP
        # side is derived here by the same rules `from_url` applies and both sides are passed
        # explicitly. `from_params` runs the same collision check, so a genuine same-host/same-port
        # misconfiguration still fails.
        parsed_url = urlparse(self._url)
        if parsed_url.scheme not in ("http", "https"):
            msg = f"Unsupported scheme: {parsed_url.scheme}"
            raise ValueError(msg)
        if parsed_url.hostname is None:
            msg = f"Could not parse a host out of url: {self._url}"
            raise ValueError(msg)
        http_secure = parsed_url.scheme == "https"
        return weaviate.connect.base.ConnectionParams.from_params(
            http_host=parsed_url.hostname,
            http_port=parsed_url.port if parsed_url.port is not None else (443 if http_secure else 80),
            http_secure=http_secure,
            grpc_host=self._grpc_host,
            grpc_port=self._grpc_port,
            # Unlike `from_url`, the scheme of `url` says nothing about the gRPC endpoint here: it is a
            # different host, so it can terminate TLS independently. `grpc_secure` is therefore taken
            # literally, as `from_params` and `weaviate.connect_to_custom` both require it to be.
            grpc_secure=self._grpc_secure,
        )

    def _connection_headers(self) -> dict[str, Any]:
        """
        Builds the headers passed to the Weaviate client.

        Merges the integration identification header into the user supplied `additional_headers`. A user
        supplied value for the same header wins, so the header can be overridden or suppressed. The merged
        headers are deliberately not stored on the instance: `to_dict()` must keep serializing only the
        headers the user actually passed, so that a serialized pipeline does not bake in the version of
        `weaviate-haystack` that happened to write it.

        :returns:
            The headers to pass to the Weaviate client.
        """
        headers: dict[str, Any] = dict(self._additional_headers) if self._additional_headers else {}
        # The comparison is case insensitive because gRPC metadata keys are case sensitive: a user supplied
        # "x-weaviate-client-integration" would otherwise end up alongside our own spelling of the header.
        if not any(key.lower() == _INTEGRATION_HEADER.lower() for key in headers):
            headers[_INTEGRATION_HEADER] = _integration_header_value()
        return headers

    @property
    def client(self) -> weaviate.WeaviateClient:
        """Return the synchronous Weaviate client, creating and connecting it if necessary."""
        if self._client:
            return self._client

        if self._url and self._url.endswith((".weaviate.network", ".weaviate.cloud")):
            # If we detect that the URL is a Weaviate Cloud URL, we use the utility function to connect
            # instead of using WeaviateClient directly like in other cases.
            # Among other things, the utility function takes care of parsing the URL.
            if not self._auth_client_secret:
                msg = "Auth credentials are required for Weaviate Cloud Services"
                raise ValueError(msg)
            self._client = weaviate.connect_to_weaviate_cloud(
                self._url,
                auth_credentials=self._auth_client_secret.resolve_value(),
                headers=self._connection_headers(),
                additional_config=self._additional_config,
            )
        else:
            # Embedded, local Docker deployment or custom connection.
            # proxies, timeout_config, trust_env are part of additional_config now
            # startup_period has been removed
            self._client = weaviate.WeaviateClient(
                connection_params=self._connection_params(),
                auth_client_secret=self._auth_client_secret.resolve_value() if self._auth_client_secret else None,
                additional_config=self._additional_config,
                additional_headers=self._connection_headers(),
                embedded_options=self._embedded_options,
                skip_init_checks=False,
            )

        self._client.connect()

        if not self._client.collections.exists(self._collection_settings["class"]):
            self._client.collections.create_from_dict(self._settings_for_new_collection())

        return self._client

    @property
    async def async_client(self) -> weaviate.WeaviateAsyncClient:
        """Return the asynchronous Weaviate client, creating and connecting it if necessary."""
        if self._async_client:
            return self._async_client

        if self._url and self._url.endswith((".weaviate.network", ".weaviate.cloud")):
            # If we detect that the URL is a Weaviate Cloud URL, we use the utility function to connect
            # instead of using WeaviateAsyncClient directly like in other cases.
            # Among other things, the utility function takes care of parsing the URL.
            if not self._auth_client_secret:
                msg = "Auth credentials are required for Weaviate Cloud Services"
                raise ValueError(msg)
            self._async_client = weaviate.use_async_with_weaviate_cloud(
                self._url,
                auth_credentials=self._auth_client_secret.resolve_value(),
                headers=self._connection_headers(),
                additional_config=self._additional_config,
            )
        else:
            # Embedded, local Docker deployment or custom connection.
            # proxies, timeout_config, trust_env are part of additional_config now
            # startup_period has been removed
            self._async_client = weaviate.WeaviateAsyncClient(
                connection_params=self._connection_params(),
                auth_client_secret=self._auth_client_secret.resolve_value() if self._auth_client_secret else None,
                additional_config=self._additional_config,
                additional_headers=self._connection_headers(),
                embedded_options=self._embedded_options,
                skip_init_checks=False,
            )

        await self._async_client.connect()

        if not await self._async_client.collections.exists(self._collection_settings["class"]):
            await self._async_client.collections.create_from_dict(self._settings_for_new_collection())

        return self._async_client

    @property
    def collection(self) -> Collection[dict[str, Any], None]:
        """Return the synchronous Weaviate collection, initializing it via the client if necessary."""
        if self._collection:
            return self._collection

        client = self.client
        self._collection = client.collections.get(self._collection_settings["class"])
        return self._collection

    @property
    async def async_collection(self) -> CollectionAsync[dict[str, Any], None]:
        """Return the asynchronous Weaviate collection, initializing it via the async client if necessary."""
        if self._async_collection:
            return self._async_collection

        async_client = await self.async_client
        self._async_collection = async_client.collections.get(self._collection_settings["class"])
        return self._async_collection

    def close(self) -> None:
        """
        Release the associated synchronous resources.
        """
        if self._client is not None:
            with suppress(Exception):
                self._client.close()
            self._client = None
            self._collection = None

    async def close_async(self) -> None:
        """
        Release the associated asynchronous resources.
        """
        if self._async_client is not None:
            with suppress(Exception):
                await self._async_client.close()
            self._async_client = None
            self._async_collection = None

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        embedded_options = asdict(self._embedded_options) if self._embedded_options else None
        additional_config = (
            json.loads(self._additional_config.model_dump_json(by_alias=True)) if self._additional_config else None
        )

        return default_to_dict(
            self,
            url=self._url,
            grpc_host=self._grpc_host,
            grpc_port=self._grpc_port,
            grpc_secure=self._grpc_secure,
            collection_settings=self._collection_settings,
            auth_client_secret=self._auth_client_secret.to_dict() if self._auth_client_secret else None,
            additional_headers=self._additional_headers,
            embedded_options=embedded_options,
            additional_config=additional_config,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WeaviateDocumentStore":
        """
        Deserializes the component from a dictionary.

        :param data:
            The dictionary to deserialize from.
        :returns:
            The deserialized component.
        """
        if (auth_client_secret := data["init_parameters"].get("auth_client_secret")) is not None:
            data["init_parameters"]["auth_client_secret"] = AuthCredentials.from_dict(auth_client_secret)
        if (embedded_options := data["init_parameters"].get("embedded_options")) is not None:
            data["init_parameters"]["embedded_options"] = EmbeddedOptions(**embedded_options)
        if (additional_config := data["init_parameters"].get("additional_config")) is not None:
            data["init_parameters"]["additional_config"] = AdditionalConfig(**additional_config)
        return default_from_dict(
            cls,
            data,
        )

    def count_documents(self) -> int:
        """
        Returns the number of documents present in the DocumentStore.
        """
        total = self.collection.aggregate.over_all(total_count=True).total_count
        return total if total else 0

    async def count_documents_async(self) -> int:
        """
        Asynchronously returns the number of documents present in the DocumentStore.
        """
        collection = await self.async_collection
        total = (await collection.aggregate.over_all(total_count=True)).total_count
        return total if total else 0

    def count_documents_by_filter(self, filters: dict[str, Any]) -> int:
        """
        Returns the number of documents that match the provided filters.

        :param filters: The filters to apply to count documents.
            For filter syntax, see
            [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
        :returns: The number of documents that match the filters.
        """
        validate_filters(filters)
        weaviate_filter = convert_filters(filters)
        total = self.collection.aggregate.over_all(filters=weaviate_filter, total_count=True).total_count
        return total if total else 0

    async def count_documents_by_filter_async(self, filters: dict[str, Any]) -> int:
        """
        Asynchronously returns the number of documents that match the provided filters.

        :param filters: The filters to apply to count documents.
            For filter syntax, see
            [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
        :returns: The number of documents that match the filters.
        """
        validate_filters(filters)
        collection = await self.async_collection
        weaviate_filter = convert_filters(filters)
        result = await collection.aggregate.over_all(filters=weaviate_filter, total_count=True)
        return result.total_count if result.total_count else 0

    def get_metadata_fields_info(self) -> dict[str, dict[str, str]]:
        """
        Returns metadata field names and their types, excluding special fields.

        Special fields (content, blob_data, blob_mime_type, _original_id, score) are excluded
        as they are not user metadata fields.

        :returns: A dictionary where keys are field names and values are dictionaries
            containing type information, e.g.:
            ```python
            {
                'number': {'type': 'int'},
                'date': {'type': 'date'},
                'category': {'type': 'text'},
                'status': {'type': 'text'}
            }
            ```
        """
        config = self.collection.config.get()
        special_fields = {prop["name"] for prop in DOCUMENT_COLLECTION_PROPERTIES}
        fields_info = {}
        for prop in config.properties:
            if prop.name not in special_fields:
                data_type = str(prop.data_type.value) if hasattr(prop.data_type, "value") else str(prop.data_type)
                fields_info[prop.name] = {"type": data_type}
        return fields_info

    async def get_metadata_fields_info_async(self) -> dict[str, dict[str, str]]:
        """
        Asynchronously returns metadata field names and their types, excluding special fields.

        Special fields (content, blob_data, blob_mime_type, _original_id, score) are excluded
        as they are not user metadata fields.

        :returns: A dictionary where keys are field names and values are dictionaries
            containing type information, e.g.:
            ```python
            {
                'number': {'type': 'int'},
                'date': {'type': 'date'},
                'category': {'type': 'text'},
                'status': {'type': 'text'}
            }
            ```
        """
        collection = await self.async_collection
        config = await collection.config.get()
        special_fields = {prop["name"] for prop in DOCUMENT_COLLECTION_PROPERTIES}
        fields_info = {}
        for prop in config.properties:
            if prop.name not in special_fields:
                data_type = str(prop.data_type.value) if hasattr(prop.data_type, "value") else str(prop.data_type)
                fields_info[prop.name] = {"type": data_type}
        return fields_info

    def get_metadata_field_min_max(self, metadata_field: str) -> dict[str, Any]:
        """
        Returns the minimum and maximum values for a numeric or date metadata field.

        :param metadata_field: The metadata field name to get min/max for.
            Can be prefixed with 'meta.' (e.g., 'meta.year' or 'year').
        :returns: A dictionary with 'min' and 'max' keys containing the respective values.
        :raises ValueError: If the field is not found or doesn't support min/max operations.
        """
        field_name = _normalize_metadata_field_name(metadata_field)

        # Get field type from schema
        config = self.collection.config.get()
        field_type = None
        for prop in config.properties:
            if prop.name == field_name:
                field_type = prop.data_type
                break

        if field_type is None:
            msg = f"Field '{field_name}' not found in collection schema"
            raise ValueError(msg)

        data_type_str = str(field_type.value) if hasattr(field_type, "value") else str(field_type)

        # Build metrics based on type.
        # Explicit type annotation needed for mypy compatibility with Python 3.10,
        # which infers the type from the first assignment and fails on reassignment.
        metrics: _MetricsInteger | _MetricsNumber | _MetricsDate
        if data_type_str.lower() == "int":
            metrics = Metrics(field_name).integer(minimum=True, maximum=True)
        elif data_type_str.lower() == "number":
            metrics = Metrics(field_name).number(minimum=True, maximum=True)
        elif data_type_str.lower() == "date":
            metrics = Metrics(field_name).date_(minimum=True, maximum=True)
        else:
            msg = f"Field type '{data_type_str}' doesn't support min/max aggregation"
            raise ValueError(msg)

        result = self.collection.aggregate.over_all(return_metrics=metrics, total_count=True)
        if not result.total_count:
            return {"min": None, "max": None}
        field_metrics = result.properties.get(field_name)

        return {
            "min": getattr(field_metrics, "minimum", None) if field_metrics else None,
            "max": getattr(field_metrics, "maximum", None) if field_metrics else None,
        }

    async def get_metadata_field_min_max_async(self, metadata_field: str) -> dict[str, Any]:
        """
        Asynchronously returns the minimum and maximum values for a numeric or date metadata field.

        :param metadata_field: The metadata field name to get min/max for.
            Can be prefixed with 'meta.' (e.g., 'meta.year' or 'year').
        :returns: A dictionary with 'min' and 'max' keys containing the respective values.
        :raises ValueError: If the field is not found or doesn't support min/max operations.
        """
        field_name = _normalize_metadata_field_name(metadata_field)

        # Get field type from schema
        collection = await self.async_collection
        config = await collection.config.get()
        field_type = None
        for prop in config.properties:
            if prop.name == field_name:
                field_type = prop.data_type
                break

        if field_type is None:
            msg = f"Field '{field_name}' not found in collection schema"
            raise ValueError(msg)

        data_type_str = str(field_type.value) if hasattr(field_type, "value") else str(field_type)

        # Build metrics based on type.
        # Explicit type annotation needed for mypy compatibility with Python 3.10,
        # which infers the type from the first assignment and fails on reassignment.
        metrics: _MetricsInteger | _MetricsNumber | _MetricsDate
        if data_type_str.lower() == "int":
            metrics = Metrics(field_name).integer(minimum=True, maximum=True)
        elif data_type_str.lower() == "number":
            metrics = Metrics(field_name).number(minimum=True, maximum=True)
        elif data_type_str.lower() == "date":
            metrics = Metrics(field_name).date_(minimum=True, maximum=True)
        else:
            msg = f"Field type '{data_type_str}' doesn't support min/max aggregation"
            raise ValueError(msg)

        result = await collection.aggregate.over_all(return_metrics=metrics, total_count=True)
        if not result.total_count:
            return {"min": None, "max": None}
        field_metrics = result.properties.get(field_name)

        return {
            "min": getattr(field_metrics, "minimum", None) if field_metrics else None,
            "max": getattr(field_metrics, "maximum", None) if field_metrics else None,
        }

    def count_unique_metadata_by_filter(self, filters: dict[str, Any], metadata_fields: list[str]) -> dict[str, int]:
        """
        Returns the count of unique values for each specified metadata field.

        :param filters: The filters to apply when counting unique values.
            For filter syntax, see
            [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
        :param metadata_fields: List of metadata field names to count unique values for.
            Field names can be prefixed with 'meta.' (e.g., 'meta.category' or 'category').
        :returns: A dictionary mapping field names to counts of unique values.
        :raises ValueError: If any of the requested fields don't exist in the collection schema.
        """
        weaviate_filter = None
        if filters:
            validate_filters(filters)
            weaviate_filter = convert_filters(filters)

        normalized_fields = [_normalize_metadata_field_name(f) for f in metadata_fields]

        # Validate that all requested fields exist in the schema
        config = self.collection.config.get()
        schema_fields = {prop.name for prop in config.properties}
        missing_fields = [f for f in normalized_fields if f not in schema_fields]
        if missing_fields:
            msg = f"Fields not found in collection schema: {missing_fields}"
            raise ValueError(msg)

        result = {}
        for field in normalized_fields:
            agg_result = self.collection.aggregate.over_all(
                filters=weaviate_filter, group_by=GroupByAggregate(prop=field)
            )
            result[field] = len(agg_result.groups) if agg_result.groups else 0

        return result

    async def count_unique_metadata_by_filter_async(
        self, filters: dict[str, Any], metadata_fields: list[str]
    ) -> dict[str, int]:
        """
        Asynchronously returns the count of unique values for each specified metadata field.

        :param filters: The filters to apply when counting unique values.
            For filter syntax, see
            [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
        :param metadata_fields: List of metadata field names to count unique values for.
            Field names can be prefixed with 'meta.' (e.g., 'meta.category' or 'category').
        :returns: A dictionary mapping field names to counts of unique values.
        :raises ValueError: If any of the requested fields don't exist in the collection schema.
        """
        weaviate_filter = None
        if filters:
            validate_filters(filters)
            weaviate_filter = convert_filters(filters)

        collection = await self.async_collection

        normalized_fields = [_normalize_metadata_field_name(f) for f in metadata_fields]

        # Validate that all requested fields exist in the schema
        config = await collection.config.get()
        schema_fields = {prop.name for prop in config.properties}
        missing_fields = [f for f in normalized_fields if f not in schema_fields]
        if missing_fields:
            msg = f"Fields not found in collection schema: {missing_fields}"
            raise ValueError(msg)

        result = {}
        for field in normalized_fields:
            agg_result = await collection.aggregate.over_all(
                filters=weaviate_filter, group_by=GroupByAggregate(prop=field)
            )
            result[field] = len(agg_result.groups) if agg_result.groups else 0

        return result

    @staticmethod
    def _compute_field_unique_values(
        agg_result: Any, search_term: str | None, from_: int, size: int
    ) -> tuple[list[Any], int]:
        """
        Computes paginated unique values from a Weaviate group-by aggregation result.

        Weaviate's `like` filter only supports case-sensitive substring matching, so instead of
        filtering server-side (which would be case-sensitive), all groups are fetched unconditionally
        and `search_term` is applied here as a case-insensitive substring match in Python.

        :param agg_result: The group-by aggregation result, with one group per unique field value.
        :param search_term: Optional term to filter the values by, matched as a case-insensitive
            substring against each value.
        :param from_: The starting offset for pagination (0-indexed).
        :param size: The maximum number of unique values to return.
        :returns: A tuple of (paginated list of unique values in their original type, total count of
            unique values). See `get_metadata_field_unique_values`'s docstring for a caveat on scalar
            int fields - `agg_result`'s numeric group keys always decode as `float`.
        """
        all_values = [g.grouped_by.value for g in agg_result.groups] if agg_result.groups else []
        if search_term:
            search_term_lower = search_term.lower()
            all_values = [value for value in all_values if search_term_lower in str(value).lower()]
        all_values.sort(key=str)  # Sort for consistent pagination
        total_count = len(all_values)

        paginated_values = all_values[from_ : from_ + size]

        return paginated_values, total_count

    def get_metadata_field_unique_values(
        self,
        metadata_field: str,
        search_term: str | None = None,
        from_: int = 0,
        size: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[Any], int]:
        """
        Returns unique values for a metadata field with pagination support.

        :param metadata_field: The metadata field name to get unique values for.
            Can be prefixed with 'meta.' (e.g., 'meta.category' or 'category').
        :param search_term: Optional term to filter the metadata field's values by
            before returning them. If provided, only values of `metadata_field` that
            contain this term will be considered.
            Note: Uses case-insensitive substring matching (no stemming).
        :param from_: The starting offset for pagination (0-indexed). Defaults to 0.
        :param size: The maximum number of unique values to return. Defaults to 10.
        :param filters: Optional filters to restrict the documents considered.
        :returns: A tuple of (list of unique values in their original type, total count of unique values).

        **Note**: a scalar `int` metadata value comes back as `float`, not `int`. weaviate-client has no
        wire-protocol field for a scalar int - non-list properties are packed into a
        `google.protobuf.Struct`, whose `Value` type only has `number_value` (a double), so the int/float
        distinction is lost before the value reaches Weaviate. `GroupByAggregate` decodes numeric group
        keys the same way, so this holds even when the field's schema type is explicitly `DataType.INT`.
        List-valued int fields (e.g. `meta={"tags": [1, 2]}`) are unaffected - those go through a
        dedicated `IntArrayProperties` wire type instead.
        """
        field_name = _normalize_metadata_field_name(metadata_field)

        config = self.collection.config.get()
        schema_fields = {prop.name for prop in config.properties}
        if field_name not in schema_fields:
            # No document has ever written this field, so Weaviate's auto-schema never created a
            # property for it - there are no values to aggregate.
            return [], 0

        weaviate_filter = None
        if filters:
            validate_filters(filters)
            weaviate_filter = convert_filters(filters)

        # Weaviate's GroupByAggregate has a default limit of 100 groups.
        # We use the document count as the limit to ensure all unique values are retrieved,
        # since the number of unique values cannot exceed the number of documents.
        doc_count = self.collection.aggregate.over_all(filters=weaviate_filter, total_count=True).total_count or 0

        agg_result = self.collection.aggregate.over_all(
            filters=weaviate_filter, group_by=GroupByAggregate(prop=field_name, limit=doc_count)
        )

        return self._compute_field_unique_values(agg_result, search_term, from_, size)

    async def get_metadata_field_unique_values_async(
        self,
        metadata_field: str,
        search_term: str | None = None,
        from_: int = 0,
        size: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[Any], int]:
        """
        Asynchronously returns unique values for a metadata field with pagination support.

        :param metadata_field: The metadata field name to get unique values for.
            Can be prefixed with 'meta.' (e.g., 'meta.category' or 'category').
        :param search_term: Optional term to filter the metadata field's values by
            before returning them. If provided, only values of `metadata_field` that
            contain this term will be considered.
            Note: Uses case-insensitive substring matching (no stemming).
        :param from_: The starting offset for pagination (0-indexed). Defaults to 0.
        :param size: The maximum number of unique values to return. Defaults to 10.
        :param filters: Optional filters to restrict the documents considered.
        :returns: A tuple of (list of unique values in their original type, total count of unique values).

        **Note**: a scalar `int` metadata value comes back as `float`, not `int`. weaviate-client has no
        wire-protocol field for a scalar int - non-list properties are packed into a
        `google.protobuf.Struct`, whose `Value` type only has `number_value` (a double), so the int/float
        distinction is lost before the value reaches Weaviate. `GroupByAggregate` decodes numeric group
        keys the same way, so this holds even when the field's schema type is explicitly `DataType.INT`.
        List-valued int fields (e.g. `meta={"tags": [1, 2]}`) are unaffected - those go through a
        dedicated `IntArrayProperties` wire type instead.
        """
        field_name = _normalize_metadata_field_name(metadata_field)

        collection = await self.async_collection
        config = await collection.config.get()
        schema_fields = {prop.name for prop in config.properties}
        if field_name not in schema_fields:
            # No document has ever written this field, so Weaviate's auto-schema never created a
            # property for it - there are no values to aggregate.
            return [], 0

        weaviate_filter = None
        if filters:
            validate_filters(filters)
            weaviate_filter = convert_filters(filters)

        # Weaviate's GroupByAggregate has a default limit of 100 groups.
        # We use the document count as the limit to ensure all unique values are retrieved,
        # since the number of unique values cannot exceed the number of documents.
        doc_count_result = await collection.aggregate.over_all(filters=weaviate_filter, total_count=True)
        doc_count = doc_count_result.total_count or 0

        agg_result = await collection.aggregate.over_all(
            filters=weaviate_filter, group_by=GroupByAggregate(prop=field_name, limit=doc_count)
        )

        return self._compute_field_unique_values(agg_result, search_term, from_, size)

    @staticmethod
    def _to_data_object(document: Document) -> dict[str, Any]:
        """
        Converts a Document to a Weaviate data object ready to be saved.
        """
        data = document.to_dict()
        # Weaviate forces a UUID as an id.
        # We don't know if the id of our Document is a UUID or not, so we save it on a different field
        # and let Weaviate a UUID that we're going to ignore completely.
        data["_original_id"] = data.pop("id")
        if (blob := data.pop("blob")) is not None:
            # Weaviate wants the blob data as a base64 encoded string
            # See the official docs for more information:
            # https://weaviate.io/developers/weaviate/config-refs/datatypes#datatype-blob
            data["blob_data"] = base64.b64encode(bytes(blob.pop("data"))).decode()
            data["blob_mime_type"] = blob.pop("mime_type")
        # The embedding vector is stored separately from the rest of the data
        del data["embedding"]

        if "sparse_embedding" in data:
            sparse_embedding = data.pop("sparse_embedding", None)
            if sparse_embedding:
                logger.warning(
                    "Document {id} has the `sparse_embedding` field set,"
                    "but storing sparse embeddings in Weaviate is not currently supported."
                    "The `sparse_embedding` field will be ignored.",
                    id=data["_original_id"],
                )

        del data["multivector_embedding"]

        return data

    @staticmethod
    def _to_document(data: Object[dict[str, Any], None]) -> Document:
        """
        Converts a data object read from Weaviate into a Document.
        """
        document_data = data.properties
        document_data["id"] = document_data.pop("_original_id")
        if isinstance(data.vector, list):
            document_data["embedding"] = data.vector
        elif isinstance(data.vector, dict):
            document_data["embedding"] = data.vector.get(_DENSE_VECTOR)
            document_data["multivector_embedding"] = data.vector.get(_MULTIVECTOR)
        else:
            document_data["embedding"] = None

        if (blob_data := document_data.get("blob_data")) is not None:
            document_data["blob"] = {
                "data": base64.b64decode(blob_data),
                "mime_type": document_data.get("blob_mime_type"),
            }

        # We always delete these fields as they're not part of the Document dataclass
        document_data.pop("blob_data", None)
        document_data.pop("blob_mime_type", None)

        for key, value in document_data.items():
            if isinstance(value, dt.datetime):
                document_data[key] = value.strftime("%Y-%m-%dT%H:%M:%SZ")

        if weaviate_meta := getattr(data, "metadata", None):
            # Depending on the type of retrieval we get score from different fields.
            # score is returned when using BM25 retrieval.
            # certainty is returned when using embedding retrieval.
            if weaviate_meta.score is not None:
                document_data["score"] = weaviate_meta.score
            elif weaviate_meta.certainty is not None:
                document_data["score"] = weaviate_meta.certainty
            elif weaviate_meta.distance is not None:
                # MaxSim does not expose cosine certainty. Negate distance so higher scores are better.
                document_data["score"] = -weaviate_meta.distance

        return Document.from_dict(document_data)

    def _query(self) -> _ObjectIterator[dict[str, Any], None]:
        properties = [p.name for p in self.collection.config.get().properties]
        try:
            result = self.collection.iterator(include_vector=True, return_properties=properties)
        except weaviate.exceptions.WeaviateQueryError as e:
            msg = f"Failed to query documents in Weaviate. Error: {e.message}"
            raise DocumentStoreError(msg) from e
        return result

    async def _query_async(self) -> _ObjectAIterator[dict[str, Any], None]:
        collection = await self.async_collection
        properties = [p.name for p in (await collection.config.get()).properties]
        try:
            result = collection.iterator(include_vector=True, return_properties=properties)
        except weaviate.exceptions.WeaviateQueryError as e:
            msg = f"Failed to query documents in Weaviate. Error: {e.message}"
            raise DocumentStoreError(msg) from e
        return result

    def _query_with_filters(self, filters: dict[str, Any]) -> list[Object[dict[str, Any], None]]:
        properties = [p.name for p in self.collection.config.get().properties]
        # When querying with filters we need to paginate using limit and offset as using
        # a cursor with after is not possible. See the official docs:
        # https://weaviate.io/developers/weaviate/api/graphql/additional-operators#cursor-with-after
        #
        # Nonetheless there's also another issue, paginating with limit and offset is not efficient
        # and it's still restricted by the QUERY_MAXIMUM_RESULTS environment variable.
        # If the sum of limit and offset is greater than QUERY_MAXIMUM_RESULTS an error is raised.
        # See the official docs for more:
        # https://weaviate.io/developers/weaviate/api/graphql/additional-operators#performance-considerations
        offset = 0
        partial_result = None
        result = []
        # Keep querying until we get all documents matching the filters
        while partial_result is None or len(partial_result.objects) == DEFAULT_QUERY_LIMIT:
            try:
                partial_result = self.collection.query.fetch_objects(
                    filters=convert_filters(filters),
                    include_vector=True,
                    limit=DEFAULT_QUERY_LIMIT,
                    offset=offset,
                    return_properties=properties,
                )
            except weaviate.exceptions.WeaviateQueryError as e:
                msg = f"Failed to query documents in Weaviate. Error: {e.message}"
                raise DocumentStoreError(msg) from e
            result.extend(partial_result.objects)
            offset += DEFAULT_QUERY_LIMIT
        return result

    async def _query_with_filters_async(self, filters: dict[str, Any]) -> list[Object[dict[str, Any], None]]:
        collection = await self.async_collection
        properties = [p.name for p in (await collection.config.get()).properties]
        # When querying with filters we need to paginate using limit and offset as using
        # a cursor with after is not possible. See the official docs:
        # https://weaviate.io/developers/weaviate/api/graphql/additional-operators#cursor-with-after
        #
        # Nonetheless there's also another issue, paginating with limit and offset is not efficient
        # and it's still restricted by the QUERY_MAXIMUM_RESULTS environment variable.
        # If the sum of limit and offset is greater than QUERY_MAXIMUM_RESULTS an error is raised.
        # See the official docs for more:
        # https://weaviate.io/developers/weaviate/api/graphql/additional-operators#performance-considerations
        offset = 0
        partial_result = None
        result = []
        # Keep querying until we get all documents matching the filters
        while partial_result is None or len(partial_result.objects) == DEFAULT_QUERY_LIMIT:
            try:
                partial_result = await collection.query.fetch_objects(
                    filters=convert_filters(filters),
                    include_vector=True,
                    limit=DEFAULT_QUERY_LIMIT,
                    offset=offset,
                    return_properties=properties,
                )
            except weaviate.exceptions.WeaviateQueryError as e:
                msg = f"Failed to query documents in Weaviate. Error: {e.message}"
                raise DocumentStoreError(msg) from e
            result.extend(partial_result.objects)
            offset += DEFAULT_QUERY_LIMIT
        return result

    def filter_documents(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """
        Returns the documents that match the filters provided.

        For a detailed specification of the filters, refer to the
        DocumentStore.filter_documents() protocol documentation.

        Note: The ``contains`` filter operator is case-sensitive (substring
        matching). For case-insensitive matching, normalize the value before
        building the filter.

        Note: ``NOT`` over the ``contains`` operator is translated to Weaviate's
        native ``NOT``, which requires Weaviate 1.33 or later.

        Note: With the default `word` tokenization, filters on `content` with `==`, `!=`, `in` and
        `not in` don't test exact equality or match a phrase: `==` matches documents whose content contains
        all the words of the value, in any order, ignoring case and punctuation, so `"New York"` also matches
        `"York and New Jersey"`. `in` matches each of its values the same way. `!=` and `not in` exclude
        documents whose content contains any of the words. Filters on `content` are useful to select documents
        containing words; for relevance-ranked text search, use a retriever.

        :param filters: The filters to apply to the document list.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
        :returns: A list of Documents that match the given filters.
        """
        validate_filters(filters)

        result = []
        if filters:
            result = self._query_with_filters(filters)
            return [WeaviateDocumentStore._to_document(doc) for doc in result]
        result_iter = self._query()
        return [WeaviateDocumentStore._to_document(doc) for doc in result_iter]

    async def filter_documents_async(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """
        Asynchronously returns the documents that match the filters provided.

        For a detailed specification of the filters, refer to the
        DocumentStore.filter_documents() protocol documentation.

        Note: The ``contains`` filter operator is case-sensitive (substring
        matching). For case-insensitive matching, normalize the value before
        building the filter.

        Note: ``NOT`` over the ``contains`` operator is translated to Weaviate's
        native ``NOT``, which requires Weaviate 1.33 or later.

        Note: With the default `word` tokenization, filters on `content` with `==`, `!=`, `in` and
        `not in` don't test exact equality or match a phrase: `==` matches documents whose content contains
        all the words of the value, in any order, ignoring case and punctuation, so `"New York"` also matches
        `"York and New Jersey"`. `in` matches each of its values the same way. `!=` and `not in` exclude
        documents whose content contains any of the words. Filters on `content` are useful to select documents
        containing words; for relevance-ranked text search, use a retriever.

        :param filters: The filters to apply to the document list.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
        :returns: A list of Documents that match the given filters.
        """
        validate_filters(filters)

        result = []
        if filters:
            result = await self._query_with_filters_async(filters)
            return [WeaviateDocumentStore._to_document(doc) for doc in result]
        result_iter = await self._query_async()
        return [WeaviateDocumentStore._to_document(doc) async for doc in result_iter]

    @staticmethod
    def _handle_failed_objects(failed_objects: list[ErrorObject]) -> NoReturn:
        # We fall back to use the UUID if the _original_id is not present, this is just to be
        mapped_objects = {}
        for obj in failed_objects:
            properties = obj.object_.properties or {}
            # We get the object uuid just in case the _original_id is not present.
            # That's extremely unlikely to happen but let's stay on the safe side.
            id_ = properties.get("_original_id", obj.object_.uuid)
            mapped_objects[id_] = obj.message

        msg = "\n".join(
            [f"Failed to write object with id '{id_}'. Error: '{message}'" for id_, message in mapped_objects.items()]
        )
        raise DocumentStoreError(msg)

    @staticmethod
    def _document_vectors(document: Document) -> VECTORS | None:
        vectors: dict[str, list[float] | list[list[float]]] = {}
        if document.embedding is not None:
            vectors[_DENSE_VECTOR] = document.embedding
        if document.multivector_embedding is not None:
            vectors[_MULTIVECTOR] = document.multivector_embedding
        return vectors or None

    def _batch_write(self, documents: list[Document]) -> int:
        """
        Writes document to Weaviate in batches.

        Documents with the same id will be overwritten.
        Raises in case of errors.
        """

        with self.client.batch.dynamic() as batch:
            for doc in documents:
                if not isinstance(doc, Document):
                    msg = f"Expected a Document, got '{type(doc)}' instead."
                    raise ValueError(msg)

                batch.add_object(
                    properties=WeaviateDocumentStore._to_data_object(doc),
                    collection=self.collection.name,
                    uuid=generate_uuid5(doc.id),
                    vector=self._document_vectors(doc),
                )
        if failed_objects := self.client.batch.failed_objects:
            self._handle_failed_objects(failed_objects)

        # If the document already exists we get no status message back from Weaviate.
        # So we assume that all Documents were written.
        return len(documents)

    async def _batch_write_async(self, documents: list[Document]) -> int:
        """
        Asynchronously writes document to Weaviate in batches.

        Documents with the same id will be overwritten.
        Raises in case of errors.
        """
        client = await self.async_client

        async with client.batch.stream() as batch:
            for doc in documents:
                if not isinstance(doc, Document):
                    msg = f"Expected a Document, got '{type(doc)}' instead."
                    raise ValueError(msg)

                await batch.add_object(
                    properties=WeaviateDocumentStore._to_data_object(doc),
                    collection=(await self.async_collection).name,
                    uuid=generate_uuid5(doc.id),
                    vector=self._document_vectors(doc),
                )

        if failed_objects := client.batch.failed_objects:
            self._handle_failed_objects(failed_objects)

        # If the document already exists we get no status message back from Weaviate.
        # So we assume that all Documents were written.
        return len(documents)

    def _write(self, documents: list[Document], policy: DuplicatePolicy) -> int:
        """
        Writes documents to Weaviate using the specified policy.

        This doesn't use the batch API, so it's slower than _batch_write.
        If policy is set to SKIP it will skip any document that already exists.
        If policy is set to FAIL it will raise an exception if any of the documents already exists.
        """
        written = 0
        duplicate_errors_ids = []
        for doc in documents:
            if not isinstance(doc, Document):
                msg = f"Expected a Document, got '{type(doc)}' instead."
                raise ValueError(msg)

            if policy == DuplicatePolicy.SKIP and self.collection.data.exists(uuid=generate_uuid5(doc.id)):
                # This Document already exists, we skip it
                continue

            try:
                self.collection.data.insert(
                    uuid=generate_uuid5(doc.id),
                    properties=WeaviateDocumentStore._to_data_object(doc),
                    vector=self._document_vectors(doc),
                )

                written += 1
            except weaviate.exceptions.UnexpectedStatusCodeError:
                if policy == DuplicatePolicy.FAIL:
                    duplicate_errors_ids.append(doc.id)
        if duplicate_errors_ids:
            msg = f"IDs '{', '.join(duplicate_errors_ids)}' already exist in the document store."
            raise DuplicateDocumentError(msg)
        return written

    async def _write_async(self, documents: list[Document], policy: DuplicatePolicy) -> int:
        """
        Asynchronously writes documents to Weaviate using the specified policy.

        This doesn't use the batch API, so it's slower than _batch_write.
        If policy is set to SKIP it will skip any document that already exists.
        If policy is set to FAIL it will raise an exception if any of the documents already exists.
        """
        collection = await self.async_collection

        written = 0
        duplicate_errors_ids = []
        for doc in documents:
            if not isinstance(doc, Document):
                msg = f"Expected a Document, got '{type(doc)}' instead."
                raise ValueError(msg)

            if policy == DuplicatePolicy.SKIP and await (await self.async_collection).data.exists(
                uuid=generate_uuid5(doc.id)
            ):
                # This Document already exists, continue
                continue

            try:
                await collection.data.insert(
                    uuid=generate_uuid5(doc.id),
                    properties=WeaviateDocumentStore._to_data_object(doc),
                    vector=self._document_vectors(doc),
                )

                written += 1
            except weaviate.exceptions.UnexpectedStatusCodeError:
                if policy == DuplicatePolicy.FAIL:
                    duplicate_errors_ids.append(doc.id)

        if duplicate_errors_ids:
            msg = f"IDs '{', '.join(duplicate_errors_ids)}' already exist in the document store."
            raise DuplicateDocumentError(msg)
        return written

    def write_documents(self, documents: list[Document], policy: DuplicatePolicy = DuplicatePolicy.NONE) -> int:
        """
        Writes documents to Weaviate using the specified policy.

        We recommend using a OVERWRITE policy as it's faster than other policies for Weaviate since it uses
        the batch API.
        We can't use the batch API for other policies as it doesn't return any information whether the document
        already exists or not. That prevents us from returning errors when using the FAIL policy or skipping a
        Document when using the SKIP policy.

        :param documents:
            A list of documents to write into the document store.
        :param policy:
            DuplicatePolicy to apply when a document with the same ID already exists in the document store.

        :raises ValueError:
            When input is not valid.
        :raises DuplicateDocumentError:
            When duplicate documents are found and using a FAIL policy.
        :raises DocumentStoreError:
            When documents have failed to be batch written.

        :returns:
            The number of documents written.
        """
        if policy in [DuplicatePolicy.NONE, DuplicatePolicy.OVERWRITE]:
            return self._batch_write(documents)

        return self._write(documents, policy)

    async def write_documents_async(
        self, documents: list[Document], policy: DuplicatePolicy = DuplicatePolicy.NONE
    ) -> int:
        """
        Asynchronously writes documents to Weaviate using the specified policy.

        We recommend using a OVERWRITE policy as it's faster than other policies for Weaviate since it uses
        the batch API.
        We can't use the batch API for other policies as it doesn't return any information whether the document
        already exists or not. That prevents us from returning errors when using the FAIL policy or skipping a
        Document when using the SKIP policy.

        :param documents:
            A list of documents to write into the document store.
        :param policy:
            DuplicatePolicy to apply when a document with the same ID already exists in the document store.

        :raises ValueError:
            When input is not valid.
        :raises DuplicateDocumentError:
            When duplicate documents are found and using a FAIL policy.
        :raises DocumentStoreError:
            When documents have failed to be batch written.

        :returns:
            The number of documents written.
        """
        if policy in [DuplicatePolicy.NONE, DuplicatePolicy.OVERWRITE]:
            return await self._batch_write_async(documents)

        return await self._write_async(documents, policy)

    def delete_documents(self, document_ids: list[str]) -> None:
        """
        Deletes all documents with matching document_ids from the DocumentStore.

        :param document_ids: The object_ids to delete.
        """
        weaviate_ids = [generate_uuid5(doc_id) for doc_id in document_ids]
        self.collection.data.delete_many(where=weaviate.classes.query.Filter.by_id().contains_any(weaviate_ids))

    async def delete_documents_async(self, document_ids: list[str]) -> None:
        """
        Asynchronously deletes all documents with matching document_ids from the DocumentStore.

        :param document_ids: The object_ids to delete.
        """
        weaviate_ids = [generate_uuid5(doc_id) for doc_id in document_ids]
        collection = await self.async_collection
        await collection.data.delete_many(where=weaviate.classes.query.Filter.by_id().contains_any(weaviate_ids))

    def delete_all_documents(self, *, recreate_index: bool = False, batch_size: int = 1000) -> None:
        """
        Deletes all documents in a collection.

        If recreate_index is False, it keeps the collection but deletes documents iteratively.
        If recreate_index is True, the collection is dropped and faithfully recreated.
        This is recommended for performance reasons.

        :param recreate_index: Use drop and recreate strategy. (recommended for performance)
        :param batch_size: Only relevant if recreate_index is false. Defines the deletion batch size.
            Note that this parameter needs to be less or equal to the set `QUERY_MAXIMUM_RESULTS` variable
            set for the weaviate deployment (default is 10000).
            Reference: https://docs.weaviate.io/weaviate/manage-objects/delete#delete-all-objects
        """

        if recreate_index:
            # get current up-to-date config from server, so we can recreate the collection faithfully
            cfg = self.client.collections.get(self._collection_settings["class"]).config.get().to_dict()
            class_name = cfg.get("class", self._collection_settings["class"])

            self.client.collections.delete(class_name)
            self.client.collections.create_from_dict(cfg)

            self._collection_settings = cfg
            self._collection = self.client.collections.get(class_name)
            return

        uuids = []
        batch_size = max(1, int(batch_size))

        for obj in self.collection.iterator(return_properties=[], include_vector=False):
            uuids.append(obj.uuid)
            if len(uuids) >= batch_size:
                res = self.collection.data.delete_many(where=weaviate.classes.query.Filter.by_id().contains_any(uuids))
                if res.successful < len(uuids):
                    logger.warning(
                        "Not all documents in the batch have been deleted. "
                        "Make sure to specify a deletion `batch_size` which is less than `QUERY_MAXIMUM_RESULTS`.",
                    )
                uuids.clear()

        if uuids:
            res = self.collection.data.delete_many(where=weaviate.classes.query.Filter.by_id().contains_any(uuids))
            if res.successful < len(uuids):
                logger.warning(
                    "Not all documents have been deleted. "
                    "Make sure to specify a deletion `batch_size` which is less than `QUERY_MAXIMUM_RESULTS`.",
                )

    async def delete_all_documents_async(self, *, recreate_index: bool = False, batch_size: int = 1000) -> None:
        """
        Asynchronously deletes all documents in a collection.

        If recreate_index is False, it keeps the collection but deletes documents iteratively.
        If recreate_index is True, the collection is dropped and faithfully recreated.
        This is recommended for performance reasons.

        :param recreate_index: Use drop and recreate strategy. (recommended for performance)
        :param batch_size: Only relevant if recreate_index is false. Defines the deletion batch size.
            Note that this parameter needs to be less or equal to the set `QUERY_MAXIMUM_RESULTS` variable
            set for the weaviate deployment (default is 10000).
            Reference: https://docs.weaviate.io/weaviate/manage-objects/delete#delete-all-objects
        """
        client = await self.async_client

        if recreate_index:
            # get current up-to-date config from server, so we can recreate the collection faithfully
            cfg = (await client.collections.get(self._collection_settings["class"]).config.get()).to_dict()
            class_name = cfg.get("class", self._collection_settings["class"])

            await client.collections.delete(class_name)
            await client.collections.create_from_dict(cfg)

            self._collection_settings = cfg
            self._async_collection = client.collections.get(class_name)
            return

        uuids = []
        batch_size = max(1, int(batch_size))

        collection = await self.async_collection
        async for obj in collection.iterator(return_properties=[], include_vector=False):
            uuids.append(obj.uuid)
            if len(uuids) >= batch_size:
                res = await collection.data.delete_many(where=weaviate.classes.query.Filter.by_id().contains_any(uuids))
                if res.successful < len(uuids):
                    logger.warning(
                        "Not all documents in the batch have been deleted. "
                        "Make sure to specify a deletion `batch_size` which is less than `QUERY_MAXIMUM_RESULTS`.",
                    )
                uuids.clear()

        if uuids:
            res = await collection.data.delete_many(where=weaviate.classes.query.Filter.by_id().contains_any(uuids))
            if res.successful < len(uuids):
                logger.warning(
                    "Not all documents have been deleted. "
                    "Make sure to specify a deletion `batch_size` which is less than `QUERY_MAXIMUM_RESULTS`.",
                )

    def delete_by_filter(self, filters: dict[str, Any]) -> int:
        """
        Deletes all documents that match the provided filters.

        :param filters: The filters to apply to select documents for deletion.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
            Filters on `content` match words, not exact values, so they also select documents whose content
            contains the words of the value within longer text, in any order. See `filter_documents` for details.
        :returns: The number of documents deleted.
        """
        validate_filters(filters)

        try:
            weaviate_filter = convert_filters(filters)
            result = self.collection.data.delete_many(where=weaviate_filter)
            deleted_count = result.successful
            logger.info(
                "Deleted {n_docs} documents from collection '{collection}' using filters.",
                n_docs=deleted_count,
                collection=self.collection.name,
            )
            return deleted_count
        except weaviate.exceptions.WeaviateQueryError as e:
            msg = f"Failed to delete documents by filter in Weaviate. Error: {e.message}"
            raise DocumentStoreError(msg) from e
        except Exception as e:
            msg = f"Failed to delete documents by filter in Weaviate: {e!s}"
            raise DocumentStoreError(msg) from e

    async def delete_by_filter_async(self, filters: dict[str, Any]) -> int:
        """
        Asynchronously deletes all documents that match the provided filters.

        :param filters: The filters to apply to select documents for deletion.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
            Filters on `content` match words, not exact values, so they also select documents whose content
            contains the words of the value within longer text, in any order. See `filter_documents` for details.
        :returns: The number of documents deleted.
        """
        validate_filters(filters)

        try:
            collection = await self.async_collection
            weaviate_filter = convert_filters(filters)
            result = await collection.data.delete_many(where=weaviate_filter)
            deleted_count = result.successful
            logger.info(
                "Deleted {n_docs} documents from collection '{collection}' using filters.",
                n_docs=deleted_count,
                collection=collection.name,
            )
            return deleted_count
        except weaviate.exceptions.WeaviateQueryError as e:
            msg = f"Failed to delete documents by filter in Weaviate. Error: {e.message}"
            raise DocumentStoreError(msg) from e
        except Exception as e:
            msg = f"Failed to delete documents by filter in Weaviate: {e!s}"
            raise DocumentStoreError(msg) from e

    def update_by_filter(self, filters: dict[str, Any], meta: dict[str, Any]) -> int:
        """
        Updates the metadata of all documents that match the provided filters.

        :param filters: The filters to apply to select documents for updating.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
            Filters on `content` match words, not exact values, so they also select documents whose content
            contains the words of the value within longer text, in any order. See `filter_documents` for details.
        :param meta: The metadata fields to update. These will be merged with existing metadata.
        :returns: The number of documents updated.
        """
        validate_filters(filters)

        if not isinstance(meta, dict):
            msg = "Meta must be a dictionary"
            raise ValueError(msg)

        try:
            matching_objects = self._query_with_filters(filters)
            if not matching_objects:
                return 0

            # Update each object with the new metadata
            # Since metadata is stored flattened in Weaviate properties, we update properties directly
            updated_count = 0
            failed_updates = []

            for obj in matching_objects:
                try:
                    # Get current properties
                    current_properties = obj.properties.copy() if obj.properties else {}

                    # Update with new metadata values
                    # Note: metadata fields are stored directly in properties (flattened)
                    for key, value in meta.items():
                        current_properties[key] = value

                    # Update the object, preserving the vector
                    # Get the vector from the object to preserve it during replace
                    vector: VECTORS | None = None
                    if isinstance(obj.vector, (list, dict)):
                        vector = obj.vector

                    self.collection.data.replace(
                        uuid=obj.uuid,
                        properties=current_properties,
                        vector=vector,
                    )
                    updated_count += 1
                except Exception as e:
                    # Collect failed updates but continue with others
                    obj_properties = obj.properties or {}
                    id_ = obj_properties.get("_original_id", obj.uuid)
                    failed_updates.append((id_, str(e)))

            if failed_updates:
                msg = "\n".join(
                    [f"Failed to update object with id '{id_}'. Error: '{error}'" for id_, error in failed_updates]
                )
                raise DocumentStoreError(msg)

            logger.info(
                "Updated {n_docs} documents in collection '{collection}' using filters.",
                n_docs=updated_count,
                collection=self.collection.name,
            )
            return updated_count
        except weaviate.exceptions.WeaviateQueryError as e:
            msg = f"Failed to update documents by filter in Weaviate. Error: {e.message}"
            raise DocumentStoreError(msg) from e
        except Exception as e:
            msg = f"Failed to update documents by filter in Weaviate: {e!s}"
            raise DocumentStoreError(msg) from e

    async def update_by_filter_async(self, filters: dict[str, Any], meta: dict[str, Any]) -> int:
        """
        Asynchronously updates the metadata of all documents that match the provided filters.

        :param filters: The filters to apply to select documents for updating.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
            Filters on `content` match words, not exact values, so they also select documents whose content
            contains the words of the value within longer text, in any order. See `filter_documents` for details.
        :param meta: The metadata fields to update. These will be merged with existing metadata.
        :returns: The number of documents updated.
        """
        validate_filters(filters)

        if not isinstance(meta, dict):
            msg = "Meta must be a dictionary"
            raise ValueError(msg)

        try:
            collection = await self.async_collection
            weaviate_filter = convert_filters(filters)
            config = await collection.config.get()
            properties = [p.name for p in config.properties]

            # Query all objects matching the filter
            matching_objects = []
            offset = 0
            partial_result = None

            # Paginate through all matching objects
            # We include vector=True to preserve vectors when updating
            while partial_result is None or len(partial_result.objects) == DEFAULT_QUERY_LIMIT:
                partial_result = await collection.query.fetch_objects(
                    filters=weaviate_filter,
                    include_vector=True,
                    limit=DEFAULT_QUERY_LIMIT,
                    offset=offset,
                    return_properties=properties,
                )
                matching_objects.extend(partial_result.objects)
                offset += DEFAULT_QUERY_LIMIT

            if not matching_objects:
                return 0

            # Update each object with the new metadata
            # Since metadata is stored flattened in Weaviate properties, we update properties directly
            updated_count = 0
            failed_updates = []

            for obj in matching_objects:
                try:
                    # Get current properties
                    current_properties = obj.properties.copy() if obj.properties else {}

                    # Update with new metadata values
                    # Note: metadata fields are stored directly in properties (flattened)
                    for key, value in meta.items():
                        current_properties[key] = value

                    # Update the object, preserving the vector
                    # Get the vector from the object to preserve it during replace
                    vector: VECTORS | None = None
                    if isinstance(obj.vector, (list, dict)):
                        vector = obj.vector

                    await collection.data.replace(
                        uuid=obj.uuid,
                        properties=current_properties,
                        vector=vector,
                    )
                    updated_count += 1
                except Exception as e:
                    # Collect failed updates but continue with others
                    obj_properties = obj.properties or {}
                    id_ = obj_properties.get("_original_id", obj.uuid)
                    failed_updates.append((id_, str(e)))

            if failed_updates:
                msg = "\n".join(
                    [f"Failed to update object with id '{id_}'. Error: '{error}'" for id_, error in failed_updates]
                )
                raise DocumentStoreError(msg)

            logger.info(
                "Updated {n_docs} documents in collection '{collection}' using filters.",
                n_docs=updated_count,
                collection=collection.name,
            )
            return updated_count
        except weaviate.exceptions.WeaviateQueryError as e:
            msg = f"Failed to update documents by filter in Weaviate. Error: {e.message}"
            raise DocumentStoreError(msg) from e
        except Exception as e:
            msg = f"Failed to update documents by filter in Weaviate: {e!s}"
            raise DocumentStoreError(msg) from e

    def _bm25_retrieval(
        self, query: str, filters: dict[str, Any] | None = None, top_k: int | None = None
    ) -> list[Document]:
        properties = [p.name for p in self.collection.config.get().properties]
        result = self.collection.query.bm25(
            query=query,
            filters=convert_filters(filters) if filters else None,
            limit=top_k,
            include_vector=True,
            query_properties=["content"],
            return_properties=properties,
            return_metadata=["score"],
        )

        return [WeaviateDocumentStore._to_document(doc) for doc in result.objects]

    async def _bm25_retrieval_async(
        self, query: str, filters: dict[str, Any] | None = None, top_k: int | None = None
    ) -> list[Document]:
        collection = await self.async_collection
        config = await collection.config.get()
        properties = [p.name for p in config.properties]
        result = await collection.query.bm25(
            query=query,
            filters=convert_filters(filters) if filters else None,
            limit=top_k,
            include_vector=True,
            query_properties=["content"],
            return_properties=properties,
            return_metadata=["score"],
        )

        return [WeaviateDocumentStore._to_document(doc) for doc in result.objects]

    def _embedding_retrieval(
        self,
        query_embedding: list[float],
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        distance: float | None = None,
        certainty: float | None = None,
    ) -> list[Document]:
        if distance is not None and certainty is not None:
            msg = "Can't use 'distance' and 'certainty' parameters together"
            raise ValueError(msg)

        config = self.collection.config.get()
        properties = [p.name for p in config.properties]
        result = self.collection.query.near_vector(
            near_vector=query_embedding,
            target_vector=_DENSE_VECTOR if config.vector_config else None,
            distance=distance,
            certainty=certainty,
            include_vector=True,
            filters=convert_filters(filters) if filters else None,
            limit=top_k,
            return_properties=properties,
            return_metadata=["certainty"],
        )

        return [WeaviateDocumentStore._to_document(doc) for doc in result.objects]

    async def _embedding_retrieval_async(
        self,
        query_embedding: list[float],
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        distance: float | None = None,
        certainty: float | None = None,
    ) -> list[Document]:
        if distance is not None and certainty is not None:
            msg = "Can't use 'distance' and 'certainty' parameters together"
            raise ValueError(msg)

        collection = await self.async_collection
        config = await collection.config.get()
        properties = [p.name for p in config.properties]
        result = await collection.query.near_vector(
            near_vector=query_embedding,
            target_vector=_DENSE_VECTOR if config.vector_config else None,
            distance=distance,
            certainty=certainty,
            include_vector=True,
            filters=convert_filters(filters) if filters else None,
            limit=top_k,
            return_properties=properties,
            return_metadata=["certainty"],
        )

        return [WeaviateDocumentStore._to_document(doc) for doc in result.objects]

    def _multivector_embedding_retrieval(
        self,
        query_multivector_embedding: list[list[float]],
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        distance: float | None = None,
    ) -> list[Document]:
        result = self.collection.query.near_vector(
            near_vector=query_multivector_embedding,
            target_vector=_MULTIVECTOR,
            distance=distance,
            include_vector=True,
            filters=convert_filters(filters) if filters else None,
            limit=top_k,
            return_properties=[p.name for p in self.collection.config.get().properties],
            return_metadata=["distance"],
        )
        return [WeaviateDocumentStore._to_document(doc) for doc in result.objects]

    async def _multivector_embedding_retrieval_async(
        self,
        query_multivector_embedding: list[list[float]],
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        distance: float | None = None,
    ) -> list[Document]:
        collection = await self.async_collection
        result = await collection.query.near_vector(
            near_vector=query_multivector_embedding,
            target_vector=_MULTIVECTOR,
            distance=distance,
            include_vector=True,
            filters=convert_filters(filters) if filters else None,
            limit=top_k,
            return_properties=[p.name for p in (await collection.config.get()).properties],
            return_metadata=["distance"],
        )
        return [WeaviateDocumentStore._to_document(doc) for doc in result.objects]

    @staticmethod
    def _prepare_hybrid_vectors(
        query_embedding: list[float] | None,
        query_multivector_embedding: list[list[float]] | None,
        vector_weights: dict[str, float] | None,
    ) -> tuple[
        list[float] | list[list[float]] | dict[str, list[float] | list[list[float]]],
        TargetVectorJoinType | None,
    ]:
        if query_embedding is not None and query_multivector_embedding is not None:
            vectors: dict[str, list[float] | list[list[float]]] = {
                _DENSE_VECTOR: query_embedding,
                _MULTIVECTOR: query_multivector_embedding,
            }
            weights = vector_weights if vector_weights is not None else {_DENSE_VECTOR: 0.5, _MULTIVECTOR: 0.5}
            if set(weights) != set(vectors):
                msg = "vector_weights must contain exactly 'default' and 'multi_vector'."
                raise ValueError(msg)
            return vectors, TargetVectors.relative_score(dict(weights))
        if query_multivector_embedding is not None:
            return query_multivector_embedding, _MULTIVECTOR
        if query_embedding is None:
            msg = "Provide query_embedding or query_multivector_embedding."
            raise ValueError(msg)
        return query_embedding, None

    def _hybrid_retrieval(
        self,
        query: str,
        query_embedding: list[float] | None = None,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        alpha: float = 0.7,
        max_vector_distance: float | None = None,
        *,
        query_multivector_embedding: list[list[float]] | None = None,
        vector_weights: dict[str, float] | None = None,
    ) -> list[Document]:
        vector, target = self._prepare_hybrid_vectors(query_embedding, query_multivector_embedding, vector_weights)
        config = self.collection.config.get()
        properties = [p.name for p in config.properties]
        result = self.collection.query.hybrid(
            query=query,
            vector=vector,
            target_vector=target or (_DENSE_VECTOR if config.vector_config else None),
            alpha=alpha,
            filters=convert_filters(filters) if filters else None,
            limit=top_k,
            max_vector_distance=max_vector_distance,
            include_vector=True,
            query_properties=["content"],
            return_properties=properties,
            return_metadata=["score"],
        )

        return [WeaviateDocumentStore._to_document(doc) for doc in result.objects]

    async def _hybrid_retrieval_async(
        self,
        query: str,
        query_embedding: list[float] | None = None,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        alpha: float = 0.7,
        max_vector_distance: float | None = None,
        *,
        query_multivector_embedding: list[list[float]] | None = None,
        vector_weights: dict[str, float] | None = None,
    ) -> list[Document]:
        vector, target = self._prepare_hybrid_vectors(query_embedding, query_multivector_embedding, vector_weights)
        collection = await self.async_collection
        config = await collection.config.get()
        properties = [p.name for p in config.properties]
        result = await collection.query.hybrid(
            query=query,
            vector=vector,
            target_vector=target or (_DENSE_VECTOR if config.vector_config else None),
            alpha=alpha,
            filters=convert_filters(filters) if filters else None,
            limit=top_k,
            max_vector_distance=max_vector_distance,
            include_vector=True,
            query_properties=["content"],
            return_properties=properties,
            return_metadata=["score"],
        )

        return [WeaviateDocumentStore._to_document(doc) for doc in result.objects]
