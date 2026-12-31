# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from contextlib import suppress
from typing import Any, Literal, cast

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.AsyncCollection import AsyncCollection
from chromadb.api.types import GetResult, Metadata, OneOrMany, QueryResult
from chromadb.config import Settings
from haystack import default_from_dict, default_to_dict, logging
from haystack.dataclasses import Document
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils.misc import _normalize_metadata_field_name

from .filters import _convert_filters
from .utils import get_embedding_function

logger = logging.getLogger(__name__)


VALID_DISTANCE_FUNCTIONS = "l2", "cosine", "ip"
# Supported ChromaDB metadata values can be found here: https://cookbook.chromadb.dev/core/concepts/#metadata
SUPPORTED_TYPES_FOR_METADATA_VALUES = str, int, float, bool
SUPPORTED_METADATA_VALUES_TYPE = str | int | float | bool


def _dedup_key(value: Any) -> Any:
    """
    Return a hashable key for comparing metadata values by type and value.

    Chroma can store list metadata, and lists are not hashable, so they are keyed by the
    keys of their items. Nested values such as `[1]` and `[True]` remain distinct.
    """
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_dedup_key(item) for item in value))
    return (type(value), value)


class ChromaDocumentStore:
    """
    A document store using [Chroma](https://docs.trychroma.com/) as the backend.

    We use the `collection.get` API to implement the document store protocol,
    the `collection.search` API will be used in the retriever instead.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_function: str = "default",
        persist_path: str | None = None,
        host: str | None = None,
        port: int | None = None,
        distance_function: Literal["l2", "cosine", "ip"] = "l2",
        metadata: dict | None = None,
        client_settings: dict[str, Any] | None = None,
        **embedding_function_params: Any,
    ) -> None:
        """
        Creates a new ChromaDocumentStore instance.

        It is meant to be connected to a Chroma collection.

        Note: for the component to be part of a serializable pipeline, the __init__
        parameters must be serializable, reason why we use a registry to configure the
        embedding function passing a string.

        :param collection_name: the name of the collection to use in the database.
        :param embedding_function: the name of the embedding function to use to embed the query
        :param persist_path: Path for local persistent storage. Cannot be used in combination with `host` and `port`.
            If none of `persist_path`, `host`, and `port` is specified, the database will be `in-memory`.
        :param host: The host address for the remote Chroma HTTP client connection. Cannot be used with `persist_path`.
        :param port: The port number for the remote Chroma HTTP client connection. Cannot be used with `persist_path`.
        :param distance_function: The distance metric for the embedding space.
            Chroma returns a distance for each match, which is converted into a score where a higher score means
            a closer match. If the collection already exists, its own distance metric decides the scores.
            - `"l2"` computes the squared Euclidean distance `d` between vectors, and the score is `1 / (1 + d)`,
            in the range (0, 1].
            - `"cosine"` computes the cosine distance between vectors, and the score is the cosine similarity,
            between -1 and 1.
            - `"ip"` stands for inner product, and the score is the inner product of the vectors.
            **Note**: `distance_function` can only be set during the creation of a collection.
            To change the distance metric of an existing collection, consider cloning the collection.
        :param metadata: a dictionary of chromadb collection parameters passed directly to chromadb's client
            method `create_collection`. If it contains the key `"hnsw:space"`, the value will take precedence over the
            `distance_function` parameter above.
        :param client_settings: a dictionary of Chroma Settings configuration options passed to
            `chromadb.config.Settings`. These settings configure the underlying Chroma client behavior.
            For available options, see [Chroma's config.py](https://github.com/chroma-core/chroma/blob/main/chromadb/config.py).
            **Note**: specifying these settings may interfere with standard client initialization parameters.
            This option is intended for advanced customization.
        :param embedding_function_params: additional parameters to pass to the embedding function.
        """

        if distance_function not in VALID_DISTANCE_FUNCTIONS:
            error_message = (
                f"Invalid distance_function: '{distance_function}' for the collection. "
                f"Valid options are: {VALID_DISTANCE_FUNCTIONS}."
            )
            raise ValueError(error_message)

        # Store the params for marshalling
        self._collection_name = collection_name
        self._embedding_function = embedding_function
        self._embedding_func = get_embedding_function(embedding_function, **embedding_function_params)
        self._embedding_function_params = embedding_function_params
        self._distance_function = distance_function
        self._metadata = metadata
        self._client_settings = client_settings

        self._persist_path = persist_path
        self._host = host
        self._port = port

        self._client: ClientAPI | None = None
        self._collection: chromadb.Collection | None = None
        self._async_collection: AsyncCollection | None = None

    def _ensure_initialized(self) -> None:
        if not self._collection:
            # Create the client instance
            if self._persist_path and (self._host or self._port is not None):
                error_message = (
                    "You must specify `persist_path` for local persistent storage or, "
                    "alternatively, `host` and `port` for remote HTTP client connection. "
                    "You cannot specify both options."
                )
                raise ValueError(error_message)

            # Use dict to conditionally pass settings because Chroma doesn't accept settings=None
            client_kwargs: dict[str, Any] = {}
            if self._client_settings:
                try:
                    client_kwargs["settings"] = Settings(**self._client_settings)
                except ValueError as e:
                    msg = f"Invalid client_settings ({self._client_settings}): {e}"
                    raise ValueError(msg) from e

            if self._host and self._port is not None:
                # Remote connection via HTTP client
                client = chromadb.HttpClient(
                    host=self._host,
                    port=self._port,
                    **client_kwargs,
                )
            elif self._persist_path is None:
                # In-memory storage
                client = chromadb.Client(**client_kwargs)
            else:
                # Local persistent storage
                client = chromadb.PersistentClient(path=self._persist_path, **client_kwargs)

            self._client = client

            # Build the collection metadata locally so `self._metadata` stays exactly as the user passed it.
            # This keeps `to_dict()` deterministic and avoids mutating a user-supplied dict in place.
            collection_metadata = dict(self._metadata) if self._metadata else {}
            collection_metadata.setdefault("hnsw:space", self._distance_function)

            existing_collection_names = [c.name for c in client.list_collections()]
            if self._collection_name in existing_collection_names:
                self._collection = client.get_collection(
                    self._collection_name,
                    embedding_function=self._embedding_func,
                )

                if collection_metadata != self._collection.metadata:
                    logger.warning(
                        "Collection already exists. The `distance_function` and `metadata` parameters will be ignored."
                    )
            else:
                self._collection = client.create_collection(
                    name=self._collection_name,
                    metadata=collection_metadata,
                    embedding_function=self._embedding_func,
                )

    async def _ensure_initialized_async(self) -> None:
        if not self._async_collection:
            if self._host is None or self._port is None:
                error_message = (
                    "Async support in Chroma is only available for remote connections. "
                    "You must specify `host` and `port` for remote asynchronous HTTP client connection. "
                )
                raise ValueError(error_message)

            # Use dict to conditionally pass settings because Chroma doesn't accept settings=None
            client_kwargs: dict[str, Any] = {}
            if self._client_settings:
                try:
                    client_kwargs["settings"] = Settings(**self._client_settings)
                except ValueError as e:
                    msg = f"Invalid client_settings ({self._client_settings}): {e}"
                    raise ValueError(msg) from e

            client = await chromadb.AsyncHttpClient(
                host=self._host,
                port=self._port,
                **client_kwargs,
            )

            self._async_client = client  # store client for potential future use

            # Build the collection metadata locally so `self._metadata` stays exactly as the user passed it.
            # This keeps `to_dict()` deterministic and avoids mutating a user-supplied dict in place.
            collection_metadata = dict(self._metadata) if self._metadata else {}
            collection_metadata.setdefault("hnsw:space", self._distance_function)

            collection = await client.list_collections()
            existing_collection_names = [c.name for c in collection]
            if self._collection_name in existing_collection_names:
                self._async_collection = await client.get_collection(
                    self._collection_name,
                    embedding_function=self._embedding_func,
                )

                if collection_metadata != self._async_collection.metadata:
                    logger.warning(
                        "Collection already exists. The `distance_function` and `metadata` parameters will be ignored."
                    )
            else:
                self._async_collection = await client.create_collection(
                    name=self._collection_name,
                    metadata=collection_metadata,
                    embedding_function=self._embedding_func,
                )

    def close(self) -> None:
        """Release the associated synchronous resources."""
        if self._client is not None:
            with suppress(Exception):
                # `close` is not declared on the `ClientAPI` interface, but the concrete Chroma clients implement it
                self._client.close()  # type: ignore[attr-defined]
            self._client = None
            self._collection = None

    @staticmethod
    def _prepare_get_kwargs(filters: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Prepare kwargs for Chroma get operations.
        """
        kwargs: dict[str, Any] = {"include": ["embeddings", "documents", "metadatas"]}

        if filters:
            chroma_filter = _convert_filters(filters)
            kwargs["where"] = chroma_filter.where

            if chroma_filter.ids:
                kwargs["ids"] = chroma_filter.ids
            if chroma_filter.where_document:
                kwargs["where_document"] = chroma_filter.where_document

        return kwargs

    @staticmethod
    def _prepare_query_kwargs(filters: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Prepare kwargs for Chroma query operations.
        """
        if not filters:
            return {"include": ["embeddings", "documents", "metadatas", "distances"]}

        chroma_filters = _convert_filters(filters=filters)
        kwargs: dict[str, Any] = {
            "where": chroma_filters.where,
            "where_document": chroma_filters.where_document,
            "include": ["embeddings", "documents", "metadatas", "distances"],
        }
        if chroma_filters.ids:
            kwargs["ids"] = chroma_filters.ids
            # Without `where`, Chroma raises an internal error for an unknown id. This one matches every document.
            kwargs["where"] = {"$or": [{"id": {"$eq": ""}}, {"id": {"$ne": ""}}]}
        return kwargs

    @staticmethod
    def _infer_type_from_value(value: Any) -> str:
        """
        Infers the Chroma/OpenSearch-compatible type from a metadata value.

        Returns types matching OpenSearch format for consistency:
        - 'keyword' for strings
        - 'long' for integers
        - 'float' for floats
        - 'boolean' for booleans

        :param value: The value to infer the type from.
        :returns: The inferred type as a string.
        """
        if isinstance(value, bool):
            return "boolean"
        elif isinstance(value, int):
            return "long"
        elif isinstance(value, float):
            return "float"
        elif isinstance(value, str):
            return "keyword"
        else:
            return "keyword"  # fallback

    @staticmethod
    def _count_unique_metadata(
        metadatas: list[Metadata] | None,
        normalized_fields: list[str],
    ) -> dict[str, int]:
        """
        Counts unique values for each specified metadata field.

        :param metadatas: List of metadata mappings from a Chroma get result.
        :param normalized_fields: List of field names to count unique values for.
        :returns: A dictionary mapping each field name to the count of its unique values.
        """
        if not metadatas:
            return dict.fromkeys(normalized_fields, 0)

        unique_counts = {}
        for field in normalized_fields:
            values = {
                _dedup_key(meta.get(field))
                for meta in metadatas
                if meta and field in meta and meta.get(field) is not None
            }
            unique_counts[field] = len(values)

        return unique_counts

    @staticmethod
    def _build_fields_info(metadatas: list[Metadata] | None) -> dict[str, dict[str, str]]:
        """
        Builds field type information by inferring types from metadata values.

        :param metadatas: List of metadata mappings from a Chroma get result.
        :returns: A dictionary mapping field names to their inferred type information.
        """
        if not metadatas:
            return {}

        field_info: dict[str, dict[str, str]] = {}

        for meta in metadatas:
            if not meta:
                continue

            for field_name, value in meta.items():
                if value is not None and field_name not in field_info:
                    field_info[field_name] = {"type": ChromaDocumentStore._infer_type_from_value(value)}

        return field_info

    @staticmethod
    def _compute_field_min_max(
        metadatas: list[Metadata] | None,
        field_name: str,
    ) -> dict[str, Any]:
        """
        Computes the minimum and maximum values for a metadata field.

        :param metadatas: List of metadata mappings from a Chroma get result.
        :param field_name: The metadata field name to compute min/max for.
        :returns: A dictionary with "min" and "max" keys.
        """
        if not metadatas:
            return {"min": None, "max": None}

        values: list[str | int | float] = []
        for meta in metadatas:
            if meta and field_name in meta:
                val = meta.get(field_name)
                if isinstance(val, str | int | float):
                    values.append(val)

        if not values:
            return {"min": None, "max": None}

        return {"min": min(values), "max": max(values)}

    @staticmethod
    def _compute_field_unique_values(
        result: GetResult,
        field_name: str,
        search_term: str | None,
        from_: int,
        size: int,
    ) -> tuple[list[Any], int]:
        """
        Computes paginated unique values for a metadata field from a Chroma get result.

        :param result: The full GetResult from a Chroma collection get operation.
        :param field_name: The metadata field name to collect unique values for.
        :param search_term: Optional search term to filter by, matched as a case-insensitive
            substring against the value of `field_name`.
        :param from_: The offset to start returning values from.
        :param size: The maximum number of unique values to return.
        :returns: A tuple of the paginated unique values (in their original type) list and the total count.
        """
        metadatas = result.get("metadatas", [])

        if not metadatas:
            return [], 0

        if search_term:
            search_term_lower = search_term.lower()
            metadatas = [
                meta
                for meta in metadatas
                if meta
                and field_name in meta
                and meta.get(field_name) is not None
                and search_term_lower in str(meta.get(field_name)).lower()
            ]

        if not metadatas:
            return [], 0

        seen: set[Any] = set()
        unique_values: list[Any] = []
        for meta in metadatas:
            if not meta or field_name not in meta:
                continue
            value = meta.get(field_name)
            if value is None:
                continue
            dedup_key = _dedup_key(value)
            if dedup_key not in seen:
                seen.add(dedup_key)
                unique_values.append(value)

        sorted_values = sorted(unique_values, key=str)
        total_count = len(sorted_values)
        end = from_ + size
        paginated_values = sorted_values[from_:end]

        return paginated_values, total_count

    def count_documents(self) -> int:
        """
        Returns how many documents are present in the document store.

        :returns: how many documents are present in the document store.
        """
        self._ensure_initialized()
        assert self._collection is not None
        return self._collection.count()

    async def count_documents_async(self) -> int:
        """
        Asynchronously returns how many documents are present in the document store.

        Asynchronous methods are only supported for HTTP connections.

        :returns: how many documents are present in the document store.
        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None
        value = await self._async_collection.count()

        return value

    def filter_documents(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """
        Returns the documents that match the filters provided.

        For a detailed specification of the filters,
        refer to the [documentation](https://docs.haystack.deepset.ai/docs/metadata-filtering).

        :param filters: the filters to apply to the document list.
        :returns: a list of Documents that match the given filters.
        """
        self._ensure_initialized()
        assert self._collection is not None

        kwargs = ChromaDocumentStore._prepare_get_kwargs(filters)
        result = self._collection.get(**kwargs)

        return self._get_result_to_documents(result)

    async def filter_documents_async(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """
        Asynchronously returns the documents that match the filters provided.

        Asynchronous methods are only supported for HTTP connections.

        For a detailed specification of the filters,
        refer to the [documentation](https://docs.haystack.deepset.ai/docs/metadata-filtering).

        :param filters: the filters to apply to the document list.
        :returns: a list of Documents that match the given filters.
        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None

        kwargs = ChromaDocumentStore._prepare_get_kwargs(filters)
        result = await self._async_collection.get(**kwargs)

        return self._get_result_to_documents(result)

    @staticmethod
    def _is_supported_metadata_value(value: Any) -> bool:
        """
        Checks whether Chroma can store a metadata value.

        Chroma stores `str`, `int`, `float` and `bool` values, and non-empty lists whose items all share one of those
        types.
        """
        if isinstance(value, SUPPORTED_TYPES_FOR_METADATA_VALUES):
            return True
        return (
            isinstance(value, list)
            and len(value) > 0
            and type(value[0]) in SUPPORTED_TYPES_FOR_METADATA_VALUES
            and all(isinstance(item, type(value[0])) for item in value)
        )

    @staticmethod
    def _filter_metadata(
        meta: dict[str, Any],
    ) -> dict[str, SUPPORTED_METADATA_VALUES_TYPE | list[SUPPORTED_METADATA_VALUES_TYPE] | None]:
        """
        Filters metadata to only include supported types for Chroma.

        returns:
            A new dictionary with only valid metadata values.
        """
        valid_meta: dict[str, SUPPORTED_METADATA_VALUES_TYPE | list[SUPPORTED_METADATA_VALUES_TYPE] | None] = {}
        discarded_keys = []

        for k, v in meta.items():
            if v is None or ChromaDocumentStore._is_supported_metadata_value(v):
                valid_meta[k] = v
            else:
                discarded_keys.append(k)

        if discarded_keys:
            logger.warning(
                "Metadata contains values of unsupported types for the keys: {keys}. "
                "These items will be discarded. Supported types are: {types}.",
                keys=", ".join(discarded_keys),
                types=", ".join([t.__name__ for t in SUPPORTED_TYPES_FOR_METADATA_VALUES]),
            )

        return valid_meta

    @staticmethod
    def _prepare_metadata_update(
        matching_docs: list[Document], meta: dict[str, Any]
    ) -> tuple[list[str], list[Metadata]]:
        """
        Prepares document IDs and updated metadata for batch update operations.

        :param matching_docs: List of documents to update.
        :param meta: New metadata to merge with existing document metadata.
        :returns: Tuple of (ids_to_update, updated_metadata).
        """
        ids_to_update = []
        updated_metadata: list[Metadata] = []

        for doc in matching_docs:
            ids_to_update.append(doc.id)
            current_meta = doc.meta or {}
            updated_meta = {**current_meta, **meta}
            filtered_meta = ChromaDocumentStore._filter_metadata(updated_meta)
            updated_metadata.append(cast(Metadata, filtered_meta))

        return ids_to_update, updated_metadata

    @staticmethod
    def _convert_document_to_chroma(doc: Document) -> dict[str, Any] | None:
        """
        Converts a Haystack Document to a Chroma document.
        """
        if not isinstance(doc, Document):
            msg = "param 'documents' must contain a list of objects of type Document"
            raise ValueError(msg)

        if doc.content is None:
            logger.warning(
                "ChromaDocumentStore cannot store documents with `content=None`. "
                "Document with id {doc_id} will be skipped.",
                doc_id=doc.id,
            )
            return None
        elif hasattr(doc, "blob") and doc.blob is not None:
            logger.warning(
                "Document with id {doc_id} contains the `blob` field. "
                "ChromaDocumentStore cannot store `blob` fields. "
                "This field will be ignored.",
                doc_id=doc.id,
            )
        data: dict[str, Any] = {"ids": [doc.id], "documents": [doc.content]}

        if doc.meta:
            valid_meta: dict[str, SUPPORTED_METADATA_VALUES_TYPE | list[SUPPORTED_METADATA_VALUES_TYPE]] = {}
            discarded_keys = []

            for k, v in doc.meta.items():
                if ChromaDocumentStore._is_supported_metadata_value(v):
                    valid_meta[k] = v
                else:
                    discarded_keys.append(k)

            if discarded_keys:
                logger.warning(
                    "Document {doc_id} contains `meta` values of unsupported types for the keys: {keys}. "
                    "These items will be discarded. Supported types are: {types}.",
                    doc_id=doc.id,
                    keys=", ".join(discarded_keys),
                    types=", ".join([t.__name__ for t in SUPPORTED_TYPES_FOR_METADATA_VALUES]),
                )

            if valid_meta:
                data["metadatas"] = [valid_meta]

        if doc.embedding is not None:
            data["embeddings"] = [doc.embedding]

        if hasattr(doc, "sparse_embedding") and doc.sparse_embedding is not None:
            logger.warning(
                "Document {doc_id} has the `sparse_embedding` field set, "
                "but storing sparse embeddings in Chroma is not currently supported. "
                "The `sparse_embedding` field will be ignored.",
                doc_id=doc.id,
            )

        return data

    def write_documents(
        self,
        documents: list[Document],
        policy: DuplicatePolicy = DuplicatePolicy.NONE,
    ) -> int:
        """
        Writes documents into the store.

        :param documents:
            A list of documents to write into the document store.
        :param policy:
            How to handle documents whose `id` already exists in the store:
            - `NONE` (default): treated as `FAIL`.
            - `OVERWRITE`: replace the existing document.
            - `SKIP`: keep the existing document and skip the new one. An `id` repeated within
              `documents` is written once.
            - `FAIL`: raise `DuplicateDocumentError`.

        :raises ValueError:
            When input is not valid.
        :raises DuplicateDocumentError:
            When `policy` is `FAIL` (or `NONE`) and any document `id` already exists or is repeated
            within `documents`.

        :returns:
            The number of documents written.
        """
        self._ensure_initialized()
        assert self._collection is not None

        if policy == DuplicatePolicy.NONE:
            policy = DuplicatePolicy.FAIL

        chroma_payloads: list[dict[str, Any]] = [
            p for p in (ChromaDocumentStore._convert_document_to_chroma(doc) for doc in documents) if p is not None
        ]
        if not chroma_payloads:
            return 0

        ids = list(dict.fromkeys(payload["ids"][0] for payload in chroma_payloads))
        if policy == DuplicatePolicy.OVERWRITE:
            existing = self._collection.get(ids=ids, include=["metadatas"])
            for payload in self._overwrite_payloads(chroma_payloads, existing):
                self._collection.upsert(**payload)
            return len(chroma_payloads)

        existing = self._collection.get(ids=ids)
        payloads_to_write = self._apply_duplicate_policy(chroma_payloads, set(existing["ids"]), policy)
        for payload in payloads_to_write:
            self._collection.add(**payload)

        return len(payloads_to_write)

    async def write_documents_async(
        self,
        documents: list[Document],
        policy: DuplicatePolicy = DuplicatePolicy.NONE,
    ) -> int:
        """
        Asynchronously writes documents into the store.

        Asynchronous methods are only supported for HTTP connections.

        :param documents:
            A list of documents to write into the document store.
        :param policy:
            How to handle documents whose `id` already exists in the store:
            - `NONE` (default): treated as `FAIL`.
            - `OVERWRITE`: replace the existing document.
            - `SKIP`: keep the existing document and skip the new one. An `id` repeated within
              `documents` is written once.
            - `FAIL`: raise `DuplicateDocumentError`.

        :raises ValueError:
            When input is not valid.
        :raises DuplicateDocumentError:
            When `policy` is `FAIL` (or `NONE`) and any document `id` already exists or is repeated
            within `documents`.

        :returns:
            The number of documents written.
        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None

        if policy == DuplicatePolicy.NONE:
            policy = DuplicatePolicy.FAIL

        chroma_payloads: list[dict[str, Any]] = [
            p for p in (ChromaDocumentStore._convert_document_to_chroma(doc) for doc in documents) if p is not None
        ]
        if not chroma_payloads:
            return 0

        ids = list(dict.fromkeys(payload["ids"][0] for payload in chroma_payloads))
        if policy == DuplicatePolicy.OVERWRITE:
            existing = await self._async_collection.get(ids=ids, include=["metadatas"])
            for payload in self._overwrite_payloads(chroma_payloads, existing):
                await self._async_collection.upsert(**payload)
            return len(chroma_payloads)

        existing = await self._async_collection.get(ids=ids)
        payloads_to_write = self._apply_duplicate_policy(chroma_payloads, set(existing["ids"]), policy)
        for payload in payloads_to_write:
            await self._async_collection.add(**payload)

        return len(payloads_to_write)

    @staticmethod
    def _overwrite_payloads(payloads: list[dict[str, Any]], existing: GetResult) -> list[dict[str, Any]]:
        """Prepare upsert payloads that clear obsolete metadata keys."""
        prepared = []
        stored_metadata = dict(zip(existing["ids"], existing["metadatas"] or [], strict=True))
        for payload in payloads:
            doc_id = payload["ids"][0]
            new_metadata = payload["metadatas"][0] if "metadatas" in payload else {}
            previous_metadata = stored_metadata.get(doc_id) or {}

            # Chroma removes a key only when the upsert explicitly sets it to None.
            metadata_update = new_metadata.copy()
            for key in previous_metadata:
                if key not in new_metadata:
                    metadata_update[key] = None

            if metadata_update:
                prepared.append({**payload, "metadatas": [metadata_update]})
            else:
                prepared.append(payload)

            # A repeated ID replaces the preceding version in this batch.
            stored_metadata[doc_id] = new_metadata

        return prepared

    @staticmethod
    def _apply_duplicate_policy(
        payloads: list[dict[str, Any]],
        existing_ids: set[str],
        policy: DuplicatePolicy,
    ) -> list[dict[str, Any]]:
        # an id repeated within the batch counts as a duplicate of its first occurrence
        seen = set(existing_ids)
        if policy == DuplicatePolicy.FAIL:
            duplicates = []
            for p in payloads:
                doc_id = p["ids"][0]
                if doc_id in seen:
                    duplicates.append(doc_id)
                seen.add(doc_id)
            if duplicates:
                msg = (
                    f"Documents with ids {duplicates} already exist in the document store or are repeated in the batch."
                )
                raise DuplicateDocumentError(msg)
            return payloads
        if policy == DuplicatePolicy.SKIP:
            to_write = []
            for p in payloads:
                doc_id = p["ids"][0]
                if doc_id not in seen:
                    to_write.append(p)
                    seen.add(doc_id)
            return to_write
        return payloads

    def delete_documents(self, document_ids: list[str]) -> None:
        """
        Deletes all documents with a matching document_ids from the document store.

        :param document_ids: the document ids to delete
        """
        self._ensure_initialized()
        assert self._collection is not None

        self._collection.delete(ids=document_ids)

    async def delete_documents_async(self, document_ids: list[str]) -> None:
        """
        Asynchronously deletes all documents with a matching document_ids from the document store.

        Asynchronous methods are only supported for HTTP connections.

        :param document_ids: the document ids to delete
        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None

        await self._async_collection.delete(ids=document_ids)

    def delete_by_filter(self, filters: dict[str, Any]) -> int:
        """
        Deletes all documents that match the provided filters.

        :param filters: The filters to apply to select documents for deletion.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :returns: The number of documents deleted.
        """
        self._ensure_initialized()
        assert self._collection is not None

        try:
            chroma_filter = _convert_filters(filters)

            # count documents before deletion since ChromaDB doesn't return count
            matching_docs = self.filter_documents(filters)
            count = len(matching_docs)

            if count == 0:
                return 0

            delete_kwargs: dict[str, Any] = {}

            if chroma_filter.ids:
                # if the filter contains IDs, use them directly
                delete_kwargs["ids"] = chroma_filter.ids
            else:
                # use where/where_document filters
                if chroma_filter.where:
                    delete_kwargs["where"] = chroma_filter.where
                if chroma_filter.where_document:
                    delete_kwargs["where_document"] = chroma_filter.where_document

            # perform deletion
            self._collection.delete(**delete_kwargs)

            logger.info(
                "Deleted {n_docs} documents from collection '{name}' using filters.",
                n_docs=count,
                name=self._collection_name,
            )
            return count
        except Exception as e:
            msg = f"Failed to delete documents by filter from ChromaDB: {e!s}"
            raise DocumentStoreError(msg) from e

    async def delete_by_filter_async(self, filters: dict[str, Any]) -> int:
        """
        Asynchronously deletes all documents that match the provided filters.

        Asynchronous methods are only supported for HTTP connections.

        :param filters: The filters to apply to select documents for deletion.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :returns: The number of documents deleted.
        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None

        try:
            chroma_filter = _convert_filters(filters)

            # count documents before deletion since ChromaDB doesn't return count
            matching_docs = await self.filter_documents_async(filters)
            count = len(matching_docs)

            if count == 0:
                return 0

            delete_kwargs: dict[str, Any] = {}

            if chroma_filter.ids:
                # if filter contains IDs, use them directly
                delete_kwargs["ids"] = chroma_filter.ids
            else:
                # use where/where_document filters
                if chroma_filter.where:
                    delete_kwargs["where"] = chroma_filter.where
                if chroma_filter.where_document:
                    delete_kwargs["where_document"] = chroma_filter.where_document

            await self._async_collection.delete(**delete_kwargs)

            logger.info(
                "Deleted {n_docs} documents from collection '{name}' using filters.",
                n_docs=count,
                name=self._collection_name,
            )
            return count
        except Exception as e:
            msg = f"Failed to delete documents by filter from ChromaDB: {e!s}"
            raise DocumentStoreError(msg) from e

    def update_by_filter(self, filters: dict[str, Any], meta: dict[str, Any]) -> int:
        """
        Updates the metadata of all documents that match the provided filters.

        **Note**: This operation is not atomic. Documents matching the filter are fetched first,
        then updated. If documents are modified between the fetch and update operations,
        those changes may be lost.

        :param filters: The filters to apply to select documents for updating.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :param meta: The metadata fields to update. This will be merged with existing metadata.
        :returns: The number of documents updated.
        """
        self._ensure_initialized()
        assert self._collection is not None

        try:
            matching_docs = self.filter_documents(filters)

            if not matching_docs:
                return 0

            ids_to_update, updated_metadata = ChromaDocumentStore._prepare_metadata_update(matching_docs, meta)

            # batch update
            self._collection.update(
                ids=ids_to_update,
                metadatas=cast(OneOrMany[Metadata], updated_metadata),
            )

            logger.info(
                "Updated {n_docs} documents in collection '{name}' using filters.",
                n_docs=len(ids_to_update),
                name=self._collection_name,
            )
            return len(ids_to_update)
        except Exception as e:
            msg = f"Failed to update documents by filter in ChromaDB: {e!s}"
            raise DocumentStoreError(msg) from e

    async def update_by_filter_async(self, filters: dict[str, Any], meta: dict[str, Any]) -> int:
        """
        Asynchronously updates the metadata of all documents that match the provided filters.

        Asynchronous methods are only supported for HTTP connections.

        **Note**: This operation is not atomic. Documents matching the filter are fetched first,
        then updated. If documents are modified between the fetch and update operations,
        those changes may be lost.

        :param filters: The filters to apply to select documents for updating.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :param meta: The metadata fields to update. This will be merged with existing metadata.
        :returns: The number of documents updated.
        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None

        try:
            matching_docs = await self.filter_documents_async(filters)

            if not matching_docs:
                return 0

            ids_to_update, updated_metadata = ChromaDocumentStore._prepare_metadata_update(matching_docs, meta)

            # batch update
            await self._async_collection.update(
                ids=ids_to_update,
                metadatas=cast(OneOrMany[Metadata], updated_metadata),
            )

            logger.info(
                "Updated {n_docs} documents in collection '{name}' using filters.",
                n_docs=len(ids_to_update),
                name=self._collection_name,
            )
            return len(ids_to_update)
        except Exception as e:
            msg = f"Failed to update documents by filter in ChromaDB: {e!s}"
            raise DocumentStoreError(msg) from e

    def delete_all_documents(self, *, recreate_index: bool = False) -> None:
        """
        Deletes all documents in the document store.

        A fast way to clear all documents from the document store while preserving any collection settings and mappings.
        :param recreate_index: Whether to recreate the index after deleting all documents.
        """
        self._ensure_initialized()  # _ensure_initialized ensures _client is not None and a collection exists
        assert self._collection is not None
        assert self._client is not None

        try:
            if recreate_index:
                # Store existing collection metadata and embedding function
                metadata = self._collection.metadata
                embedding_function = self._collection._embedding_function
                collection_name = self._collection_name

                # Delete the collection
                self._client.delete_collection(name=collection_name)

                # Recreate the collection with previous metadata
                self._collection = self._client.create_collection(
                    name=collection_name,
                    metadata=metadata,
                    embedding_function=embedding_function,
                )

            else:
                collection = self._collection.get()
                ids = collection.get("ids", [])
                if ids:
                    self._collection.delete(ids=ids)  # type: ignore
                    logger.info(
                        "Deleted all the {n_docs} documents from the collection '{name}'.",
                        name=self._collection_name,
                        n_docs=len(ids),
                    )
        except Exception as e:
            msg = f"Failed to delete all documents from ChromaDB: {e!s}"
            raise DocumentStoreError(msg) from e

    async def delete_all_documents_async(self, *, recreate_index: bool = False) -> None:
        """
        Asynchronously deletes all documents in the document store.

        A fast way to clear all documents from the document store while preserving any collection settings and mappings.
        :param recreate_index: Whether to recreate the index after deleting all documents.
        """
        await self._ensure_initialized_async()  # ensures _async_client is not None
        assert self._async_collection is not None

        try:
            if recreate_index:
                # Store existing collection metadata and embedding function
                metadata = self._async_collection.metadata
                embedding_function = self._async_collection._embedding_function
                collection_name = self._collection_name

                # Delete the collection
                await self._async_client.delete_collection(name=collection_name)

                # Recreate the collection with previous metadata
                self._async_collection = await self._async_client.create_collection(
                    name=collection_name,
                    metadata=metadata,
                    embedding_function=embedding_function,
                )
            else:
                collection = await self._async_collection.get()
                ids = collection.get("ids", [])
                if ids:
                    await self._async_collection.delete(ids=ids)  # type: ignore
                    logger.info(
                        "Deleted all the {n_docs} documents from the collection '{name}'.",
                        name=self._collection_name,
                        n_docs=len(ids),
                    )

        except Exception as e:
            msg = f"Failed to delete all documents from ChromaDB: {e!s}"
            raise DocumentStoreError(msg) from e

    def search(
        self,
        queries: list[str],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[list[Document]]:
        """
        Search the documents in the store using the provided text queries.

        :param queries: the list of queries to search for.
        :param top_k: top_k documents to return for each query.
        :param filters: a dictionary of filters to apply to the search. Accepts filters in haystack format.
        :returns: matching documents for each query, where a higher score means a closer match.
        """
        self._ensure_initialized()
        assert self._collection is not None

        kwargs = ChromaDocumentStore._prepare_query_kwargs(filters)
        results = self._collection.query(
            query_texts=queries,
            n_results=top_k,
            **kwargs,
        )

        return self._query_result_to_documents(results, distance_function=self._get_distance_function(self._collection))

    async def search_async(
        self,
        queries: list[str],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[list[Document]]:
        """
        Asynchronously search the documents in the store using the provided text queries.

        Asynchronous methods are only supported for HTTP connections.

        :param queries: the list of queries to search for.
        :param top_k: top_k documents to return for each query.
        :param filters: a dictionary of filters to apply to the search. Accepts filters in haystack format.
        :returns: matching documents for each query, where a higher score means a closer match.
        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None

        kwargs = ChromaDocumentStore._prepare_query_kwargs(filters)
        results = await self._async_collection.query(
            query_texts=queries,
            n_results=top_k,
            **kwargs,
        )

        return self._query_result_to_documents(
            results, distance_function=self._get_distance_function(self._async_collection)
        )

    def search_embeddings(
        self,
        query_embeddings: list[list[float]],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[list[Document]]:
        """
        Perform vector search on the stored document, pass the embeddings of the queries instead of their text.

        :param query_embeddings: a list of embeddings to use as queries.
        :param top_k: the maximum number of documents to retrieve.
        :param filters: a dictionary of filters to apply to the search. Accepts filters in haystack format.

        :returns: a list of lists of documents that match the given filters, where a higher score means a closer
            match.

        """
        self._ensure_initialized()
        assert self._collection is not None

        kwargs = ChromaDocumentStore._prepare_query_kwargs(filters)
        results = self._collection.query(
            query_embeddings=cast(list[Sequence[float]], query_embeddings),
            n_results=top_k,
            **kwargs,
        )

        return self._query_result_to_documents(results, distance_function=self._get_distance_function(self._collection))

    async def search_embeddings_async(
        self,
        query_embeddings: list[list[float]],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[list[Document]]:
        """
        Asynchronously perform vector search using query embeddings instead of text.

        Asynchronous methods are only supported for HTTP connections.

        :param query_embeddings: a list of embeddings to use as queries.
        :param top_k: the maximum number of documents to retrieve.
        :param filters: a dictionary of filters to apply to the search. Accepts filters in haystack format.

        :returns: a list of lists of documents that match the given filters, where a higher score means a closer
            match.

        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None

        kwargs = ChromaDocumentStore._prepare_query_kwargs(filters)
        results = await self._async_collection.query(
            query_embeddings=cast(list[Sequence[float]], query_embeddings),
            n_results=top_k,
            **kwargs,
        )

        return self._query_result_to_documents(
            results, distance_function=self._get_distance_function(self._async_collection)
        )

    def count_documents_by_filter(self, filters: dict[str, Any]) -> int:
        """
        Returns the number of documents that match the provided filters.

        :param filters: The filters to apply to count documents.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :returns: The number of documents that match the filters.
        """
        self._ensure_initialized()
        assert self._collection is not None

        # Use existing filter infrastructure with minimal data transfer
        kwargs = ChromaDocumentStore._prepare_get_kwargs(filters)
        # Only retrieve IDs to minimize data transfer
        kwargs["include"] = []

        result = self._collection.get(**kwargs)
        return len(result["ids"])

    async def count_documents_by_filter_async(self, filters: dict[str, Any]) -> int:
        """
        Asynchronously returns the number of documents that match the provided filters.

        Asynchronous methods are only supported for HTTP connections.

        :param filters: The filters to apply to count documents.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :returns: The number of documents that match the filters.
        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None

        # Use existing filter infrastructure with minimal data transfer
        kwargs = ChromaDocumentStore._prepare_get_kwargs(filters)
        # Only retrieve IDs to minimize data transfer
        kwargs["include"] = []

        result = await self._async_collection.get(**kwargs)
        return len(result["ids"])

    def count_unique_metadata_by_filter(self, filters: dict[str, Any], metadata_fields: list[str]) -> dict[str, int]:
        """
        Return unique value counts for metadata fields of documents matching the provided filters.

        :param filters: The filters to apply to count documents.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :param metadata_fields: List of field names to calculate unique values for.
            Field names can include or omit the "meta." prefix.
        :returns: A dictionary mapping each metadata field name to the count of
                  its unique values among the filtered documents.
        """
        self._ensure_initialized()
        assert self._collection is not None

        normalized_fields = [_normalize_metadata_field_name(field) for field in metadata_fields]

        kwargs = ChromaDocumentStore._prepare_get_kwargs(filters)
        kwargs["include"] = ["metadatas"]

        result = self._collection.get(**kwargs)
        return self._count_unique_metadata(result.get("metadatas", []), normalized_fields)

    async def count_unique_metadata_by_filter_async(
        self, filters: dict[str, Any], metadata_fields: list[str]
    ) -> dict[str, int]:
        """
        Asynchronously return unique value counts for metadata fields of documents matching the provided filters.

        Asynchronous methods are only supported for HTTP connections.

        :param filters: The filters to apply to count documents.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :param metadata_fields: List of field names to calculate unique values for.
            Field names can include or omit the "meta." prefix.
        :returns: A dictionary mapping each metadata field name to the count of
                  its unique values among the filtered documents.
        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None

        normalized_fields = [_normalize_metadata_field_name(field) for field in metadata_fields]

        kwargs = ChromaDocumentStore._prepare_get_kwargs(filters)
        kwargs["include"] = ["metadatas"]

        result = await self._async_collection.get(**kwargs)
        return self._count_unique_metadata(result.get("metadatas", []), normalized_fields)

    def get_metadata_fields_info(self) -> dict[str, dict[str, str]]:
        """
        Returns information about the metadata fields in the collection.

        Since ChromaDB doesn't maintain a schema, this method samples documents
        to infer field types.

        If we populated the collection with documents like:

        ```python
        Document(content="Doc 1", meta={"category": "A", "status": "active", "priority": 1})
        Document(content="Doc 2", meta={"category": "B", "status": "inactive"})
        ```

        This method would return:

        ```python
        {
            'category': {'type': 'keyword'},
            'status': {'type': 'keyword'},
            'priority': {'type': 'long'},
        }
        ```

        :returns: Dictionary mapping field names to their type information.
        """
        self._ensure_initialized()
        assert self._collection is not None

        result = self._collection.get(include=["metadatas"], limit=10000)
        return self._build_fields_info(result.get("metadatas", []))

    async def get_metadata_fields_info_async(self) -> dict[str, dict[str, str]]:
        """
        Asynchronously returns information about the metadata fields in the collection.

        Asynchronous methods are only supported for HTTP connections.

        Since ChromaDB doesn't maintain a schema, this method samples documents
        to infer field types.

        If we populated the collection with documents like:

        ```python
        Document(content="Doc 1", meta={"category": "A", "status": "active", "priority": 1})
        Document(content="Doc 2", meta={"category": "B", "status": "inactive"})
        ```

        This method would return:

        ```python
        {
            'category': {'type': 'keyword'},
            'status': {'type': 'keyword'},
            'priority': {'type': 'long'},
        }
        ```

        :returns: Dictionary mapping field names to their type information.
        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None

        result = await self._async_collection.get(include=["metadatas"], limit=10000)
        return self._build_fields_info(result.get("metadatas", []))

    def get_metadata_field_min_max(self, metadata_field: str) -> dict[str, Any]:
        """
        Returns the minimum and maximum values for the given metadata field.

        :param metadata_field: The metadata field to get the minimum and maximum values for.
            Can include or omit the "meta." prefix.
        :returns: A dictionary with the keys "min" and "max", where each value is
                  the minimum or maximum value of the metadata field across all documents.
                  Returns:
                  ```python
                    {"min": None, "max": None}
                  ```
                  if field doesn't exist or has no values.
        """
        self._ensure_initialized()
        assert self._collection is not None

        field_name = _normalize_metadata_field_name(metadata_field)

        result = self._collection.get(include=["metadatas"])
        return self._compute_field_min_max(result.get("metadatas", []), field_name)

    async def get_metadata_field_min_max_async(self, metadata_field: str) -> dict[str, Any]:
        """
        Asynchronously returns the minimum and maximum values for the given metadata field.

        Asynchronous methods are only supported for HTTP connections.

        :param metadata_field: The metadata field to get the minimum and maximum values for.
            Can include or omit the "meta." prefix.
        :returns: A dictionary with the keys "min" and "max", where each value is
                  the minimum or maximum value of the metadata field across all documents.
                  Returns:
                  ```python
                    {"min": None, "max": None}
                  ```
                  if field doesn't exist or has no values.
        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None

        field_name = _normalize_metadata_field_name(metadata_field)

        result = await self._async_collection.get(include=["metadatas"])
        return self._compute_field_min_max(result.get("metadatas", []), field_name)

    def get_metadata_field_unique_values(
        self,
        metadata_field: str,
        search_term: str | None = None,
        from_: int = 0,
        size: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[Any], int]:
        """
        Return unique metadata field values, optionally filtered by a search term, with pagination.

        :param metadata_field: The metadata field to get unique values for.
            Can include or omit the "meta." prefix.
        :param search_term: Optional search term to filter values, matched as a
            case-insensitive substring against the metadata field's value.
        :param from_: The offset to start returning values from (for pagination).
        :param size: The maximum number of unique values to return.
        :param filters: Optional filters to restrict the documents considered.
        :returns: A tuple containing list of unique values (in their original type) and total count of unique values.
        """
        self._ensure_initialized()
        assert self._collection is not None

        field_name = _normalize_metadata_field_name(metadata_field)

        kwargs = ChromaDocumentStore._prepare_get_kwargs(filters)
        kwargs["include"] = ["metadatas"]
        result = self._collection.get(**kwargs)
        return self._compute_field_unique_values(result, field_name, search_term, from_, size)

    async def get_metadata_field_unique_values_async(
        self,
        metadata_field: str,
        search_term: str | None = None,
        from_: int = 0,
        size: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[Any], int]:
        """
        Asynchronously return unique metadata field values, optionally filtered by a search term, with pagination.

        Asynchronous methods are only supported for HTTP connections.

        :param metadata_field: The metadata field to get unique values for.
            Can include or omit the "meta." prefix.
        :param search_term: Optional search term to filter values, matched as a
            case-insensitive substring against the metadata field's value.
        :param from_: The offset to start returning values from (for pagination).
        :param size: The maximum number of unique values to return.
        :param filters: Optional filters to restrict the documents considered.
        :returns: A tuple containing list of unique values (in their original type) and total count of unique values.
        """
        await self._ensure_initialized_async()
        assert self._async_collection is not None

        field_name = _normalize_metadata_field_name(metadata_field)

        kwargs = ChromaDocumentStore._prepare_get_kwargs(filters)
        kwargs["include"] = ["metadatas"]
        result = await self._async_collection.get(**kwargs)
        return self._compute_field_unique_values(result, field_name, search_term, from_, size)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChromaDocumentStore":
        """
        Deserializes the component from a dictionary.

        :param data:
            Dictionary to deserialize from.
        :returns:
            Deserialized component.
        """
        return default_from_dict(cls, data)

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            collection_name=self._collection_name,
            embedding_function=self._embedding_function,
            persist_path=self._persist_path,
            host=self._host,
            port=self._port,
            distance_function=self._distance_function,
            metadata=self._metadata,
            client_settings=self._client_settings,
            **self._embedding_function_params,
        )

    @staticmethod
    def _get_result_to_documents(result: GetResult) -> list[Document]:
        """
        Helper function to convert Chroma results into Haystack Documents
        """
        retval = []
        documents = result.get("documents") or []
        for i in range(len(documents)):
            document_dict: dict[str, Any] = {"id": result["ids"][i]}

            result_documents = result.get("documents")
            if result_documents:
                document_dict["content"] = result_documents[i]

            result_metadata = result.get("metadatas")
            # Ensure metadata[i] is not None or don't add it to the document dict
            if result_metadata and result_metadata[i]:
                document_dict["meta"] = result_metadata[i]

            result_embeddings = result.get("embeddings")
            # Chroma can return different types of embeddings
            # https://github.com/chroma-core/chroma/blob/8ca12208aa3d3b33192a4a0f8b37501fd8293bfb/chromadb/api/types.py#L378

            if result_embeddings is not None:
                try:
                    # we first try to call tolist() which is available for numpy arrays
                    document_dict["embedding"] = result_embeddings[i].tolist()  # type: ignore
                except AttributeError:
                    document_dict["embedding"] = result_embeddings[i]

            retval.append(Document.from_dict(document_dict))

        return retval

    @staticmethod
    def _get_distance_function(collection: chromadb.Collection | AsyncCollection) -> str:
        """
        Returns the distance function of the collection.

        It can differ from `distance_function` when the collection already existed.
        """
        configuration = collection.configuration_json
        index_configuration = configuration.get("hnsw") or configuration.get("spann") or {}
        return index_configuration.get("space") or (collection.metadata or {}).get("hnsw:space", "l2")

    @staticmethod
    def _query_result_to_documents(result: QueryResult, distance_function: str) -> list[list[Document]]:
        """
        Helper function to convert Chroma results into Haystack Documents
        """
        retval: list[list[Document]] = []
        documents = result.get("documents")
        if documents is None:
            return retval

        for i, answers in enumerate(documents):
            converted_answers = []
            for j in range(len(answers)):
                document_dict: dict[str, Any] = {
                    "id": result["ids"][i][j],
                    "content": answers[j],
                }

                # prepare metadata
                metadatas = result.get("metadatas")
                try:
                    if metadatas and metadatas[i][j] is not None:
                        document_dict["meta"] = metadatas[i][j]
                except IndexError:
                    pass

                if embeddings := result.get("embeddings"):
                    document_dict["embedding"] = embeddings[i][j]

                if distances := result.get("distances"):
                    distance = distances[i][j]
                    # Chroma returns distances, where lower means closer: the squared L2 distance for "l2", and one
                    # minus the cosine similarity or the inner product for "cosine" and "ip". Convert them to scores
                    # where higher means closer: 1 / (1 + d) for "l2", as FAISS does, and the similarity otherwise.
                    document_dict["score"] = 1 / (1 + distance) if distance_function == "l2" else 1 - distance

                converted_answers.append(Document.from_dict(document_dict))
            retval.append(converted_answers)

        return retval
