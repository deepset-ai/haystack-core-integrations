# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import inspect
from collections.abc import AsyncGenerator, Generator
from contextlib import suppress
from dataclasses import replace
from itertools import islice
from typing import Any, ClassVar, cast

import qdrant_client
from haystack import default_from_dict, default_to_dict, logging
from haystack.dataclasses import Document
from haystack.dataclasses.sparse_embedding import SparseEmbedding
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils import Secret
from haystack.utils.misc import _normalize_metadata_field_name
from numpy import exp
from qdrant_client.http import models as rest
from tqdm import tqdm

from .converters import (
    DENSE_VECTORS_NAME,
    MULTIVECTOR_NAME,
    SPARSE_VECTORS_NAME,
    convert_haystack_documents_to_qdrant_points,
    convert_id,
    convert_qdrant_point_to_haystack_document,
)
from .filters import convert_filters_to_qdrant

logger = logging.getLogger(__name__)

# Default group size to apply when using group_by
# - Our methods use None as the default for optional group_size parameter.
# - Qdrant expects an integer and internally defaults to 3 when performing grouped queries.
# - When group_by is specified but group_size is None, we use this value instead of passing None.
DEFAULT_GROUP_SIZE = 3
# Multiple of `top_k` used as the default per-prefetch limit in hybrid queries
DEFAULT_PREFETCH_LIMIT_FACTOR = 2


class QdrantStoreError(DocumentStoreError):
    pass


FilterType = dict[str, dict[str, Any] | list[Any] | str | int | float | bool]


def get_batches_from_generator(iterable: list, n: int) -> Generator:
    """
    Batch elements of an iterable into fixed-length chunks or blocks.
    """
    it = iter(iterable)
    x = tuple(islice(it, n))
    while x:
        yield x
        x = tuple(islice(it, n))


def _build_rrf_query(
    rrf_k: int | None = None,
    rrf_weights: list[float] | None = None,
) -> Any:
    """Build a Qdrant RRF query object, using custom params when provided."""
    if rrf_k is not None or rrf_weights is not None:
        rrf_kwargs: dict[str, Any] = {}
        if rrf_k is not None:
            rrf_kwargs["k"] = rrf_k
        if rrf_weights is not None:
            rrf_kwargs["weights"] = rrf_weights
        return rest.RrfQuery(rrf=rest.Rrf(**rrf_kwargs))
    return rest.FusionQuery(fusion=rest.Fusion.RRF)


class QdrantDocumentStore:
    """
    A QdrantDocumentStore implementation that you can use with any Qdrant instance.

    Supports in-memory, disk-persisted, Docker-based, and Qdrant Cloud Cluster deployments.

    Usage example by creating an in-memory instance:

    ```python
    from haystack.dataclasses.document import Document
    from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

    document_store = QdrantDocumentStore(
        ":memory:",
        recreate_index=True,
        embedding_dim=5
    )
    document_store.write_documents([
        Document(content="This is first", embedding=[0.0]*5),
        Document(content="This is second", embedding=[0.1, 0.2, 0.3, 0.4, 0.5])
    ])
    ```

    Usage example with Qdrant Cloud:

    ```python
    from haystack.dataclasses.document import Document
    from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

    document_store = QdrantDocumentStore(
            url="https://xxxxxx-xxxxx-xxxxx-xxxx-xxxxxxxxx.us-east.aws.cloud.qdrant.io:6333",
        api_key="<your-api-key>",
    )
    document_store.write_documents([
        Document(content="This is first", embedding=[0.0]*5),
        Document(content="This is second", embedding=[0.1, 0.2, 0.3, 0.4, 0.5])
    ])
    ```
    """

    SIMILARITY: ClassVar[dict[str, rest.Distance]] = {
        "cosine": rest.Distance.COSINE,
        "dot_product": rest.Distance.DOT,
        "l2": rest.Distance.EUCLID,
    }

    def __init__(
        self,
        location: str | None = None,
        url: str | None = None,
        port: int = 6333,
        grpc_port: int = 6334,
        prefer_grpc: bool = False,
        https: bool | None = None,
        api_key: Secret | None = None,
        prefix: str | None = None,
        timeout: int | None = None,
        host: str | None = None,
        path: str | None = None,
        force_disable_check_same_thread: bool = False,
        index: str = "Document",
        embedding_dim: int = 768,
        on_disk: bool = False,
        use_sparse_embeddings: bool = False,
        sparse_idf: bool = False,
        similarity: str = "cosine",
        return_embedding: bool = False,
        progress_bar: bool = True,
        recreate_index: bool = False,
        shard_number: int | None = None,
        replication_factor: int | None = None,
        write_consistency_factor: int | None = None,
        on_disk_payload: bool | None = None,
        hnsw_config: dict | None = None,
        optimizers_config: dict | None = None,
        wal_config: dict | None = None,
        quantization_config: dict | None = None,
        wait_result_from_api: bool = True,
        metadata: dict | None = None,
        write_batch_size: int = 100,
        scroll_size: int = 10_000,
        payload_fields_to_index: list[dict] | None = None,
        client_kwargs: dict[str, Any] | None = None,
        *,
        multivector_embedding_dim: int | None = None,
    ) -> None:
        """
        Initializes a QdrantDocumentStore.

        :param location:
            If `":memory:"` - use in-memory Qdrant instance.
            If `str` - use it as a URL parameter.
            If `None` - use default values for host and port.
        :param url:
            Either host or str of `Optional[scheme], host, Optional[port], Optional[prefix]`.
        :param port:
            Port of the REST API interface.
        :param grpc_port:
            Port of the gRPC interface.
        :param prefer_grpc:
            If `True` - use gRPC interface whenever possible in custom methods.
        :param https:
            If `True` - use HTTPS(SSL) protocol.
        :param api_key:
            API key for authentication in Qdrant Cloud.
        :param prefix:
            If not `None` - add prefix to the REST URL path.
            Example: service/v1 will result in http://localhost:6333/service/v1/{qdrant-endpoint}
            for REST API.
        :param timeout:
            Timeout for REST and gRPC API requests.
        :param host:
            Host name of Qdrant service. If ùrl` and `host` are `None`, set to `localhost`.
        :param path:
            Persistence path for QdrantLocal.
        :param force_disable_check_same_thread:
            For QdrantLocal, force disable check_same_thread.
            Only use this if you can guarantee that you can resolve the thread safety outside QdrantClient.
        :param index:
            Name of the index.
        :param embedding_dim:
            Dimension of the embeddings.
        :param on_disk:
            Whether to store the collection on disk.
        :param use_sparse_embeddings:
            If set to `True`, enables support for sparse embeddings.
        :param sparse_idf:
            If set to `True`, computes the Inverse Document Frequency (IDF) when using sparse embeddings.
            It is required to use techniques like BM42. It is ignored if `use_sparse_embeddings` is `False`.
        :param similarity:
            The similarity metric to use.
        :param return_embedding:
            Whether to return embeddings in the search results.
        :param progress_bar:
            Whether to show a progress bar or not.
        :param recreate_index:
            Whether to recreate the index.
        :param shard_number:
            Number of shards in the collection.
        :param replication_factor:
            Replication factor for the collection.
            Defines how many copies of each shard will be created. Effective only in distributed mode.
        :param write_consistency_factor:
            Write consistency factor for the collection. Minimum value is 1.
            Defines how many replicas should apply to the operation for it to be considered successful.
            Increasing this number makes the collection more resilient to inconsistencies
            but will cause failures if not enough replicas are available.
            Effective only in distributed mode.
        :param on_disk_payload:
            If `True`, the point's payload will not be stored in memory and
            will be read from the disk every time it is requested.
            This setting saves RAM by slightly increasing response time.
            Note: indexed payload values remain in RAM.
        :param hnsw_config:
            Params for HNSW index.
        :param optimizers_config:
            Params for optimizer.
        :param wal_config:
            Params for Write-Ahead-Log.
        :param quantization_config:
            Params for quantization. If `None`, quantization will be disabled.
        :param wait_result_from_api:
            Whether to wait for the result from the API after each request.
        :param metadata:
            Additional metadata to include with the documents.
        :param write_batch_size:
            The batch size for writing documents.
        :param scroll_size:
            The scroll size for reading documents.
        :param payload_fields_to_index:
            List of payload fields to index.
        :param client_kwargs:
            Additional keyword arguments passed to both `QdrantClient` and `AsyncQdrantClient`.
            These arguments take precedence over named client parameters in case of overlap.
            Serialized as-is by `to_dict()`: callbacks and `httpx.Limits` may not serialize, and
            authentication headers will appear in plain text in pipeline YAML.
            The same arguments are used for sync and async clients. For example, an async
            `auth_token_provider` is also passed to `QdrantClient`, where it may not work with
            synchronous requests.
        :param multivector_embedding_dim:
            Dimension of each vector in a multivector embedding. Set to enable multivector support.
        :raises ValueError:
            `multivector_embedding_dim` is not positive.
        """

        if multivector_embedding_dim is not None and multivector_embedding_dim <= 0:
            msg = "multivector_embedding_dim must be greater than zero."
            raise ValueError(msg)
        self.multivector_embedding_dim = multivector_embedding_dim
        self._client: qdrant_client.QdrantClient | None = None
        self._async_client: qdrant_client.AsyncQdrantClient | None = None

        # Store the Qdrant client specific attributes
        self.location = location
        self.url = url
        self.port = port
        self.grpc_port = grpc_port
        self.prefer_grpc = prefer_grpc
        self.https = https
        self.api_key = api_key
        self.prefix = prefix
        self.timeout = timeout
        self.host = host
        self.path = path
        self.force_disable_check_same_thread = force_disable_check_same_thread
        self.metadata = metadata or {}
        self.client_kwargs = dict(client_kwargs or {})

        # Store the Qdrant collection specific attributes
        self.shard_number = shard_number
        self.replication_factor = replication_factor
        self.write_consistency_factor = write_consistency_factor
        self.on_disk_payload = on_disk_payload
        self.hnsw_config = hnsw_config
        self.optimizers_config = optimizers_config
        self.wal_config = wal_config
        self.quantization_config = quantization_config
        self.wait_result_from_api = wait_result_from_api
        self.recreate_index = recreate_index
        self.payload_fields_to_index = payload_fields_to_index
        self.use_sparse_embeddings = use_sparse_embeddings
        self.sparse_idf = use_sparse_embeddings and sparse_idf
        self.embedding_dim = embedding_dim
        self.on_disk = on_disk
        self.similarity = similarity
        self.index = index
        self.return_embedding = return_embedding
        self.progress_bar = progress_bar
        self.write_batch_size = write_batch_size
        self.scroll_size = scroll_size
        self._dense_vector_name = (
            DENSE_VECTORS_NAME if use_sparse_embeddings or multivector_embedding_dim is not None else None
        )

    def _initialize_client(self) -> None:
        if self._client is None:
            client_params = self._prepare_client_params()
            # This step adds the api-key and User-Agent to metadata
            self._client = qdrant_client.QdrantClient(**client_params)
            # Make sure the collection is properly set up
            self._set_up_collection(
                self.index,
                self.embedding_dim,
                self.recreate_index,
                self.similarity,
                self.use_sparse_embeddings,
                self.sparse_idf,
                self.on_disk,
                self.payload_fields_to_index,
            )
            self._warn_if_in_memory_clients_are_mixed()

    async def _initialize_async_client(self) -> None:
        """
        Returns the asynchronous Qdrant client, initializing it if necessary.
        """
        if self._async_client is None:
            client_params = self._prepare_client_params()
            self._async_client = qdrant_client.AsyncQdrantClient(
                **client_params,
            )
            await self._set_up_collection_async(
                self.index,
                self.embedding_dim,
                self.recreate_index,
                self.similarity,
                self.use_sparse_embeddings,
                self.sparse_idf,
                self.on_disk,
                self.payload_fields_to_index,
            )
            self._warn_if_in_memory_clients_are_mixed()

    def _warn_if_in_memory_clients_are_mixed(self) -> None:
        """Warns when an in-memory store has both a sync and an async client, which don't share data."""
        if self.location == ":memory:" and self._client is not None and self._async_client is not None:
            logger.warning(
                "In-memory sync and async clients don't share data; use `url` or `host` to mix sync and async calls."
            )

    def close(self) -> None:
        """
        Release the associated synchronous resources.
        """
        if self._client is not None:
            with suppress(Exception):
                self._client.close()
            self._client = None

    async def close_async(self) -> None:
        """
        Release the associated asynchronous resources.
        """
        if self._async_client is not None:
            with suppress(Exception):
                await self._async_client.close()
            self._async_client = None

    def count_documents(self) -> int:
        """
        Returns the number of documents present in the Document Store.

        :returns: The number of documents in the collection.
        :raises QdrantStoreError: Counting documents fails.
        """
        self._initialize_client()
        assert self._client is not None
        try:
            response = self._client.count(
                collection_name=self.index,
            )
            return response.count
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.count_documents(): {e}"
            raise QdrantStoreError(msg) from e

    async def count_documents_async(self) -> int:
        """
        Asynchronously returns the number of documents present in the document store.

        :returns: The number of documents in the collection.
        :raises QdrantStoreError: Counting documents fails.
        """
        await self._initialize_async_client()
        assert self._async_client is not None
        try:
            response = await self._async_client.count(
                collection_name=self.index,
            )
            return response.count
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.count_documents_async(): {e}"
            raise QdrantStoreError(msg) from e

    def filter_documents(
        self,
        filters: dict[str, Any] | rest.Filter | None = None,
    ) -> list[Document]:
        """
        Returns the documents that match the provided filters.

        For a detailed specification of the filters, refer to the
        [documentation](https://docs.haystack.deepset.ai/docs/metadata-filtering)

        :param filters: The filters to apply to the document list.
        :returns: A list of documents that match the given filters.
        """
        # No need to initialize client here as _get_documents_generator
        # will handle client initialization internally

        QdrantDocumentStore._validate_filters(filters)
        return list(
            self._get_documents_generator(
                filters,
            )
        )

    async def filter_documents_async(
        self,
        filters: dict[str, Any] | rest.Filter | None = None,
    ) -> list[Document]:
        """
        Asynchronously returns the documents that match the provided filters.
        """
        # No need to initialize client here as _get_documents_generator_async
        # will handle client initialization internally

        QdrantDocumentStore._validate_filters(filters)
        return [doc async for doc in self._get_documents_generator_async(filters)]

    def write_documents(
        self,
        documents: list[Document],
        policy: DuplicatePolicy = DuplicatePolicy.FAIL,
    ) -> int:
        """
        Writes documents to Qdrant using the specified policy.

        The QdrantDocumentStore can handle duplicate documents based on the given policy.
        The available policies are:
        - `FAIL`: The operation will raise an error if any document already exists.
        - `OVERWRITE`: Existing documents will be overwritten with the new ones.
        - `SKIP`: Existing documents will be skipped, and only new documents will be added.

        :param documents: A list of Document objects to write to Qdrant.
        :param policy: The policy for handling duplicate documents.

        :returns: The number of documents written to the document store.
        """

        self._initialize_client()
        assert self._client is not None

        for doc in documents:
            if not isinstance(doc, Document):
                msg = f"DocumentStore.write_documents() expects a list of Documents but got an element of {type(doc)}."
                raise ValueError(msg)

            if doc.multivector_embedding is not None:
                self._validate_multivector_embedding(doc.multivector_embedding)

        if len(documents) == 0:
            logger.warning("Calling QdrantDocumentStore.write_documents() with empty list")
            return 0

        document_objects = self._handle_duplicate_documents(
            documents=documents,
            policy=policy,
        )

        batched_documents = get_batches_from_generator(document_objects, self.write_batch_size)
        with tqdm(total=len(document_objects), disable=not self.progress_bar) as progress_bar:
            for document_batch in batched_documents:
                batch = convert_haystack_documents_to_qdrant_points(
                    document_batch,
                    use_sparse_embeddings=self.use_sparse_embeddings,
                    use_multivector_embeddings=self.multivector_embedding_dim is not None,
                )

                self._client.upsert(
                    collection_name=self.index,
                    points=batch,
                    wait=self.wait_result_from_api,
                )

                progress_bar.update(len(document_batch))
        return len(document_objects)

    async def write_documents_async(
        self,
        documents: list[Document],
        policy: DuplicatePolicy = DuplicatePolicy.FAIL,
    ) -> int:
        """
        Asynchronously writes documents to Qdrant using the specified policy.

        The QdrantDocumentStore can handle duplicate documents based on the given policy.
        The available policies are:
        - `FAIL`: The operation will raise an error if any document already exists.
        - `OVERWRITE`: Existing documents will be overwritten with the new ones.
        - `SKIP`: Existing documents will be skipped, and only new documents will be added.

        :param documents: A list of Document objects to write to Qdrant.
        :param policy: The policy for handling duplicate documents.

        :returns: The number of documents written to the document store.
        """

        await self._initialize_async_client()
        assert self._async_client is not None

        for doc in documents:
            if not isinstance(doc, Document):
                msg = f"""DocumentStore.write_documents_async() expects a list of
                Documents but got an element of {type(doc)}."""
                raise ValueError(msg)

            if doc.multivector_embedding is not None:
                self._validate_multivector_embedding(doc.multivector_embedding)

        if len(documents) == 0:
            logger.warning("Calling QdrantDocumentStore.write_documents_async() with empty list")
            return 0

        document_objects = await self._handle_duplicate_documents_async(
            documents=documents,
            policy=policy,
        )

        batched_documents = get_batches_from_generator(document_objects, self.write_batch_size)
        with tqdm(total=len(document_objects), disable=not self.progress_bar) as progress_bar:
            for document_batch in batched_documents:
                batch = convert_haystack_documents_to_qdrant_points(
                    document_batch,
                    use_sparse_embeddings=self.use_sparse_embeddings,
                    use_multivector_embeddings=self.multivector_embedding_dim is not None,
                )

                await self._async_client.upsert(
                    collection_name=self.index,
                    points=batch,
                    wait=self.wait_result_from_api,
                )

                progress_bar.update(len(document_batch))
        return len(document_objects)

    def delete_documents(self, document_ids: list[str]) -> None:
        """
        Deletes documents that match the provided `document_ids` from the document store.

        :param document_ids: the document ids to delete
        """

        self._initialize_client()
        assert self._client is not None

        try:
            self._client.delete(
                collection_name=self.index,
                points_selector=rest.PointIdsList(points=[convert_id(_id) for _id in document_ids]),
                wait=self.wait_result_from_api,
            )
        except KeyError:
            logger.warning(
                "Called QdrantDocumentStore.delete_documents() on a non-existing ID",
            )

    async def delete_documents_async(self, document_ids: list[str]) -> None:
        """
        Asynchronously deletes documents that match the provided `document_ids` from the document store.

        :param document_ids: the document ids to delete
        """

        await self._initialize_async_client()
        assert self._async_client is not None

        try:
            await self._async_client.delete(
                collection_name=self.index,
                points_selector=rest.PointIdsList(points=[convert_id(_id) for _id in document_ids]),
                wait=self.wait_result_from_api,
            )
        except KeyError:
            logger.warning(
                "Called QdrantDocumentStore.delete_documents_async() on a non-existing ID",
            )

    def delete_by_filter(self, filters: dict[str, Any]) -> int:
        """
        Deletes all documents that match the provided filters.

        :param filters: The filters to apply to select documents for deletion.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)

        :returns:
            The number of documents deleted.
        """
        self._initialize_client()
        assert self._client is not None

        try:
            qdrant_filter = convert_filters_to_qdrant(filters)
            if qdrant_filter is None:
                return 0

            count_response = self._client.count(
                collection_name=self.index,
                count_filter=qdrant_filter,
            )
            deleted_count = count_response.count

            self._client.delete(
                collection_name=self.index,
                points_selector=rest.FilterSelector(filter=qdrant_filter),
                wait=self.wait_result_from_api,
            )
            return deleted_count

        except Exception as e:
            msg = f"Failed to delete documents by filter from Qdrant: {e!s}"
            raise QdrantStoreError(msg) from e

    async def delete_by_filter_async(self, filters: dict[str, Any]) -> int:
        """
        Asynchronously deletes all documents that match the provided filters.

        :param filters: The filters to apply to select documents for deletion.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)

        :returns:
            The number of documents deleted.
        """
        await self._initialize_async_client()
        assert self._async_client is not None

        try:
            qdrant_filter = convert_filters_to_qdrant(filters)
            if qdrant_filter is None:
                return 0

            count_response = await self._async_client.count(
                collection_name=self.index,
                count_filter=qdrant_filter,
            )
            deleted_count = count_response.count

            await self._async_client.delete(
                collection_name=self.index,
                points_selector=rest.FilterSelector(filter=qdrant_filter),
                wait=self.wait_result_from_api,
            )
            return deleted_count

        except Exception as e:
            msg = f"Failed to delete documents by filter from Qdrant: {e!s}"
            raise QdrantStoreError(msg) from e

    @staticmethod
    def _check_stop_scrolling(next_offset: Any) -> bool:
        """
        Checks if scrolling should stop based on the next_offset value.

        :param next_offset: The offset returned from the scroll operation.
        :returns: True if scrolling should stop, False otherwise.
        """
        return next_offset is None or (
            hasattr(next_offset, "num")
            and hasattr(next_offset, "uuid")
            and next_offset.num == 0
            and next_offset.uuid == ""
        )

    @staticmethod
    def _infer_type_from_value(value: Any) -> str:
        """
        Infers the type from a metadata value for get_metadata_fields_info.

        Returns types matching OpenSearch format for consistency:
        - 'keyword' for strings
        - 'long' for integers
        - 'float' for floats
        - 'boolean' for booleans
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
            return "keyword"

    @staticmethod
    def _process_records_fields_info(records: list[Any], field_info: dict[str, dict[str, str]]) -> None:
        """
        Update field_info from a batch of Qdrant records.

        Used by get_metadata_fields_info (sync/async). Extracts metadata from
        payload["meta"] and infers types for each field.
        """
        for record in records:
            if record.payload and "meta" in record.payload:
                meta = record.payload["meta"]
                for field_name, value in meta.items():
                    if value is not None and field_name not in field_info:
                        field_info[field_name] = {"type": QdrantDocumentStore._infer_type_from_value(value)}

    @staticmethod
    def _metadata_fields_info_from_schema(payload_schema: dict[str, Any]) -> dict[str, dict[str, str]]:
        """
        Build field name -> {type: ...} dict from Qdrant payload_schema.

        Covers only the indexed metadata fields (e.g. meta.category); unindexed fields
        are added by scrolling. Returns empty dict when schema has no metadata field info.
        """
        fields_info: dict[str, dict[str, str]] = {}
        for field_name, field_config in payload_schema.items():
            if field_name.startswith("meta."):
                meta_field = field_name[5:]
                if hasattr(field_config, "data_type"):
                    qdrant_type = str(field_config.data_type).lower()
                    fields_info[meta_field] = {"type": qdrant_type}
                else:
                    fields_info[meta_field] = {"type": "unknown"}
        return fields_info

    @staticmethod
    def _process_records_min_max(
        records: list[Any], metadata_field: str, min_value: Any, max_value: Any
    ) -> tuple[Any, Any]:
        """Update min/max from a batch of Qdrant records. Used by get_metadata_field_min_max (sync/async)."""
        for record in records:
            if record.payload and "meta" in record.payload:
                meta = record.payload["meta"]
                if metadata_field in meta:
                    value = meta[metadata_field]
                    if value is not None:
                        if min_value is None or value < min_value:
                            min_value = value
                        if max_value is None or value > max_value:
                            max_value = value
        return min_value, max_value

    @staticmethod
    def _process_records_count_unique(
        records: list[Any], metadata_fields: list[str], unique_values_by_field: dict[str, set[tuple[type, Any]]]
    ) -> None:
        """
        Update unique_values_by_field from a batch of Qdrant records.

        Used by count_unique_metadata_by_filter (sync/async).
        """
        for record in records:
            if record.payload and "meta" in record.payload:
                meta = record.payload["meta"]
                for field in metadata_fields:
                    if field in meta:
                        value = meta[field]
                        if value is not None:
                            # Values of different types can be equal in Python (`1 == True`, `1 == 1.0`), so
                            # a plain set would silently merge them. Dedupe by (type, value) instead - lists
                            # and dicts aren't hashable, so they're keyed by their str() form.
                            hashable_value = str(value) if isinstance(value, (list, dict)) else value
                            unique_values_by_field[field].add((type(value), hashable_value))

    @staticmethod
    def _process_records_unique_values(
        records: list[Any],
        metadata_field: str,
        unique_values: list[Any],
        unique_values_set: set[Any],
        search_term: str | None = None,
    ) -> None:
        """Collect unique values from a batch of records into unique_values / unique_values_set."""
        for record in records:
            if record.payload and "meta" in record.payload:
                meta = record.payload["meta"]
                if metadata_field in meta:
                    value = meta[metadata_field]
                    if value is not None:
                        if search_term is not None and search_term.lower() not in str(value).lower():
                            continue
                        # Values of different types can be equal in Python (`1 == True`, `1 == 1.0`), so
                        # a plain set would silently merge them. Dedupe by (type, value) instead - lists
                        # and dicts aren't hashable, so they're keyed by their str() form.
                        hashable_value = str(value) if isinstance(value, (list, dict)) else value
                        dedup_key = (type(value), hashable_value)
                        if dedup_key not in unique_values_set:
                            unique_values_set.add(dedup_key)
                            unique_values.append(value)

    @staticmethod
    def _create_updated_point_from_record(record: Any, meta: dict[str, Any]) -> rest.PointStruct:
        """
        Creates an updated PointStruct from a Qdrant record with merged metadata.

        :param record: The Qdrant record to update.
        :param meta: The metadata fields to merge with existing metadata.
        :returns: A PointStruct with updated metadata and preserved vectors.
        """
        # merge existing payload with new metadata
        # Metadata is stored under the "meta" key in the payload
        updated_payload = dict(record.payload or {})
        if "meta" not in updated_payload:
            updated_payload["meta"] = {}
        updated_payload["meta"].update(meta)

        # create updated point preserving vectors
        # Type cast needed because record.vector type doesn't include all PointStruct vector types
        vector_value = record.vector if record.vector is not None else {}
        return rest.PointStruct(
            id=record.id,
            vector=cast(Any, vector_value),
            payload=updated_payload,
        )

    def update_by_filter(self, filters: dict[str, Any], meta: dict[str, Any]) -> int:
        """
        Updates the metadata of all documents that match the provided filters.

        **Note**: This operation is not atomic. Documents matching the filter are fetched first,
        then updated. If documents are modified between the fetch and update operations,
        those changes may be lost.

        :param filters: The filters to apply to select documents for updating.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :param meta: The metadata fields to update. This will be merged with existing metadata.

        :returns:
            The number of documents updated.
        """
        self._initialize_client()
        assert self._client is not None

        try:
            qdrant_filter = convert_filters_to_qdrant(filters)
            if qdrant_filter is None:
                return 0

            # get all matching documents using scroll
            updated_points = []
            next_offset = None

            while True:
                records, next_offset = self._client.scroll(
                    collection_name=self.index,
                    scroll_filter=qdrant_filter,
                    limit=self.scroll_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=True,
                )

                # update payload for each record
                for record in records:
                    updated_points.append(self._create_updated_point_from_record(record, meta))

                if self._check_stop_scrolling(next_offset):
                    break

            if not updated_points:
                return 0

            # upsert updated points back in batches
            for batch in get_batches_from_generator(updated_points, self.write_batch_size):
                self._client.upsert(
                    collection_name=self.index,
                    points=list(batch),
                    wait=self.wait_result_from_api,
                )

            logger.info(
                "Updated {n_docs} documents in collection '{name}' using filters.",
                n_docs=len(updated_points),
                name=self.index,
            )
            return len(updated_points)
        except Exception as e:
            msg = f"Failed to update documents by filter in Qdrant: {e!s}"
            raise QdrantStoreError(msg) from e

    async def update_by_filter_async(self, filters: dict[str, Any], meta: dict[str, Any]) -> int:
        """
        Asynchronously updates the metadata of all documents that match the provided filters.

        **Note**: This operation is not atomic. Documents matching the filter are fetched first,
        then updated. If documents are modified between the fetch and update operations,
        those changes may be lost.

        :param filters: The filters to apply to select documents for updating.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :param meta: The metadata fields to update. This will be merged with existing metadata.

        :returns:
            The number of documents updated.
        """
        await self._initialize_async_client()
        assert self._async_client is not None

        try:
            qdrant_filter = convert_filters_to_qdrant(filters)
            if qdrant_filter is None:
                return 0

            updated_points = []
            next_offset = None

            while True:
                records, next_offset = await self._async_client.scroll(
                    collection_name=self.index,
                    scroll_filter=qdrant_filter,
                    limit=self.scroll_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=True,
                )

                # update payload for each record
                for record in records:
                    updated_points.append(self._create_updated_point_from_record(record, meta))

                if self._check_stop_scrolling(next_offset):
                    break

            if not updated_points:
                return 0

            # upsert updated points back in batches
            for batch in get_batches_from_generator(updated_points, self.write_batch_size):
                await self._async_client.upsert(
                    collection_name=self.index,
                    points=list(batch),
                    wait=self.wait_result_from_api,
                )

            logger.info(
                "Updated {n_docs} documents in collection '{name}' using filters.",
                n_docs=len(updated_points),
                name=self.index,
            )
            return len(updated_points)
        except Exception as e:
            msg = f"Failed to update documents by filter in Qdrant: {e!s}"
            raise QdrantStoreError(msg) from e

    def delete_all_documents(self, recreate_index: bool = False) -> None:
        """
        Deletes all documents from the document store.

        :param recreate_index: Whether to recreate the index after deleting all documents.
        :raises QdrantStoreError: Deleting documents or recreating the collection fails.
        """

        self._initialize_client()
        assert self._client is not None

        try:
            if recreate_index:
                # get current collection config as json
                collection_info = self._client.get_collection(collection_name=self.index)
                info_json = collection_info.model_dump()
                vectors_config = info_json["config"]["params"]["vectors"]
                dense_config = (
                    vectors_config[DENSE_VECTORS_NAME] if DENSE_VECTORS_NAME in vectors_config else vectors_config
                )

                # deal with the Optional use_sparse_embeddings
                sparse_vectors = info_json["config"]["params"]["sparse_vectors"]
                use_sparse_embeddings = True if sparse_vectors else False

                # deal with the Optional sparse_idf
                sparse_idf = bool(sparse_vectors and sparse_vectors[SPARSE_VECTORS_NAME].get("modifier") == "idf")

                # recreate collection
                self._set_up_collection(
                    collection_name=self.index,
                    embedding_dim=dense_config["size"],
                    recreate_collection=True,
                    similarity=self.similarity,
                    use_sparse_embeddings=use_sparse_embeddings,
                    sparse_idf=sparse_idf,
                    on_disk=dense_config.get("on_disk"),
                    payload_fields_to_index=info_json["payload_schema"],
                )

            else:
                self._client.delete(
                    collection_name=self.index,
                    points_selector=rest.FilterSelector(
                        filter=rest.Filter(
                            must=[],
                        )
                    ),
                    wait=self.wait_result_from_api,
                )
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.delete_all_documents(): {e}"
            raise QdrantStoreError(msg) from e

    async def delete_all_documents_async(self, recreate_index: bool = False) -> None:
        """
        Asynchronously deletes all documents from the document store.

        :param recreate_index: Whether to recreate the index after deleting all documents.
        :raises QdrantStoreError: Deleting documents or recreating the collection fails.
        """

        await self._initialize_async_client()
        assert self._async_client is not None

        try:
            if recreate_index:
                # get current collection config as json
                collection_info = await self._async_client.get_collection(collection_name=self.index)
                info_json = collection_info.model_dump()
                vectors_config = info_json["config"]["params"]["vectors"]
                dense_config = (
                    vectors_config[DENSE_VECTORS_NAME] if DENSE_VECTORS_NAME in vectors_config else vectors_config
                )

                # deal with the Optional use_sparse_embeddings
                sparse_vectors = info_json["config"]["params"]["sparse_vectors"]
                use_sparse_embeddings = True if sparse_vectors else False

                # deal with the Optional sparse_idf
                sparse_idf = bool(sparse_vectors and sparse_vectors[SPARSE_VECTORS_NAME].get("modifier") == "idf")

                # recreate collection
                await self._set_up_collection_async(
                    collection_name=self.index,
                    embedding_dim=dense_config["size"],
                    recreate_collection=True,
                    similarity=self.similarity,
                    use_sparse_embeddings=use_sparse_embeddings,
                    sparse_idf=sparse_idf,
                    on_disk=dense_config.get("on_disk"),
                    payload_fields_to_index=info_json["payload_schema"],
                )

            else:
                await self._async_client.delete(
                    collection_name=self.index,
                    points_selector=rest.FilterSelector(
                        filter=rest.Filter(
                            must=[],
                        )
                    ),
                    wait=self.wait_result_from_api,
                )
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.delete_all_documents_async(): {e}"
            raise QdrantStoreError(msg) from e

    def count_documents_by_filter(self, filters: dict[str, Any]) -> int:
        """
        Returns the number of documents that match the provided filters.

        :param filters: The filters to apply to count documents.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)

        :returns: The number of documents that match the filters.
        :raises QdrantStoreError: Counting documents matching the filters fails.
        """
        self._initialize_client()
        assert self._client is not None

        qdrant_filter = convert_filters_to_qdrant(filters)
        try:
            response = self._client.count(
                collection_name=self.index,
                count_filter=qdrant_filter,
            )
            return response.count
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.count_documents_by_filter(): {e}"
            raise QdrantStoreError(msg) from e

    async def count_documents_by_filter_async(self, filters: dict[str, Any]) -> int:
        """
        Asynchronously returns the number of documents that match the provided filters.

        :param filters: The filters to apply to select documents for counting.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)

        :returns:
            The number of documents that match the filters.
        :raises QdrantStoreError: Counting documents matching the filters fails.
        """
        await self._initialize_async_client()
        assert self._async_client is not None

        qdrant_filter = convert_filters_to_qdrant(filters)
        try:
            response = await self._async_client.count(
                collection_name=self.index,
                count_filter=qdrant_filter,
            )
            return response.count
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.count_documents_by_filter_async(): {e}"
            raise QdrantStoreError(msg) from e

    def get_metadata_fields_info(self) -> dict[str, dict[str, str]]:
        """
        Returns the information about the metadata fields in the collection.

        Indexed metadata fields take their type from the collection's payload schema.
        Qdrant has no schema for unindexed metadata, so this method also scrolls
        through documents to infer the type of every other field from payload["meta"].

        :returns:
            A dictionary mapping field names to their type information e.g.:
            ```python
            {"category": {"type": "keyword"}, "priority": {"type": "long"}}
            ```
        :raises QdrantStoreError: Retrieving or processing metadata field information fails.
        """
        self._initialize_client()
        assert self._client is not None

        try:
            collection_info = self._client.get_collection(self.index)
            payload_schema = collection_info.payload_schema or {}
            fields_info = self._metadata_fields_info_from_schema(payload_schema)

            # Indexed fields only cover part of the metadata, so scroll even when the schema
            # has entries. Fields already typed by the schema keep their indexed type.
            next_offset = None
            while True:
                records, next_offset = self._client.scroll(
                    collection_name=self.index,
                    scroll_filter=None,
                    limit=self.scroll_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                self._process_records_fields_info(records, fields_info)
                if self._check_stop_scrolling(next_offset):
                    break

            return fields_info
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.get_metadata_fields_info(): {e}"
            raise QdrantStoreError(msg) from e

    async def get_metadata_fields_info_async(self) -> dict[str, dict[str, str]]:
        """
        Asynchronously returns the information about the metadata fields in the collection.

        Indexed metadata fields take their type from the collection's payload schema.
        Qdrant has no schema for unindexed metadata, so this method also scrolls
        through documents to infer the type of every other field from payload["meta"].

        :returns:
            A dictionary mapping field names to their type information e.g.:
            ```python
            {"category": {"type": "keyword"}, "priority": {"type": "long"}}
            ```
        :raises QdrantStoreError: Retrieving or processing metadata field information fails.
        """
        await self._initialize_async_client()
        assert self._async_client is not None

        try:
            collection_info = await self._async_client.get_collection(self.index)
            payload_schema = collection_info.payload_schema or {}
            fields_info = self._metadata_fields_info_from_schema(payload_schema)

            # Indexed fields only cover part of the metadata, so scroll even when the schema
            # has entries. Fields already typed by the schema keep their indexed type.
            next_offset = None
            while True:
                records, next_offset = await self._async_client.scroll(
                    collection_name=self.index,
                    scroll_filter=None,
                    limit=self.scroll_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                self._process_records_fields_info(records, fields_info)
                if self._check_stop_scrolling(next_offset):
                    break

            return fields_info
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.get_metadata_fields_info_async(): {e}"
            raise QdrantStoreError(msg) from e

    def get_metadata_field_min_max(self, metadata_field: str) -> dict[str, Any]:
        """
        Returns the minimum and maximum values for the given metadata field.

        :param metadata_field: The metadata field key (inside ``meta``) to get the minimum and maximum values for.

        :returns: A dictionary with the keys "min" and "max", where each value is the minimum or maximum value of the
                  metadata field across all documents. Returns ``{"min": None, "max": None}`` if no documents have
                  the field.
        :raises QdrantStoreError: Retrieving or computing the metadata bounds fails.
        """
        self._initialize_client()
        assert self._client is not None

        field_name = _normalize_metadata_field_name(metadata_field)
        try:
            min_value: Any = None
            max_value: Any = None
            next_offset = None

            while True:
                records, next_offset = self._client.scroll(
                    collection_name=self.index,
                    scroll_filter=None,
                    limit=self.scroll_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                min_value, max_value = self._process_records_min_max(records, field_name, min_value, max_value)
                if self._check_stop_scrolling(next_offset):
                    break

            return {"min": min_value, "max": max_value}
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.get_metadata_field_min_max(): {e}"
            raise QdrantStoreError(msg) from e

    async def get_metadata_field_min_max_async(self, metadata_field: str) -> dict[str, Any]:
        """
        Asynchronously returns the minimum and maximum values for the given metadata field.

        :param metadata_field: The metadata field key (inside ``meta``) to get the minimum and maximum values for.

        :returns: A dictionary with the keys "min" and "max", where each value is the minimum or maximum value of the
                  metadata field across all documents. Returns ``{"min": None, "max": None}`` if no documents have
                  the field.
        :raises QdrantStoreError: Retrieving or computing the metadata bounds fails.
        """
        await self._initialize_async_client()
        assert self._async_client is not None

        field_name = _normalize_metadata_field_name(metadata_field)
        try:
            min_value: Any = None
            max_value: Any = None
            next_offset = None

            while True:
                records, next_offset = await self._async_client.scroll(
                    collection_name=self.index,
                    scroll_filter=None,
                    limit=self.scroll_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                min_value, max_value = self._process_records_min_max(records, field_name, min_value, max_value)
                if self._check_stop_scrolling(next_offset):
                    break

            return {"min": min_value, "max": max_value}
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.get_metadata_field_min_max_async(): {e}"
            raise QdrantStoreError(msg) from e

    def count_unique_metadata_by_filter(self, filters: dict[str, Any], metadata_fields: list[str]) -> dict[str, int]:
        """
        Returns the number of unique values for each specified metadata field among documents that match the filters.

        :param filters: The filters to restrict the documents considered.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :param metadata_fields: List of metadata field keys (inside ``meta``) to count unique values for.
            Field names can include or omit the "meta." prefix.

        :returns: A dictionary mapping each metadata field name to the count of its unique values among the filtered
                  documents.
        :raises QdrantStoreError: Retrieving or counting unique metadata values fails.
        """
        self._initialize_client()
        assert self._client is not None

        qdrant_filter = convert_filters_to_qdrant(filters) if filters else None
        metadata_fields = [_normalize_metadata_field_name(field) for field in metadata_fields]
        unique_values_by_field: dict[str, set[tuple[type, Any]]] = {field: set() for field in metadata_fields}

        try:
            next_offset = None
            while True:
                records, next_offset = self._client.scroll(
                    collection_name=self.index,
                    scroll_filter=qdrant_filter,
                    limit=self.scroll_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                self._process_records_count_unique(records, metadata_fields, unique_values_by_field)
                if self._check_stop_scrolling(next_offset):
                    break

            return {field: len(unique_values_by_field[field]) for field in metadata_fields}
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.count_unique_metadata_by_filter(): {e}"
            raise QdrantStoreError(msg) from e

    async def count_unique_metadata_by_filter_async(
        self, filters: dict[str, Any], metadata_fields: list[str]
    ) -> dict[str, int]:
        """
        Asynchronously returns the number of unique values for each specified metadata field among documents.

        Only documents that match the filters are considered.

        :param filters: The filters to restrict the documents considered.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :param metadata_fields: List of metadata field keys (inside ``meta``) to count unique values for.
            Field names can include or omit the "meta." prefix.

        :returns: A dictionary mapping each metadata field name to the count of its unique values among the filtered
                  documents.
        :raises QdrantStoreError: Retrieving or counting unique metadata values fails.
        """
        await self._initialize_async_client()
        assert self._async_client is not None

        qdrant_filter = convert_filters_to_qdrant(filters) if filters else None
        metadata_fields = [_normalize_metadata_field_name(field) for field in metadata_fields]
        unique_values_by_field: dict[str, set[tuple[type, Any]]] = {field: set() for field in metadata_fields}

        try:
            next_offset = None
            while True:
                records, next_offset = await self._async_client.scroll(
                    collection_name=self.index,
                    scroll_filter=qdrant_filter,
                    limit=self.scroll_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                self._process_records_count_unique(records, metadata_fields, unique_values_by_field)
                if self._check_stop_scrolling(next_offset):
                    break

            return {field: len(unique_values_by_field[field]) for field in metadata_fields}
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.count_unique_metadata_by_filter_async(): {e}"
            raise QdrantStoreError(msg) from e

    def get_metadata_field_unique_values(
        self,
        metadata_field: str,
        search_term: str | None = None,
        from_: int = 0,
        size: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[Any], int]:
        """
        Returns unique values for a metadata field, with optional filters, search term and pagination.

        Unique values are sorted by string representation, then by type name, before pagination is applied.

        **Note**: This operation can be expensive for metadata fields with many unique values, since all
        matching documents must be scrolled through to compute the total count.

        :param metadata_field: The metadata field key (inside ``meta``) to get unique values for.
        :param search_term: Optional case-insensitive substring filter applied to the metadata field's own value.
        :param from_: The offset for pagination (0-based). Defaults to 0.
        :param size: The maximum number of unique values to return. Defaults to 10.
        :param filters: Optional filters to restrict the documents considered.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)

        :returns: A tuple containing (list of unique values, total count of unique matching values).
        :raises QdrantStoreError: Retrieving or processing unique metadata values fails.
        """
        self._initialize_client()
        assert self._client is not None

        field_name = _normalize_metadata_field_name(metadata_field)
        qdrant_filter = convert_filters_to_qdrant(filters) if filters else None
        unique_values: list[Any] = []
        unique_values_set: set[Any] = set()

        try:
            next_offset = None
            while True:
                records, next_offset = self._client.scroll(
                    collection_name=self.index,
                    scroll_filter=qdrant_filter,
                    limit=self.scroll_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                self._process_records_unique_values(records, field_name, unique_values, unique_values_set, search_term)
                if self._check_stop_scrolling(next_offset):
                    break

            unique_values.sort(key=lambda v: (str(v), type(v).__name__))
            total_count = len(unique_values)
            return unique_values[from_ : from_ + size], total_count
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.get_metadata_field_unique_values(): {e}"
            raise QdrantStoreError(msg) from e

    async def get_metadata_field_unique_values_async(
        self,
        metadata_field: str,
        search_term: str | None = None,
        from_: int = 0,
        size: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[Any], int]:
        """
        Asynchronously returns unique values for a metadata field, with optional filters, search term and pagination.

        Unique values are sorted by string representation, then by type name, before pagination is applied.

        **Note**: This operation can be expensive for metadata fields with many unique values, since all
        matching documents must be scrolled through to compute the total count.

        :param metadata_field: The metadata field key (inside ``meta``) to get unique values for.
        :param search_term: Optional case-insensitive substring filter applied to the metadata field's own value.
        :param from_: The offset for pagination (0-based). Defaults to 0.
        :param size: The maximum number of unique values to return. Defaults to 10.
        :param filters: Optional filters to restrict the documents considered.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)

        :returns: A tuple containing (list of unique values, total count of unique matching values).
        :raises QdrantStoreError: Retrieving or processing unique metadata values fails.
        """
        await self._initialize_async_client()
        assert self._async_client is not None

        field_name = _normalize_metadata_field_name(metadata_field)
        qdrant_filter = convert_filters_to_qdrant(filters) if filters else None
        unique_values: list[Any] = []
        unique_values_set: set[Any] = set()

        try:
            next_offset = None
            while True:
                records, next_offset = await self._async_client.scroll(
                    collection_name=self.index,
                    scroll_filter=qdrant_filter,
                    limit=self.scroll_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                self._process_records_unique_values(records, field_name, unique_values, unique_values_set, search_term)
                if self._check_stop_scrolling(next_offset):
                    break

            unique_values.sort(key=lambda v: (str(v), type(v).__name__))
            total_count = len(unique_values)
            return unique_values[from_ : from_ + size], total_count
        except Exception as e:
            msg = f"Error when calling QdrantDocumentStore.get_metadata_field_unique_values_async(): {e}"
            raise QdrantStoreError(msg) from e

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QdrantDocumentStore":
        """
        Deserializes the component from a dictionary.

        :param data:
            The dictionary to deserialize from.
        :returns:
            The deserialized component.
        """
        return default_from_dict(cls, data)

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        params = inspect.signature(self.__init__).parameters  # type: ignore
        # All the __init__ params must be set as attributes
        # Set as init_parms without default values
        init_params = {k: getattr(self, k) for k in params}
        init_params["api_key"] = self.api_key.to_dict() if self.api_key else None
        return default_to_dict(
            self,
            **init_params,
        )

    def _get_documents_generator(
        self,
        filters: dict[str, Any] | rest.Filter | None = None,
    ) -> Generator[Document, None, None]:
        """
        Returns a generator that yields documents from Qdrant based on the provided filters.

        :param filters: Filters applied to the retrieved documents.
        :returns: A generator that yields documents retrieved from Qdrant.
        """

        self._initialize_client()
        assert self._client is not None

        index = self.index
        qdrant_filters = convert_filters_to_qdrant(filters)

        next_offset = None
        stop_scrolling = False
        while not stop_scrolling:
            records, next_offset = self._client.scroll(
                collection_name=index,
                scroll_filter=qdrant_filters,
                limit=self.scroll_size,
                offset=next_offset,
                with_payload=True,
                with_vectors=True,
            )
            stop_scrolling = next_offset is None or (
                hasattr(next_offset, "num")
                and hasattr(next_offset, "uuid")
                and next_offset.num == 0
                and next_offset.uuid == ""
            )  # PointId always has num and uuid

            for record in records:
                yield convert_qdrant_point_to_haystack_document(
                    record, use_sparse_embeddings=self.use_sparse_embeddings
                )

    async def _get_documents_generator_async(
        self,
        filters: dict[str, Any] | rest.Filter | None = None,
    ) -> AsyncGenerator[Document, None]:
        """
        Returns an asynchronous generator that yields documents from Qdrant based on the provided filters.

        :param filters: Filters applied to the retrieved documents.
        :returns: An asynchronous generator that yields documents retrieved from Qdrant.
        """

        await self._initialize_async_client()
        assert self._async_client is not None

        index = self.index
        qdrant_filters = convert_filters_to_qdrant(filters)

        next_offset = None
        stop_scrolling = False
        while not stop_scrolling:
            records, next_offset = await self._async_client.scroll(
                collection_name=index,
                scroll_filter=qdrant_filters,
                limit=self.scroll_size,
                offset=next_offset,
                with_payload=True,
                with_vectors=True,
            )
            stop_scrolling = next_offset is None or (
                hasattr(next_offset, "num")
                and hasattr(next_offset, "uuid")
                and next_offset.num == 0
                and next_offset.uuid == ""
            )  # PointId always has num and uuid

            for record in records:
                yield convert_qdrant_point_to_haystack_document(
                    record, use_sparse_embeddings=self.use_sparse_embeddings
                )

    def get_documents_by_id(
        self,
        ids: list[str],
    ) -> list[Document]:
        """
        Retrieves documents from Qdrant by their IDs.

        :param ids:
            A list of document IDs to retrieve.
        :returns:
            A list of documents.
        """
        documents: list[Document] = []

        self._initialize_client()
        assert self._client is not None

        ids = [convert_id(_id) for _id in ids]
        records = self._client.retrieve(
            collection_name=self.index,
            ids=ids,
            with_payload=True,
            with_vectors=True,
        )

        for record in records:
            documents.append(
                convert_qdrant_point_to_haystack_document(record, use_sparse_embeddings=self.use_sparse_embeddings)
            )
        return documents

    async def get_documents_by_id_async(
        self,
        ids: list[str],
    ) -> list[Document]:
        """
        Retrieves documents from Qdrant by their IDs.

        :param ids:
            A list of document IDs to retrieve.
        :returns:
            A list of documents.
        """
        documents: list[Document] = []

        await self._initialize_async_client()
        assert self._async_client is not None

        ids = [convert_id(_id) for _id in ids]
        records = await self._async_client.retrieve(
            collection_name=self.index,
            ids=ids,
            with_payload=True,
            with_vectors=True,
        )

        for record in records:
            documents.append(
                convert_qdrant_point_to_haystack_document(record, use_sparse_embeddings=self.use_sparse_embeddings)
            )
        return documents

    def _query_by_sparse(
        self,
        query_sparse_embedding: SparseEmbedding,
        filters: dict[str, Any] | rest.Filter | None = None,
        top_k: int = 10,
        scale_score: bool = False,
        return_embedding: bool = False,
        score_threshold: float | None = None,
        group_by: str | None = None,
        group_size: int | None = None,
    ) -> list[Document]:
        """
        Queries Qdrant using a sparse embedding and returns the most relevant documents.

        :param query_sparse_embedding: Sparse embedding of the query.
        :param filters: Filters applied to the retrieved documents.
        :param top_k: Maximum number of documents to return. If using `group_by` parameters, maximum number of
             groups to return.
        :param scale_score: Whether to scale the scores of the retrieved documents.
        :param return_embedding: Whether to return the embeddings of the retrieved documents.
        :param score_threshold: A minimal score threshold for the result.
            Score of the returned result might be higher or smaller than the threshold
             depending on the Distance function used.
            E.g. for cosine similarity only higher scores will be returned.
        :param group_by: Payload field to group by, must be a string or number field. If the field contains more than 1
             value, all values will be used for grouping. One point can be in multiple groups.
        :param group_size: Maximum amount of points to return per group. Default is 3.

        :returns: List of documents that are most similar to `query_sparse_embedding`.

        :raises QdrantStoreError:
            If the Document Store was initialized with `use_sparse_embeddings=False`.
        """
        self._initialize_client()
        assert self._client is not None

        if not self.use_sparse_embeddings:
            message = (
                "You are trying to query using sparse embeddings, but the Document Store "
                "was initialized with `use_sparse_embeddings=False`. "
            )
            raise QdrantStoreError(message)

        qdrant_filters = convert_filters_to_qdrant(filters)
        query_indices = query_sparse_embedding.indices
        query_values = query_sparse_embedding.values
        if group_by:
            groups = self._client.query_points_groups(
                collection_name=self.index,
                query=rest.SparseVector(
                    indices=query_indices,
                    values=query_values,
                ),
                using=SPARSE_VECTORS_NAME,
                query_filter=qdrant_filters,
                limit=top_k,
                group_by=group_by,
                group_size=group_size or DEFAULT_GROUP_SIZE,
                with_vectors=return_embedding,
                score_threshold=score_threshold,
            ).groups
            return self._process_group_results(groups, scale_score=scale_score, sparse=True)
        else:
            points = self._client.query_points(
                collection_name=self.index,
                query=rest.SparseVector(
                    indices=query_indices,
                    values=query_values,
                ),
                using=SPARSE_VECTORS_NAME,
                query_filter=qdrant_filters,
                limit=top_k,
                with_vectors=return_embedding,
                score_threshold=score_threshold,
            ).points
            return self._process_query_point_results(points, scale_score=scale_score, sparse=True)

    def _query_by_embedding(
        self,
        query_embedding: list[float],
        filters: dict[str, Any] | rest.Filter | None = None,
        top_k: int = 10,
        scale_score: bool = False,
        return_embedding: bool = False,
        score_threshold: float | None = None,
        group_by: str | None = None,
        group_size: int | None = None,
    ) -> list[Document]:
        """
        Queries Qdrant using a dense embedding and returns the most relevant documents.

        :param query_embedding: Dense embedding of the query.
        :param filters: Filters applied to the retrieved documents.
        :param top_k: Maximum number of documents to return. If using `group_by` parameters, maximum number of
             groups to return.
        :param scale_score: Whether to scale the scores of the retrieved documents.
        :param return_embedding: Whether to return the embeddings of the retrieved documents.
        :param score_threshold: A minimal score threshold for the result.
            Score of the returned result might be higher or smaller than the threshold
             depending on the Distance function used.
            E.g. for cosine similarity only higher scores will be returned.
        :param group_by: Payload field to group by, must be a string or number field. If the field contains more than 1
             value, all values will be used for grouping. One point can be in multiple groups.
        :param group_size: Maximum amount of points to return per group. Default is 3.

        :returns: List of documents that are most similar to `query_embedding`.
        """
        self._initialize_client()
        assert self._client is not None

        qdrant_filters = convert_filters_to_qdrant(filters)
        if group_by:
            groups = self._client.query_points_groups(
                collection_name=self.index,
                query=query_embedding,
                using=self._dense_vector_name,
                query_filter=qdrant_filters,
                limit=top_k,
                group_by=group_by,
                group_size=group_size or DEFAULT_GROUP_SIZE,
                with_vectors=return_embedding,
                score_threshold=score_threshold,
            ).groups
            return self._process_group_results(groups, scale_score=scale_score)

        else:
            points = self._client.query_points(
                collection_name=self.index,
                query=query_embedding,
                using=self._dense_vector_name,
                query_filter=qdrant_filters,
                limit=top_k,
                with_vectors=return_embedding,
                score_threshold=score_threshold,
            ).points
            return self._process_query_point_results(points, scale_score=scale_score)

    def _query_by_multivector_embedding(
        self,
        query_multivector_embedding: list[list[float]],
        *,
        filters: dict[str, Any] | rest.Filter | None = None,
        top_k: int = 10,
        return_embedding: bool = False,
        prefetch: list[rest.Prefetch] | None = None,
    ) -> list[Document]:
        """
        Queries Qdrant using a multivector embedding and returns the most relevant documents.

        :param prefetch: Optional candidate queries to restrict MaxSim scoring. Include filters in each prefetch.
        :param query_multivector_embedding: Multivector embedding of the query.
        :param filters: Filters applied to the retrieved documents.
        :param top_k: Maximum number of documents to return.
        :param return_embedding: Whether to return the embeddings of the retrieved documents.

        :returns: List of documents ordered by descending dot-product MaxSim score.

        :raises ValueError:
            Multivector support is disabled, the query is empty or has an incompatible dimension,
            `top_k` is not positive, or filters have an invalid format.
        :raises QdrantStoreError:
            The collection is incompatible or the backend query fails.
        """
        self._validate_multivector_embedding(query_multivector_embedding)
        if top_k <= 0:
            msg = "top_k must be greater than zero."
            raise ValueError(msg)
        self._validate_filters(filters)
        qdrant_filters = convert_filters_to_qdrant(filters)
        self._initialize_client()
        assert self._client is not None
        try:
            points = self._client.query_points(
                collection_name=self.index,
                query=query_multivector_embedding,
                using=MULTIVECTOR_NAME,
                prefetch=prefetch,
                query_filter=qdrant_filters,
                limit=top_k,
                with_payload=True,
                with_vectors=return_embedding,
            ).points
        except Exception as error:
            msg = f"Error querying multivector embeddings: {error}"
            raise QdrantStoreError(msg) from error
        return self._process_query_point_results(points)

    def _query_hybrid(
        self,
        query_embedding: list[float],
        query_sparse_embedding: SparseEmbedding,
        filters: dict[str, Any] | rest.Filter | None = None,
        top_k: int = 10,
        return_embedding: bool = False,
        score_threshold: float | None = None,
        group_by: str | None = None,
        group_size: int | None = None,
        rrf_k: int | None = None,
        rrf_weights: list[float] | None = None,
        prefetch_limit: int | None = None,
    ) -> list[Document]:
        """
        Retrieves documents based on dense and sparse embeddings and fuses the results using Reciprocal Rank Fusion.

        This method is not part of the public interface of `QdrantDocumentStore` and shouldn't be used directly.
        Use the `QdrantHybridRetriever` instead.

        :param query_embedding: Dense embedding of the query.
        :param query_sparse_embedding: Sparse embedding of the query.
        :param filters: Filters applied to the retrieved documents.
        :param top_k: Maximum number of documents to return. If using `group_by` parameters, maximum number of
             groups to return.
        :param return_embedding: Whether to return the embeddings of the retrieved documents.
        :param score_threshold: A minimal score threshold for the result.
            The threshold is applied to the fused Reciprocal Rank Fusion (RRF) scores, so only documents with a
            higher fused score are returned. RRF scores are not comparable to dense or sparse similarity scores,
            so thresholds tuned for those retrievers don't carry over. With `group_by`, groups with no surviving
            hits are dropped.
        :param group_by: Payload field to group by, must be a string or number field. If the field contains more than 1
             value, all values will be used for grouping. One point can be in multiple groups.
        :param group_size: Maximum amount of points to return per group. Default is 3.
        :param rrf_k: The `k` constant for Reciprocal Rank Fusion. Controls the ranking formula smoothing.
            Requires Qdrant server >= 1.16.0.
        :param rrf_weights: Per-prefetch weights for RRF fusion. Must have 2 elements: [sparse_weight, dense_weight].
            Requires Qdrant server >= 1.17.0.
        :param prefetch_limit: Maximum number of candidates that each prefetch (sparse and dense) passes to RRF fusion.
            If `None`, defaults to `2 * top_k`. With `group_by`, `None` leaves the limit to Qdrant, which enlarges
            the prefetches itself until the groups are filled.

        :returns: List of Document that are most similar to `query_embedding` and `query_sparse_embedding`.

        :raises QdrantStoreError:
            If the Document Store was initialized with `use_sparse_embeddings=False`.
        """

        # This implementation is based on the code from the Python Qdrant client:
        # https://github.com/qdrant/qdrant-client/blob/8e3ea58f781e4110d11c0a6985b5e6bb66b85d33/qdrant_client/qdrant_fastembed.py#L519

        self._initialize_client()
        assert self._client is not None

        if not self.use_sparse_embeddings:
            message = (
                "You are trying to query using sparse embeddings, but the Document Store "
                "was initialized with `use_sparse_embeddings=False`. "
            )
            raise QdrantStoreError(message)

        qdrant_filters = convert_filters_to_qdrant(filters)
        rrf_query = _build_rrf_query(rrf_k=rrf_k, rrf_weights=rrf_weights)
        ungrouped_prefetch_limit = (
            prefetch_limit if prefetch_limit is not None else DEFAULT_PREFETCH_LIMIT_FACTOR * top_k
        )

        try:
            if group_by:
                groups = self._client.query_points_groups(
                    collection_name=self.index,
                    prefetch=[
                        rest.Prefetch(
                            query=rest.SparseVector(
                                indices=query_sparse_embedding.indices,
                                values=query_sparse_embedding.values,
                            ),
                            using=SPARSE_VECTORS_NAME,
                            filter=qdrant_filters,
                            limit=prefetch_limit,
                        ),
                        rest.Prefetch(
                            query=query_embedding,
                            using=DENSE_VECTORS_NAME,
                            filter=qdrant_filters,
                            limit=prefetch_limit,
                        ),
                    ],
                    query=rrf_query,
                    limit=top_k,
                    group_by=group_by,
                    group_size=group_size or DEFAULT_GROUP_SIZE,
                    score_threshold=score_threshold,
                    with_payload=True,
                    with_vectors=return_embedding,
                ).groups
            else:
                points = self._client.query_points(
                    collection_name=self.index,
                    prefetch=[
                        rest.Prefetch(
                            query=rest.SparseVector(
                                indices=query_sparse_embedding.indices,
                                values=query_sparse_embedding.values,
                            ),
                            using=SPARSE_VECTORS_NAME,
                            filter=qdrant_filters,
                            limit=ungrouped_prefetch_limit,
                        ),
                        rest.Prefetch(
                            query=query_embedding,
                            using=DENSE_VECTORS_NAME,
                            filter=qdrant_filters,
                            limit=ungrouped_prefetch_limit,
                        ),
                    ],
                    query=rrf_query,
                    limit=top_k,
                    score_threshold=score_threshold,
                    with_payload=True,
                    with_vectors=return_embedding,
                ).points

        except Exception as e:
            msg = "Error during hybrid search"
            raise QdrantStoreError(msg) from e

        if group_by:
            return self._process_group_results(groups)
        else:
            return self._process_query_point_results(points)

    async def _query_by_sparse_async(
        self,
        query_sparse_embedding: SparseEmbedding,
        filters: dict[str, Any] | rest.Filter | None = None,
        top_k: int = 10,
        scale_score: bool = False,
        return_embedding: bool = False,
        score_threshold: float | None = None,
        group_by: str | None = None,
        group_size: int | None = None,
    ) -> list[Document]:
        """
        Asynchronously queries Qdrant using a sparse embedding and returns the most relevant documents.

        :param query_sparse_embedding: Sparse embedding of the query.
        :param filters: Filters applied to the retrieved documents.
        :param top_k: Maximum number of documents to return. If using `group_by` parameters, maximum number of
             groups to return.
        :param scale_score: Whether to scale the scores of the retrieved documents.
        :param return_embedding: Whether to return the embeddings of the retrieved documents.
        :param score_threshold: A minimal score threshold for the result.
            Score of the returned result might be higher or smaller than the threshold
             depending on the Distance function used.
            E.g. for cosine similarity only higher scores will be returned.
        :param group_by: Payload field to group by, must be a string or number field. If the field contains more than 1
             value, all values will be used for grouping. One point can be in multiple groups.
        :param group_size: Maximum amount of points to return per group. Default is 3.

        :returns: List of documents that are most similar to `query_sparse_embedding`.

        :raises QdrantStoreError:
            If the Document Store was initialized with `use_sparse_embeddings=False`.
        """

        await self._initialize_async_client()
        assert self._async_client is not None

        if not self.use_sparse_embeddings:
            message = (
                "You are trying to query using sparse embeddings, but the Document Store "
                "was initialized with `use_sparse_embeddings=False`. "
            )
            raise QdrantStoreError(message)

        qdrant_filters = convert_filters_to_qdrant(filters)
        query_indices = query_sparse_embedding.indices
        query_values = query_sparse_embedding.values
        if group_by:
            response = await self._async_client.query_points_groups(
                collection_name=self.index,
                query=rest.SparseVector(
                    indices=query_indices,
                    values=query_values,
                ),
                using=SPARSE_VECTORS_NAME,
                query_filter=qdrant_filters,
                limit=top_k,
                group_by=group_by,
                group_size=group_size or DEFAULT_GROUP_SIZE,
                with_vectors=return_embedding,
                score_threshold=score_threshold,
            )
            groups = response.groups
            return self._process_group_results(groups, scale_score=scale_score, sparse=True)
        else:
            query_response = await self._async_client.query_points(
                collection_name=self.index,
                query=rest.SparseVector(
                    indices=query_indices,
                    values=query_values,
                ),
                using=SPARSE_VECTORS_NAME,
                query_filter=qdrant_filters,
                limit=top_k,
                with_vectors=return_embedding,
                score_threshold=score_threshold,
            )
            points = query_response.points
            return self._process_query_point_results(points, scale_score=scale_score, sparse=True)

    async def _query_by_embedding_async(
        self,
        query_embedding: list[float],
        filters: dict[str, Any] | rest.Filter | None = None,
        top_k: int = 10,
        scale_score: bool = False,
        return_embedding: bool = False,
        score_threshold: float | None = None,
        group_by: str | None = None,
        group_size: int | None = None,
    ) -> list[Document]:
        """
        Asynchronously queries Qdrant using a dense embedding and returns the most relevant documents.

        :param query_embedding: Dense embedding of the query.
        :param filters: Filters applied to the retrieved documents.
        :param top_k: Maximum number of documents to return. If using `group_by` parameters, maximum number of
             groups to return.
        :param scale_score: Whether to scale the scores of the retrieved documents.
        :param return_embedding: Whether to return the embeddings of the retrieved documents.
        :param score_threshold: A minimal score threshold for the result.
            Score of the returned result might be higher or smaller than the threshold
             depending on the Distance function used.
            E.g. for cosine similarity only higher scores will be returned.
        :param group_by: Payload field to group by, must be a string or number field. If the field contains more than 1
             value, all values will be used for grouping. One point can be in multiple groups.
        :param group_size: Maximum amount of points to return per group. Default is 3.

        :returns: List of documents that are most similar to `query_embedding`.
        """
        await self._initialize_async_client()
        assert self._async_client is not None

        qdrant_filters = convert_filters_to_qdrant(filters)
        if group_by:
            response = await self._async_client.query_points_groups(
                collection_name=self.index,
                query=query_embedding,
                using=self._dense_vector_name,
                query_filter=qdrant_filters,
                limit=top_k,
                group_by=group_by,
                group_size=group_size or DEFAULT_GROUP_SIZE,
                with_vectors=return_embedding,
                score_threshold=score_threshold,
            )
            groups = response.groups
            return self._process_group_results(groups, scale_score=scale_score)
        else:
            query_response = await self._async_client.query_points(
                collection_name=self.index,
                query=query_embedding,
                using=self._dense_vector_name,
                query_filter=qdrant_filters,
                limit=top_k,
                with_vectors=return_embedding,
                score_threshold=score_threshold,
            )
            points = query_response.points
            return self._process_query_point_results(points, scale_score=scale_score)

    async def _query_by_multivector_embedding_async(
        self,
        query_multivector_embedding: list[list[float]],
        *,
        filters: dict[str, Any] | rest.Filter | None = None,
        top_k: int = 10,
        return_embedding: bool = False,
        prefetch: list[rest.Prefetch] | None = None,
    ) -> list[Document]:
        """
        Asynchronously queries Qdrant using a multivector embedding and returns the most relevant documents.

        :param prefetch: Optional candidate queries to restrict MaxSim scoring. Include filters in each prefetch.
        :param query_multivector_embedding: Multivector embedding of the query.
        :param filters: Filters applied to the retrieved documents.
        :param top_k: Maximum number of documents to return.
        :param return_embedding: Whether to return the embeddings of the retrieved documents.

        :returns: List of documents ordered by descending dot-product MaxSim score.

        :raises ValueError:
            Multivector support is disabled, the query is empty or has an incompatible dimension,
            `top_k` is not positive, or filters have an invalid format.
        :raises QdrantStoreError:
            The collection is incompatible or the backend query fails.
        """
        self._validate_multivector_embedding(query_multivector_embedding)
        if top_k <= 0:
            msg = "top_k must be greater than zero."
            raise ValueError(msg)
        self._validate_filters(filters)
        qdrant_filters = convert_filters_to_qdrant(filters)
        await self._initialize_async_client()
        assert self._async_client is not None
        try:
            response = await self._async_client.query_points(
                collection_name=self.index,
                query=query_multivector_embedding,
                using=MULTIVECTOR_NAME,
                prefetch=prefetch,
                query_filter=qdrant_filters,
                limit=top_k,
                with_payload=True,
                with_vectors=return_embedding,
            )
        except Exception as error:
            msg = f"Error querying multivector embeddings: {error}"
            raise QdrantStoreError(msg) from error
        return self._process_query_point_results(response.points)

    async def _query_hybrid_async(
        self,
        query_embedding: list[float],
        query_sparse_embedding: SparseEmbedding,
        filters: dict[str, Any] | rest.Filter | None = None,
        top_k: int = 10,
        return_embedding: bool = False,
        score_threshold: float | None = None,
        group_by: str | None = None,
        group_size: int | None = None,
        rrf_k: int | None = None,
        rrf_weights: list[float] | None = None,
        prefetch_limit: int | None = None,
    ) -> list[Document]:
        """
        Asynchronously retrieves documents based on dense and sparse embeddings.

        Fuses the results using Reciprocal Rank Fusion.

        This method is not part of the public interface of `QdrantDocumentStore` and shouldn't be used directly.
        Use the `QdrantHybridRetriever` instead.

        :param query_embedding: Dense embedding of the query.
        :param query_sparse_embedding: Sparse embedding of the query.
        :param filters: Filters applied to the retrieved documents.
        :param top_k: Maximum number of documents to return. If using `group_by` parameters, maximum number of
             groups to return.
        :param return_embedding: Whether to return the embeddings of the retrieved documents.
        :param score_threshold: A minimal score threshold for the result.
            The threshold is applied to the fused Reciprocal Rank Fusion (RRF) scores, so only documents with a
            higher fused score are returned. RRF scores are not comparable to dense or sparse similarity scores,
            so thresholds tuned for those retrievers don't carry over. With `group_by`, groups with no surviving
            hits are dropped.
        :param group_by: Payload field to group by, must be a string or number field. If the field contains more than 1
             value, all values will be used for grouping. One point can be in multiple groups.
        :param group_size: Maximum amount of points to return per group. Default is 3.
        :param rrf_k: The `k` constant for Reciprocal Rank Fusion. Requires Qdrant server >= 1.16.0.
        :param rrf_weights: Per-prefetch weights for RRF fusion. Requires Qdrant server >= 1.17.0.
        :param prefetch_limit: Maximum number of candidates that each prefetch (sparse and dense) passes to RRF fusion.
            If `None`, defaults to `2 * top_k`. With `group_by`, `None` leaves the limit to Qdrant, which enlarges
            the prefetches itself until the groups are filled.

        :returns: List of Document that are most similar to `query_embedding` and `query_sparse_embedding`.

        :raises QdrantStoreError:
            If the Document Store was initialized with `use_sparse_embeddings=False`.
        """

        await self._initialize_async_client()
        assert self._async_client is not None

        if not self.use_sparse_embeddings:
            message = (
                "You are trying to query using sparse embeddings, but the Document Store "
                "was initialized with `use_sparse_embeddings=False`. "
            )
            raise QdrantStoreError(message)

        qdrant_filters = convert_filters_to_qdrant(filters)
        rrf_query = _build_rrf_query(rrf_k=rrf_k, rrf_weights=rrf_weights)
        ungrouped_prefetch_limit = (
            prefetch_limit if prefetch_limit is not None else DEFAULT_PREFETCH_LIMIT_FACTOR * top_k
        )

        try:
            if group_by:
                response = await self._async_client.query_points_groups(
                    collection_name=self.index,
                    prefetch=[
                        rest.Prefetch(
                            query=rest.SparseVector(
                                indices=query_sparse_embedding.indices,
                                values=query_sparse_embedding.values,
                            ),
                            using=SPARSE_VECTORS_NAME,
                            filter=qdrant_filters,
                            limit=prefetch_limit,
                        ),
                        rest.Prefetch(
                            query=query_embedding,
                            using=DENSE_VECTORS_NAME,
                            filter=qdrant_filters,
                            limit=prefetch_limit,
                        ),
                    ],
                    query=rrf_query,
                    limit=top_k,
                    group_by=group_by,
                    group_size=group_size or DEFAULT_GROUP_SIZE,
                    score_threshold=score_threshold,
                    with_payload=True,
                    with_vectors=return_embedding,
                )
                groups = response.groups
            else:
                query_response = await self._async_client.query_points(
                    collection_name=self.index,
                    prefetch=[
                        rest.Prefetch(
                            query=rest.SparseVector(
                                indices=query_sparse_embedding.indices,
                                values=query_sparse_embedding.values,
                            ),
                            using=SPARSE_VECTORS_NAME,
                            filter=qdrant_filters,
                            limit=ungrouped_prefetch_limit,
                        ),
                        rest.Prefetch(
                            query=query_embedding,
                            using=DENSE_VECTORS_NAME,
                            filter=qdrant_filters,
                            limit=ungrouped_prefetch_limit,
                        ),
                    ],
                    query=rrf_query,
                    limit=top_k,
                    score_threshold=score_threshold,
                    with_payload=True,
                    with_vectors=return_embedding,
                )
                points = query_response.points

        except Exception as e:
            msg = "Error during hybrid search"
            raise QdrantStoreError(msg) from e

        if group_by:
            return self._process_group_results(groups)
        else:
            return self._process_query_point_results(points)

    def get_distance(self, similarity: str) -> rest.Distance:
        """
        Retrieves the distance metric for the specified similarity measure.

        :param similarity:
            The similarity measure to retrieve the distance.
        :returns:
            The corresponding rest.Distance object.
        :raises QdrantStoreError:
            If the provided similarity measure is not supported.
        """
        try:
            return self.SIMILARITY[similarity]
        except KeyError as ke:
            msg = (
                f"Provided similarity '{similarity}' is not supported by Qdrant "
                f"document store. Please choose one of the options: "
                f"{', '.join(self.SIMILARITY.keys())}"
            )
            raise QdrantStoreError(msg) from ke

    def _create_payload_index(self, collection_name: str, payload_fields_to_index: list[dict] | None = None) -> None:
        """
        Create payload index for the collection if payload_fields_to_index is provided.

        See: https://qdrant.tech/documentation/concepts/indexing/#payload-index
        """
        if payload_fields_to_index is not None:
            for payload_index in payload_fields_to_index:
                # self._client is initialized at this point
                # since _initialize_client() is called before this method is executed

                assert self._client is not None
                self._client.create_payload_index(
                    collection_name=collection_name,
                    field_name=payload_index["field_name"],
                    field_schema=payload_index["field_schema"],
                )

    async def _create_payload_index_async(
        self, collection_name: str, payload_fields_to_index: list[dict] | None = None
    ) -> None:
        """
        Asynchronously create payload index for the collection if payload_fields_to_index is provided.

        See: https://qdrant.tech/documentation/concepts/indexing/#payload-index
        """
        if payload_fields_to_index is not None:
            for payload_index in payload_fields_to_index:
                # self._async_client is initialized at this point
                # since _initialize_async_client() is called before this method is executed
                assert self._async_client is not None

                await self._async_client.create_payload_index(
                    collection_name=collection_name,
                    field_name=payload_index["field_name"],
                    field_schema=payload_index["field_schema"],
                )

    def _set_up_collection(
        self,
        collection_name: str,
        embedding_dim: int,
        recreate_collection: bool,
        similarity: str,
        use_sparse_embeddings: bool,
        sparse_idf: bool,
        on_disk: bool = False,
        payload_fields_to_index: list[dict] | None = None,
    ) -> None:
        """
        Sets up the Qdrant collection with the specified parameters.

        :param collection_name:
            The name of the collection to set up.
        :param embedding_dim:
            The dimension of the embeddings.
        :param recreate_collection:
            Whether to recreate the collection if it already exists.
        :param similarity:
            The similarity measure to use.
        :param use_sparse_embeddings:
            Whether to use sparse embeddings.
        :param sparse_idf:
            Whether to compute the Inverse Document Frequency (IDF) when using sparse embeddings. Required for BM42.
        :param on_disk:
            Whether to store the collection on disk.
        :param payload_fields_to_index:
            List of payload fields to index.

        :raises QdrantStoreError:
            If the collection exists with incompatible settings.
        :raises ValueError:
            If the collection exists with a different similarity measure or embedding dimension.

        """

        self._initialize_client()
        assert self._client is not None

        distance = self.get_distance(similarity)

        if recreate_collection or not self._client.collection_exists(collection_name):
            # There is no need to verify the current configuration of that
            # collection. It might be just recreated again or does not exist yet.
            self.recreate_collection(
                collection_name, distance, embedding_dim, on_disk, use_sparse_embeddings, sparse_idf
            )
            # Create Payload index if payload_fields_to_index is provided
            self._create_payload_index(collection_name, payload_fields_to_index)
            return

        collection_info = self._client.get_collection(collection_name)

        self._validate_collection_compatibility(collection_name, collection_info, distance, embedding_dim)

    async def _set_up_collection_async(
        self,
        collection_name: str,
        embedding_dim: int,
        recreate_collection: bool,
        similarity: str,
        use_sparse_embeddings: bool,
        sparse_idf: bool,
        on_disk: bool = False,
        payload_fields_to_index: list[dict] | None = None,
    ) -> None:
        """
        Asynchronously sets up the Qdrant collection with the specified parameters.

        :param collection_name:
            The name of the collection to set up.
        :param embedding_dim:
            The dimension of the embeddings.
        :param recreate_collection:
            Whether to recreate the collection if it already exists.
        :param similarity:
            The similarity measure to use.
        :param use_sparse_embeddings:
            Whether to use sparse embeddings.
        :param sparse_idf:
            Whether to compute the Inverse Document Frequency (IDF) when using sparse embeddings. Required for BM42.
        :param on_disk:
            Whether to store the collection on disk.
        :param payload_fields_to_index:
            List of payload fields to index.

        :raises QdrantStoreError:
            If the collection exists with incompatible settings.
        :raises ValueError:
            If the collection exists with a different similarity measure or embedding dimension.

        """

        await self._initialize_async_client()
        assert self._async_client is not None

        distance = self.get_distance(similarity)

        if recreate_collection or not await self._async_client.collection_exists(collection_name):
            # There is no need to verify the current configuration of that
            # collection. It might be just recreated again or does not exist yet.
            await self.recreate_collection_async(
                collection_name, distance, embedding_dim, on_disk, use_sparse_embeddings, sparse_idf
            )
            # Create Payload index if payload_fields_to_index is provided
            await self._create_payload_index_async(collection_name, payload_fields_to_index)
            return

        collection_info = await self._async_client.get_collection(collection_name)

        self._validate_collection_compatibility(collection_name, collection_info, distance, embedding_dim)

    def recreate_collection(
        self,
        collection_name: str,
        distance: rest.Distance,
        embedding_dim: int,
        on_disk: bool | None = None,
        use_sparse_embeddings: bool | None = None,
        sparse_idf: bool = False,
    ) -> None:
        """
        Recreates the Qdrant collection with the specified parameters.

        :param collection_name:
            The name of the collection to recreate.
        :param distance:
            The distance metric to use for the collection.
        :param embedding_dim:
            The dimension of the embeddings.
        :param on_disk:
            Whether to store the collection on disk.
        :param use_sparse_embeddings:
            Whether to use sparse embeddings.
        :param sparse_idf:
            Whether to compute the Inverse Document Frequency (IDF) when using sparse embeddings. Required for BM42.
        """
        vectors_config, sparse_vectors_config = self._prepare_collection_config(
            embedding_dim, distance, on_disk, use_sparse_embeddings, sparse_idf
        )
        collection_params = self._prepare_collection_params()

        self._initialize_client()
        assert self._client is not None

        if self._client.collection_exists(collection_name):
            self._client.delete_collection(collection_name)

        self._client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config,
            **collection_params,
        )

    async def recreate_collection_async(
        self,
        collection_name: str,
        distance: rest.Distance,
        embedding_dim: int,
        on_disk: bool | None = None,
        use_sparse_embeddings: bool | None = None,
        sparse_idf: bool = False,
    ) -> None:
        """
        Asynchronously recreates the Qdrant collection with the specified parameters.

        :param collection_name:
            The name of the collection to recreate.
        :param distance:
            The distance metric to use for the collection.
        :param embedding_dim:
            The dimension of the embeddings.
        :param on_disk:
            Whether to store the collection on disk.
        :param use_sparse_embeddings:
            Whether to use sparse embeddings.
        :param sparse_idf:
            Whether to compute the Inverse Document Frequency (IDF) when using sparse embeddings. Required for BM42.
        """
        vectors_config, sparse_vectors_config = self._prepare_collection_config(
            embedding_dim, distance, on_disk, use_sparse_embeddings, sparse_idf
        )
        collection_params = self._prepare_collection_params()

        await self._initialize_async_client()
        assert self._async_client is not None

        if await self._async_client.collection_exists(collection_name):
            await self._async_client.delete_collection(collection_name)

        await self._async_client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config,
            **collection_params,
        )

    def _handle_duplicate_documents(
        self,
        documents: list[Document],
        policy: DuplicatePolicy | None = None,
    ) -> list[Document]:
        """
        Checks whether any of the passed documents is already existing in the chosen index.

        Returns a list of documents that are not in the index yet.

        :param documents: A list of Haystack Document objects.
        :param policy: The duplicate policy to use when writing documents.
        :returns: A list of Haystack Document objects.
        """

        if policy in (DuplicatePolicy.SKIP, DuplicatePolicy.FAIL):
            documents = self._drop_duplicate_documents(documents)
            documents_found = self.get_documents_by_id(ids=[doc.id for doc in documents])
            ids_exist_in_db: list[str] = [doc.id for doc in documents_found]

            if len(ids_exist_in_db) > 0 and policy == DuplicatePolicy.FAIL:
                msg = f"Document with ids '{', '.join(ids_exist_in_db)} already exists in index = '{self.index}'."
                raise DuplicateDocumentError(msg)

            documents = list(filter(lambda doc: doc.id not in ids_exist_in_db, documents))

        return documents

    async def _handle_duplicate_documents_async(
        self,
        documents: list[Document],
        policy: DuplicatePolicy | None = None,
    ) -> list[Document]:
        """
        Asynchronously checks whether any of the passed documents is already existing in the chosen index.

        Returns a list of documents that are not in the index yet.

        :param documents: A list of Haystack Document objects.
        :param policy: The duplicate policy to use when writing documents.
        :returns: A list of Haystack Document objects.
        """

        if policy in (DuplicatePolicy.SKIP, DuplicatePolicy.FAIL):
            documents = self._drop_duplicate_documents(documents)
            documents_found = await self.get_documents_by_id_async(ids=[doc.id for doc in documents])
            ids_exist_in_db: list[str] = [doc.id for doc in documents_found]

            if len(ids_exist_in_db) > 0 and policy == DuplicatePolicy.FAIL:
                msg = f"Document with ids '{', '.join(ids_exist_in_db)} already exists in index = '{self.index}'."
                raise DuplicateDocumentError(msg)

            documents = list(filter(lambda doc: doc.id not in ids_exist_in_db, documents))

        return documents

    def _drop_duplicate_documents(self, documents: list[Document]) -> list[Document]:
        """
        Drop duplicate documents based on same hash ID.

        """
        _hash_ids: set = set()
        _documents: list[Document] = []

        for document in documents:
            if document.id in _hash_ids:
                logger.info(
                    "Duplicate Documents: Document with id '{document_id}' already exists in index '{index}'",
                    document_id=document.id,
                    index=self.index,
                )
                continue
            _documents.append(document)
            _hash_ids.add(document.id)

        return _documents

    def _prepare_collection_params(self) -> dict[str, Any]:
        """
        Prepares the common parameters for collection creation.
        """
        return {
            "shard_number": self.shard_number,
            "replication_factor": self.replication_factor,
            "write_consistency_factor": self.write_consistency_factor,
            "on_disk_payload": self.on_disk_payload,
            "hnsw_config": self.hnsw_config,
            "optimizers_config": self.optimizers_config,
            "wal_config": self.wal_config,
            "quantization_config": self.quantization_config,
        }

    def _prepare_client_params(self) -> dict[str, Any]:
        """
        Prepares the common parameters for client initialization.

        """
        return {
            "location": self.location,
            "url": self.url,
            "port": self.port,
            "grpc_port": self.grpc_port,
            "prefer_grpc": self.prefer_grpc,
            "https": self.https,
            "api_key": self.api_key.resolve_value() if self.api_key else None,
            "prefix": self.prefix,
            "timeout": self.timeout,
            "host": self.host,
            "path": self.path,
            # NOTE: We purposefully expand the fields of self.metadata to avoid modifying the original self.metadata
            # class attribute. For example, the resolved api key is added to metadata by the QdrantClient class
            # when using a hosted Qdrant service, which means running to_dict() exposes the api key.
            "metadata": {**self.metadata},
            "force_disable_check_same_thread": self.force_disable_check_same_thread,
            **{key: {**value} if isinstance(value, dict) else value for key, value in self.client_kwargs.items()},
        }

    def _prepare_collection_config(
        self,
        embedding_dim: int,
        distance: rest.Distance,
        on_disk: bool | None = None,
        use_sparse_embeddings: bool | None = None,
        sparse_idf: bool = False,
    ) -> tuple[dict[str, rest.VectorParams] | rest.VectorParams, dict[str, rest.SparseVectorParams] | None]:
        """
        Prepares the configuration for creating or recreating a Qdrant collection.

        """
        if on_disk is None:
            on_disk = self.on_disk

        if use_sparse_embeddings is None:
            use_sparse_embeddings = self.use_sparse_embeddings

        dense_config = rest.VectorParams(size=embedding_dim, on_disk=on_disk, distance=distance)
        if not use_sparse_embeddings and self.multivector_embedding_dim is None:
            return dense_config, None

        vectors_config = {DENSE_VECTORS_NAME: dense_config}
        if self.multivector_embedding_dim is not None:
            vectors_config[MULTIVECTOR_NAME] = rest.VectorParams(
                size=self.multivector_embedding_dim,
                distance=rest.Distance.DOT,
                on_disk=on_disk,
                multivector_config=rest.MultiVectorConfig(comparator=rest.MultiVectorComparator.MAX_SIM),
                hnsw_config=rest.HnswConfigDiff(m=0),
            )

        sparse_vectors_config = None
        if use_sparse_embeddings:
            sparse_vectors_config = {
                SPARSE_VECTORS_NAME: rest.SparseVectorParams(
                    index=rest.SparseIndexParams(on_disk=on_disk),
                    modifier=rest.Modifier.IDF if sparse_idf else None,
                ),
            }

        return vectors_config, sparse_vectors_config

    def _validate_multivector_embedding(self, embedding: list[list[float]]) -> None:
        """
        Validates multivector support and the embedding dimensions before writing or querying.

        :param embedding: Non-empty multivector embedding with each vector matching `multivector_embedding_dim`.
        :raises ValueError: Multivector support is disabled, the embedding is empty, or a vector has the wrong
            dimension.
        """
        if self.multivector_embedding_dim is None:
            msg = "Set multivector_embedding_dim before writing or querying multivector embeddings."
            raise ValueError(msg)
        if not embedding or any(len(vector) != self.multivector_embedding_dim for vector in embedding):
            msg = "A multivector embedding must be non-empty and match multivector_embedding_dim."
            raise ValueError(msg)

    @staticmethod
    def _validate_filters(filters: dict[str, Any] | rest.Filter | None = None) -> None:
        """
        Validates the filters provided for querying.

        :param filters: Filters to validate. Can be a dictionary or an instance of `qdrant_client.http.models.Filter`.
        :raises ValueError: If the filters are not in the correct format or syntax.
        """
        if filters and not isinstance(filters, dict) and not isinstance(filters, rest.Filter):
            msg = "Filter must be a dictionary or an instance of `qdrant_client.http.models.Filter`"
            raise ValueError(msg)

        if filters and not isinstance(filters, rest.Filter) and "operator" not in filters:
            msg = "Invalid filter syntax. See https://docs.haystack.deepset.ai/docs/metadata-filtering for details."
            raise ValueError(msg)

    def _scale_score(self, score: float, sparse: bool) -> float:
        """
        Scales a raw Qdrant score to the range [0, 1], keeping higher scores for better matches.

        Sparse vectors are always compared with dot product, whatever `similarity` is set for the dense vectors.

        :param score: The raw score returned by Qdrant.
        :param sparse: Whether the score comes from a query on the sparse vectors.
        :returns: The scaled score.
        """
        if sparse or self.similarity == "dot_product":
            return float(1 / (1 + exp(-score / 100)))
        if self.similarity == "cosine":
            return (score + 1) / 2
        # Euclidean distance: 0 for an exact match and growing as documents get further away
        return float(1 / (1 + score))

    def _process_query_point_results(
        self, results: list[rest.ScoredPoint], scale_score: bool = False, sparse: bool = False
    ) -> list[Document]:
        """
        Processes query results from Qdrant.

        :param results: The scored points returned by Qdrant.
        :param scale_score: Whether to scale the scores to the range [0, 1].
        :param sparse: Whether the results come from a query on the sparse vectors.
        """
        documents = [
            convert_qdrant_point_to_haystack_document(point, use_sparse_embeddings=self.use_sparse_embeddings)
            for point in results
        ]

        if scale_score:
            documents = [
                replace(document, score=self._scale_score(document.score, sparse=sparse))
                if document.score is not None
                else document
                for document in documents
            ]

        return documents

    def _process_group_results(
        self, groups: list[rest.PointGroup], scale_score: bool = False, sparse: bool = False
    ) -> list[Document]:
        """
        Processes grouped query results from Qdrant.

        """
        if not groups:
            return []

        return self._process_query_point_results(
            [point for group in groups for point in group.hits], scale_score=scale_score, sparse=sparse
        )

    def _validate_collection_compatibility(
        self,
        collection_name: str,
        collection_info: rest.CollectionInfo,
        distance: rest.Distance,
        embedding_dim: int,
    ) -> None:
        """
        Validates that an existing collection is compatible with the current configuration.
        """
        vectors_config = collection_info.config.params.vectors

        if vectors_config is None:
            msg = f"Collection '{collection_name}' has no vector configuration."
            raise QdrantStoreError(msg)

        existing_multivector_config = vectors_config.get(MULTIVECTOR_NAME) if isinstance(vectors_config, dict) else None
        expected_vectors, _ = self._prepare_collection_config(embedding_dim, distance)
        expected_multivector_config = (
            expected_vectors.get(MULTIVECTOR_NAME) if isinstance(expected_vectors, dict) else None
        )
        for field in ("size", "distance", "multivector_config"):
            existing_value = getattr(existing_multivector_config, field, None)
            expected_value = getattr(expected_multivector_config, field, None)
            if existing_value == expected_value:
                continue

            msg = (
                f"Collection '{collection_name}' has incompatible multivector configuration. "
                "Set `multivector_embedding_dim` to match the existing collection "
                "(None if multivectors are not configured), or choose a new collection "
                "using the `index` parameter. "
                "To recreate the collection, set `recreate_index=True`; "
                "this deletes all existing documents."
            )
            raise QdrantStoreError(msg)

        has_named_vectors = isinstance(vectors_config, dict)

        if has_named_vectors and DENSE_VECTORS_NAME not in vectors_config:
            msg = (
                f"Collection '{collection_name}' already exists in Qdrant, "
                f"but it has been originally created outside of Haystack and is not supported. "
                f"If possible, you should create a new Document Store with Haystack. "
                f"In case you want to migrate the existing collection, see an example script in "
                f"https://github.com/deepset-ai/haystack-core-integrations/blob/main/integrations/qdrant/src/"
                f"haystack_integrations/document_stores/qdrant/migrate_to_sparse.py."
            )
            raise QdrantStoreError(msg)

        has_sparse_vectors = SPARSE_VECTORS_NAME in (collection_info.config.params.sparse_vectors or {})
        if self.use_sparse_embeddings and not has_sparse_vectors:
            msg = (
                f"Collection '{collection_name}' already exists in Qdrant, "
                f"but it has been originally created without sparse embedding vectors. "
                f"If you want to use that collection, you can set `use_sparse_embeddings=False`. "
                f"To use sparse embeddings, you need to recreate the collection or migrate the existing one. "
                f"See `migrate_to_sparse_embeddings_support` function in "
                f"`haystack_integrations.document_stores.qdrant`."
            )
            raise QdrantStoreError(msg)

        if not self.use_sparse_embeddings and has_sparse_vectors:
            msg = (
                f"Collection '{collection_name}' already exists in Qdrant, "
                f"but it has been originally created with sparse embedding vectors."
                f"If you want to use that collection, please set `use_sparse_embeddings=True`."
            )
            raise QdrantStoreError(msg)

        # Get current distance and vector size based on collection configuration
        if self.use_sparse_embeddings or self.multivector_embedding_dim is not None:
            if not isinstance(vectors_config, dict):
                msg = f"Collection '{collection_name}' has invalid configuration for named vectors."
                raise QdrantStoreError(msg)

            dense_vector_config = vectors_config[DENSE_VECTORS_NAME]
            current_distance = dense_vector_config.distance
            current_vector_size = dense_vector_config.size
        else:
            if isinstance(vectors_config, dict):
                msg = f"Collection '{collection_name}' has invalid vector configuration for dense embeddings only."
                raise QdrantStoreError(msg)

            current_distance = vectors_config.distance
            current_vector_size = vectors_config.size

        # Validate distance metric
        if current_distance != distance:
            msg = (
                f"Collection '{collection_name}' already exists in Qdrant, "
                f"but it is configured with a similarity '{current_distance.name}'. "
                f"If you want to use that collection, but with a different "
                f"similarity, please set `recreate_collection=True` argument."
            )
            raise ValueError(msg)

        # Validate embedding dimension
        if current_vector_size != embedding_dim:
            msg = (
                f"Collection '{collection_name}' already exists in Qdrant, "
                f"but it is configured with a vector size '{current_vector_size}'. "
                f"If you want to use that collection, but with a different "
                f"vector size, please set `recreate_collection=True` argument."
            )
            raise ValueError(msg)
