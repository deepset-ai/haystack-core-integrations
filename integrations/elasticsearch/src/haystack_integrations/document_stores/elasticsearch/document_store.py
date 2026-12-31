# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import copy

# ruff: noqa: FBT002, FBT001    boolean-type-hint-positional-argument and boolean-default-value-positional-argument
# ruff: noqa: B008              function-call-in-default-argument
# ruff: noqa: S101              disable checks for uses of the assert keyword
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import replace
from typing import Any, Literal

import numpy as np
from elastic_transport import NodeConfig
from haystack import default_from_dict, default_to_dict, logging
from haystack.dataclasses import Document
from haystack.dataclasses.sparse_embedding import SparseEmbedding
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils import Secret
from haystack.utils.misc import _normalize_metadata_field_name
from haystack.version import __version__ as haystack_version

from elasticsearch import AsyncElasticsearch, Elasticsearch, helpers

from .filters import _normalize_filters

logger = logging.getLogger(__name__)


Hosts = str | list[str | Mapping[str, str | int] | NodeConfig]

# document scores are essentially unbounded and will be scaled to values between 0 and 1 if scale_score is set to
# True. Scaling uses the expit function (inverse of the logit function) after applying a scaling factor
# (e.g., BM25_SCALING_FACTOR for the bm25_retrieval method).
# Larger scaling factor decreases scaled scores. For example, an input of 10 is scaled to 0.99 with
# BM25_SCALING_FACTOR=2 but to 0.78 with BM25_SCALING_FACTOR=8 (default). The defaults were chosen empirically.
# Increase the default if most unscaled scores are larger than expected (>30) and otherwise would incorrectly
# all be mapped to scores ~1.
BM25_SCALING_FACTOR = 8
DOC_ALREADY_EXISTS = 409

UPDATE_SCRIPT = """
            for (entry in params.entrySet()) {
                ctx._source[entry.getKey()] = entry.getValue();
            }
            """

SPECIAL_FIELDS = {"content", "embedding", "id", "score", "sparse_embedding", "blob"}


class ElasticsearchDocumentStore:
    """
    An ElasticsearchDocumentStore instance that works with Elastic Cloud or your own Elasticsearch cluster.

    Usage example (Elastic Cloud):
    ```python
    from haystack_integrations.document_stores.elasticsearch import ElasticsearchDocumentStore
    document_store = ElasticsearchDocumentStore(
        api_key_id=Secret.from_env_var("ELASTIC_API_KEY_ID", strict=False),
        api_key=Secret.from_env_var("ELASTIC_API_KEY", strict=False),
    )
    ```

    Usage example (self-hosted Elasticsearch instance):
    ```python
    from haystack_integrations.document_stores.elasticsearch import ElasticsearchDocumentStore
    document_store = ElasticsearchDocumentStore(hosts="http://localhost:9200")
    ```
    In the above example we connect with security disabled just to show the basic usage.
    We strongly recommend to enable security so that only authorized users can access your data.

    For more details on how to connect to Elasticsearch and configure security,
    see the official Elasticsearch
    [documentation](https://www.elastic.co/guide/en/elasticsearch/client/python-api/current/connecting.html)

    All extra keyword arguments will be passed to the Elasticsearch client.
    """

    def __init__(
        self,
        *,
        hosts: Hosts | None = None,
        custom_mapping: dict[str, Any] | None = None,
        index: str = "default",
        api_key: Secret | str | None = Secret.from_env_var("ELASTIC_API_KEY", strict=False),
        api_key_id: Secret | str | None = Secret.from_env_var("ELASTIC_API_KEY_ID", strict=False),
        embedding_similarity_function: Literal["cosine", "dot_product", "l2_norm", "max_inner_product"] = "cosine",
        sparse_vector_field: str | None = None,
        ingest_pipeline: str | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Creates a new ElasticsearchDocumentStore instance.

        It will also try to create that index if it doesn't exist yet. Otherwise, it will use the existing one.

        One can also set the similarity function used to compare Documents embeddings. This is mostly useful
        when using the `ElasticsearchDocumentStore` in a Pipeline with an `ElasticsearchEmbeddingRetriever`.

        For more information on connection parameters, see the official Elasticsearch
        [documentation](https://www.elastic.co/guide/en/elasticsearch/client/python-api/current/connecting.html)

        For the full list of supported kwargs, see the official Elasticsearch
        [reference](https://elasticsearch-py.readthedocs.io/en/stable/api.html#module-elasticsearch)

        Authentication is provided via Secret objects, which by default are loaded from environment variables.
        You can either provide both `api_key_id` and `api_key`, or just `api_key` containing a base64-encoded string
        of `id:secret`. Secret instances can also be loaded from a token using the `Secret.from_token()` method.

        :param hosts: List of hosts running the Elasticsearch client.
        :param custom_mapping: Custom mapping for the index. If not provided, a default mapping will be used.
            With the default mapping, a metadata field whose first value is an integer only accepts whole numbers:
            writing `4.5` or `"4"` to it raises a `DocumentStoreError`. To mix integers and floats in a field, map it
            as `double` in a custom mapping.
        :param index: Name of index in Elasticsearch.
        :param api_key: A Secret object containing the API key for authenticating or base64-encoded with the
                        concatenated secret and id for authenticating with Elasticsearch (separated by “:”).
        :param api_key_id: A Secret object containing the API key ID for authenticating with Elasticsearch.
        :param embedding_similarity_function: The similarity function used to compare Documents embeddings.
            This parameter only takes effect if the index does not yet exist and is created.
            To choose the most appropriate function, look for information about your embedding model.
            To understand how document scores are computed, see the Elasticsearch
            [documentation](https://www.elastic.co/guide/en/elasticsearch/reference/current/dense-vector.html#dense-vector-params)
        :param sparse_vector_field: If set, the name of the Elasticsearch field where sparse embeddings
            will be stored using the `sparse_vector` field type. When not set, any `sparse_embedding`
            data on Documents is silently dropped during writes.
        :param ingest_pipeline: If set, the id of an Elasticsearch ingest pipeline to run on each bulk
            index or create. This is the recommended way to generate embeddings at index time using
            Elasticsearch's inference processors (e.g. ELSER or a dense model) without running a
            Haystack embedder component. Leading and trailing whitespace is stripped.

            Requirements when using inference processors:

            - Configure the processor with ``input_output`` so the embedding is written directly
              to the right field: ``output_field`` must match ``"embedding"`` (for dense retrieval)
              or the value of ``sparse_vector_field`` (for ELSER / sparse retrieval). The ES default
              target ``ml.inference.<tag>`` will not be found by Haystack's retrievers.
            - Do **not** also run a Haystack ``DocumentEmbedder`` upstream. If documents arrive with
              a pre-computed ``embedding``, the pipeline will overwrite it with its own model's
              vectors, causing a silent mismatch between stored and query embeddings at retrieval time.
            - If you supply ``custom_mapping``, include the output field with the correct type
              (``dense_vector`` or ``sparse_vector``).

            Sparse embedding note: Elasticsearch does not store ``sparse_vector`` data generated
            by inference pipelines in ``_source``; it goes only into the inverted index. Haystack
            works around this by requesting the field via the ES ``fields`` API on every search so
            that ``Document.sparse_embedding`` is populated correctly on returned documents.
        :param **kwargs: Optional arguments that `Elasticsearch` takes.
        """
        self._hosts = hosts
        self._client: Elasticsearch | None = None
        self._async_client: AsyncElasticsearch | None = None
        self._index = index
        self._api_key = api_key
        self._api_key_id = api_key_id
        self._embedding_similarity_function = embedding_similarity_function
        self._sparse_vector_field = sparse_vector_field
        if ingest_pipeline is not None:
            stripped_pipeline = ingest_pipeline.strip()
            if not stripped_pipeline:
                msg = "ingest_pipeline must be a non-empty string when set."
                raise ValueError(msg)
            self._ingest_pipeline: str | None = stripped_pipeline
        else:
            self._ingest_pipeline = None
        self._custom_mapping = custom_mapping
        self._kwargs = kwargs
        self._headers = self._kwargs.pop("headers", {})
        self._headers["user-agent"] = f"haystack-py-ds/{haystack_version}"

        if self._sparse_vector_field and self._sparse_vector_field in SPECIAL_FIELDS:
            msg = f"sparse_vector_field '{self._sparse_vector_field}' conflicts with a reserved field name."
            raise ValueError(msg)

        if self._custom_mapping and not isinstance(self._custom_mapping, dict):
            msg = "custom_mapping must be a dictionary"
            raise ValueError(msg)

        if self._custom_mapping and self._sparse_vector_field:
            self._custom_mapping = copy.deepcopy(custom_mapping)  # original custom_mapping dict is left unchanged
            self._custom_mapping.setdefault("properties", {})  # type: ignore # can't be None here
            self._custom_mapping["properties"][self._sparse_vector_field] = {"type": "sparse_vector"}  # type: ignore # can't be None here

        if not self._custom_mapping:
            self._default_mappings: dict[str, Any] = {
                "properties": {
                    "embedding": {
                        "type": "dense_vector",
                        "index": True,
                        "similarity": self._embedding_similarity_function,
                    },
                    "content": {"type": "text"},
                },
                "dynamic_templates": [
                    {
                        "strings": {
                            "path_match": "*",
                            "match_mapping_type": "string",
                            "mapping": {
                                "type": "keyword",
                            },
                        }
                    },
                    {
                        # By default, floats written to a `long` field are silently truncated in the index,
                        # so filters return the wrong documents. Reject them instead.
                        "integers": {
                            "match_mapping_type": "long",
                            "mapping": {"type": "long", "coerce": False},
                        }
                    },
                ],
            }
            if self._sparse_vector_field:
                self._default_mappings["properties"][self._sparse_vector_field] = {"type": "sparse_vector"}

    def _create_async_client(self) -> AsyncElasticsearch:
        return AsyncElasticsearch(self._hosts, api_key=self._handle_auth(), headers=self._headers, **self._kwargs)

    def _ensure_initialized(self) -> None:
        """
        Ensures the synchronous client is initialized and the index exists.
        """
        if self._client is None:
            self._client = Elasticsearch(
                self._hosts, api_key=self._handle_auth(), headers=self._headers, **self._kwargs
            )
            # Check client connection, this will raise if not connected
            self._client.info()
            mappings = self._custom_mapping if self._custom_mapping else self._default_mappings
            if not self._client.indices.exists(index=self._index):
                self._client.indices.create(index=self._index, mappings=mappings)

    async def _ensure_initialized_async(self) -> None:
        """
        Ensures the asynchronous client is initialized and the index exists.
        """
        if self._async_client is None:
            self._async_client = self._create_async_client()
            # Check client connection, this will raise if not connected
            await self._async_client.info()
            mappings = self._custom_mapping if self._custom_mapping else self._default_mappings
            if not await self._async_client.indices.exists(index=self._index):
                await self._async_client.indices.create(index=self._index, mappings=mappings)

    def _handle_auth(self) -> str | tuple[str, str] | None:
        """
        Handles authentication for the Elasticsearch client.

        There are three possible scenarios.

        1) Authentication with both api_key and api_key_id, either as Secrets or as environment variables. In this case,
           use both for authentication.

        2) Authentication with only api_key, either as a Secret or as an environment variable. In this case, the api_key
           must be a base64-encoded string that encodes both id and secret <id:secret>.

        3) There's no authentication, neither api_key nor api_key_id are provided as a Secret nor defined as
           environment variables. In this case, the client will connect without authentication.

        :returns:
            api_key: Optional[Union[str, Tuple[str, str]]]

        """

        api_key: str | tuple[str, str] | None  # make the type checker happy

        api_key_resolved = self._api_key.resolve_value() if isinstance(self._api_key, Secret) else self._api_key
        api_key_id_resolved = (
            self._api_key_id.resolve_value() if isinstance(self._api_key_id, Secret) else self._api_key_id
        )

        # Scenario 1: both are found, use them
        if api_key_id_resolved and api_key_resolved:
            api_key = (api_key_id_resolved, api_key_resolved)
            return api_key

        # Scenario 2: only api_key is set, must be a base64-encoded string that encodes id and secret (separated by “:”)
        elif api_key_resolved and not api_key_id_resolved:
            return api_key_resolved

        # Error: only api_key_id is found, raise an error
        elif api_key_id_resolved and not api_key_resolved:
            msg = "api_key_id is provided but api_key is missing."
            raise ValueError(msg)

        else:
            # Scenario 3: neither found, no authentication
            return None

    @property
    def client(self) -> Elasticsearch:
        """
        Returns the synchronous Elasticsearch client, initializing it if necessary.
        """
        self._ensure_initialized()
        assert self._client is not None
        return self._client

    @property
    def async_client(self) -> AsyncElasticsearch:
        """
        Returns the asynchronous Elasticsearch client, constructing it if necessary.
        """
        if self._async_client is None:
            self._async_client = self._create_async_client()
        return self._async_client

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

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        # This is not the best solution to serialise this class but is the fastest to implement.
        # Not all kwargs types can be serialised to text so this can fail. We must serialise each
        # type explicitly to handle this properly.
        return default_to_dict(
            self,
            hosts=self._hosts,
            custom_mapping=self._custom_mapping,
            index=self._index,
            api_key=self._api_key.to_dict() if isinstance(self._api_key, Secret) else None,
            api_key_id=self._api_key_id.to_dict() if isinstance(self._api_key_id, Secret) else None,
            embedding_similarity_function=self._embedding_similarity_function,
            sparse_vector_field=self._sparse_vector_field,
            ingest_pipeline=self._ingest_pipeline,
            **self._kwargs,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ElasticsearchDocumentStore":
        """
        Deserializes the component from a dictionary.

        :param data:
            Dictionary to deserialize from.
        :returns:
            Deserialized component.
        """
        if (api_key := data.get("api_key")) is not None and isinstance(api_key, dict):
            data["api_key"] = Secret.from_dict(api_key)
        if (api_key_id := data.get("api_key_id")) is not None and isinstance(api_key_id, dict):
            data["api_key_id"] = Secret.from_dict(api_key_id)
        return default_from_dict(cls, data)

    def count_documents(self) -> int:
        """
        Returns how many documents are present in the document store.

        :returns:
            Number of documents in the document store.
        """
        self._ensure_initialized()
        return self.client.count(index=self._index)["count"]

    async def count_documents_async(self) -> int:
        """
        Asynchronously returns how many documents are present in the document store.

        :returns: Number of documents in the document store.
        """
        await self._ensure_initialized_async()
        result = await self._async_client.count(index=self._index)  # type: ignore
        return result["count"]

    def _search_documents(self, **kwargs: Any) -> list[Document]:
        """
        Calls the Elasticsearch client's search method and handles pagination.
        """
        top_k = kwargs.get("size")
        if top_k is None and "knn" in kwargs and "k" in kwargs["knn"]:
            top_k = kwargs["knn"]["k"]

        # When an ingest pipeline is configured, sparse_vector data is not stored in _source
        # (ES indexes it but omits it from the stored document). Request it via the fields API
        # so that _deserialize_document can populate Document.sparse_embedding correctly.
        # Merge rather than replace: a caller may already pass fields=["title", ...] for a custom
        # projection — dropping their list would silently hide sparse embeddings on those docs.
        if self._ingest_pipeline and self._sparse_vector_field:
            existing = list(kwargs.get("fields") or [])
            if self._sparse_vector_field not in existing:
                kwargs["fields"] = [*existing, self._sparse_vector_field]

        documents: list[Document] = []
        from_ = 0
        # Handle pagination
        while True:
            res = self.client.search(
                index=self._index,
                from_=from_,
                **kwargs,
            )

            documents.extend(self._deserialize_document(hit) for hit in res["hits"]["hits"])
            from_ = len(documents)

            if top_k is not None and from_ >= top_k:
                break
            if from_ >= res["hits"]["total"]["value"]:
                break
        return documents

    async def _search_documents_async(self, **kwargs: Any) -> list[Document]:
        """
        Asynchronously calls the Elasticsearch client's search method and handles pagination.
        """
        top_k = kwargs.get("size")
        if top_k is None and "knn" in kwargs and "k" in kwargs["knn"]:
            top_k = kwargs["knn"]["k"]

        # When an ingest pipeline is configured, sparse_vector data is not stored in _source
        # (ES indexes it but omits it from the stored document). Request it via the fields API
        # so that _deserialize_document can populate Document.sparse_embedding correctly.
        # Merge rather than replace: a caller may already pass fields=["title", ...] for a custom
        # projection — dropping their list would silently hide sparse embeddings on those docs.
        if self._ingest_pipeline and self._sparse_vector_field:
            existing = list(kwargs.get("fields") or [])
            if self._sparse_vector_field not in existing:
                kwargs["fields"] = [*existing, self._sparse_vector_field]

        documents: list[Document] = []
        from_ = 0

        # handle pagination
        while True:
            res = await self._async_client.search(index=self._index, from_=from_, **kwargs)  # type: ignore
            documents.extend(self._deserialize_document(hit) for hit in res["hits"]["hits"])  # type: ignore
            from_ = len(documents)

            if top_k is not None and from_ >= top_k:
                break

            if from_ >= res["hits"]["total"]["value"]:
                break

        return documents

    def filter_documents(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """
        The main query method for the document store. It retrieves all documents that match the filters.

        :param filters: A dictionary of filters to apply. For the filter syntax, see the
            [documentation](https://docs.haystack.deepset.ai/docs/metadata-filtering).
            `content` is an analyzed text field, so filters on it with `==`, `!=`, `in` and `not in` don't test exact
            equality: they match documents whose content contains the value as a phrase, that is, the same words in the
            same order and next to each other, ignoring case and punctuation. For example, `==` with the value
            `"Foo Document"` matches a document with the content `"A foo document."`, and `!=` excludes it.
            Filters on `content` are useful to select documents containing a phrase; for relevance-ranked text search,
            use a retriever.
        :returns: List of `Document`s that match the filters.
        """
        if filters and "operator" not in filters and "conditions" not in filters:
            msg = "Invalid filter syntax. See https://docs.haystack.deepset.ai/docs/metadata-filtering for details."
            raise ValueError(msg)

        self._ensure_initialized()
        query = {"bool": {"filter": _normalize_filters(filters)}} if filters else None
        documents = self._search_documents(query=query)
        return documents

    async def filter_documents_async(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """
        Asynchronously retrieves all documents that match the filters.

        :param filters: A dictionary of filters to apply. For the filter syntax, see the
            [documentation](https://docs.haystack.deepset.ai/docs/metadata-filtering).
            `content` is an analyzed text field, so filters on it with `==`, `!=`, `in` and `not in` don't test exact
            equality: they match documents whose content contains the value as a phrase, that is, the same words in the
            same order and next to each other, ignoring case and punctuation. For example, `==` with the value
            `"Foo Document"` matches a document with the content `"A foo document."`, and `!=` excludes it.
            Filters on `content` are useful to select documents containing a phrase; for relevance-ranked text search,
            use a retriever.
        :returns: List of `Document`s that match the filters.
        """
        if filters and "operator" not in filters and "conditions" not in filters:
            msg = "Invalid filter syntax. See https://docs.haystack.deepset.ai/docs/metadata-filtering for details."
            raise ValueError(msg)

        await self._ensure_initialized_async()
        query = {"bool": {"filter": _normalize_filters(filters)}} if filters else None
        documents = await self._search_documents_async(query=query)
        return documents

    def _deserialize_document(self, hit: dict[str, Any]) -> Document:
        """
        Creates a `Document` from the search hit provided.

        This is mostly useful in self.filter_documents() and self.filter_documents_async().

        :param hit: A search hit from Elasticsearch.
        :returns: `Document` created from the search hit.
        """
        data = hit["_source"]

        if "highlight" in hit:
            data["metadata"]["highlighted"] = hit["highlight"]
        data["score"] = hit["_score"]

        if self._sparse_vector_field:
            sparse_field = self._sparse_vector_field
            # Prefer the fields API response over _source: sparse_vector data written by an
            # ingest pipeline (e.g. ELSER) is indexed but not stored in _source. The fields
            # API returns it when requested by _search_documents / _search_documents_async.
            # For documents indexed directly by Haystack the data is in _source as usual.
            fields_hit = hit.get("fields", {})
            if sparse_field in fields_hit:
                values = fields_hit[sparse_field]  # fields API wraps values in a list
                es_sparse = values[0] if values else None
                data.pop(sparse_field, None)
            else:
                es_sparse = data.pop(sparse_field, None)

            if es_sparse:
                try:
                    # Haystack SparseEmbedding requires integer indices. Documents indexed via
                    # Haystack use numeric string keys ("0", "1", ...). Documents indexed by an
                    # ES inference pipeline (e.g. ELSER) use token-string keys ("berlin", ...) which
                    # cannot be mapped to integer indices, so sparse_embedding is left unset.
                    sorted_items = sorted(es_sparse.items(), key=lambda x: int(x[0]))
                    data["sparse_embedding"] = {
                        "indices": [int(k) for k, _ in sorted_items],
                        "values": [v for _, v in sorted_items],
                    }
                except ValueError:
                    pass

        return Document.from_dict(data)

    @staticmethod
    def _sparse_embedding_to_es_vector(indices: list[int], values: list[float]) -> dict[str, float]:
        """
        Converts sparse embedding indices and values to Elasticsearch sparse_vector format.

        :param indices: Sparse embedding indices.
        :param values: Sparse embedding values.
        :returns: Sparse embedding in Elasticsearch sparse_vector format.
        :raises ValueError: If indices or values are empty.
        """
        if not indices or not values:
            msg = "sparse_embedding must contain non-empty indices and values"
            raise ValueError(msg)

        return {str(idx): val for idx, val in zip(indices, values, strict=True)}

    def _handle_sparse_embedding(self, doc_dict: dict[str, Any], doc_id: str) -> None:
        """
        Extracts the sparse_embedding from a document dict and converts it to the Elasticsearch sparse_vector format.

        :param doc_dict: The dictionary representation of the document.
        :param doc_id: The document ID, used for warning messages.
        """
        if "sparse_embedding" not in doc_dict:
            return
        sparse_embedding = doc_dict.pop("sparse_embedding")
        if not sparse_embedding:
            return
        if not sparse_embedding.get("indices"):
            return
        if self._sparse_vector_field:
            doc_dict[self._sparse_vector_field] = self._sparse_embedding_to_es_vector(
                sparse_embedding["indices"], sparse_embedding["values"]
            )
        else:
            logger.warning(
                "Document {doc_id} has the `sparse_embedding` field set, "
                "but `sparse_vector_field` is not configured for this ElasticsearchDocumentStore. "
                "The `sparse_embedding` field will be ignored.",
                doc_id=doc_id,
            )

    def _create_sparse_retrieval_body(
        self,
        query_sparse_embedding: SparseEmbedding,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """
        Builds the Elasticsearch search body for sparse vector retrieval.

        :param query_sparse_embedding: Sparse embedding to search for.
        :param filters: Optional filters to narrow down the search space.
        :param top_k: Maximum number of documents to return.
        :returns: Search body for Elasticsearch.
        :raises ValueError: If sparse retrieval is not configured or the query sparse embedding is empty.
        """
        if not self._sparse_vector_field:
            msg = "sparse_vector_field must be set for sparse vector retrieval"
            raise ValueError(msg)

        query_vector = self._sparse_embedding_to_es_vector(
            query_sparse_embedding.indices, query_sparse_embedding.values
        )
        body: dict[str, Any] = {
            "size": top_k,
            "query": {
                "bool": {
                    "must": [
                        {
                            "sparse_vector": {
                                "field": self._sparse_vector_field,
                                "query_vector": query_vector,
                            }
                        }
                    ]
                }
            },
        }

        if filters:
            body["query"]["bool"]["filter"] = _normalize_filters(filters)

        return body

    def _create_sparse_retrieval_inference_body(
        self,
        query: str,
        inference_id: str,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """
        Builds the Elasticsearch search body for sparse vector retrieval using inference.

        :param query: Query text to use for inference-based sparse retrieval.
        :param inference_id: Identifier of the inference model to use.
        :param filters: Optional filters to narrow down the search space.
        :param top_k: Maximum number of documents to return.
        :returns: Search body for Elasticsearch.
        :raises ValueError: If sparse retrieval is not configured or the query is empty.
        """
        if not self._sparse_vector_field:
            msg = "sparse_vector_field must be set for sparse vector retrieval"
            raise ValueError(msg)

        if not query:
            msg = "query must be a non-empty string for inference-based sparse retrieval"
            raise ValueError(msg)

        body: dict[str, Any] = {
            "size": top_k,
            "query": {
                "bool": {
                    "must": [
                        {
                            "sparse_vector": {
                                "field": self._sparse_vector_field,
                                "query": query,
                                "inference_id": inference_id,
                            }
                        }
                    ]
                }
            },
        }

        if filters:
            body["query"]["bool"]["filter"] = _normalize_filters(filters)

        return body

    def write_documents(
        self,
        documents: list[Document],
        policy: DuplicatePolicy = DuplicatePolicy.NONE,
        refresh: Literal["wait_for", True, False] = "wait_for",
    ) -> int:
        """
        Writes `Document`s to Elasticsearch.

        :param documents: List of Documents to write to the document store.
        :param policy: DuplicatePolicy to apply when a document with the same ID already exists in the document store.
        :param refresh: Controls when changes are made visible to search operations.
            - `True`: Force refresh immediately after the operation.
            - `False`: Do not refresh (better performance for bulk operations).
            - `"wait_for"`: Wait for the next refresh cycle (default, ensures read-your-writes consistency).
            For more details, see the [Elasticsearch refresh documentation](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/refresh-parameter).
        :raises ValueError: If `documents` is not a list of `Document`s.
        :raises DuplicateDocumentError: If a document with the same ID already exists in the document store and
            `policy` is set to `DuplicatePolicy.FAIL` or `DuplicatePolicy.NONE`.
        :raises DocumentStoreError: If an error occurs while writing the documents to the document store.
        :returns: Number of documents written to the document store.
        """
        if len(documents) > 0:
            if not isinstance(documents[0], Document):
                msg = "param 'documents' must contain a list of objects of type Document"
                raise ValueError(msg)

        if policy == DuplicatePolicy.NONE:
            policy = DuplicatePolicy.FAIL

        action = "index" if policy == DuplicatePolicy.OVERWRITE else "create"

        elasticsearch_actions = []
        for doc in documents:
            doc_dict = doc.to_dict()
            # ES rejects null for strongly-typed fields (dense_vector, sparse_vector) when the
            # index mapping carries explicit configuration such as `dims`. This applies to all
            # writes, not just ingest pipeline writes: any index with a custom_mapping that
            # declares explicit field types will reject null values. A missing field is always
            # valid — ES treats it as "no value stored". We only strip the known Haystack
            # document fields here; metadata values are left untouched intentionally.
            for field in ("embedding", "blob", "score"):
                if doc_dict.get(field) is None:
                    doc_dict.pop(field, None)
            self._handle_sparse_embedding(doc_dict, doc.id)
            elasticsearch_actions.append(
                {
                    "_op_type": action,
                    "_id": doc.id,
                    "_source": doc_dict,
                }
            )

        bulk_kwargs: dict[str, Any] = {
            "client": self.client,
            "actions": elasticsearch_actions,
            "refresh": refresh,
            "index": self._index,
            "raise_on_error": False,
            "stats_only": False,
        }
        if self._ingest_pipeline is not None:
            bulk_kwargs["pipeline"] = self._ingest_pipeline

        documents_written, errors = helpers.bulk(**bulk_kwargs)

        if errors:
            # with stats_only=False, errors is guaranteed to be a list of dicts
            assert isinstance(errors, list)
            duplicate_errors_ids = []
            other_errors = []
            for error in errors:
                # With the OVERWRITE policy, errors are reported under "index" instead of "create"
                if "create" not in error:
                    other_errors.append(error)
                    continue
                error_type = error["create"]["error"]["type"]
                if policy == DuplicatePolicy.FAIL and error_type == "version_conflict_engine_exception":
                    duplicate_errors_ids.append(error["create"]["_id"])
                elif policy == DuplicatePolicy.SKIP and error_type == "version_conflict_engine_exception":
                    # when the policy is skip, duplication errors are OK and we should not raise an exception
                    continue
                else:
                    other_errors.append(error)

            if len(duplicate_errors_ids) > 0:
                msg = f"IDs '{', '.join(duplicate_errors_ids)}' already exist in the document store."
                raise DuplicateDocumentError(msg)

            if len(other_errors) > 0:
                msg = f"Failed to write documents to Elasticsearch. Errors:\n{other_errors}"
                raise DocumentStoreError(msg)

        return documents_written

    async def write_documents_async(
        self,
        documents: list[Document],
        policy: DuplicatePolicy = DuplicatePolicy.NONE,
        refresh: Literal["wait_for", True, False] = "wait_for",
    ) -> int:
        """
        Asynchronously writes `Document`s to Elasticsearch.

        :param documents: List of Documents to write to the document store.
        :param policy: DuplicatePolicy to apply when a document with the same ID already exists in the document store.
        :param refresh: Controls when changes are made visible to search operations.
            - `True`: Force refresh immediately after the operation.
            - `False`: Do not refresh (better performance for bulk operations).
            - `"wait_for"`: Wait for the next refresh cycle (default, ensures read-your-writes consistency).
            For more details, see the [Elasticsearch refresh documentation](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/refresh-parameter).
        :raises ValueError: If `documents` is not a list of `Document`s.
        :raises DuplicateDocumentError: If a document with the same ID already exists in the document store and
            `policy` is set to `DuplicatePolicy.FAIL` or `DuplicatePolicy.NONE`.
        :raises DocumentStoreError: If an error occurs while writing the documents to the document store.
        :returns: Number of documents written to the document store.
        """
        await self._ensure_initialized_async()

        if len(documents) > 0:
            if not isinstance(documents[0], Document):
                msg = "param 'documents' must contain a list of objects of type Document"
                raise ValueError(msg)

        if policy == DuplicatePolicy.NONE:
            policy = DuplicatePolicy.FAIL

        actions = []
        for doc in documents:
            doc_dict = doc.to_dict()
            # ES rejects null for strongly-typed fields (dense_vector, sparse_vector) when the
            # index mapping carries explicit configuration such as `dims`. This applies to all
            # writes, not just ingest pipeline writes: any index with a custom_mapping that
            # declares explicit field types will reject null values. A missing field is always
            # valid — ES treats it as "no value stored". We only strip the known Haystack
            # document fields here; metadata values are left untouched intentionally.
            for field in ("embedding", "blob", "score"):
                if doc_dict.get(field) is None:
                    doc_dict.pop(field, None)
            self._handle_sparse_embedding(doc_dict, doc.id)

            action = {
                "_op_type": "index" if policy == DuplicatePolicy.OVERWRITE else "create",
                "_id": doc.id,
                "_source": doc_dict,
            }
            actions.append(action)

        async_bulk_kwargs: dict[str, Any] = {
            "client": self.async_client,
            "actions": actions,
            "index": self._index,
            "refresh": refresh,
            "raise_on_error": False,
            "stats_only": False,
        }
        if self._ingest_pipeline is not None:
            async_bulk_kwargs["pipeline"] = self._ingest_pipeline

        documents_written, errors = await helpers.async_bulk(**async_bulk_kwargs)

        if errors:
            # with stats_only=False, errors is guaranteed to be a list of dicts
            assert isinstance(errors, list)
            duplicate_errors_ids = []
            other_errors = []
            for error in errors:
                # With the OVERWRITE policy, errors are reported under "index" instead of "create"
                if "create" not in error:
                    other_errors.append(error)
                    continue
                error_type = error["create"]["error"]["type"]
                if policy == DuplicatePolicy.FAIL and error_type == "version_conflict_engine_exception":
                    duplicate_errors_ids.append(error["create"]["_id"])
                elif policy == DuplicatePolicy.SKIP and error_type == "version_conflict_engine_exception":
                    continue
                else:
                    other_errors.append(error)

            if len(duplicate_errors_ids) > 0:
                msg = f"IDs '{', '.join(duplicate_errors_ids)}' already exist in the document store."
                raise DuplicateDocumentError(msg)

            if len(other_errors) > 0:
                msg = f"Failed to write documents to Elasticsearch. Errors:\n{other_errors}"
                raise DocumentStoreError(msg)

        return documents_written

    def delete_documents(self, document_ids: list[str], refresh: Literal["wait_for", True, False] = "wait_for") -> None:
        """
        Deletes all documents with a matching document_ids from the document store.

        :param document_ids: the document ids to delete
        :param refresh: Controls when changes are made visible to search operations.
            - `True`: Force refresh immediately after the operation.
            - `False`: Do not refresh (better performance for bulk operations).
            - `"wait_for"`: Wait for the next refresh cycle (default, ensures read-your-writes consistency).
            For more details, see the [Elasticsearch refresh documentation](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/refresh-parameter).
        """
        helpers.bulk(
            client=self.client,
            actions=({"_op_type": "delete", "_id": id_} for id_ in document_ids),
            refresh=refresh,
            index=self._index,
            raise_on_error=False,
        )

    def _prepare_delete_all_request(self, *, is_async: bool, refresh: bool) -> dict[str, Any]:
        return {
            "index": self._index,
            "body": {"query": {"match_all": {}}},  # Delete all documents
            "wait_for_completion": False if is_async else True,  # block until done (set False for async)
            "refresh": refresh,
        }

    async def delete_documents_async(
        self, document_ids: list[str], refresh: Literal["wait_for", True, False] = "wait_for"
    ) -> None:
        """
        Asynchronously deletes all documents with a matching document_ids from the document store.

        :param document_ids: the document ids to delete
        :param refresh: Controls when changes are made visible to search operations.
            - `True`: Force refresh immediately after the operation.
            - `False`: Do not refresh (better performance for bulk operations).
            - `"wait_for"`: Wait for the next refresh cycle (default, ensures read-your-writes consistency).
            For more details, see the [Elasticsearch refresh documentation](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/refresh-parameter).
        """
        await self._ensure_initialized_async()

        await helpers.async_bulk(
            client=self.async_client,
            actions=({"_op_type": "delete", "_id": id_} for id_ in document_ids),
            index=self._index,
            refresh=refresh,
            raise_on_error=False,
        )

    def delete_all_documents(self, recreate_index: bool = False, refresh: bool = True) -> None:
        """
        Deletes all documents in the document store.

        A fast way to clear all documents from the document store while preserving any index settings and mappings.

        :param recreate_index: If True, the index will be deleted and recreated with the original mappings and
            settings. If False, all documents will be deleted using the `delete_by_query` API.
        :param refresh: If True, Elasticsearch refreshes all shards involved in the delete by query after the request
            completes. If False, no refresh is performed. For more details, see the
            [Elasticsearch delete_by_query refresh documentation](https://www.elastic.co/docs/api/doc/elasticsearch/operation/operation-delete-by-query#operation-delete-by-query-refresh).
        """
        self._ensure_initialized()  # _ensure_initialized ensures _client is not None and an index exists

        if recreate_index:
            # get the current index mappings and settings
            index_name = self._index
            mappings = self._client.indices.get(index=self._index)[index_name]["mappings"]  # type: ignore
            settings = self._client.indices.get(index=self._index)[index_name]["settings"]  # type: ignore

            # remove settings that cannot be set during index creation
            settings["index"].pop("uuid", None)
            settings["index"].pop("creation_date", None)
            settings["index"].pop("provided_name", None)
            settings["index"].pop("version", None)

            self._client.indices.delete(index=self._index)  # type: ignore
            self._client.indices.create(index=self._index, settings=settings, mappings=mappings)  # type: ignore

        else:
            result = self._client.delete_by_query(**self._prepare_delete_all_request(is_async=False, refresh=refresh))  # type: ignore
            logger.info(
                "Deleted all the {n_docs} documents from the index '{index}'.",
                index=self._index,
                n_docs=result["deleted"],
            )

    async def delete_all_documents_async(self, recreate_index: bool = False, refresh: bool = True) -> None:
        """
        Asynchronously deletes all documents in the document store.

        A fast way to clear all documents from the document store while preserving any index settings and mappings.
        :param recreate_index: If True, the index will be deleted and recreated with the original mappings and
            settings. If False, all documents will be deleted using the `delete_by_query` API.
        :param refresh: If True, Elasticsearch refreshes all shards involved in the delete by query after the request
            completes. If False, no refresh is performed. For more details, see the
            [Elasticsearch delete_by_query refresh documentation](https://www.elastic.co/docs/api/doc/elasticsearch/operation/operation-delete-by-query#operation-delete-by-query-refresh).
        """
        await self._ensure_initialized_async()  # ensures _async_client is not None

        try:
            if recreate_index:
                # get the current index mappings and settings
                index_name = self._index
                index_info = await self._async_client.indices.get(index=self._index)  # type: ignore
                mappings = index_info[index_name]["mappings"]
                settings = index_info[index_name]["settings"]

                # remove settings that cannot be set during index creation
                settings["index"].pop("uuid", None)
                settings["index"].pop("creation_date", None)
                settings["index"].pop("provided_name", None)
                settings["index"].pop("version", None)

                # delete index
                await self._async_client.indices.delete(index=self._index)  # type: ignore

                # recreate with settings and mappings
                await self._async_client.indices.create(index=self._index, settings=settings, mappings=mappings)  # type: ignore

            else:
                # use delete_by_query for more efficient deletion without index recreation
                # For async, we need to wait for completion to get the deleted count
                delete_request = self._prepare_delete_all_request(is_async=True, refresh=refresh)
                delete_request["wait_for_completion"] = True  # Override to wait for completion in async
                result = await self._async_client.delete_by_query(**delete_request)  # type: ignore
                logger.info(
                    "Deleted all the {n_docs} documents from the index '{index}'.",
                    index=self._index,
                    n_docs=result["deleted"],
                )

        except Exception as e:
            msg = f"Failed to delete all documents from Elasticsearch: {e!s}"
            raise DocumentStoreError(msg) from e

    def delete_by_filter(self, filters: dict[str, Any], refresh: bool = False) -> int:
        """
        Deletes all documents that match the provided filters.

        :param filters: The filters to apply to select documents for deletion.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
            Filters on `content` match the value as a phrase, not exact equality, so they can select documents whose
            content only contains the value. See `filter_documents` for details.
        :param refresh: If True, Elasticsearch refreshes all shards involved in the delete by query after the request
            completes. If False, no refresh is performed. For more details, see the
            [Elasticsearch delete_by_query refresh documentation](https://www.elastic.co/docs/api/doc/elasticsearch/operation/operation-delete-by-query#operation-delete-by-query-refresh).
        :returns: The number of documents deleted.
        """
        self._ensure_initialized()

        try:
            normalized_filters = _normalize_filters(filters)
            body = {"query": {"bool": {"filter": normalized_filters}}}
            result = self.client.delete_by_query(index=self._index, body=body, refresh=refresh)  # type: ignore
            deleted_count = result.get("deleted", 0)
            logger.info(
                "Deleted {n_docs} documents from index '{index}' using filters.",
                n_docs=deleted_count,
                index=self._index,
            )
            return deleted_count
        except Exception as e:
            msg = f"Failed to delete documents by filter from Elasticsearch: {e!s}"
            raise DocumentStoreError(msg) from e

    async def delete_by_filter_async(self, filters: dict[str, Any], refresh: bool = False) -> int:
        """
        Asynchronously deletes all documents that match the provided filters.

        :param filters: The filters to apply to select documents for deletion.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
            Filters on `content` match the value as a phrase, not exact equality, so they can select documents whose
            content only contains the value. See `filter_documents` for details.
        :param refresh: If True, Elasticsearch refreshes all shards involved in the delete by query after the request
            completes. If False, no refresh is performed. For more details, see the
            [Elasticsearch refresh documentation](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/refresh-parameter).
        :returns: The number of documents deleted.
        """
        await self._ensure_initialized_async()

        try:
            normalized_filters = _normalize_filters(filters)
            body = {"query": {"bool": {"filter": normalized_filters}}}
            result = await self.async_client.delete_by_query(index=self._index, body=body, refresh=refresh)  # type: ignore
            deleted_count = result.get("deleted", 0)
            logger.info(
                "Deleted {n_docs} documents from index '{index}' using filters.",
                n_docs=deleted_count,
                index=self._index,
            )
            return deleted_count
        except Exception as e:
            msg = f"Failed to delete documents by filter from Elasticsearch: {e!s}"
            raise DocumentStoreError(msg) from e

    def update_by_filter(self, filters: dict[str, Any], meta: dict[str, Any], refresh: bool = False) -> int:
        """
        Updates the metadata of all documents that match the provided filters.

        :param filters: The filters to apply to select documents for updating.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
            Filters on `content` match the value as a phrase, not exact equality, so they can select documents whose
            content only contains the value. See `filter_documents` for details.
        :param meta: The metadata fields to update.
        :param refresh: If True, Elasticsearch refreshes all shards involved in the update by query after the request
            completes. If False, no refresh is performed. For more details, see the
            [Elasticsearch update_by_query refresh documentation](https://www.elastic.co/docs/api/doc/elasticsearch/operation/operation-update-by-query#operation-update-by-query-refresh).
        :raises DocumentStoreError: If the update fails, for example because a value doesn't fit the type of its field.
        :returns: The number of documents updated.
        """
        self._ensure_initialized()

        try:
            normalized_filters = _normalize_filters(filters)
            # Build the update script to modify metadata fields
            # Documents are stored with flattened metadata, so update fields directly in ctx._source
            body = {
                "query": {"bool": {"filter": normalized_filters}},
                "script": {"source": UPDATE_SCRIPT, "params": meta, "lang": "painless"},
            }

            result = self.client.update_by_query(index=self._index, body=body, refresh=refresh)  # type: ignore
            updated_count = result.get("updated", 0)
            logger.info(
                "Updated {n_docs} documents in index '{index}' using filters.",
                n_docs=updated_count,
                index=self._index,
            )
            return updated_count
        except Exception as e:
            msg = f"Failed to update documents by filter in Elasticsearch: {e!s}"
            raise DocumentStoreError(msg) from e

    async def update_by_filter_async(self, filters: dict[str, Any], meta: dict[str, Any], refresh: bool = False) -> int:
        """
        Asynchronously updates the metadata of all documents that match the provided filters.

        :param filters: The filters to apply to select documents for updating.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
            Filters on `content` match the value as a phrase, not exact equality, so they can select documents whose
            content only contains the value. See `filter_documents` for details.
        :param meta: The metadata fields to update.
        :param refresh: If True, Elasticsearch refreshes all shards involved in the update by query after the request
            completes. If False, no refresh is performed. For more details, see the
            [Elasticsearch update_by_query refresh documentation](https://www.elastic.co/docs/api/doc/elasticsearch/operation/operation-update-by-query#operation-update-by-query-refresh).
        :raises DocumentStoreError: If the update fails, for example because a value doesn't fit the type of its field.
        :returns: The number of documents updated.
        """
        await self._ensure_initialized_async()

        try:
            normalized_filters = _normalize_filters(filters)
            # Build the update script to modify metadata fields
            # Documents are stored with flattened metadata, so update fields directly in ctx._source
            body = {
                "query": {"bool": {"filter": normalized_filters}},
                "script": {"source": UPDATE_SCRIPT, "params": meta, "lang": "painless"},
            }

            result = await self.async_client.update_by_query(index=self._index, body=body, refresh=refresh)  # type: ignore
            updated_count = result.get("updated", 0)
            logger.info(
                "Updated {n_docs} documents in index '{index}' using filters.",
                n_docs=updated_count,
                index=self._index,
            )
            return updated_count
        except Exception as e:
            msg = f"Failed to update documents by filter in Elasticsearch: {e!s}"
            raise DocumentStoreError(msg) from e

    def _bm25_retrieval(
        self,
        query: str,
        *,
        filters: dict[str, Any] | None = None,
        fuzziness: str = "AUTO",
        top_k: int = 10,
        scale_score: bool = False,
    ) -> list[Document]:
        """
        Retrieves documents using BM25 retrieval.

        :param query: The query string to search for
        :param filters: Optional filters to narrow down the search space
        :param fuzziness: Fuzziness parameter for the search query
        :param top_k: Maximum number of documents to return
        :param scale_score: Whether to scale the similarity score to the range [0,1]
        :returns: List of Documents that match the query
        :raises ValueError: If query_embedding is empty
        """
        if not query:
            msg = "query must be a non empty string"
            raise ValueError(msg)

        body: dict[str, Any] = {
            "size": top_k,
            "query": {
                "bool": {
                    "must": [
                        {
                            "multi_match": {
                                "query": query,
                                "fuzziness": fuzziness,
                                "type": "most_fields",
                                "operator": "OR",
                            }
                        }
                    ]
                }
            },
        }

        if filters:
            body["query"]["bool"]["filter"] = _normalize_filters(filters)

        documents = self._search_documents(**body)

        if scale_score:
            documents = [
                replace(doc, score=float(1 / (1 + np.exp(-np.asarray(doc.score / BM25_SCALING_FACTOR)))))
                if doc.score is not None
                else doc
                for doc in documents
            ]

        return documents

    async def _bm25_retrieval_async(
        self,
        query: str,
        *,
        filters: dict[str, Any] | None = None,
        fuzziness: str = "AUTO",
        top_k: int = 10,
        scale_score: bool = False,
    ) -> list[Document]:
        """
        Asynchronously retrieves documents using BM25 retrieval.

        :param query: The query string to search for
        :param filters: Optional filters to narrow down the search space
        :param fuzziness: Fuzziness parameter for the search query
        :param top_k: Maximum number of documents to return
        :param scale_score: Whether to scale the similarity score to the range [0,1]
        :returns: List of Documents that match the query
        :raises ValueError: If query_embedding is empty
        """
        await self._ensure_initialized_async()

        if not query:
            msg = "query must be a non empty string"
            raise ValueError(msg)

        # Prepare the search body
        search_body = {
            "size": top_k,
            "query": {
                "bool": {
                    "must": [
                        {
                            "multi_match": {
                                "query": query,
                                "type": "most_fields",
                                "operator": "OR",
                                "fuzziness": fuzziness,
                            }
                        }
                    ]
                }
            },
        }

        if filters:
            search_body["query"]["bool"]["filter"] = _normalize_filters(filters)  # type:ignore

        documents = await self._search_documents_async(**search_body)

        if scale_score:
            documents = [
                replace(doc, score=float(1 / (1 + np.exp(-(doc.score / float(BM25_SCALING_FACTOR))))))
                if doc.score is not None
                else doc
                for doc in documents
            ]

        return documents

    def _embedding_retrieval(
        self,
        query_embedding: list[float],
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
        num_candidates: int | None = None,
    ) -> list[Document]:
        """
        Retrieves documents using dense vector similarity search.

        :param query_embedding: Embedding vector to search for
        :param filters: Optional filters to narrow down the search space
        :param top_k: Maximum number of documents to return
        :param num_candidates: Number of candidates to consider in the search
        :returns: List of Documents most similar to query_embedding
        :raises ValueError: If query_embedding is empty
        """
        if not query_embedding:
            msg = "query_embedding must be a non-empty list of floats"
            raise ValueError(msg)

        if not num_candidates:
            num_candidates = top_k * 10

        body: dict[str, Any] = {
            "knn": {
                "field": "embedding",
                "query_vector": query_embedding,
                "k": top_k,
                "num_candidates": num_candidates,
            },
        }

        if filters:
            body["knn"]["filter"] = _normalize_filters(filters)

        docs = self._search_documents(**body)
        return docs

    async def _embedding_retrieval_async(
        self,
        query_embedding: list[float],
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
        num_candidates: int | None = None,
    ) -> list[Document]:
        """
        Asynchronously retrieves documents using dense vector similarity search.

        :param query_embedding: Embedding vector to search for
        :param filters: Optional filters to narrow down the search space
        :param top_k: Maximum number of documents to return
        :param num_candidates: Number of candidates to consider in the search
        :returns: List of Documents most similar to query_embedding
        :raises ValueError: If query_embedding is empty
        """
        await self._ensure_initialized_async()

        if not query_embedding:
            msg = "query_embedding must be a non-empty list of floats"
            raise ValueError(msg)

        # If num_candidates is not set, use top_k * 10 as default
        if num_candidates is None:
            num_candidates = top_k * 10

        # Prepare the search body
        search_body = {
            "knn": {
                "field": "embedding",
                "query_vector": query_embedding,
                "k": top_k,
                "num_candidates": num_candidates,
            },
        }

        if filters:
            search_body["knn"]["filter"] = _normalize_filters(filters)

        return await self._search_documents_async(**search_body)

    def _sparse_vector_retrieval(
        self,
        query_sparse_embedding: SparseEmbedding,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
    ) -> list[Document]:
        """
        Retrieves documents using sparse vector similarity search.

        :param query_sparse_embedding: Sparse embedding to search for.
        :param filters: Optional filters to narrow down the search space.
        :param top_k: Maximum number of documents to return.
        :returns: List of Documents most similar to query_sparse_embedding.
        :raises ValueError: If sparse retrieval is not configured or the query sparse embedding is empty.
        """
        body = self._create_sparse_retrieval_body(
            query_sparse_embedding=query_sparse_embedding,
            filters=filters,
            top_k=top_k,
        )
        return self._search_documents(**body)

    async def _sparse_vector_retrieval_async(
        self,
        query_sparse_embedding: SparseEmbedding,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
    ) -> list[Document]:
        """
        Asynchronously retrieves documents using sparse vector similarity search.

        :param query_sparse_embedding: Sparse embedding to search for.
        :param filters: Optional filters to narrow down the search space.
        :param top_k: Maximum number of documents to return.
        :returns: List of Documents most similar to query_sparse_embedding.
        :raises ValueError: If sparse retrieval is not configured or the query sparse embedding is empty.
        """
        await self._ensure_initialized_async()
        search_body = self._create_sparse_retrieval_body(
            query_sparse_embedding=query_sparse_embedding,
            filters=filters,
            top_k=top_k,
        )
        return await self._search_documents_async(**search_body)

    def _sparse_vector_retrieval_inference(
        self,
        query: str,
        inference_id: str,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
    ) -> list[Document]:
        """
        Retrieves documents using sparse vector inference search.

        :param query: Query text to use for inference-based sparse retrieval.
        :param inference_id: Identifier of the inference model to use.
        :param filters: Optional filters to narrow down the search space.
        :param top_k: Maximum number of documents to return.
        :returns: List of Documents most similar to the inference query.
        """
        body = self._create_sparse_retrieval_inference_body(
            query=query,
            inference_id=inference_id,
            filters=filters,
            top_k=top_k,
        )
        return self._search_documents(**body)

    async def _sparse_vector_retrieval_inference_async(
        self,
        query: str,
        inference_id: str,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
    ) -> list[Document]:
        """
        Asynchronously retrieves documents using sparse vector inference search.

        :param query: Query text to use for inference-based sparse retrieval.
        :param inference_id: Identifier of the inference model to use.
        :param filters: Optional filters to narrow down the search space.
        :param top_k: Maximum number of documents to return.
        :returns: List of Documents most similar to the inference query.
        """
        await self._ensure_initialized_async()
        search_body = self._create_sparse_retrieval_inference_body(
            query=query,
            inference_id=inference_id,
            filters=filters,
            top_k=top_k,
        )
        return await self._search_documents_async(**search_body)

    def _create_hybrid_retrieval_inference_body(
        self,
        query: str,
        inference_id: str,
        *,
        filters: dict[str, Any] | None = None,
        fuzziness: str = "AUTO",
        top_k: int = 10,
        rank_window_size: int = 100,
        rank_constant: int = 60,
    ) -> dict[str, Any]:
        """
        Builds the Elasticsearch search body for server-side hybrid retrieval using the RRF retriever API.

        Combines BM25 (multi_match) and sparse vector (ELSER inference) as two standard sub-retrievers
        inside a single `retriever.rrf` request — no client-side merging.

        :param query: Query text.
        :param inference_id: Elasticsearch inference model ID (e.g. ".elser_model_2").
        :param filters: Optional filters applied to both sub-retrievers.
        :param fuzziness: Fuzziness for the BM25 multi_match query.
        :param top_k: Number of documents to return.
        :param rank_window_size: Number of candidates each sub-retriever collects before RRF merging.
        :param rank_constant: RRF rank constant (higher values reduce the impact of rank differences).
        :returns: Search body for Elasticsearch.
        :raises ValueError: If `sparse_vector_field` is not configured or `query` is empty.
        """
        if not self._sparse_vector_field:
            msg = "sparse_vector_field must be set for hybrid retrieval"
            raise ValueError(msg)
        if not query:
            msg = "query must be a non-empty string"
            raise ValueError(msg)

        bm25_clause: dict[str, Any] = {
            "standard": {
                "query": {
                    "multi_match": {
                        "query": query,
                        "fuzziness": fuzziness,
                        "type": "most_fields",
                        "operator": "OR",
                    }
                }
            }
        }
        sparse_clause: dict[str, Any] = {
            "standard": {
                "query": {
                    "sparse_vector": {
                        "field": self._sparse_vector_field,
                        "inference_id": inference_id,
                        "query": query,
                    }
                }
            }
        }

        if filters:
            normalized = _normalize_filters(filters)
            bm25_clause["standard"]["filter"] = normalized
            sparse_clause["standard"]["filter"] = normalized

        return {
            "retriever": {
                "rrf": {
                    "retrievers": [bm25_clause, sparse_clause],
                    "rank_window_size": rank_window_size,
                    "rank_constant": rank_constant,
                }
            },
            "size": top_k,
        }

    def _hybrid_retrieval_inference(
        self,
        query: str,
        inference_id: str,
        *,
        filters: dict[str, Any] | None = None,
        fuzziness: str = "AUTO",
        top_k: int = 10,
        rank_window_size: int = 100,
        rank_constant: int = 60,
    ) -> list[Document]:
        """
        Retrieves documents using a fully server-side hybrid search (BM25 + ELSER RRF).

        Issues a single Elasticsearch request using the `retriever.rrf` API (available since ES 8.9,
        Retriever API since ES 8.14). No client-side score merging is performed.

        :param query: Query text.
        :param inference_id: Elasticsearch inference model ID (e.g. ".elser_model_2").
        :param filters: Optional filters applied to both sub-retrievers.
        :param fuzziness: Fuzziness for the BM25 multi_match query.
        :param top_k: Maximum number of documents to return.
        :param rank_window_size: Number of candidates each sub-retriever collects before RRF merging.
        :param rank_constant: RRF rank constant.
        :returns: List of Documents ranked by RRF score.
        """
        body = self._create_hybrid_retrieval_inference_body(
            query=query,
            inference_id=inference_id,
            filters=filters,
            fuzziness=fuzziness,
            top_k=top_k,
            rank_window_size=rank_window_size,
            rank_constant=rank_constant,
        )
        return self._search_documents(**body)

    async def _hybrid_retrieval_inference_async(
        self,
        query: str,
        inference_id: str,
        *,
        filters: dict[str, Any] | None = None,
        fuzziness: str = "AUTO",
        top_k: int = 10,
        rank_window_size: int = 100,
        rank_constant: int = 60,
    ) -> list[Document]:
        """
        Asynchronously retrieves documents using a fully server-side hybrid search (BM25 + ELSER RRF).

        :param query: Query text.
        :param inference_id: Elasticsearch inference model ID (e.g. ".elser_model_2").
        :param filters: Optional filters applied to both sub-retrievers.
        :param fuzziness: Fuzziness for the BM25 multi_match query.
        :param top_k: Maximum number of documents to return.
        :param rank_window_size: Number of candidates each sub-retriever collects before RRF merging.
        :param rank_constant: RRF rank constant.
        :returns: List of Documents ranked by RRF score.
        """
        await self._ensure_initialized_async()
        body = self._create_hybrid_retrieval_inference_body(
            query=query,
            inference_id=inference_id,
            filters=filters,
            fuzziness=fuzziness,
            top_k=top_k,
            rank_window_size=rank_window_size,
            rank_constant=rank_constant,
        )
        return await self._search_documents_async(**body)

    def _create_dense_retrieval_inference_body(
        self,
        query: str,
        inference_id: str,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
        num_candidates: int | None = None,
    ) -> dict[str, Any]:
        """
        Builds the Elasticsearch kNN search body for server-side dense retrieval using an inference endpoint.

        The query embedding is generated by Elasticsearch via the inference API — no local embedding
        model is required. Uses ``knn.query_vector_builder`` (available since ES 8.0).

        :param query: Query text to embed and search with.
        :param inference_id: Elasticsearch inference endpoint ID (e.g. ``".multilingual-e5-small-elasticsearch"``).
        :param filters: Optional filters to narrow down the search space.
        :param top_k: Maximum number of documents to return.
        :param num_candidates: Number of approximate kNN candidates per shard. Defaults to ``top_k * 10``.
        :returns: Search body for Elasticsearch.
        :raises ValueError: If ``query`` is empty.
        """
        if not query:
            msg = "query must be a non-empty string for inference-based dense retrieval"
            raise ValueError(msg)

        if num_candidates is None:
            num_candidates = top_k * 10

        body: dict[str, Any] = {
            "knn": {
                "field": "embedding",
                "query_vector_builder": {
                    "text_embedding": {
                        "model_id": inference_id,
                        "model_text": query,
                    }
                },
                "k": top_k,
                "num_candidates": num_candidates,
            },
        }

        if filters:
            body["knn"]["filter"] = _normalize_filters(filters)

        return body

    def _dense_retrieval_inference(
        self,
        query: str,
        inference_id: str,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
        num_candidates: int | None = None,
    ) -> list[Document]:
        """
        Retrieves documents using server-side dense vector inference search.

        Elasticsearch generates the query embedding from ``query`` using the specified inference
        endpoint — no local embedder is needed.

        :param query: Query text to use for inference-based dense retrieval.
        :param inference_id: Elasticsearch inference endpoint ID.
        :param filters: Optional filters to narrow down the search space.
        :param top_k: Maximum number of documents to return.
        :param num_candidates: Number of approximate kNN candidates per shard.
        :returns: List of Documents most similar to the query.
        """
        body = self._create_dense_retrieval_inference_body(
            query=query,
            inference_id=inference_id,
            filters=filters,
            top_k=top_k,
            num_candidates=num_candidates,
        )
        return self._search_documents(**body)

    async def _dense_retrieval_inference_async(
        self,
        query: str,
        inference_id: str,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
        num_candidates: int | None = None,
    ) -> list[Document]:
        """
        Asynchronously retrieves documents using server-side dense vector inference search.

        :param query: Query text to use for inference-based dense retrieval.
        :param inference_id: Elasticsearch inference endpoint ID.
        :param filters: Optional filters to narrow down the search space.
        :param top_k: Maximum number of documents to return.
        :param num_candidates: Number of approximate kNN candidates per shard.
        :returns: List of Documents most similar to the query.
        """
        await self._ensure_initialized_async()
        body = self._create_dense_retrieval_inference_body(
            query=query,
            inference_id=inference_id,
            filters=filters,
            top_k=top_k,
            num_candidates=num_candidates,
        )
        return await self._search_documents_async(**body)

    def count_documents_by_filter(self, filters: dict[str, Any]) -> int:
        """
        Returns the number of documents that match the provided filters.

        :param filters: The filters to apply to count documents.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :returns: The number of documents that match the filters.
        """
        self._ensure_initialized()

        normalized_filters = _normalize_filters(filters)
        body = {"query": {"bool": {"filter": normalized_filters}}}
        return self.client.count(index=self._index, body=body)["count"]

    async def count_documents_by_filter_async(self, filters: dict[str, Any]) -> int:
        """
        Asynchronously returns the number of documents that match the provided filters.

        :param filters: The filters to apply to count documents.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :returns: The number of documents that match the filters.
        """
        await self._ensure_initialized_async()

        normalized_filters = _normalize_filters(filters)
        body = {"query": {"bool": {"filter": normalized_filters}}}
        result = await self.async_client.count(index=self._index, body=body)
        return result["count"]

    @staticmethod
    def _build_cardinality_aggregations(index_mapping: dict[str, Any], fields: list[str]) -> dict[str, Any]:
        """
        Builds cardinality aggregations for specified metadata fields in the index mapping.

        :param index_mapping: The index mapping containing field definitions.
        :param fields: List of field names to build aggregations for.
        :returns: Dictionary of cardinality aggregations.

        See: https://www.elastic.co/guide/en/elasticsearch/reference/current/search-aggregations-metrics-cardinality-aggregation.html
        """
        aggs = {}
        for field_name in fields:
            if field_name not in SPECIAL_FIELDS and field_name in index_mapping:
                aggs[f"{field_name}_cardinality"] = {"cardinality": {"field": field_name}}
        return aggs

    @staticmethod
    def _build_distinct_values_query_body(filters: dict[str, Any] | None, aggs: dict[str, Any]) -> dict[str, Any]:
        """
        Builds the query body for distinct values counting with filters and aggregations.
        """
        if filters:
            normalized_filters = _normalize_filters(filters)
            return {
                "query": {"bool": {"filter": normalized_filters}},
                "aggs": aggs,
                "size": 0,  # we only need aggregations, not documents
            }
        else:
            return {
                "query": {"match_all": {}},
                "aggs": aggs,
                "size": 0,  # we only need aggregations, not documents
            }

    @staticmethod
    def _extract_distinct_counts_from_aggregations(
        aggregations: dict[str, Any], index_mapping: dict[str, Any], fields: list[str]
    ) -> dict[str, int]:
        """
        Extracts distinct value counts from search result aggregations.

        :param aggregations: The aggregations result from the search query.
        :param index_mapping: The index mapping containing field definitions.
        :param fields: List of field names to extract counts for.
        :returns: Dictionary mapping field names to their distinct value counts.
        """
        distinct_counts = {}
        for field_name in fields:
            if field_name not in SPECIAL_FIELDS and field_name in index_mapping:
                agg_key = f"{field_name}_cardinality"
                if agg_key in aggregations:
                    distinct_counts[field_name] = aggregations[agg_key]["value"]
        return distinct_counts

    def count_unique_metadata_by_filter(self, filters: dict[str, Any], metadata_fields: list[str]) -> dict[str, int]:
        """
        Returns the number of unique values for each specified metadata field that match the provided filters.

        :param filters: The filters to apply to count documents.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :param metadata_fields: List of field names to calculate unique values for.
            Field names can include or omit the "meta." prefix.
        :returns: A dictionary mapping each metadata field name to the count of its unique values among the filtered
                  documents.
        :raises ValueError: If any of the requested fields don't exist in the index mapping.
        """
        self._ensure_initialized()

        # use index mapping to get all fields
        mapping = self.client.indices.get_mapping(index=self._index)
        index_mapping = mapping[self._index]["mappings"]["properties"]

        # normalize field names, e.g: remove "meta." prefix if present
        normalized_metadata_fields = [_normalize_metadata_field_name(field) for field in metadata_fields]

        # validate that all requested fields exist in the index mapping
        missing_fields = [f for f in normalized_metadata_fields if f not in index_mapping]
        if missing_fields:
            msg = f"Fields not found in index mapping: {missing_fields}"
            raise ValueError(msg)

        # build aggregations for specified metadata fields
        aggs = self._build_cardinality_aggregations(index_mapping, normalized_metadata_fields)
        if not aggs:
            return {}

        # build and execute search query
        body = self._build_distinct_values_query_body(filters, aggs)
        result = self.client.search(index=self._index, body=body)

        # extract cardinality values from aggregations
        return self._extract_distinct_counts_from_aggregations(
            result.get("aggregations", {}), index_mapping, normalized_metadata_fields
        )

    async def count_unique_metadata_by_filter_async(
        self, filters: dict[str, Any], metadata_fields: list[str]
    ) -> dict[str, int]:
        """
        Asynchronously returns unique value counts for each specified metadata field matching the provided filters.

        :param filters: The filters to apply to count documents.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :param metadata_fields: List of field names to calculate unique values for.
            Field names can include or omit the "meta." prefix.
        :returns: A dictionary mapping each metadata field name to the count of its unique values among the filtered
                  documents.
        :raises ValueError: If any of the requested fields don't exist in the index mapping.
        """
        await self._ensure_initialized_async()

        # use index mapping to get all fields
        mapping = await self.async_client.indices.get_mapping(index=self._index)
        index_mapping = mapping[self._index]["mappings"]["properties"]

        # normalize field names
        normalized_metadata_fields = [_normalize_metadata_field_name(field) for field in metadata_fields]
        # validate that all requested fields exist in the index mapping
        missing_fields = [f for f in normalized_metadata_fields if f not in index_mapping]
        if missing_fields:
            msg = f"Fields not found in index mapping: {missing_fields}"
            raise ValueError(msg)

        # build aggregations for specified metadata fields
        aggs = self._build_cardinality_aggregations(index_mapping, normalized_metadata_fields)
        if not aggs:
            return {}

        # build and execute search query
        body = self._build_distinct_values_query_body(filters, aggs)
        result = await self.async_client.search(index=self._index, body=body)

        # extract cardinality values from aggregations
        return self._extract_distinct_counts_from_aggregations(
            result.get("aggregations", {}), index_mapping, normalized_metadata_fields
        )

    def get_metadata_fields_info(self) -> dict[str, dict[str, str]]:
        """
        Returns the information about the fields in the index.

        If we populated the index with documents like:

        ```python
            Document(content="Doc 1", meta={"category": "A", "status": "active", "priority": 1})
            Document(content="Doc 2", meta={"category": "B", "status": "inactive"})
        ```

        This method would return:

        ```python
            {
                'content': {'type': 'text'},
                'category': {'type': 'keyword'},
                'status': {'type': 'keyword'},
                'priority': {'type': 'long'},
            }
        ```

        :returns: The information about the fields in the index.
        """
        self._ensure_initialized()

        mapping = self.client.indices.get_mapping(index=self._index)  # type: ignore
        index_mapping = mapping[self._index]["mappings"]["properties"]
        # remove all fields that are not metadata fields
        index_mapping = {k: v for k, v in index_mapping.items() if k not in SPECIAL_FIELDS}
        return index_mapping

    async def get_metadata_fields_info_async(self) -> dict[str, dict[str, str]]:
        """
        Asynchronously returns the information about the fields in the index.

        If we populated the index with documents like:

        ```python
            Document(content="Doc 1", meta={"category": "A", "status": "active", "priority": 1})
            Document(content="Doc 2", meta={"category": "B", "status": "inactive"})
        ```

        This method would return:

        ```python
            {
                'content': {'type': 'text'},
                'category': {'type': 'keyword'},
                'status': {'type': 'keyword'},
                'priority': {'type': 'long'},
            }
        ```

        :returns: The information about the fields in the index.
        """
        await self._ensure_initialized_async()

        mapping = await self.async_client.indices.get_mapping(index=self._index)
        index_mapping = mapping[self._index]["mappings"]["properties"]
        # remove all fields that are not metadata fields
        index_mapping = {k: v for k, v in index_mapping.items() if k not in SPECIAL_FIELDS}
        return index_mapping

    @staticmethod
    def _build_min_max_query_body(field_name: str) -> dict[str, Any]:
        """
        Builds the query body for getting min and max values using stats aggregation.
        """
        return {
            "query": {"match_all": {}},
            "aggs": {
                "field_stats": {
                    "stats": {
                        "field": field_name,
                    }
                }
            },
            "size": 0,  # We only need aggregations, not documents
        }

    @staticmethod
    def _extract_min_max_from_stats(stats: dict[str, Any]) -> dict[str, int | None]:
        """
        Extracts min and max values from stats aggregation results.
        """
        min_value = stats.get("min")
        max_value = stats.get("max")
        return {"min": min_value, "max": max_value}

    def get_metadata_field_min_max(self, metadata_field: str) -> dict[str, int | None]:
        """
        Returns the minimum and maximum values for the given metadata field.

        :param metadata_field: The metadata field to get the minimum and maximum values for.
        :returns: A dictionary with the keys "min" and "max", where each value is the minimum or maximum value of the
                  metadata field across all documents.
        """
        self._ensure_initialized()

        field_name = _normalize_metadata_field_name(metadata_field)
        body = self._build_min_max_query_body(field_name)
        result = self.client.search(index=self._index, body=body)
        stats = result.get("aggregations", {}).get("field_stats", {})

        return self._extract_min_max_from_stats(stats)

    async def get_metadata_field_min_max_async(self, metadata_field: str) -> dict[str, int | None]:
        """
        Asynchronously returns the minimum and maximum values for the given metadata field.

        :param metadata_field: The metadata field to get the minimum and maximum values for.
        :returns: A dictionary with the keys "min" and "max", where each value is the minimum or maximum value of the
                  metadata field across all documents.
        """
        await self._ensure_initialized_async()

        field_name = _normalize_metadata_field_name(metadata_field)
        body = self._build_min_max_query_body(field_name)
        result = await self.async_client.search(index=self._index, body=body)
        stats = result.get("aggregations", {}).get("field_stats", {})

        return self._extract_min_max_from_stats(stats)

    @staticmethod
    def _build_unique_values_field_query(
        field_name: str, search_term: str | None, filters: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """
        Builds a query matching docs whose metadata field's contains `search_term`, optionally restricted `filters`.

        Matching is a case-insensitive substring match (not against the document content).
        """
        clauses: list[dict[str, Any]] = []
        if filters:
            clauses.append(_normalize_filters(filters))
        if search_term:
            clauses.append(
                {
                    "script": {
                        "script": {
                            "source": (
                                "def v = doc[params.field]; "
                                "if (v.size() == 0) { return false; } "
                                "return v.value.toString().toLowerCase().contains(params.term)"
                            ),
                            "params": {"field": field_name, "term": search_term.lower()},
                        }
                    }
                }
            )

        if not clauses:
            return {"match_all": {}}
        if len(clauses) == 1:
            return clauses[0]
        return {"bool": {"filter": clauses}}

    @staticmethod
    def _build_composite_agg_body(
        field_name: str,
        query: dict[str, Any],
        size: int,
        after: dict[str, Any] | None,
        *,
        with_count: bool,
    ) -> dict[str, Any]:
        composite_agg: dict[str, Any] = {
            "size": size,
            "sources": [{field_name: {"terms": {"field": field_name}}}],
        }
        if after is not None:
            composite_agg["after"] = after

        aggs: dict[str, Any] = {"unique_values": {"composite": composite_agg}}
        if with_count:
            # cardinality is a single-pass, approximate distinct count - computed alongside the
            # page fetch at no extra round trip, unlike walking the composite agg to exhaustion.
            aggs["unique_values_count"] = {"cardinality": {"field": field_name}}

        return {"query": query, "aggs": aggs, "size": 0}

    @staticmethod
    def _extract_unique_values_and_count(result: dict[str, Any], field_name: str) -> tuple[list[Any], int]:
        aggregations = result.get("aggregations", {})
        buckets = aggregations.get("unique_values", {}).get("buckets", [])
        unique_values = [bucket["key"][field_name] for bucket in buckets]
        total_count = int(aggregations.get("unique_values_count", {}).get("value", 0))
        return unique_values, total_count

    def _skip_unique_values(
        self, field_name: str, query: dict[str, Any], offset: int, batch_size: int = 10000
    ) -> dict[str, Any] | None:
        """
        Walks composite aggregation pages to reach `offset`, discarding buckets along the way.

        Composite aggregations only support cursor-based iteration (no native offset), so this
        replay is the only way to honor an arbitrary `from_` - cost scales with `offset`, not `size`.
        """
        after_key = None
        remaining = offset
        while remaining > 0:
            step = min(batch_size, remaining)
            body = self._build_composite_agg_body(field_name, query, step, after_key, with_count=False)
            result = self.client.search(index=self._index, body=body)
            buckets = result.get("aggregations", {}).get("unique_values", {}).get("buckets", [])
            if not buckets:
                return after_key
            after_key = result["aggregations"]["unique_values"].get("after_key")
            remaining -= len(buckets)
            if len(buckets) < step:
                return after_key
        return after_key

    async def _skip_unique_values_async(
        self, field_name: str, query: dict[str, Any], offset: int, batch_size: int = 10000
    ) -> dict[str, Any] | None:
        """
        Async counterpart of `_skip_unique_values`. See that method for the cost trade-off explanation.
        """
        after_key = None
        remaining = offset
        while remaining > 0:
            step = min(batch_size, remaining)
            body = self._build_composite_agg_body(field_name, query, step, after_key, with_count=False)
            result = await self.async_client.search(index=self._index, body=body)
            buckets = result.get("aggregations", {}).get("unique_values", {}).get("buckets", [])
            if not buckets:
                return after_key
            after_key = result["aggregations"]["unique_values"].get("after_key")
            remaining -= len(buckets)
            if len(buckets) < step:
                return after_key
        return after_key

    def get_metadata_field_unique_values(
        self,
        metadata_field: str,
        search_term: str | None = None,
        from_: int = 0,
        size: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[Any], int]:
        """
        Returns unique values for a metadata field, optionally filtered by a search term.

        Internally still backed by composite aggregations, which only support cursor-based iteration.
        Reaching offset `from_` therefore requires walking and discarding the first `from_` buckets -
        cost scales with `from_`, not `size`.

        **Note**: To keep this signature uniform across document stores, offset-based pagination is
        emulated on top of the cursor by re-fetching and discarding every bucket before `from_` on each
        call, requiring additional search round-trips proportional to `from_`.

        **Note**: `total_count` is computed via an approximate cardinality aggregation; for fields with
        very high cardinality it may not be exact.

        :param metadata_field: The metadata field to get unique values for. Can include or omit the
            "meta." prefix.
        :param search_term: Optional case-insensitive substring to filter the returned values by, matched
            against the metadata field's own value (not the document content).
            NOTE: The matching is done with a server-side script to accomplish the substring matching on the value
            of the field and this operation is quite expensive for a large corpus

        :param from_: Offset to start returning values from. Defaults to 0.
        :param size: The number of unique values to return per page. Defaults to 10.
        :param filters: Optional filters to restrict the documents considered.
        :returns: A tuple of (list of unique values in their original type, total count of distinct values
            for the field matching `search_term`). Note that filters also narrows down the number of documents
            against which the search term is matched.
        """
        self._ensure_initialized()

        field_name = _normalize_metadata_field_name(metadata_field)
        query = self._build_unique_values_field_query(field_name, search_term, filters)

        after_key = self._skip_unique_values(field_name, query, from_) if from_ > 0 else None

        body = self._build_composite_agg_body(field_name, query, size, after_key, with_count=True)
        result = self.client.search(index=self._index, body=body)
        return self._extract_unique_values_and_count(dict(result), field_name)

    async def get_metadata_field_unique_values_async(
        self,
        metadata_field: str,
        search_term: str | None = None,
        from_: int = 0,
        size: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[Any], int]:
        """
        Asynchronous counterpart of `get_metadata_field_unique_values`.

        :param metadata_field: The metadata field to get unique values for. Can include or omit the
            "meta." prefix.
        :param search_term: Optional case-insensitive substring to filter the returned values by, matched
            against the metadata field's own value (not the document content).
            NOTE: The matching is done with a server-side script to accomplish the substring matching on the value
            of the field and this operation is quite expensive for a large corpus

        :param from_: Offset to start returning values from. Defaults to 0.
        :param size: The number of unique values to return per page. Defaults to 10.
        :param filters: Optional filters to restrict the documents considered.
        :returns: A tuple of (list of unique values in their original type, total count of distinct values
            for the field matching `search_term`). Note that filters also narrows down the number of documents
            against which the search term is matched.

        """
        await self._ensure_initialized_async()

        field_name = _normalize_metadata_field_name(metadata_field)
        query = self._build_unique_values_field_query(field_name, search_term, filters)

        after_key = await self._skip_unique_values_async(field_name, query, from_) if from_ > 0 else None

        body = self._build_composite_agg_body(field_name, query, size, after_key, with_count=True)
        result = await self.async_client.search(index=self._index, body=body)
        return self._extract_unique_values_and_count(dict(result), field_name)

    def _query_sql(self, query: str, fetch_size: int | None = None) -> dict[str, Any]:
        """
        Execute a raw Elasticsearch SQL query against the index.

        This method is not meant to be part of the public interface of
        `ElasticsearchDocumentStore` nor called directly.
        `ElasticsearchSQLRetriever` uses this method directly and is the public interface for it.

        See `ElasticsearchSQLRetriever` for more information.

        :param query: The Elasticsearch SQL query to execute
        :param fetch_size: Optional number of results to fetch per page.
        :returns: The raw JSON response from Elasticsearch SQL API.
        """
        self._ensure_initialized()
        assert self._client is not None

        try:
            body: dict[str, Any] = {"query": query}
            if fetch_size is not None:
                body["fetch_size"] = fetch_size

            response = self._client.sql.query(body=body)

            return dict(response)
        except Exception as e:
            msg = f"Failed to execute SQL query in Elasticsearch: {e!s}"
            raise DocumentStoreError(msg) from e

    async def _query_sql_async(self, query: str, fetch_size: int | None = None) -> dict[str, Any]:
        """
        Asynchronously execute a raw Elasticsearch SQL query against the index.

        This method is not meant to be part of the public interface of
        `ElasticsearchDocumentStore` nor called directly.
        `ElasticsearchSQLRetriever` uses this method directly and is the public interface for it.

        See `ElasticsearchSQLRetriever` for more information.

        :param query: The Elasticsearch SQL query to execute
        :param fetch_size: Optional number of results to fetch per page.
        :returns: The raw JSON response from Elasticsearch SQL API.
        """
        await self._ensure_initialized_async()
        assert self._async_client is not None

        try:
            body: dict[str, Any] = {"query": query}
            if fetch_size is not None:
                body["fetch_size"] = fetch_size

            response = await self._async_client.sql.query(body=body)

            return dict(response)
        except Exception as e:
            msg = f"Failed to execute SQL query in Elasticsearch: {e!s}"
            raise DocumentStoreError(msg) from e
