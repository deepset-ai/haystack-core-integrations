# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from haystack import Document, component, default_from_dict, default_to_dict
from haystack.document_stores.types import FilterPolicy
from haystack.document_stores.types.filter_policy import apply_filter_policy

from haystack_integrations.common.aerospike._validation import _validate_top_k
from haystack_integrations.document_stores.aerospike import AerospikeDocumentStore


@component
class AerospikeEmbeddingRetriever:
    """
    Retrieve Documents using exhaustive server-side cosine Top-K from Aerospike.

    Requires an Aerospike document store with native VECTOR, distance expressions,
    query operation projection, and native Top-K. Tested with Aerospike Server
    Enterprise 8.2.1.0 and `aerospike-sdk` 1.1.0. There is no feature fallback.

    Metadata filtering precedes ranking and limiting. Missing/zero embeddings
    are not searched; sparse/multivector embeddings only round-trip. Similarity
    scores are raw cosine values descending; ties follow ascending server digest
    order, not ID/insertion order. Retrieval replaces only the returned Document's
    score, never the stored payload. This is O(ND) exhaustive search, not ANN.
    The store owns independent sync/async clients shared by its retrievers;
    close each resource separately and use native async APIs on event-loop threads.
    """

    def __init__(
        self,
        *,
        document_store: AerospikeDocumentStore,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
        filter_policy: str | FilterPolicy = FilterPolicy.REPLACE,
    ) -> None:
        """
        Configure a retriever without connecting to Aerospike.

        :param document_store: Aerospike store that owns the connections.
        :param filters: Default Haystack filters, or None for no default predicate.
        :param top_k: Maximum number of results, an integer in [1, 1000]; defaults to 10.
        :param filter_policy: REPLACE (default) uses supplied runtime filters instead of defaults;
            MERGE AND-combines them. Runtime None keeps the default filters.
        :raises TypeError: The store or filters have an incorrect type.
        :raises ValueError: The result limit or filter policy is invalid.
        """
        if not isinstance(document_store, AerospikeDocumentStore):
            msg = "document_store must be an AerospikeDocumentStore."
            raise TypeError(msg)
        if filters is not None and not isinstance(filters, dict):
            msg = "filters must be a dictionary or None."
            raise TypeError(msg)
        _validate_top_k(top_k)
        self.document_store = document_store
        self.filters = filters.copy() if filters is not None else None
        self.top_k = top_k
        self.filter_policy = (
            filter_policy if isinstance(filter_policy, FilterPolicy) else FilterPolicy.from_str(filter_policy)
        )

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this component and its store configuration.

        :returns: Component type and constructor parameters.
        """
        return default_to_dict(
            self,
            document_store=self.document_store.to_dict(),
            filters=self.filters,
            top_k=self.top_k,
            filter_policy=self.filter_policy.value,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AerospikeEmbeddingRetriever":
        """
        Deserialize a retriever and its unconnected store without changing the input.

        :param data: Serialized component type and constructor parameters.
        :returns: An unconnected retriever.
        """
        data = data.copy()
        init_parameters = data["init_parameters"].copy()
        init_parameters["document_store"] = AerospikeDocumentStore.from_dict(init_parameters["document_store"])
        data["init_parameters"] = init_parameters
        return default_from_dict(cls, data)

    def warm_up(self) -> None:
        """
        Warm up only the store's synchronous connection.

        Do not use the synchronous SDK path on a running event-loop thread.

        :raises ValueError: Authentication credentials are incomplete or empty.
        :raises DocumentStoreError: The connection or session cannot be created.
        """
        self.document_store.warm_up()

    async def warm_up_async(self) -> None:
        """
        Warm up only the store's native asynchronous connection.

        :raises ValueError: Authentication credentials are incomplete or empty.
        :raises DocumentStoreError: Initialization fails or an open connection belongs to another event loop.
        """
        await self.document_store.warm_up_async()

    def close(self) -> None:
        """
        Close only the store's synchronous connection.

        Also affects other retrievers sharing the store; later warm-up can reopen it.

        :raises DocumentStoreError: Closing fails; resources are retained for a retry.
        """
        self.document_store.close()

    async def close_async(self) -> None:
        """
        Close only the store's asynchronous connection.

        Also affects other retrievers sharing the store; close on the owning event loop.

        :raises DocumentStoreError: Closing fails or the connection belongs to another event loop.
        """
        await self.document_store.close_async()

    @component.output_types(documents=list[Document])
    def run(
        self,
        query_embedding: list[float],
        *,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> dict[str, list[Document]]:
        """
        Retrieve matching Documents using native server-side cosine Top-K.

        :param query_embedding: Finite, nonzero dense query embedding matching the configured dimension.
        :param filters: Runtime Haystack filters combined according to `filter_policy`.
        :param top_k: Result limit in [1, 1000], or None to use the configured limit.
        :returns: A mapping with `documents`, up to K full Documents sorted by cosine
            similarity descending, with query similarities as scores. Missing/zero
            embeddings are excluded; the list can be empty.
        :raises TypeError: Runtime filters are not a dictionary or None.
        :raises ValueError: The result limit or embedding is invalid.
        :raises FilterError: A filter or visited ordering comparison is invalid.
        :raises DocumentStoreError: Native capabilities are absent or the backend query fails.
        """
        limit = self.top_k if top_k is None else top_k
        _validate_top_k(limit)
        if filters is not None and not isinstance(filters, dict):
            msg = "filters must be a dictionary or None."
            raise TypeError(msg)
        return {
            "documents": self.document_store._embedding_retrieval(
                query_embedding=query_embedding,
                filters=apply_filter_policy(self.filter_policy, self.filters, filters),
                top_k=limit,
            )
        }

    @component.output_types(documents=list[Document])
    async def run_async(
        self,
        query_embedding: list[float],
        *,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> dict[str, list[Document]]:
        """
        Retrieve matching Documents through the native async cosine Top-K path.

        :param query_embedding: Finite, nonzero dense query embedding matching the configured dimension.
        :param filters: Runtime Haystack filters combined according to `filter_policy`.
        :param top_k: Result limit in [1, 1000], or None to use the configured limit.
        :returns: A mapping with `documents`, up to K full Documents sorted by cosine
            similarity descending, with query similarities as scores. Missing/zero
            embeddings are excluded; the list can be empty.
        :raises TypeError: Runtime filters are not a dictionary or None.
        :raises ValueError: The result limit or embedding is invalid.
        :raises FilterError: A filter or visited ordering comparison is invalid.
        :raises DocumentStoreError: Native capabilities are absent or the backend query fails.
        """
        limit = self.top_k if top_k is None else top_k
        _validate_top_k(limit)
        if filters is not None and not isinstance(filters, dict):
            msg = "filters must be a dictionary or None."
            raise TypeError(msg)
        return {
            "documents": await self.document_store._embedding_retrieval_async(
                query_embedding=query_embedding,
                filters=apply_filter_policy(self.filter_policy, self.filters, filters),
                top_k=limit,
            )
        }
