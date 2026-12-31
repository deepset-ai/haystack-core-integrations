# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from haystack import component, default_from_dict, default_to_dict
from haystack.dataclasses import ChatMessage

from haystack_integrations.memory_stores.supermemory.memory_store import Rerank, SearchMode, SupermemoryMemoryStore


@component
class SupermemoryMemoryRetriever:
    """
    Retrieves memories from a SupermemoryMemoryStore as a list of ChatMessage objects.

    Use this component in a Haystack Pipeline to fetch relevant memories before passing
    context to a language model or Agent. The returned memories are system messages.
    The `namespace` is a runtime input so the same pipeline instance can serve many users.

    ### Usage example
    ```python
    from haystack_integrations.components.retrievers.supermemory import SupermemoryMemoryRetriever
    from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore

    store = SupermemoryMemoryStore()
    retriever = SupermemoryMemoryRetriever(memory_store=store, top_k=3)

    result = retriever.run(query="What does Alice like?", namespace="alice")
    memories = result["memories"]
    print([message.text for message in memories])

    # Pass query=None to retrieve the namespace profile.
    profile = retriever.run(query=None, namespace="alice")["memories"]
    ```
    """

    def __init__(
        self,
        *,
        memory_store: SupermemoryMemoryStore,
        top_k: int = 5,
        search_mode: SearchMode | None = None,
        threshold: float | None = None,
        rerank: Rerank | None = None,
        rewrite_query: bool | None = None,
        include_profile: bool = False,
        buckets: list[str] | None = None,
    ) -> None:
        """
        Initialize the SupermemoryMemoryRetriever.

        :param memory_store: The SupermemoryMemoryStore instance to retrieve memories from.
        :param top_k: Default maximum number of memories to return per query, from 1 to 100.
        :param search_mode: What to search: `"memories"`, `"chunks"`, or `"hybrid"`. If `None`, the store's
            `search_mode` is used.
        :param threshold: Minimum similarity score from 0 to 1 for a result to be returned. If `None`, the
            Supermemory default is used.
        :param rerank: Post-retrieval ranking. `"order"` improves result ordering, and `"aggregate"` also combines
            overlapping context. If `None`, results are not reranked.
        :param rewrite_query: Whether Supermemory expands and clarifies the query before searching, which adds about
            400 ms of latency. If `None`, the query is not rewritten.
        :param include_profile: Whether to also return the namespace profile with each query search. The profile comes
            first, followed by search results that are not already in it.
        :param buckets: Names of profile buckets to return whenever the profile is returned. If `None`, buckets are
            left out.
        """
        self.memory_store = memory_store
        self.top_k = top_k
        self.search_mode = search_mode
        self.threshold = threshold
        self.rerank = rerank
        self.rewrite_query = rewrite_query
        self.include_profile = include_profile
        self.buckets = buckets

    def warm_up(self) -> None:
        """Create the Supermemory client of the memory store."""
        self.memory_store.warm_up()

    @component.output_types(memories=list[ChatMessage])
    def run(
        self,
        query: str | None,
        *,
        namespace: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> dict[str, list[ChatMessage]]:
        """
        Retrieve memories matching the query from Supermemory.

        :param query: Text query used to search for relevant memories. Pass `None` to retrieve the namespace
            profile instead.
        :param namespace: Namespace to search, such as a user or project ID.
        :param filters: Haystack-style filters on memory metadata. Supports `==`, `!=`, `>`, `>=`, `<`, `<=`, `in`,
            and `not in` comparisons combined with `AND` and `OR`.
        :param top_k: Maximum number of memories to return for query searches. Overrides the init-time default.
        :returns: Dictionary with key `memories` containing a list of ChatMessage objects. Metadata stored with
            the memories is included in each message's meta. Supermemory fields such as `id`, `result_type`, and
            `similarity` are included under `meta["supermemory"]`.
        """
        memories = self.memory_store.search_memories(
            query=query, namespace=namespace, filters=filters, **self._search_params(top_k)
        )
        return {"memories": memories}

    @component.output_types(memories=list[ChatMessage])
    async def run_async(
        self,
        query: str | None,
        *,
        namespace: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> dict[str, list[ChatMessage]]:
        """
        Asynchronously retrieve memories matching the query from Supermemory.

        :param query: Text query used to search for relevant memories. Pass `None` to retrieve the namespace
            profile instead.
        :param namespace: Namespace to search, such as a user or project ID.
        :param filters: Haystack-style filters on memory metadata. Supports `==`, `!=`, `>`, `>=`, `<`, `<=`, `in`,
            and `not in` comparisons combined with `AND` and `OR`.
        :param top_k: Maximum number of memories to return for query searches. Overrides the init-time default.
        :returns: Dictionary with key `memories` containing a list of ChatMessage objects.
        """
        memories = await self.memory_store.search_memories_async(
            query=query, namespace=namespace, filters=filters, **self._search_params(top_k)
        )
        return {"memories": memories}

    def _search_params(self, top_k: int | None) -> dict[str, Any]:
        return {
            "top_k": top_k if top_k is not None else self.top_k,
            "search_mode": self.search_mode,
            "threshold": self.threshold,
            "rerank": self.rerank,
            "rewrite_query": self.rewrite_query,
            "include_profile": self.include_profile,
            "buckets": self.buckets,
        }

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this component to a dictionary.

        :returns: Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            memory_store=self.memory_store.to_dict(),
            top_k=self.top_k,
            search_mode=self.search_mode,
            threshold=self.threshold,
            rerank=self.rerank,
            rewrite_query=self.rewrite_query,
            include_profile=self.include_profile,
            buckets=self.buckets,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SupermemoryMemoryRetriever":
        """
        Deserialize this component from a dictionary.

        :param data: Dictionary to deserialize from.
        :returns: Deserialized component.
        """
        init_params = dict(data.get("init_parameters", {}))
        if init_params.get("memory_store"):
            init_params["memory_store"] = SupermemoryMemoryStore.from_dict(init_params["memory_store"])
        return default_from_dict(cls, {**data, "init_parameters": init_params})
