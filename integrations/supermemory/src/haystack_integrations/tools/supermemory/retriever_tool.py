# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import Any

from haystack.core.serialization import generate_qualified_class_name
from haystack.dataclasses import ChatMessage
from haystack.tools import Tool

from haystack_integrations.memory_stores.supermemory.memory_store import Rerank, SearchMode, SupermemoryMemoryStore

_DEFAULT_DESCRIPTION = (
    "Search long-term memories relevant to a query, or return the user's profile when no query is provided. "
    "Use this tool when stored context from past conversations or facts could help answer the user."
)

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": ["string", "null"],
            "description": "The search query to find relevant memories. Omit or pass null to get the user's profile.",
        },
        "top_k": {
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "description": "Maximum number of memories to return for query searches.",
        },
    },
}

_DEFAULT_INPUTS_FROM_STATE: dict[str, str] = {"namespace": "namespace"}


class SupermemoryMemoryRetrieverTool(Tool):
    """
    A tool that searches a SupermemoryMemoryStore for memories.

    The `namespace` is injected at runtime from Agent State via `inputs_from_state`,
    so a single tool instance can serve many users. The LLM only sees `query` and `top_k` by default.
    If the LLM omits `query` or passes `None`, the tool returns the namespace profile.
    Each extracted memory is listed with its ID, so the LLM can pass it to `SupermemoryMemoryForgetTool`.

    The `inputs_from_state` mapping keys are Agent State keys and the values are this tool's parameter names.
    For example, use `inputs_from_state={"user_id": "namespace"}` to pass `state["user_id"]` as the namespace.

    ### Usage example
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore
    from haystack_integrations.tools.supermemory import SupermemoryMemoryRetrieverTool

    store = SupermemoryMemoryStore()
    retrieve_memories = SupermemoryMemoryRetrieverTool(memory_store=store, top_k=5)

    agent = Agent(
        chat_generator=OpenAIChatGenerator(model="gpt-4o-mini"),
        tools=[retrieve_memories],
        state_schema={"namespace": {"type": str}},
    )

    result = agent.run(
        messages=[ChatMessage.from_user("What do you remember about me?")],
        namespace="alice",
    )
    print(result["last_message"].text)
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
        filters: dict[str, Any] | None = None,
        name: str = "retrieve_memories",
        description: str = _DEFAULT_DESCRIPTION,
        parameters: dict[str, Any] = _PARAMETERS,
        inputs_from_state: dict[str, str] = _DEFAULT_INPUTS_FROM_STATE,
    ) -> None:
        """
        Initialize the SupermemoryMemoryRetrieverTool.

        :param memory_store: The SupermemoryMemoryStore instance to query.
        :param top_k: Default maximum number of memories to return, from 1 to 100. The LLM may override this.
        :param search_mode: What to search: `"memories"`, `"chunks"`, or `"hybrid"`. If `None`, the store's
            `search_mode` is used.
        :param threshold: Minimum similarity score from 0 to 1 for a result to be returned. If `None`, the
            Supermemory default is used.
        :param rerank: Post-retrieval ranking. `"order"` improves result ordering, and `"aggregate"` also combines
            overlapping context. If `None`, results are not reranked.
        :param rewrite_query: Whether Supermemory expands and clarifies the query before searching, which adds about
            400 ms of latency. If `None`, the query is not rewritten.
        :param include_profile: Whether to also return the namespace profile with each query search.
        :param buckets: Names of profile buckets to return whenever the profile is returned. If `None`, buckets are
            left out.
        :param filters: Haystack-style metadata filters applied to every call, such as
            `{"field": "topic", "operator": "==", "value": "work"}`. The LLM cannot see or change them.
        :param name: Tool name exposed to the LLM.
        :param description: Tool description exposed to the LLM.
        :param parameters: JSON schema for the parameters exposed to the LLM. Defaults to optional `query` and `top_k`.
        :param inputs_from_state: Mapping from Agent State keys to this tool's parameter names. Defaults to
            `{"namespace": "namespace"}`, which injects `state["namespace"]` into the `namespace` parameter. The
            Agent's `state_schema` must define the mapped State keys.
        """
        self.memory_store = memory_store
        self.top_k = top_k
        self.search_mode = search_mode
        self.threshold = threshold
        self.rerank = rerank
        self.rewrite_query = rewrite_query
        self.include_profile = include_profile
        self.buckets = buckets
        self.filters = filters
        super().__init__(
            name=name,
            description=description,
            parameters=deepcopy(parameters),
            function=self.retrieve,
            async_function=self.retrieve_async,
            inputs_from_state=dict(inputs_from_state),
        )

    def warm_up(self) -> None:
        """Create the Supermemory clients of the memory store."""
        self.memory_store.warm_up()

    def retrieve(self, query: str | None = None, *, top_k: int | None = None, namespace: str | None = None) -> str:
        """
        Retrieve memories relevant to a query, or the namespace profile when no query is provided.

        :param query: Text query used to search for relevant memories. If omitted or `None`, the namespace profile
            is returned.
        :param top_k: Maximum number of memories to return for query searches. Overrides the tool default.
        :param namespace: Namespace to search. Injected from Agent State by default.
        :returns: Retrieved memories formatted for the Agent, or a message when no memories were found.
        :raises ValueError: If no namespace is provided.
        """
        memories = self.memory_store.search_memories(query=query, **self._search_params(top_k, namespace))
        return self._format(memories)

    async def retrieve_async(
        self, query: str | None = None, *, top_k: int | None = None, namespace: str | None = None
    ) -> str:
        """
        Asynchronously retrieve memories relevant to a query, or the namespace profile when no query is provided.

        :param query: Text query used to search for relevant memories. If omitted or `None`, the namespace profile
            is returned.
        :param top_k: Maximum number of memories to return for query searches. Overrides the tool default.
        :param namespace: Namespace to search. Injected from Agent State by default.
        :returns: Retrieved memories formatted for the Agent, or a message when no memories were found.
        :raises ValueError: If no namespace is provided.
        """
        memories = await self.memory_store.search_memories_async(query=query, **self._search_params(top_k, namespace))
        return self._format(memories)

    def _search_params(self, top_k: int | None, namespace: str | None) -> dict[str, Any]:
        if not namespace:
            msg = "No namespace provided. Add the namespace to the Agent State or map it with `inputs_from_state`."
            raise ValueError(msg)
        return {
            "namespace": namespace,
            "top_k": top_k if top_k is not None else self.top_k,
            "search_mode": self.search_mode,
            "threshold": self.threshold,
            "rerank": self.rerank,
            "rewrite_query": self.rewrite_query,
            "include_profile": self.include_profile,
            "buckets": self.buckets,
            "filters": self.filters,
        }

    @staticmethod
    def _format(memories: list[ChatMessage]) -> str:
        lines = []
        for memory in memories:
            if not memory.text:
                continue
            supermemory = memory.meta.get("supermemory", {})
            is_memory = supermemory.get("result_type") != "chunk" and supermemory.get("id")
            lines.append(f"- {memory.text} (memory id: {supermemory['id']})" if is_memory else f"- {memory.text}")
        return "\n".join(lines) if lines else "No memories found."

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this tool to a dictionary.

        :returns: Dictionary with serialized data.
        """
        return {
            "type": generate_qualified_class_name(type(self)),
            "data": {
                "memory_store": self.memory_store.to_dict(),
                "top_k": self.top_k,
                "search_mode": self.search_mode,
                "threshold": self.threshold,
                "rerank": self.rerank,
                "rewrite_query": self.rewrite_query,
                "include_profile": self.include_profile,
                "buckets": self.buckets,
                "filters": self.filters,
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
                "inputs_from_state": self.inputs_from_state,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SupermemoryMemoryRetrieverTool":
        """
        Deserialize this tool from a dictionary.

        :param data: Dictionary to deserialize from.
        :returns: Deserialized tool.
        """
        inner = dict(data["data"])
        inner["memory_store"] = SupermemoryMemoryStore.from_dict(inner["memory_store"])
        return cls(**inner)
