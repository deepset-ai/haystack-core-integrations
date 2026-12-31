# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, ClassVar, Literal

from haystack import logging
from haystack.components.agents.state import State
from haystack.components.agents.state.state_utils import replace_values
from haystack.core.serialization import default_from_dict, default_to_dict
from haystack.dataclasses import ChatMessage, ChatRole

from haystack_integrations.memory_stores.supermemory.errors import SupermemoryMemoryStoreError
from haystack_integrations.memory_stores.supermemory.memory_store import Rerank, SearchMode, SupermemoryMemoryStore

logger = logging.getLogger(__name__)

_RECALL_META_KEY = "supermemory_recall"

_DEFAULT_PROMPT = (
    "Relevant memories about the user from past conversations. Use them when they help with the request, and "
    "ignore them otherwise:"
)


class SupermemoryRecallHook:
    """
    Adds relevant memories from Supermemory to an Agent's conversation before each run.

    Register it at the `before_run` hook point. The hook reads the namespace from Agent State, looks up memories,
    and inserts them as one system message after the Agent's system prompt, so the model sees them without having
    to call a tool. A message added by an earlier run is replaced, so passing a run's `messages` back to the next
    run does not pile up old memories. Nothing is added when no memories are found.

    - `"profile"` adds the namespace profile: durable facts and recent context about the user.
    - `"query"` adds memories matching the last user message.
    - `"full"` (default) adds both, the profile first.

    Pair it with `SupermemoryCaptureHook` to also save each run automatically:

    <!-- test-ignore -->
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.hooks.supermemory import SupermemoryCaptureHook, SupermemoryRecallHook
    from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore

    store = SupermemoryMemoryStore()
    agent = Agent(
        chat_generator=OpenAIChatGenerator(),
        state_schema={"namespace": {"type": str}, "session_id": {"type": str}},
        hooks={
            "before_run": [SupermemoryRecallHook(memory_store=store)],
            "after_run": [SupermemoryCaptureHook(memory_store=store, document_id_key="session_id")],
        },
    )

    result = agent.run(
        messages=[ChatMessage.from_user("Suggest a snack for after my run.")],
        namespace="alice",
        session_id="chat-42",
    )
    print(result["last_message"].text)
    ```

    If Supermemory cannot be reached, a warning is logged and the run continues without memories, unless
    `raise_on_failure` is set.
    """

    allowed_hook_points: ClassVar[tuple[str, ...]] = ("before_run",)

    def __init__(
        self,
        *,
        memory_store: SupermemoryMemoryStore,
        mode: Literal["profile", "query", "full"] = "full",
        top_k: int = 5,
        search_mode: SearchMode | None = "memories",
        threshold: float | None = None,
        rerank: Rerank | None = None,
        rewrite_query: bool | None = None,
        buckets: list[str] | None = None,
        filters: dict[str, Any] | None = None,
        namespace_key: str = "namespace",
        prompt: str = _DEFAULT_PROMPT,
        raise_on_failure: bool = False,
    ) -> None:
        """
        Initialize the hook.

        :param memory_store: The SupermemoryMemoryStore instance to read memories from.
        :param mode: Which memories to add: `"profile"`, `"query"`, or `"full"` for both.
        :param top_k: Maximum number of search results to add, from 1 to 100. The profile is not truncated.
        :param search_mode: What to search. `"memories"` adds only the facts Supermemory extracted, which can take
            several minutes to appear after a conversation when the store uses `dreaming="dynamic"`. `"hybrid"` also
            adds passages of the stored conversations, which are searchable within seconds. If `None`, the store's
            `search_mode` is used.
        :param threshold: Minimum similarity score from 0 to 1 for a search result to be added. If `None`, the
            Supermemory default is used.
        :param rerank: Post-retrieval ranking: `"order"` or `"aggregate"`. If `None`, results are not reranked.
        :param rewrite_query: Whether Supermemory expands and clarifies the query before searching, which adds about
            400 ms of latency. If `None`, the query is not rewritten.
        :param buckets: Names of profile buckets to add with the profile. If `None`, buckets are left out.
        :param filters: Haystack-style metadata filters applied to the profile and the search, such as
            `{"field": "topic", "operator": "==", "value": "work"}`.
        :param namespace_key: Agent State key holding the namespace, such as a user ID. The Agent's `state_schema`
            must define it.
        :param prompt: Text placed before the list of memories in the added system message.
        :param raise_on_failure: Whether to raise when Supermemory fails instead of logging a warning.
        """
        self.memory_store = memory_store
        self.mode = mode
        self.top_k = top_k
        self.search_mode = search_mode
        self.threshold = threshold
        self.rerank = rerank
        self.rewrite_query = rewrite_query
        self.buckets = buckets
        self.filters = filters
        self.namespace_key = namespace_key
        self.prompt = prompt
        self.raise_on_failure = raise_on_failure

    def warm_up(self) -> None:
        """Create the Supermemory clients of the memory store. The Agent calls this from its own `warm_up`."""
        self.memory_store.warm_up()

    def run(self, state: State) -> None:
        """
        Add memories to the conversation in `state`.

        :param state: Agent State holding the conversation and the namespace.
        :raises ValueError: If the namespace is missing from the Agent State.
        :raises SupermemoryMemoryStoreError: If Supermemory fails and `raise_on_failure` is set.
        """
        params = self._search_params(state)
        if params is None:
            return
        try:
            memories = self.memory_store.search_memories(**params)
        except SupermemoryMemoryStoreError as error:
            _report_failure(error, raise_on_failure=self.raise_on_failure, action="Recalling memories")
            return
        self._insert(state, memories)

    async def run_async(self, state: State) -> None:
        """
        Asynchronously add memories to the conversation in `state`.

        :param state: Agent State holding the conversation and the namespace.
        :raises ValueError: If the namespace is missing from the Agent State.
        :raises SupermemoryMemoryStoreError: If Supermemory fails and `raise_on_failure` is set.
        """
        params = self._search_params(state)
        if params is None:
            return
        try:
            memories = await self.memory_store.search_memories_async(**params)
        except SupermemoryMemoryStoreError as error:
            _report_failure(error, raise_on_failure=self.raise_on_failure, action="Recalling memories")
            return
        self._insert(state, memories)

    def _search_params(self, state: State) -> dict[str, Any] | None:
        namespace = _namespace(state, self.namespace_key)
        messages = state.get("messages") or []
        index = _last_user_index(messages)
        query = messages[index].text if index is not None and self.mode != "profile" else None
        if self.mode == "query" and not query:
            return None
        return {
            "query": query,
            "namespace": namespace,
            "top_k": self.top_k,
            "search_mode": self.search_mode,
            "threshold": self.threshold,
            "rerank": self.rerank,
            "rewrite_query": self.rewrite_query,
            "include_profile": self.mode == "full",
            "buckets": self.buckets,
            "filters": self.filters,
        }

    def _insert(self, state: State, memories: list[ChatMessage]) -> None:
        messages = [message for message in state.get("messages") or [] if not message.meta.get(_RECALL_META_KEY)]
        lines = [f"- {memory.text}" for memory in memories if memory.text]
        if lines:
            index = next((i for i, m in enumerate(messages) if not m.is_from(ChatRole.SYSTEM)), len(messages))
            text = "\n".join([self.prompt, *lines])
            messages.insert(index, ChatMessage.from_system(text, meta={_RECALL_META_KEY: True}))
        state.set("messages", messages, handler_override=replace_values)

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this hook to a dictionary.

        :returns: Serialized representation of the hook.
        """
        return default_to_dict(
            self,
            memory_store=self.memory_store.to_dict(),
            mode=self.mode,
            top_k=self.top_k,
            search_mode=self.search_mode,
            threshold=self.threshold,
            rerank=self.rerank,
            rewrite_query=self.rewrite_query,
            buckets=self.buckets,
            filters=self.filters,
            namespace_key=self.namespace_key,
            prompt=self.prompt,
            raise_on_failure=self.raise_on_failure,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SupermemoryRecallHook":
        """
        Create a hook from its serialized representation.

        :param data: Serialized hook data.
        :returns: The deserialized hook.
        """
        init_params = dict(data.get("init_parameters", {}))
        init_params["memory_store"] = SupermemoryMemoryStore.from_dict(init_params["memory_store"])
        return default_from_dict(cls, {**data, "init_parameters": init_params})


class SupermemoryCaptureHook:
    """
    Saves each Agent run to Supermemory, so Supermemory can learn from it.

    Register it at the `after_run` hook point. The hook stores the run's turn: the last user message and every
    message after it, so passing the full history to each run never stores a turn twice. Set `document_id_key` to
    append each turn of a session to one Supermemory document. System messages, including memories added by
    `SupermemoryRecallHook`, are not stored.

    See `SupermemoryRecallHook` for a usage example with both hooks.

    If Supermemory cannot be reached, a warning is logged and the Agent still returns its result, unless
    `raise_on_failure` is set.
    """

    allowed_hook_points: ClassVar[tuple[str, ...]] = ("after_run",)

    def __init__(
        self,
        *,
        memory_store: SupermemoryMemoryStore,
        namespace_key: str = "namespace",
        document_id_key: str | None = None,
        metadata: dict[str, Any] | None = None,
        metadata_fields: list[str] | None = None,
        include_tool_results: bool = False,
        raise_on_failure: bool = False,
    ) -> None:
        """
        Initialize the hook.

        :param memory_store: The SupermemoryMemoryStore instance to write to.
        :param namespace_key: Agent State key holding the namespace, such as a user ID. The Agent's `state_schema`
            must define it.
        :param document_id_key: Agent State key holding a document ID, such as a session ID. When set and present
            in the State, each turn is appended to that document. Otherwise each turn is stored as a new document.
        :param metadata: Metadata to attach to every stored turn and the memories extracted from it.
        :param metadata_fields: Keys of `ChatMessage.meta` to store as document metadata.
        :param include_tool_results: Whether to store tool results as `Tool (<tool name>): <result>` lines.
        :param raise_on_failure: Whether to raise when Supermemory fails instead of logging a warning.
        """
        self.memory_store = memory_store
        self.namespace_key = namespace_key
        self.document_id_key = document_id_key
        self.metadata = metadata
        self.metadata_fields = metadata_fields
        self.include_tool_results = include_tool_results
        self.raise_on_failure = raise_on_failure

    def warm_up(self) -> None:
        """Create the Supermemory clients of the memory store. The Agent calls this from its own `warm_up`."""
        self.memory_store.warm_up()

    def run(self, state: State) -> None:
        """
        Store the run's turn from `state`.

        :param state: Agent State holding the conversation and the namespace.
        :raises ValueError: If the namespace is missing from the Agent State.
        :raises SupermemoryMemoryStoreError: If Supermemory fails and `raise_on_failure` is set.
        """
        params = self._add_params(state)
        if params is None:
            return
        try:
            self.memory_store.add_memories(**params)
        except SupermemoryMemoryStoreError as error:
            _report_failure(error, raise_on_failure=self.raise_on_failure, action="Saving the conversation")

    async def run_async(self, state: State) -> None:
        """
        Asynchronously store the run's turn from `state`.

        :param state: Agent State holding the conversation and the namespace.
        :raises ValueError: If the namespace is missing from the Agent State.
        :raises SupermemoryMemoryStoreError: If Supermemory fails and `raise_on_failure` is set.
        """
        params = self._add_params(state)
        if params is None:
            return
        try:
            await self.memory_store.add_memories_async(**params)
        except SupermemoryMemoryStoreError as error:
            _report_failure(error, raise_on_failure=self.raise_on_failure, action="Saving the conversation")

    def _add_params(self, state: State) -> dict[str, Any] | None:
        namespace = _namespace(state, self.namespace_key)
        messages = state.get("messages") or []
        index = _last_user_index(messages)
        if index is None:
            return None
        return {
            "messages": messages[index:],
            "namespace": namespace,
            "document_id": state.get(self.document_id_key) if self.document_id_key else None,
            "metadata": self.metadata,
            "metadata_fields": self.metadata_fields,
            "include_tool_results": self.include_tool_results,
        }

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this hook to a dictionary.

        :returns: Serialized representation of the hook.
        """
        return default_to_dict(
            self,
            memory_store=self.memory_store.to_dict(),
            namespace_key=self.namespace_key,
            document_id_key=self.document_id_key,
            metadata=self.metadata,
            metadata_fields=self.metadata_fields,
            include_tool_results=self.include_tool_results,
            raise_on_failure=self.raise_on_failure,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SupermemoryCaptureHook":
        """
        Create a hook from its serialized representation.

        :param data: Serialized hook data.
        :returns: The deserialized hook.
        """
        init_params = dict(data.get("init_parameters", {}))
        init_params["memory_store"] = SupermemoryMemoryStore.from_dict(init_params["memory_store"])
        return default_from_dict(cls, {**data, "init_parameters": init_params})


def _namespace(state: State, key: str) -> str:
    namespace = state.get(key)
    if not namespace:
        msg = f"No namespace in Agent State key '{key}'. Add it to the Agent's `state_schema` and pass it to `run`."
        raise ValueError(msg)
    return namespace


def _last_user_index(messages: list[ChatMessage]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.is_from(ChatRole.USER) and message.text and not message.meta.get("system_reminder"):
            return index
    return None


def _report_failure(error: SupermemoryMemoryStoreError, *, raise_on_failure: bool, action: str) -> None:
    if raise_on_failure:
        raise error
    logger.warning("{action} failed; continuing without Supermemory. Error: {error}", action=action, error=error)
