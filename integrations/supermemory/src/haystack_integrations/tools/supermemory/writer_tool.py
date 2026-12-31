# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import Any

from haystack.core.serialization import generate_qualified_class_name
from haystack.tools import Tool

from haystack_integrations.memory_stores.supermemory.memory_store import Dreaming, SupermemoryMemoryStore

_DEFAULT_DESCRIPTION = (
    "Store a piece of information as a long-term memory. "
    "Use this tool to persist important facts, preferences, or context for future conversations. "
    "Pass a URL to remember the content of that page."
)

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "description": "The information to store as a memory, or a URL to remember."},
    },
    "required": ["text"],
}

_DEFAULT_INPUTS_FROM_STATE: dict[str, str] = {"namespace": "namespace"}


class SupermemoryMemoryWriterTool(Tool):
    """
    A tool that writes a memory to a SupermemoryMemoryStore.

    The `namespace` is injected at runtime from Agent State via `inputs_from_state`,
    so a single tool instance can serve many users. The LLM only sees `text`.
    The text is stored as is, so when it is a URL, Supermemory fetches the page and remembers its content.

    The `inputs_from_state` mapping keys are Agent State keys and the values are this tool's parameter names.
    For example, use `inputs_from_state={"user_id": "namespace"}` to pass `state["user_id"]` as the namespace.

    ### Usage example
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore
    from haystack_integrations.tools.supermemory import SupermemoryMemoryWriterTool

    store = SupermemoryMemoryStore()
    store_memory = SupermemoryMemoryWriterTool(memory_store=store)

    agent = Agent(
        chat_generator=OpenAIChatGenerator(model="gpt-4o-mini"),
        tools=[store_memory],
        state_schema={"namespace": {"type": str}},
    )

    result = agent.run(
        messages=[ChatMessage.from_user("Remember that I prefer concise Python examples.")],
        namespace="alice",
    )
    print(result["last_message"].text)
    ```
    """

    def __init__(
        self,
        *,
        memory_store: SupermemoryMemoryStore,
        dreaming: Dreaming | None = "instant",
        name: str = "store_memory",
        description: str = _DEFAULT_DESCRIPTION,
        parameters: dict[str, Any] = _PARAMETERS,
        inputs_from_state: dict[str, str] = _DEFAULT_INPUTS_FROM_STATE,
    ) -> None:
        """
        Initialize the SupermemoryMemoryWriterTool.

        :param memory_store: The SupermemoryMemoryStore instance to write to.
        :param dreaming: When Supermemory extracts memories from the stored text. `"instant"` makes them available in
            about a minute and is billed as an extra operation per call, while `"dynamic"` can take several minutes.
            If `None`, the store's `dreaming` is used.
        :param name: Tool name exposed to the LLM.
        :param description: Tool description exposed to the LLM.
        :param parameters: JSON schema for the parameters exposed to the LLM. Defaults to a required `text`.
        :param inputs_from_state: Mapping from Agent State keys to this tool's parameter names. Defaults to
            `{"namespace": "namespace"}`, which injects `state["namespace"]` into the `namespace` parameter. The
            Agent's `state_schema` must define the mapped State keys.
        """
        self.memory_store = memory_store
        self.dreaming = dreaming
        super().__init__(
            name=name,
            description=description,
            parameters=deepcopy(parameters),
            function=self.store,
            async_function=self.store_async,
            inputs_from_state=dict(inputs_from_state),
        )

    def warm_up(self) -> None:
        """Create the Supermemory clients of the memory store."""
        self.memory_store.warm_up()

    def store(self, text: str, *, namespace: str | None = None) -> str:
        """
        Store text or a URL as a memory.

        :param text: The information to store, or a URL whose page Supermemory fetches.
        :param namespace: Namespace to store the memory in. Injected from Agent State by default.
        :returns: A message saying whether the memory was stored.
        :raises ValueError: If no namespace is provided.
        """
        target = self._namespace(namespace)
        if not text.strip():
            return "Nothing to store."
        self.memory_store.add_content(content=text, namespace=target, **self._options())
        return "Stored the memory."

    async def store_async(self, text: str, *, namespace: str | None = None) -> str:
        """
        Asynchronously store text or a URL as a memory.

        :param text: The information to store, or a URL whose page Supermemory fetches.
        :param namespace: Namespace to store the memory in. Injected from Agent State by default.
        :returns: A message saying whether the memory was stored.
        :raises ValueError: If no namespace is provided.
        """
        target = self._namespace(namespace)
        if not text.strip():
            return "Nothing to store."
        await self.memory_store.add_content_async(content=text, namespace=target, **self._options())
        return "Stored the memory."

    def _options(self) -> dict[str, Any]:
        return {"dreaming": self.dreaming} if self.dreaming else {}

    @staticmethod
    def _namespace(namespace: str | None) -> str:
        if not namespace:
            msg = "No namespace provided. Add the namespace to the Agent State or map it with `inputs_from_state`."
            raise ValueError(msg)
        return namespace

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this tool to a dictionary.

        :returns: Dictionary with serialized data.
        """
        return {
            "type": generate_qualified_class_name(type(self)),
            "data": {
                "memory_store": self.memory_store.to_dict(),
                "dreaming": self.dreaming,
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
                "inputs_from_state": self.inputs_from_state,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SupermemoryMemoryWriterTool":
        """
        Deserialize this tool from a dictionary.

        :param data: Dictionary to deserialize from.
        :returns: Deserialized tool.
        """
        inner = dict(data["data"])
        inner["memory_store"] = SupermemoryMemoryStore.from_dict(inner["memory_store"])
        return cls(**inner)
