# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import Any

from haystack.core.serialization import generate_qualified_class_name
from haystack.tools import Tool

from haystack_integrations.memory_stores.supermemory.memory_store import SupermemoryMemoryStore

_DEFAULT_DESCRIPTION = (
    "Forget long-term memories by ID. Use this tool when the user asks you to forget something or a stored memory "
    "is wrong. Get the IDs from the memory retrieval tool first."
)

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "memory_ids": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": "IDs of the memories to forget, as listed by the memory retrieval tool.",
        },
    },
    "required": ["memory_ids"],
}

_DEFAULT_INPUTS_FROM_STATE: dict[str, str] = {"namespace": "namespace"}


class SupermemoryMemoryForgetTool(Tool):
    """
    A tool that forgets memories in a SupermemoryMemoryStore by ID.

    Use it together with `SupermemoryMemoryRetrieverTool`, which lists each memory with its ID. Forgotten memories
    no longer appear in memory searches or the profile, while the content they were extracted from is kept.

    The `namespace` is injected at runtime from Agent State via `inputs_from_state`, so the LLM can only forget
    memories of the current namespace. The LLM only sees `memory_ids`.

    ### Usage example
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore
    from haystack_integrations.tools.supermemory import SupermemoryMemoryForgetTool, SupermemoryMemoryRetrieverTool

    store = SupermemoryMemoryStore()

    agent = Agent(
        chat_generator=OpenAIChatGenerator(model="gpt-4o-mini"),
        tools=[SupermemoryMemoryRetrieverTool(memory_store=store), SupermemoryMemoryForgetTool(memory_store=store)],
        state_schema={"namespace": {"type": str}},
    )

    result = agent.run(messages=[ChatMessage.from_user("Forget that I live in Berlin.")], namespace="alice")
    print(result["last_message"].text)
    ```
    """

    def __init__(
        self,
        *,
        memory_store: SupermemoryMemoryStore,
        name: str = "forget_memories",
        description: str = _DEFAULT_DESCRIPTION,
        parameters: dict[str, Any] = _PARAMETERS,
        inputs_from_state: dict[str, str] = _DEFAULT_INPUTS_FROM_STATE,
    ) -> None:
        """
        Initialize the SupermemoryMemoryForgetTool.

        :param memory_store: The SupermemoryMemoryStore instance to forget memories in.
        :param name: Tool name exposed to the LLM.
        :param description: Tool description exposed to the LLM.
        :param parameters: JSON schema for the parameters exposed to the LLM. Defaults to a required `memory_ids`.
        :param inputs_from_state: Mapping from Agent State keys to this tool's parameter names. Defaults to
            `{"namespace": "namespace"}`, which injects `state["namespace"]` into the `namespace` parameter. The
            Agent's `state_schema` must define the mapped State keys.
        """
        self.memory_store = memory_store
        super().__init__(
            name=name,
            description=description,
            parameters=deepcopy(parameters),
            function=self.forget,
            async_function=self.forget_async,
            inputs_from_state=dict(inputs_from_state),
        )

    def warm_up(self) -> None:
        """Create the Supermemory clients of the memory store."""
        self.memory_store.warm_up()

    def forget(self, memory_ids: list[str], *, namespace: str | None = None) -> str:
        """
        Forget memories by ID.

        :param memory_ids: IDs of the memories to forget.
        :param namespace: Namespace the memories belong to. Injected from Agent State by default.
        :returns: A message saying how many memories were forgotten, and which IDs can be forgotten when some
            could not.
        :raises ValueError: If no namespace is provided.
        """
        count = self.memory_store.delete_memories(memory_ids=memory_ids, namespace=self._namespace(namespace))
        return self._result(count, len(memory_ids))

    async def forget_async(self, memory_ids: list[str], *, namespace: str | None = None) -> str:
        """
        Asynchronously forget memories by ID.

        :param memory_ids: IDs of the memories to forget.
        :param namespace: Namespace the memories belong to. Injected from Agent State by default.
        :returns: A message saying how many memories were forgotten.
        :raises ValueError: If no namespace is provided.
        """
        count = await self.memory_store.delete_memories_async(
            memory_ids=memory_ids, namespace=self._namespace(namespace)
        )
        return self._result(count, len(memory_ids))

    @staticmethod
    def _result(count: int, requested: int) -> str:
        if count == requested:
            return f"Forgot {count} memories."
        return (
            f"Forgot {count} of {requested} memories. Only IDs listed as `memory id` by the memory retrieval tool "
            "can be forgotten; stored conversation passages without one cannot."
        )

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
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
                "inputs_from_state": self.inputs_from_state,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SupermemoryMemoryForgetTool":
        """
        Deserialize this tool from a dictionary.

        :param data: Dictionary to deserialize from.
        :returns: Deserialized tool.
        """
        inner = dict(data["data"])
        inner["memory_store"] = SupermemoryMemoryStore.from_dict(inner["memory_store"])
        return cls(**inner)
