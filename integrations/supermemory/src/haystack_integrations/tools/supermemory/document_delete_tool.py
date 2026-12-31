# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import Any

from haystack.core.serialization import generate_qualified_class_name
from haystack.tools import Tool

from haystack_integrations.memory_stores.supermemory.memory_store import SupermemoryMemoryStore

_DEFAULT_DESCRIPTION = (
    "Permanently delete documents from long-term memory by ID, such as past conversations or web pages, together with "
    "everything remembered from them. Use this tool only when the user clearly asks to delete them. Get the IDs from "
    "the document list tool first."
)

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "document_ids": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 100,
            "description": "IDs of the documents to delete, as listed by the document list tool.",
        },
    },
    "required": ["document_ids"],
}

_DEFAULT_INPUTS_FROM_STATE: dict[str, str] = {"namespace": "namespace"}


class SupermemoryDocumentDeleteTool(Tool):
    """
    A tool that permanently deletes documents from a SupermemoryMemoryStore by ID.

    Use it together with `SupermemoryDocumentListTool`, which lists each document with its ID. Deleting a document
    also removes the memories extracted from it. To forget a single fact and keep the conversation it came from, use
    `SupermemoryMemoryForgetTool` instead.

    The `namespace` is injected at runtime from Agent State via `inputs_from_state`, so the LLM can only delete
    documents of the current namespace. The LLM only sees `document_ids`.

    ### Usage example
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore
    from haystack_integrations.tools.supermemory import SupermemoryDocumentDeleteTool, SupermemoryDocumentListTool

    store = SupermemoryMemoryStore()

    agent = Agent(
        chat_generator=OpenAIChatGenerator(model="gpt-4o-mini"),
        tools=[SupermemoryDocumentListTool(memory_store=store), SupermemoryDocumentDeleteTool(memory_store=store)],
        state_schema={"namespace": {"type": str}},
    )

    result = agent.run(messages=[ChatMessage.from_user("Delete our chat about Berlin.")], namespace="alice")
    print(result["last_message"].text)
    ```
    """

    def __init__(
        self,
        *,
        memory_store: SupermemoryMemoryStore,
        name: str = "delete_documents",
        description: str = _DEFAULT_DESCRIPTION,
        parameters: dict[str, Any] = _PARAMETERS,
        inputs_from_state: dict[str, str] = _DEFAULT_INPUTS_FROM_STATE,
    ) -> None:
        """
        Initialize the SupermemoryDocumentDeleteTool.

        :param memory_store: The SupermemoryMemoryStore instance to delete documents from.
        :param name: Tool name exposed to the LLM.
        :param description: Tool description exposed to the LLM.
        :param parameters: JSON schema for the parameters exposed to the LLM. Defaults to a required `document_ids`.
        :param inputs_from_state: Mapping from Agent State keys to this tool's parameter names. Defaults to
            `{"namespace": "namespace"}`, which injects `state["namespace"]` into the `namespace` parameter. The
            Agent's `state_schema` must define the mapped State keys.
        """
        self.memory_store = memory_store
        super().__init__(
            name=name,
            description=description,
            parameters=deepcopy(parameters),
            function=self.delete,
            async_function=self.delete_async,
            inputs_from_state=dict(inputs_from_state),
        )

    def warm_up(self) -> None:
        """Create the Supermemory clients of the memory store."""
        self.memory_store.warm_up()

    def delete(self, document_ids: list[str], *, namespace: str | None = None) -> str:
        """
        Permanently delete documents by ID.

        :param document_ids: IDs of the documents to delete, up to 100.
        :param namespace: Namespace the documents belong to. Injected from Agent State by default.
        :returns: A message saying how many documents were deleted.
        :raises ValueError: If no namespace is provided.
        """
        count = self.memory_store.delete_documents(document_ids=document_ids, namespace=self._namespace(namespace))
        return self._result(count, len(document_ids))

    async def delete_async(self, document_ids: list[str], *, namespace: str | None = None) -> str:
        """
        Asynchronously and permanently delete documents by ID.

        :param document_ids: IDs of the documents to delete, up to 100.
        :param namespace: Namespace the documents belong to. Injected from Agent State by default.
        :returns: A message saying how many documents were deleted.
        :raises ValueError: If no namespace is provided.
        """
        count = await self.memory_store.delete_documents_async(
            document_ids=document_ids, namespace=self._namespace(namespace)
        )
        return self._result(count, len(document_ids))

    @staticmethod
    def _result(count: int, requested: int) -> str:
        if count == requested:
            return f"Deleted {count} documents."
        return (
            f"Deleted {count} of {requested} documents. Check the remaining IDs with the document list tool. "
            "Documents that are still being processed may not be deletable yet."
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
    def from_dict(cls, data: dict[str, Any]) -> "SupermemoryDocumentDeleteTool":
        """
        Deserialize this tool from a dictionary.

        :param data: Dictionary to deserialize from.
        :returns: Deserialized tool.
        """
        inner = dict(data["data"])
        inner["memory_store"] = SupermemoryMemoryStore.from_dict(inner["memory_store"])
        return cls(**inner)
