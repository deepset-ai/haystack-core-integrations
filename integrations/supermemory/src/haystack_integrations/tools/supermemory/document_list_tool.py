# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import Any

from haystack.core.serialization import generate_qualified_class_name
from haystack.tools import Tool

from haystack_integrations.memory_stores.supermemory.memory_store import SupermemoryMemoryStore

_DEFAULT_DESCRIPTION = (
    "List the documents stored in long-term memory, such as past conversations, web pages, and files, newest first. "
    "Use this tool when the user asks what is stored, or to find the ID of a document to delete."
)

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "page": {"type": "integer", "minimum": 1, "description": "Page to return, starting at 1."},
    },
}

_DEFAULT_INPUTS_FROM_STATE: dict[str, str] = {"namespace": "namespace"}


class SupermemoryDocumentListTool(Tool):
    """
    A tool that lists the documents stored in a SupermemoryMemoryStore.

    Documents are what memories are extracted from: stored conversations, text, web pages, and files. Each one is
    listed with its ID, so the LLM can pass it to `SupermemoryDocumentDeleteTool`.

    The `namespace` is injected at runtime from Agent State via `inputs_from_state`, so the LLM can only list
    documents of the current namespace. The LLM only sees `page`.

    ### Usage example
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore
    from haystack_integrations.tools.supermemory import SupermemoryDocumentListTool

    store = SupermemoryMemoryStore()

    agent = Agent(
        chat_generator=OpenAIChatGenerator(model="gpt-4o-mini"),
        tools=[SupermemoryDocumentListTool(memory_store=store)],
        state_schema={"namespace": {"type": str}},
    )

    result = agent.run(messages=[ChatMessage.from_user("Which pages did I save?")], namespace="alice")
    print(result["last_message"].text)
    ```
    """

    def __init__(
        self,
        *,
        memory_store: SupermemoryMemoryStore,
        limit: int = 10,
        name: str = "list_documents",
        description: str = _DEFAULT_DESCRIPTION,
        parameters: dict[str, Any] = _PARAMETERS,
        inputs_from_state: dict[str, str] = _DEFAULT_INPUTS_FROM_STATE,
    ) -> None:
        """
        Initialize the SupermemoryDocumentListTool.

        :param memory_store: The SupermemoryMemoryStore instance to list documents of.
        :param limit: Number of documents per page, from 1 to 100.
        :param name: Tool name exposed to the LLM.
        :param description: Tool description exposed to the LLM.
        :param parameters: JSON schema for the parameters exposed to the LLM. Defaults to an optional `page`.
        :param inputs_from_state: Mapping from Agent State keys to this tool's parameter names. Defaults to
            `{"namespace": "namespace"}`, which injects `state["namespace"]` into the `namespace` parameter. The
            Agent's `state_schema` must define the mapped State keys.
        """
        self.memory_store = memory_store
        self.limit = limit
        super().__init__(
            name=name,
            description=description,
            parameters=deepcopy(parameters),
            function=self.list_documents,
            async_function=self.list_documents_async,
            inputs_from_state=dict(inputs_from_state),
        )

    def warm_up(self) -> None:
        """Create the Supermemory clients of the memory store."""
        self.memory_store.warm_up()

    def list_documents(self, page: int = 1, *, namespace: str | None = None) -> str:
        """
        List stored documents.

        :param page: Page to return, starting at 1.
        :param namespace: Namespace to list. Injected from Agent State by default.
        :returns: One line per document with its title, ID, type, status, and creation date, or a message when there
            are none.
        :raises ValueError: If no namespace is provided.
        """
        documents = self.memory_store.list_documents(namespace=self._namespace(namespace), limit=self.limit, page=page)
        return self._format(documents, page)

    async def list_documents_async(self, page: int = 1, *, namespace: str | None = None) -> str:
        """
        Asynchronously list stored documents.

        :param page: Page to return, starting at 1.
        :param namespace: Namespace to list. Injected from Agent State by default.
        :returns: One line per document with its title, ID, type, status, and creation date, or a message when there
            are none.
        :raises ValueError: If no namespace is provided.
        """
        documents = await self.memory_store.list_documents_async(
            namespace=self._namespace(namespace), limit=self.limit, page=page
        )
        return self._format(documents, page)

    def _format(self, documents: list[dict[str, Any]], page: int) -> str:
        if not documents:
            return "No documents found."
        lines = [
            f"- {document['title'] or 'Untitled'} (document id: {document['id']}, type: {document['type']}, "
            f"status: {document['status']}, added: {document['created_at']:%Y-%m-%d})"
            for document in documents
        ]
        if len(documents) == self.limit:
            lines.append(f"There may be more documents on page {page + 1}.")
        return "\n".join(lines)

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
                "limit": self.limit,
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
                "inputs_from_state": self.inputs_from_state,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SupermemoryDocumentListTool":
        """
        Deserialize this tool from a dictionary.

        :param data: Dictionary to deserialize from.
        :returns: Deserialized tool.
        """
        inner = dict(data["data"])
        inner["memory_store"] = SupermemoryMemoryStore.from_dict(inner["memory_store"])
        return cls(**inner)
