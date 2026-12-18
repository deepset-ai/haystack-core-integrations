# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from haystack import component, default_from_dict, default_to_dict
from haystack.dataclasses import ChatMessage

from haystack_integrations.memory_stores.supermemory.memory_store import SupermemoryMemoryStore


@component
class SupermemoryMemoryWriter:
    """
    Writes a conversation to a SupermemoryMemoryStore.

    Use this component in a Haystack Pipeline to persist conversation messages. Supermemory stores the
    conversation as one document and extracts memories from it in the background.
    The `namespace` is a runtime input so the same pipeline instance can serve many users.

    ### Usage example
    ```python
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.components.writers.supermemory import SupermemoryMemoryWriter
    from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore

    store = SupermemoryMemoryStore()
    writer = SupermemoryMemoryWriter(memory_store=store)

    result = writer.run(
        messages=[
            ChatMessage.from_user("I'm moving to Berlin next month."),
            ChatMessage.from_assistant("Congrats! Do you need help finding an apartment?"),
        ],
        namespace="alice",
        document_id="chat-42",
    )
    print(result["document_id"])
    ```
    """

    def __init__(
        self,
        *,
        memory_store: SupermemoryMemoryStore,
        metadata_fields: list[str] | None = None,
        include_tool_results: bool = False,
    ) -> None:
        """
        Initialize the SupermemoryMemoryWriter.

        :param memory_store: The SupermemoryMemoryStore instance to write memories to.
        :param metadata_fields: Keys of `ChatMessage.meta` to store as document metadata. When several messages have
            the same key, the last one wins, and the `metadata` input overrides them all.
        :param include_tool_results: Whether to store tool results as `Tool (<tool name>): <result>` lines.
        """
        self.memory_store = memory_store
        self.metadata_fields = metadata_fields
        self.include_tool_results = include_tool_results

    def warm_up(self) -> None:
        """Create the Supermemory client of the memory store."""
        self.memory_store.warm_up()

    @component.output_types(document_id=str | None)
    def run(
        self,
        messages: list[ChatMessage],
        *,
        namespace: str,
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, str | None]:
        """
        Write messages to the Supermemory store.

        :param messages: List of ChatMessage objects to store. User and assistant messages with text are stored, and
            tool results too when `include_tool_results` is set.
        :param namespace: Namespace to store the conversation in, such as a user or project ID.
        :param document_id: ID of the Supermemory document to write. Reuse the same ID for every turn of a
            conversation to append to it instead of storing each turn as a new document, and pass only the new
            messages each time.
        :param metadata: Metadata to attach to the conversation and the memories extracted from it.
        :returns: Dictionary with key `document_id` containing the ID of the Supermemory document, or `None` when
            no message had text to store.
        """
        stored_id = self.memory_store.add_memories(
            messages=messages,
            namespace=namespace,
            document_id=document_id,
            metadata=metadata,
            metadata_fields=self.metadata_fields,
            include_tool_results=self.include_tool_results,
        )
        return {"document_id": stored_id}

    @component.output_types(document_id=str | None)
    async def run_async(
        self,
        messages: list[ChatMessage],
        *,
        namespace: str,
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, str | None]:
        """
        Asynchronously write messages to the Supermemory store.

        :param messages: List of ChatMessage objects to store.
        :param namespace: Namespace to store the conversation in, such as a user or project ID.
        :param document_id: ID of the Supermemory document to write. Reuse it to append to a conversation, passing
            only the new messages each time.
        :param metadata: Metadata to attach to the conversation and the memories extracted from it.
        :returns: Dictionary with key `document_id` containing the ID of the Supermemory document, or `None` when
            no message had text to store.
        """
        stored_id = await self.memory_store.add_memories_async(
            messages=messages,
            namespace=namespace,
            document_id=document_id,
            metadata=metadata,
            metadata_fields=self.metadata_fields,
            include_tool_results=self.include_tool_results,
        )
        return {"document_id": stored_id}

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this component to a dictionary.

        :returns: Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            memory_store=self.memory_store.to_dict(),
            metadata_fields=self.metadata_fields,
            include_tool_results=self.include_tool_results,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SupermemoryMemoryWriter":
        """
        Deserialize this component from a dictionary.

        :param data: Dictionary to deserialize from.
        :returns: Deserialized component.
        """
        init_params = dict(data.get("init_parameters", {}))
        if init_params.get("memory_store"):
            init_params["memory_store"] = SupermemoryMemoryStore.from_dict(init_params["memory_store"])
        return default_from_dict(cls, {**data, "init_parameters": init_params})
