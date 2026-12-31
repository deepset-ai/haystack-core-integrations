# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from haystack import default_from_dict, default_to_dict, logging
from haystack.dataclasses import ByteStream, ChatMessage, ChatRole
from haystack.utils import Secret

from haystack_integrations.memory_stores.supermemory.errors import SupermemoryMemoryStoreError
from haystack_integrations.memory_stores.supermemory.filters import normalize_filters
from supermemory import AsyncSupermemory, Supermemory
from supermemory.types import (
    DeleteDocumentsResult,
    ForgetResult,
    ListResponse,
    ProfileFact,
    ProfileResponse,
    SearchResponse,
)

logger = logging.getLogger(__name__)

SearchMode = Literal["hybrid", "memories", "chunks"]
Rerank = Literal["none", "order", "aggregate"]
Dreaming = Literal["dynamic", "instant"]

_STORED_ROLES = (ChatRole.USER, ChatRole.ASSISTANT)
_MERGED_SUMMARY_ID_PREFIX = "aggregated_"


class SupermemoryMemoryStore:
    """
    A memory store backed by the Supermemory API.

    Stores conversations, text, URLs, and files, and retrieves memories scoped by a Supermemory namespace, such as a
    user or project ID. Supermemory extracts memories from stored content in the background and keeps a profile for
    each namespace. The Supermemory clients are created lazily on first use (or explicitly via `warm_up()`).
    Every method has an async counterpart named `<method>_async`.

    ### Usage example
    ```python
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore

    store = SupermemoryMemoryStore()
    store.add_memories(
        messages=[ChatMessage.from_user("I prefer concise Python examples.")],
        namespace="alice",
    )
    memories = store.search_memories(query="How should I write examples?", namespace="alice")
    print([memory.text for memory in memories])
    ```
    """

    def __init__(
        self,
        *,
        api_key: Secret = Secret.from_env_var("SUPERMEMORY_API_KEY"),
        base_url: str | None = None,
        search_mode: SearchMode = "hybrid",
        dreaming: Dreaming = "dynamic",
    ) -> None:
        """
        Initialize the Supermemory memory store.

        :param api_key: The Supermemory API key.
        :param base_url: Base URL of the Supermemory API. Use it for self-hosted deployments. If `None`, the SDK
            uses `https://api.supermemory.ai`.
        :param search_mode: What `search_memories` searches by default. `"memories"` returns facts Supermemory
            extracted from stored content, `"chunks"` returns passages of the stored content, and `"hybrid"` returns
            both. Extracted memories can take several minutes to appear with `dreaming="dynamic"`, while chunks are
            searchable within seconds.
        :param dreaming: When Supermemory extracts memories from added content. `"dynamic"` batches extraction
            for lower cost; `"instant"` extracts right away and is billed as an extra operation per add. See
            [How it works](https://supermemory.ai/docs/concepts/how-it-works).
        """
        self.api_key = api_key
        self.base_url = base_url
        self.search_mode = search_mode
        self.dreaming = dreaming
        self._client: Supermemory | None = None
        self._async_client: AsyncSupermemory | None = None

    def warm_up(self) -> None:
        """
        Create the sync and async Supermemory clients. Called automatically on first use if not called explicitly.

        :raises ValueError: If the API key environment variable is not set.
        """
        if self._client is None:
            self._client = Supermemory(api_key=self.api_key.resolve_value(), base_url=self.base_url)
        if self._async_client is None:
            self._async_client = AsyncSupermemory(api_key=self.api_key.resolve_value(), base_url=self.base_url)

    @property
    def client(self) -> Supermemory:
        """
        Return the sync client, creating it if necessary.

        :returns: The Supermemory client.
        """
        if self._client is None:
            self._client = Supermemory(api_key=self.api_key.resolve_value(), base_url=self.base_url)
        return self._client

    @property
    def async_client(self) -> AsyncSupermemory:
        """
        Return the async client, creating it if necessary.

        :returns: The async Supermemory client.
        """
        if self._async_client is None:
            self._async_client = AsyncSupermemory(api_key=self.api_key.resolve_value(), base_url=self.base_url)
        return self._async_client

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the store configuration to a dictionary.

        :returns: Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            api_key=self.api_key,
            base_url=self.base_url,
            search_mode=self.search_mode,
            dreaming=self.dreaming,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SupermemoryMemoryStore":
        """
        Deserialize the store from a dictionary.

        :param data: Dictionary to deserialize from.
        :returns: Deserialized store.
        """
        return default_from_dict(cls, data)

    def add_memories(
        self,
        *,
        messages: list[ChatMessage],
        namespace: str,
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        metadata_fields: list[str] | None = None,
        include_tool_results: bool = False,
        **kwargs: Any,
    ) -> str | None:
        """
        Add a conversation to Supermemory.

        User and assistant messages with text are joined into one transcript with role prefixes, such as
        `User: Hi` and `Assistant: Hello`, and stored as one Supermemory document. System messages, messages
        without text, and Haystack system reminders (`meta["system_reminder"]`) are skipped.

        When you reuse a `document_id`, pass only the messages that are new since the last call. Supermemory merges
        a resent conversation that starts with the stored one, but appends anything else, so resending a trimmed
        history stores the overlapping turns twice.

        :param messages: List of ChatMessage objects to store.
        :param namespace: Namespace to store the conversation in, such as a user or project ID. It can contain
            letters, numbers, underscores, hyphens, and colons, up to 100 characters.
        :param document_id: ID of the Supermemory document to write. Reuse the same ID for every turn of a
            conversation to append to it instead of storing each turn as a new document.
        :param metadata: Metadata to attach to the conversation and the memories extracted from it. Values can be
            strings, numbers, booleans, or lists of strings. Search filters match these keys.
        :param metadata_fields: Keys of `ChatMessage.meta` to store as document metadata. When several messages have
            the same key, the last one wins, and `metadata` overrides them all.
        :param include_tool_results: Whether to store tool results as `Tool (<tool name>): <result>` lines. If the
            Agent also has a memory retrieval tool, its results are stored too.
        :param kwargs: Additional keyword arguments forwarded to the Supermemory client `add` method, such as
            `dreaming` to override the store's setting.
        :returns: ID of the Supermemory document, or `None` when no message had text to store.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        request = self._conversation_request(messages, document_id, metadata, metadata_fields, include_tool_results)
        if request is None:
            return None
        try:
            document = self.client.add(namespace, **{**request, **kwargs})
        except Exception as e:
            msg = f"Failed to add memories: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return document.id

    async def add_memories_async(
        self,
        *,
        messages: list[ChatMessage],
        namespace: str,
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        metadata_fields: list[str] | None = None,
        include_tool_results: bool = False,
        **kwargs: Any,
    ) -> str | None:
        """
        Asynchronously add a conversation to Supermemory.

        See `add_memories` for how messages are stored.

        :param messages: List of ChatMessage objects to store.
        :param namespace: Namespace to store the conversation in, such as a user or project ID.
        :param document_id: ID of the Supermemory document to write. Reuse it to append to a conversation.
        :param metadata: Metadata to attach to the conversation and the memories extracted from it.
        :param metadata_fields: Keys of `ChatMessage.meta` to store as document metadata.
        :param include_tool_results: Whether to store tool results as `Tool (<tool name>): <result>` lines.
        :param kwargs: Additional keyword arguments forwarded to the Supermemory client `add` method, such as
            `dreaming` to override the store's setting.
        :returns: ID of the Supermemory document, or `None` when no message had text to store.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        request = self._conversation_request(messages, document_id, metadata, metadata_fields, include_tool_results)
        if request is None:
            return None
        try:
            document = await self.async_client.add(namespace, **{**request, **kwargs})
        except Exception as e:
            msg = f"Failed to add memories: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return document.id

    def add_content(
        self,
        *,
        content: str,
        namespace: str,
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Add text or a URL to Supermemory as is.

        Supermemory fetches the page when `content` is a URL, and extracts memories from text without role prefixes.

        :param content: Text or a URL to store.
        :param namespace: Namespace to store the content in, such as a user or project ID.
        :param document_id: ID of the Supermemory document to write.
        :param metadata: Metadata to attach to the document and the memories extracted from it.
        :param kwargs: Additional keyword arguments forwarded to the Supermemory client `add` method, such as
            `dreaming` to override the store's setting.
        :returns: ID of the Supermemory document.
        :raises ValueError: If `content` is empty.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        request = self._content_request(content, document_id, metadata)
        try:
            document = self.client.add(namespace, **{**request, **kwargs})
        except Exception as e:
            msg = f"Failed to add content: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return document.id

    async def add_content_async(
        self,
        *,
        content: str,
        namespace: str,
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Asynchronously add text or a URL to Supermemory as is.

        :param content: Text or a URL to store. Supermemory fetches the page when it is a URL.
        :param namespace: Namespace to store the content in, such as a user or project ID.
        :param document_id: ID of the Supermemory document to write.
        :param metadata: Metadata to attach to the document and the memories extracted from it.
        :param kwargs: Additional keyword arguments forwarded to the Supermemory client `add` method, such as
            `dreaming` to override the store's setting.
        :returns: ID of the Supermemory document.
        :raises ValueError: If `content` is empty.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        request = self._content_request(content, document_id, metadata)
        try:
            document = await self.async_client.add(namespace, **{**request, **kwargs})
        except Exception as e:
            msg = f"Failed to add content: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return document.id

    def add_file(
        self,
        *,
        source: str | Path | ByteStream,
        namespace: str,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Upload a file, such as a PDF, image, audio, or video file, to Supermemory.

        Supermemory extracts the file's content and memories from it in the background.

        :param source: Path to the file, or a `ByteStream` with its bytes. A `ByteStream` is named after
            `meta["file_name"]` or `meta["file_path"]` when present.
        :param namespace: Namespace to store the file in, such as a user or project ID.
        :param metadata: Metadata to attach to the document and the memories extracted from it.
        :param kwargs: Additional keyword arguments forwarded to the Supermemory client `documents.upload_file`
            method, such as `file_type`.
        :returns: ID of the Supermemory document.
        :raises FileNotFoundError: If `source` is a path that does not exist.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        request = self._file_request(source, metadata)
        try:
            document = self.client.documents.upload_file(namespace, **{**request, **kwargs})
        except Exception as e:
            msg = f"Failed to add file: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return document.id

    async def add_file_async(
        self,
        *,
        source: str | Path | ByteStream,
        namespace: str,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Asynchronously upload a file to Supermemory.

        :param source: Path to the file, or a `ByteStream` with its bytes.
        :param namespace: Namespace to store the file in, such as a user or project ID.
        :param metadata: Metadata to attach to the document and the memories extracted from it.
        :param kwargs: Additional keyword arguments forwarded to the Supermemory client `documents.upload_file`
            method, such as `file_type`.
        :returns: ID of the Supermemory document.
        :raises FileNotFoundError: If `source` is a path that does not exist.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        request = self._file_request(source, metadata)
        try:
            document = await self.async_client.documents.upload_file(namespace, **{**request, **kwargs})
        except Exception as e:
            msg = f"Failed to add file: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return document.id

    def search_memories(
        self,
        *,
        query: str | None = None,
        namespace: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
        search_mode: SearchMode | None = None,
        threshold: float | None = None,
        rerank: Rerank | None = None,
        rewrite_query: bool | None = None,
        include_profile: bool = False,
        buckets: list[str] | None = None,
        **kwargs: Any,
    ) -> list[ChatMessage]:
        """
        Search for memories in a Supermemory namespace.

        With a `query`, runs a Supermemory search. Without a `query`, returns the namespace profile: durable facts
        (`static`) followed by recent context (`dynamic`).

        Forgetting a memory with `delete_memories` does not remove the stored content it came from, so `"chunks"` and
        `"hybrid"` searches can still return that content. Use `delete_documents` to remove it.

        :param query: Text query to search. If omitted, returns the namespace profile.
        :param namespace: Namespace to search, such as a user or project ID.
        :param filters: Haystack-style filters on the metadata passed when adding content. Supports `==`, `!=`, `>`,
            `>=`, `<`, `<=`, `in`, and `not in` comparisons combined with `AND` and `OR`, nested up to 5 levels.
            `>`, `>=`, `<`, and `<=` compare numbers only. See
            [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering).
        :param top_k: Maximum number of results to return for query searches, from 1 to 100. The profile is not
            truncated.
        :param search_mode: What to search: `"memories"`, `"chunks"`, or `"hybrid"`. If `None`, the store's
            `search_mode` is used.
        :param threshold: Minimum similarity score from 0 to 1 for a result to be returned. If `None`, the
            Supermemory default is used.
        :param rerank: Post-retrieval ranking. `"order"` improves result ordering, and `"aggregate"` also combines
            overlapping context. If `None`, results are not reranked.
        :param rewrite_query: Whether Supermemory expands and clarifies the query before searching, which improves
            recall for conversational queries and adds about 400 ms of latency. If `None`, the query is not rewritten.
        :param include_profile: Whether to also return the namespace profile with a query search. The profile comes
            first, followed by search results that are not already in it.
        :param buckets: Names of profile buckets to return with the profile, up to 50. Buckets are named profile
            sections, such as `"work"`, that you define in Supermemory. Each fact is returned once, and the buckets it
            belongs to are listed under `meta["supermemory"]["buckets"]`. If `None`, buckets are left out. Only used
            when the profile is returned.
        :param kwargs: Additional keyword arguments forwarded to the Supermemory client `search` method. They have no
            effect without a `query`.
        :returns: List of ChatMessage (system role) objects containing the retrieved memories. Metadata stored with
            the content is included in each message's meta. Supermemory fields such as `id`, `result_type`, and
            `similarity` are included under `meta["supermemory"]`. The `id` is `None` for summaries that Supermemory
            merged from several memories, which happens with `rerank="aggregate"` and in large profiles.
        :raises FilterError: If `filters` cannot be translated to a Supermemory filter.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        search_filter = normalize_filters(filters) if filters else None
        profile_request = self._profile_request(search_filter, buckets)
        profile: list[ChatMessage] = []
        if include_profile or not query:
            try:
                profile = self._profile_messages(self.client.profile(namespace, **profile_request), buckets)
            except Exception as e:
                msg = f"Failed to get the profile: {e}"
                raise SupermemoryMemoryStoreError(msg) from e
        if not query:
            return profile

        request = self._search_request(top_k, search_mode, threshold, rerank, rewrite_query, search_filter)
        try:
            response = self.client.search(namespace, query=query, **{**request, **kwargs})
        except Exception as e:
            msg = f"Failed to search memories: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return self._merge(profile, self._search_messages(response))

    async def search_memories_async(
        self,
        *,
        query: str | None = None,
        namespace: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
        search_mode: SearchMode | None = None,
        threshold: float | None = None,
        rerank: Rerank | None = None,
        rewrite_query: bool | None = None,
        include_profile: bool = False,
        buckets: list[str] | None = None,
        **kwargs: Any,
    ) -> list[ChatMessage]:
        """
        Asynchronously search for memories in a Supermemory namespace.

        See `search_memories` for the search behavior. With `include_profile`, the profile and the search are fetched
        concurrently.

        :param query: Text query to search. If omitted, returns the namespace profile.
        :param namespace: Namespace to search, such as a user or project ID.
        :param filters: Haystack-style filters on the metadata passed when adding content.
        :param top_k: Maximum number of results to return for query searches, from 1 to 100.
        :param search_mode: What to search: `"memories"`, `"chunks"`, or `"hybrid"`. If `None`, the store's
            `search_mode` is used.
        :param threshold: Minimum similarity score from 0 to 1 for a result to be returned.
        :param rerank: Post-retrieval ranking: `"none"`, `"order"`, or `"aggregate"`.
        :param rewrite_query: Whether Supermemory expands and clarifies the query before searching.
        :param include_profile: Whether to also return the namespace profile with a query search.
        :param buckets: Names of profile buckets to return with the profile. If `None`, buckets are left out.
        :param kwargs: Additional keyword arguments forwarded to the Supermemory client `search` method.
        :returns: List of ChatMessage (system role) objects containing the retrieved memories.
        :raises FilterError: If `filters` cannot be translated to a Supermemory filter.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        search_filter = normalize_filters(filters) if filters else None
        profile_request = self._profile_request(search_filter, buckets)
        if not query:
            try:
                return self._profile_messages(await self.async_client.profile(namespace, **profile_request), buckets)
            except Exception as e:
                msg = f"Failed to get the profile: {e}"
                raise SupermemoryMemoryStoreError(msg) from e

        request = self._search_request(top_k, search_mode, threshold, rerank, rewrite_query, search_filter)
        try:
            if include_profile:
                profile_response, response = await asyncio.gather(
                    self.async_client.profile(namespace, **profile_request),
                    self.async_client.search(namespace, query=query, **{**request, **kwargs}),
                )
                return self._merge(self._profile_messages(profile_response, buckets), self._search_messages(response))
            response = await self.async_client.search(namespace, query=query, **{**request, **kwargs})
        except Exception as e:
            msg = f"Failed to search memories: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return self._search_messages(response)

    def list_documents(
        self, *, namespace: str, filters: dict[str, Any] | None = None, limit: int = 10, page: int = 1
    ) -> list[dict[str, Any]]:
        """
        List the documents stored in a namespace, such as conversations, web pages, and files, newest first.

        :param namespace: Namespace to list, such as a user or project ID.
        :param filters: Haystack-style filters on the metadata passed when adding content. See `search_memories`.
        :param limit: Maximum number of documents to return, from 1 to 100.
        :param page: Page to return, starting at 1.
        :returns: One dictionary per document with the keys `id`, `title`, `type`, `status`, `created_at`, and
            `metadata`.
        :raises FilterError: If `filters` cannot be translated to a Supermemory filter.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        request = self._list_request(filters, limit, page)
        try:
            response = self.client.list(namespace, "documents", **request)
        except Exception as e:
            msg = f"Failed to list documents: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return self._documents(response)

    async def list_documents_async(
        self, *, namespace: str, filters: dict[str, Any] | None = None, limit: int = 10, page: int = 1
    ) -> list[dict[str, Any]]:
        """
        Asynchronously list the documents stored in a namespace, newest first.

        :param namespace: Namespace to list, such as a user or project ID.
        :param filters: Haystack-style filters on the metadata passed when adding content. See `search_memories`.
        :param limit: Maximum number of documents to return, from 1 to 100.
        :param page: Page to return, starting at 1.
        :returns: One dictionary per document with the keys `id`, `title`, `type`, `status`, `created_at`, and
            `metadata`.
        :raises FilterError: If `filters` cannot be translated to a Supermemory filter.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        request = self._list_request(filters, limit, page)
        try:
            response = await self.async_client.list(namespace, "documents", **request)
        except Exception as e:
            msg = f"Failed to list documents: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return self._documents(response)

    def delete_memories(self, *, memory_ids: list[str], namespace: str) -> int:
        """
        Forget memories by ID.

        Forgotten memories no longer appear in memory search results or the profile. Supermemory keeps their history
        for auditing. The content they were extracted from is kept, so use `delete_documents` to remove it.
        Use the `id` from `meta["supermemory"]` of memories returned by `search_memories`.

        :param memory_ids: IDs of the memories to forget, up to 500.
        :param namespace: Namespace the memories belong to.
        :returns: Number of memories forgotten. IDs that could not be forgotten are logged as warnings.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        if not memory_ids:
            return 0
        try:
            result = self.client.memories.forget(namespace, ids=memory_ids)
        except Exception as e:
            msg = f"Failed to delete memories: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return self._count_with_warnings(result, "memory")

    async def delete_memories_async(self, *, memory_ids: list[str], namespace: str) -> int:
        """
        Asynchronously forget memories by ID.

        :param memory_ids: IDs of the memories to forget, up to 500.
        :param namespace: Namespace the memories belong to.
        :returns: Number of memories forgotten. IDs that could not be forgotten are logged as warnings.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        if not memory_ids:
            return 0
        try:
            result = await self.async_client.memories.forget(namespace, ids=memory_ids)
        except Exception as e:
            msg = f"Failed to delete memories: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return self._count_with_warnings(result, "memory")

    def delete_documents(self, *, document_ids: list[str], namespace: str) -> int:
        """
        Delete documents, such as stored conversations, by ID, together with their chunks and extracted memories.

        :param document_ids: IDs of the documents to delete, up to 100, such as the `document_id` used with
            `add_memories` or the `id` returned by `list_documents`.
        :param namespace: Namespace the documents belong to.
        :returns: Number of documents deleted. IDs that could not be deleted are logged as warnings.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        if not document_ids:
            return 0
        try:
            result = self.client.documents.delete(namespace, ids=document_ids)
        except Exception as e:
            msg = f"Failed to delete documents: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return self._count_with_warnings(result, "document")

    async def delete_documents_async(self, *, document_ids: list[str], namespace: str) -> int:
        """
        Asynchronously delete documents by ID, together with their chunks and extracted memories.

        :param document_ids: IDs of the documents to delete, up to 100.
        :param namespace: Namespace the documents belong to.
        :returns: Number of documents deleted. IDs that could not be deleted are logged as warnings.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        if not document_ids:
            return 0
        try:
            result = await self.async_client.documents.delete(namespace, ids=document_ids)
        except Exception as e:
            msg = f"Failed to delete documents: {e}"
            raise SupermemoryMemoryStoreError(msg) from e
        return self._count_with_warnings(result, "document")

    def delete_all_memories(self, *, namespace: str) -> None:
        """
        Delete a namespace with all its documents, memories, and profile, such as everything stored for one user.

        Supermemory may finish the deletion in the background, so content can stay searchable for a short time.

        :param namespace: Namespace to delete.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        try:
            self.client.namespaces.delete(namespace)
        except Exception as e:
            msg = f"Failed to delete all memories: {e}"
            raise SupermemoryMemoryStoreError(msg) from e

    async def delete_all_memories_async(self, *, namespace: str) -> None:
        """
        Asynchronously delete a namespace with all its documents, memories, and profile.

        :param namespace: Namespace to delete.
        :raises SupermemoryMemoryStoreError: If the Supermemory API call fails.
        """
        try:
            await self.async_client.namespaces.delete(namespace)
        except Exception as e:
            msg = f"Failed to delete all memories: {e}"
            raise SupermemoryMemoryStoreError(msg) from e

    def _conversation_request(
        self,
        messages: list[ChatMessage],
        document_id: str | None,
        metadata: dict[str, Any] | None,
        metadata_fields: list[str] | None,
        include_tool_results: bool,
    ) -> dict[str, Any] | None:
        lines = []
        merged_metadata: dict[str, Any] = {}
        for message in messages:
            if message.meta.get("system_reminder"):
                continue
            if message.role in _STORED_ROLES and message.text:
                lines.append(f"{message.role.value.capitalize()}: {message.text}")
            elif include_tool_results and message.tool_call_result is not None:
                result = message.tool_call_result
                parts = [result.result] if isinstance(result.result, str) else result.result
                text = "\n".join(part if isinstance(part, str) else getattr(part, "text", "") for part in parts)
                lines.append(f"Tool ({result.origin.tool_name}): {text}")
            merged_metadata.update({key: message.meta[key] for key in metadata_fields or [] if key in message.meta})
        if not lines:
            logger.warning("No messages with text to add. Returning without calling Supermemory.")
            return None

        merged_metadata.update(metadata or {})
        request: dict[str, Any] = {"content": "\n\n".join(lines), "dreaming": self.dreaming}
        if document_id is not None:
            request["id"] = document_id
        if merged_metadata:
            request["metadata"] = merged_metadata
        return request

    def _content_request(
        self, content: str, document_id: str | None, metadata: dict[str, Any] | None
    ) -> dict[str, Any]:
        if not content.strip():
            msg = "content must not be empty."
            raise ValueError(msg)
        request: dict[str, Any] = {"content": content, "dreaming": self.dreaming}
        if document_id is not None:
            request["id"] = document_id
        if metadata:
            request["metadata"] = metadata
        return request

    def _file_request(self, source: str | Path | ByteStream, metadata: dict[str, Any] | None) -> dict[str, Any]:
        if isinstance(source, ByteStream):
            name = source.meta.get("file_name") or Path(source.meta.get("file_path") or "file").name
            file: tuple[str, bytes] | tuple[str, bytes, str] = (
                (name, source.data, source.mime_type) if source.mime_type else (name, source.data)
            )
        else:
            path = Path(source)
            file = (path.name, path.read_bytes())
        request: dict[str, Any] = {"file": file, "dreaming": self.dreaming}
        if metadata:
            request["metadata"] = json.dumps(metadata)
        return request

    def _search_request(
        self,
        top_k: int,
        search_mode: SearchMode | None,
        threshold: float | None,
        rerank: Rerank | None,
        rewrite_query: bool | None,
        search_filter: dict[str, Any] | None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {"limit": top_k, "search_mode": search_mode or self.search_mode}
        optional = {"filter": search_filter, "threshold": threshold, "rerank": rerank, "rewrite_query": rewrite_query}
        request.update({key: value for key, value in optional.items() if value is not None})
        return request

    @staticmethod
    def _profile_request(search_filter: dict[str, Any] | None, buckets: list[str] | None) -> dict[str, Any]:
        optional = {"filter": search_filter, "buckets": buckets}
        return {key: value for key, value in optional.items() if value}

    @staticmethod
    def _list_request(filters: dict[str, Any] | None, limit: int, page: int) -> dict[str, Any]:
        request: dict[str, Any] = {"limit": limit, "page": page}
        if filters:
            request["filter"] = normalize_filters(filters)
        return request

    @staticmethod
    def _documents(response: ListResponse) -> list[dict[str, Any]]:
        return [
            {
                "id": document.id,
                "title": document.title,
                "type": document.type,
                "status": document.system.status,
                "created_at": document.system.created_at,
                "metadata": document.metadata,
            }
            for document in response.documents
        ]

    @staticmethod
    def _search_messages(response: SearchResponse) -> list[ChatMessage]:
        result_messages = []
        for result in response.results:
            text = result.memory if result.memory is not None else result.chunk
            if not text:
                continue
            meta = dict(result.metadata or {})
            meta["supermemory"] = {
                "id": _memory_id(result.id),
                "result_type": "memory" if result.memory is not None else "chunk",
                "similarity": result.similarity,
                "is_inference": result.is_inference,
                "created_at": result.system.created_at,
                "updated_at": result.system.updated_at,
            }
            result_messages.append(ChatMessage.from_system(text=text, meta=meta))
        return result_messages

    @staticmethod
    def _profile_messages(response: ProfileResponse, buckets: list[str] | None) -> list[ChatMessage]:
        profile = response.profile
        sections: list[tuple[str, str | None, list[ProfileFact]]] = [
            ("profile_static", None, profile.static),
            ("profile_dynamic", None, profile.dynamic),
        ]
        sections += [("profile_bucket", name, profile.buckets.get(name, [])) for name in buckets or []]

        messages: list[ChatMessage] = []
        by_id: dict[str, ChatMessage] = {}
        for result_type, bucket, facts in sections:
            for fact in facts:
                memory_id = _memory_id(fact.id)
                message = by_id.get(memory_id) if memory_id else None
                if message is None:
                    meta = {"supermemory": {"id": memory_id, "result_type": result_type}}
                    message = ChatMessage.from_system(text=fact.memory, meta=meta)
                    messages.append(message)
                    if memory_id:
                        by_id[memory_id] = message
                if bucket:
                    message.meta["supermemory"].setdefault("buckets", []).append(bucket)
        return messages

    @staticmethod
    def _merge(profile: list[ChatMessage], results: list[ChatMessage]) -> list[ChatMessage]:
        profile_ids = {message.meta["supermemory"]["id"] for message in profile} - {None}
        return profile + [message for message in results if message.meta["supermemory"]["id"] not in profile_ids]

    @staticmethod
    def _count_with_warnings(result: ForgetResult | DeleteDocumentsResult, kind: str) -> int:
        for error in result.errors:
            logger.warning("Could not delete {kind} {id}: {error}", kind=kind, id=error.id, error=error.error)
        return result.count


def _memory_id(result_id: str) -> str | None:
    return None if result_id.startswith(_MERGED_SUMMARY_ID_PREFIX) else result_id
