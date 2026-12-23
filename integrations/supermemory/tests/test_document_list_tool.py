# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime

import pytest
from haystack.tools.errors import ToolInvocationError

from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore
from haystack_integrations.tools.supermemory import SupermemoryDocumentListTool


def _document(document_id: str, title: str | None) -> dict:
    return {
        "id": document_id,
        "title": title,
        "type": "text",
        "status": "done",
        "created_at": datetime(2026, 12, 1, tzinfo=UTC),
        "metadata": {},
    }


class TestSupermemoryDocumentListTool:
    def test_init_default(self, store):
        tool = SupermemoryDocumentListTool(memory_store=store)
        assert tool.name == "list_documents"
        assert tool.limit == 10
        assert set(tool.parameters["properties"]) == {"page"}
        assert tool.inputs_from_state == {"namespace": "namespace"}

    def test_warm_up(self, store, mock_supermemory_class):
        SupermemoryDocumentListTool(memory_store=store).warm_up()
        assert store._client is mock_supermemory_class.return_value

    @pytest.mark.asyncio
    async def test_invoke_lists_documents_with_ids(self, store, call, mock_store_method):
        list_documents = mock_store_method("list_documents", [_document("chat-1", "Berlin"), _document("doc-2", None)])
        tool = SupermemoryDocumentListTool(memory_store=store, limit=2)

        result = await call(tool, "invoke", page=3, namespace="alice")

        assert result == (
            "- Berlin (document id: chat-1, type: text, status: done, added: 2026-12-01)\n"
            "- Untitled (document id: doc-2, type: text, status: done, added: 2026-12-01)\n"
            "There may be more documents on page 4."
        )
        list_documents.assert_called_once_with(namespace="alice", limit=2, page=3)

    @pytest.mark.asyncio
    async def test_invoke_without_documents(self, store, call, mock_store_method):
        list_documents = mock_store_method("list_documents", [])
        tool = SupermemoryDocumentListTool(memory_store=store)

        assert await call(tool, "invoke", namespace="alice") == "No documents found."
        list_documents.assert_called_once_with(namespace="alice", limit=10, page=1)

    @pytest.mark.asyncio
    async def test_invoke_without_namespace_raises(self, store, call):
        with pytest.raises(ToolInvocationError, match="No namespace provided"):
            await call(SupermemoryDocumentListTool(memory_store=store), "invoke")

    def test_to_dict_from_dict_round_trip(self, store):
        tool = SupermemoryDocumentListTool(
            memory_store=store, limit=25, name="list", inputs_from_state={"user_id": "namespace"}
        )

        data = tool.to_dict()
        assert data["type"] == "haystack_integrations.tools.supermemory.document_list_tool.SupermemoryDocumentListTool"

        restored = SupermemoryDocumentListTool.from_dict(data)
        assert isinstance(restored.memory_store, SupermemoryMemoryStore)
        assert restored.to_dict() == data
