# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from haystack.tools.errors import ToolInvocationError

from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore
from haystack_integrations.tools.supermemory import SupermemoryDocumentDeleteTool


class TestSupermemoryDocumentDeleteTool:
    def test_init_default(self, store):
        tool = SupermemoryDocumentDeleteTool(memory_store=store)
        assert tool.name == "delete_documents"
        assert tool.parameters["required"] == ["document_ids"]
        assert tool.inputs_from_state == {"namespace": "namespace"}

    def test_warm_up(self, store, mock_supermemory_class):
        SupermemoryDocumentDeleteTool(memory_store=store).warm_up()
        assert store._client is mock_supermemory_class.return_value

    @pytest.mark.parametrize(
        ("count", "expected"),
        [(2, "Deleted 2 documents."), (1, "Deleted 1 of 2 documents. Check the remaining IDs")],
    )
    @pytest.mark.asyncio
    async def test_invoke(self, store, call, mock_store_method, count, expected):
        delete = mock_store_method("delete_documents", count)
        tool = SupermemoryDocumentDeleteTool(memory_store=store)

        result = await call(tool, "invoke", document_ids=["d1", "d2"], namespace="alice")

        assert result.startswith(expected)
        delete.assert_called_once_with(document_ids=["d1", "d2"], namespace="alice")

    @pytest.mark.asyncio
    async def test_invoke_without_namespace_raises(self, store, call):
        with pytest.raises(ToolInvocationError, match="No namespace provided"):
            await call(SupermemoryDocumentDeleteTool(memory_store=store), "invoke", document_ids=["d1"])

    def test_to_dict_from_dict_round_trip(self, store):
        tool = SupermemoryDocumentDeleteTool(
            memory_store=store, name="delete", inputs_from_state={"user_id": "namespace"}
        )

        data = tool.to_dict()
        assert data["type"] == (
            "haystack_integrations.tools.supermemory.document_delete_tool.SupermemoryDocumentDeleteTool"
        )

        restored = SupermemoryDocumentDeleteTool.from_dict(data)
        assert isinstance(restored.memory_store, SupermemoryMemoryStore)
        assert restored.to_dict() == data
