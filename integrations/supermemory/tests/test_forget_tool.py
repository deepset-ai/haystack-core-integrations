# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from haystack.tools import Tool
from haystack.tools.errors import ToolInvocationError

from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore
from haystack_integrations.tools.supermemory import SupermemoryMemoryForgetTool


class TestSupermemoryMemoryForgetTool:
    def test_init_default(self, store):
        tool = SupermemoryMemoryForgetTool(memory_store=store)
        assert isinstance(tool, Tool)
        assert tool.name == "forget_memories"
        assert tool.parameters["required"] == ["memory_ids"]
        assert tool.inputs_from_state == {"namespace": "namespace"}

    def test_warm_up(self, store, mock_supermemory_class):
        SupermemoryMemoryForgetTool(memory_store=store).warm_up()
        assert store._client is mock_supermemory_class.return_value

    @pytest.mark.parametrize(
        ("count", "expected"),
        [(2, "Forgot 2 memories."), (1, "Forgot 1 of 2 memories. Only IDs listed as `memory id`")],
    )
    @pytest.mark.asyncio
    async def test_invoke(self, store, call, mock_store_method, count, expected):
        delete = mock_store_method("delete_memories", count)
        tool = SupermemoryMemoryForgetTool(memory_store=store)

        result = await call(tool, "invoke", memory_ids=["m1", "m2"], namespace="alice")

        assert result.startswith(expected)
        delete.assert_called_once_with(memory_ids=["m1", "m2"], namespace="alice")

    @pytest.mark.asyncio
    async def test_invoke_without_namespace_raises(self, store, call):
        tool = SupermemoryMemoryForgetTool(memory_store=store)
        with pytest.raises(ToolInvocationError, match="No namespace provided"):
            await call(tool, "invoke", memory_ids=["m1"])

    def test_to_dict_from_dict_round_trip(self, store):
        tool = SupermemoryMemoryForgetTool(
            memory_store=store, name="forget", description="Forget facts", inputs_from_state={"user_id": "namespace"}
        )

        data = tool.to_dict()
        assert data["type"] == "haystack_integrations.tools.supermemory.forget_tool.SupermemoryMemoryForgetTool"
        assert data["data"]["memory_store"] == store.to_dict()

        restored = SupermemoryMemoryForgetTool.from_dict(data)
        assert isinstance(restored.memory_store, SupermemoryMemoryStore)
        assert restored.to_dict() == data
