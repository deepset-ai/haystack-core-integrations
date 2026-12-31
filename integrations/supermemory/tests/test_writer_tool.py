# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from haystack.tools import Tool
from haystack.tools.errors import ToolInvocationError

from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore
from haystack_integrations.tools.supermemory import SupermemoryMemoryWriterTool


class TestSupermemoryMemoryWriterTool:
    def test_init_default(self, store):
        tool = SupermemoryMemoryWriterTool(memory_store=store)
        assert isinstance(tool, Tool)
        assert tool.name == "store_memory"
        assert tool.parameters["required"] == ["text"]
        assert tool.inputs_from_state == {"namespace": "namespace"}

    @pytest.mark.parametrize("text", ["Alice prefers tea.", "https://example.com/recipe"])
    @pytest.mark.asyncio
    async def test_invoke_stores_text_as_is(self, store, call, mock_store_method, text):
        add = mock_store_method("add_content", "doc_1")
        tool = SupermemoryMemoryWriterTool(memory_store=store)

        assert await call(tool, "invoke", text=text, namespace="alice") == "Stored the memory."
        add.assert_called_once_with(content=text, namespace="alice", dreaming="instant")

    @pytest.mark.asyncio
    async def test_invoke_with_the_dreaming_of_the_store(self, store, call, mock_store_method):
        add = mock_store_method("add_content", "doc_1")
        tool = SupermemoryMemoryWriterTool(memory_store=store, dreaming=None)

        await call(tool, "invoke", text="Alice prefers tea.", namespace="alice")
        add.assert_called_once_with(content="Alice prefers tea.", namespace="alice")

    @pytest.mark.asyncio
    async def test_invoke_with_blank_text_does_not_store(self, store, call, mock_store_method):
        add = mock_store_method("add_content", "doc_1")
        tool = SupermemoryMemoryWriterTool(memory_store=store)

        assert await call(tool, "invoke", text="  ", namespace="alice") == "Nothing to store."
        add.assert_not_called()

    @pytest.mark.asyncio
    async def test_invoke_without_namespace_raises(self, store, call):
        tool = SupermemoryMemoryWriterTool(memory_store=store)
        with pytest.raises(ToolInvocationError, match="No namespace provided"):
            await call(tool, "invoke", text="Alice prefers tea.")

    def test_to_dict_from_dict_round_trip(self, store):
        tool = SupermemoryMemoryWriterTool(
            memory_store=store,
            dreaming="dynamic",
            name="remember",
            description="Save a fact",
            inputs_from_state={"user_id": "namespace"},
        )

        data = tool.to_dict()
        assert data["type"] == "haystack_integrations.tools.supermemory.writer_tool.SupermemoryMemoryWriterTool"
        assert data["data"]["memory_store"] == store.to_dict()

        restored = SupermemoryMemoryWriterTool.from_dict(data)
        assert isinstance(restored.memory_store, SupermemoryMemoryStore)
        assert restored.to_dict() == data
