# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
from haystack.components.generators.utils import print_streaming_chunk
from haystack.dataclasses import ChatMessage, StreamingChunk
from haystack.tools import Tool
from haystack.utils.auth import Secret

from haystack_integrations.components.generators.mistral import MistralResponsesChatGenerator


def weather(city: str) -> str:
    """Get weather for a given city."""
    return f"The weather in {city} is sunny and 32°C"


@pytest.fixture
def tools():
    return [
        Tool(
            name="weather",
            description="useful to determine the weather in a given location",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            function=weather,
        )
    ]


class TestMistralResponsesChatGenerator:
    def test_init_default(self, monkeypatch):
        monkeypatch.setenv("MISTRAL_API_KEY", "test-api-key")
        component = MistralResponsesChatGenerator()

        assert component.api_key == Secret.from_env_var("MISTRAL_API_KEY")
        assert component.model == "mistral-small-latest"
        assert component.api_base_url == "https://api.mistral.ai/v1"
        assert component.organization is None
        assert component.streaming_callback is None
        assert component.generation_kwargs == {}
        assert component.tools is None

    def test_init_with_parameters(self, tools):
        component = MistralResponsesChatGenerator(
            api_key=Secret.from_token("test-api-key"),
            model="mistral-large-latest",
            streaming_callback=print_streaming_chunk,
            api_base_url="https://eu.mistral.example/v1",
            generation_kwargs={"reasoning": {"effort": "high"}},
            timeout=10.0,
            max_retries=2,
            tools=tools,
            tools_strict=True,
            http_client_kwargs={"proxy": "http://localhost:8080"},
        )

        assert component.model == "mistral-large-latest"
        assert component.streaming_callback is print_streaming_chunk
        assert component.api_base_url == "https://eu.mistral.example/v1"
        assert component.generation_kwargs == {"reasoning": {"effort": "high"}}
        assert component.timeout == 10.0
        assert component.max_retries == 2
        assert component.tools == tools
        assert component.tools_strict
        assert component.http_client_kwargs == {"proxy": "http://localhost:8080"}

    @pytest.mark.parametrize("param", ["reasoning_effort", "prompt_mode"])
    def test_init_warns_on_ignored_chat_completions_params(self, caplog, param):
        MistralResponsesChatGenerator(api_key=Secret.from_token("test-api-key"), generation_kwargs={param: "high"})

        assert f"The Mistral Responses API ignores the `{param}` parameter" in caplog.text

    def test_to_dict_from_dict(self, monkeypatch, tools):
        monkeypatch.setenv("CUSTOM_MISTRAL_KEY", "test-api-key")
        component = MistralResponsesChatGenerator(
            api_key=Secret.from_env_var("CUSTOM_MISTRAL_KEY"),
            model="mistral-large-latest",
            streaming_callback=print_streaming_chunk,
            api_base_url="https://eu.mistral.example/v1",
            generation_kwargs={"reasoning": {"effort": "high"}},
            timeout=10.0,
            max_retries=2,
            tools=tools,
            tools_strict=True,
            http_client_kwargs={"proxy": "http://localhost:8080"},
        )

        data = component.to_dict()

        assert data["type"] == (
            "haystack_integrations.components.generators.mistral.chat.responses_chat_generator."
            "MistralResponsesChatGenerator"
        )
        assert "organization" not in data["init_parameters"]
        assert data["init_parameters"]["api_key"] == {
            "type": "env_var",
            "env_vars": ["CUSTOM_MISTRAL_KEY"],
            "strict": True,
        }
        assert (
            data["init_parameters"]["streaming_callback"]
            == "haystack.components.generators.utils.print_streaming_chunk"
        )

        restored = MistralResponsesChatGenerator.from_dict(data)

        assert restored.api_key.resolve_value() == "test-api-key"
        assert restored.model == "mistral-large-latest"
        assert restored.streaming_callback is print_streaming_chunk
        assert restored.api_base_url == "https://eu.mistral.example/v1"
        assert restored.generation_kwargs == {"reasoning": {"effort": "high"}}
        assert restored.timeout == 10.0
        assert restored.max_retries == 2
        assert restored.tools == tools
        assert restored.tools_strict
        assert restored.http_client_kwargs == {"proxy": "http://localhost:8080"}


@pytest.mark.skipif(
    not os.environ.get("MISTRAL_API_KEY", None),
    reason="Export an env var called MISTRAL_API_KEY containing the Mistral API key to run this test.",
)
@pytest.mark.integration
class TestMistralResponsesChatGeneratorLive:
    def test_live_run_with_reasoning(self):
        component = MistralResponsesChatGenerator(generation_kwargs={"reasoning": {"effort": "high"}})
        reply = component.run([ChatMessage.from_user("What is 17 * 23?")])["replies"][0]

        assert "391" in reply.text
        assert reply.reasoning is not None
        assert reply.reasoning.reasoning_text

    def test_live_run_streaming_with_reasoning(self):
        chunks: list[StreamingChunk] = []
        component = MistralResponsesChatGenerator(
            generation_kwargs={"reasoning": {"effort": "high"}}, streaming_callback=chunks.append
        )
        reply = component.run([ChatMessage.from_user("What is 17 * 23?")])["replies"][0]

        assert "391" in reply.text
        assert reply.reasoning is not None
        assert reply.reasoning.reasoning_text
        assert any(chunk.reasoning for chunk in chunks)
        assert all(isinstance(chunk.content, str) for chunk in chunks)

    def test_live_run_with_tool_call_round_trip(self, tools):
        component = MistralResponsesChatGenerator(tools=tools)
        messages = [ChatMessage.from_user("What's the weather like in Paris? Use the weather tool.")]

        tool_call_reply = component.run(messages)["replies"][0]
        assert tool_call_reply.tool_calls
        tool_call = tool_call_reply.tool_calls[0]
        assert tool_call.tool_name == "weather"
        assert tool_call.arguments == {"city": "Paris"}

        tool_result = ChatMessage.from_tool(tool_result=weather(**tool_call.arguments), origin=tool_call)
        final_reply = component.run([*messages, tool_call_reply, tool_result])["replies"][0]
        assert "32" in final_reply.text or "sunny" in final_reply.text.lower()
