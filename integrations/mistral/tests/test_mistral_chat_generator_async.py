import json
import os
from unittest.mock import AsyncMock, patch

import pytest
from haystack.dataclasses import (
    ChatMessage,
    ChatRole,
    ReasoningContent,
    StreamingChunk,
)
from haystack.tools import Tool
from haystack.utils.auth import Secret
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice as ChoiceChunk
from openai.types.chat.chat_completion_chunk import ChoiceDelta

from haystack_integrations.components.generators.mistral.chat.chat_generator import (
    MistralChatGenerator,
)


@pytest.fixture
def chat_messages():
    return [
        ChatMessage.from_system("You are a helpful assistant"),
        ChatMessage.from_user("What's the capital of France"),
    ]


def weather(city: str):
    """Get weather for a given city."""
    return f"The weather in {city} is sunny and 32°C"


@pytest.fixture
def tools():
    tool_parameters = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }
    tool = Tool(
        name="weather",
        description="useful to determine the weather in a given location",
        parameters=tool_parameters,
        function=weather,
    )

    return [tool]


@pytest.fixture
def mock_async_chat_completion():
    """
    Mock the Async OpenAI API completion response and reuse it for async tests
    """
    with patch(
        "openai.resources.chat.completions.AsyncCompletions.create",
        new_callable=AsyncMock,
    ) as mock_chat_completion_create:
        mock_response = type("MockRawResponse", (), {})()
        mock_response.text = json.dumps(
            {
                "id": "foo",
                "model": "mistral-small-latest",
                "object": "chat.completion",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello world!"},
                    }
                ],
                "created": 1234567890,
                "usage": {"prompt_tokens": 57, "completion_tokens": 40, "total_tokens": 97},
            }
        )
        mock_chat_completion_create.return_value = mock_response
        yield mock_chat_completion_create


class TestMistralChatGeneratorAsync:
    @pytest.mark.asyncio
    async def test_warm_up_async(self, monkeypatch):
        monkeypatch.setenv("MISTRAL_API_KEY", "test-api-key")
        component = MistralChatGenerator()
        await component.warm_up_async()

        assert isinstance(component.async_client, AsyncOpenAI)
        assert component.async_client.api_key == "test-api-key"
        assert component.async_client.base_url == "https://api.mistral.ai/v1/"

    @pytest.mark.asyncio
    async def test_run_async(self, chat_messages, mock_async_chat_completion, monkeypatch):  # noqa: ARG002
        monkeypatch.setenv("MISTRAL_API_KEY", "fake-api-key")
        component = MistralChatGenerator()
        response = await component.run_async(chat_messages)

        # check that the component returns the correct ChatMessage response
        assert isinstance(response, dict)
        assert "replies" in response
        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert [isinstance(reply, ChatMessage) for reply in response["replies"]]

    @pytest.mark.asyncio
    async def test_run_async_with_params(self, chat_messages, mock_async_chat_completion, monkeypatch):
        monkeypatch.setenv("MISTRAL_API_KEY", "fake-api-key")
        component = MistralChatGenerator(generation_kwargs={"max_tokens": 10, "temperature": 0.5})
        response = await component.run_async(chat_messages)

        # check that the component calls the OpenAI API with the correct parameters
        _, kwargs = mock_async_chat_completion.call_args
        assert kwargs["max_tokens"] == 10
        assert kwargs["temperature"] == 0.5

        # check that the component returns the correct response
        assert isinstance(response, dict)
        assert "replies" in response
        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert [isinstance(reply, ChatMessage) for reply in response["replies"]]

    @pytest.mark.asyncio
    async def test_run_async_with_generation_kwargs(self, chat_messages, mock_async_chat_completion, monkeypatch):
        monkeypatch.setenv("MISTRAL_API_KEY", "fake-api-key")
        component = MistralChatGenerator(generation_kwargs={"max_tokens": 10, "temperature": 0.5})
        await component.run_async(chat_messages, generation_kwargs={"temperature": 0.9})

        _, kwargs = mock_async_chat_completion.call_args
        assert kwargs["max_tokens"] == 10
        assert kwargs["temperature"] == 0.9

    @pytest.mark.skipif(
        not os.environ.get("MISTRAL_API_KEY", None),
        reason="Export an env var called MISTRAL_API_KEY containing the OpenAI API key to run this test.",
    )
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_live_run_async(self):
        chat_messages = [ChatMessage.from_user("What's the capital of France")]
        component = MistralChatGenerator()
        results = await component.run_async(chat_messages)
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert "Paris" in message.text
        assert "mistral-small-latest" in message.meta["model"]
        assert message.meta["finish_reason"] == "stop"

    @pytest.mark.skipif(
        not os.environ.get("MISTRAL_API_KEY", None),
        reason="Export an env var called MISTRAL_API_KEY containing the OpenAI API key to run this test.",
    )
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_live_run_streaming_async(self):
        counter = 0
        responses = ""

        async def callback(chunk: StreamingChunk):
            nonlocal counter
            nonlocal responses
            counter += 1
            responses += chunk.content if chunk.content else ""

        component = MistralChatGenerator(streaming_callback=callback)
        results = await component.run_async([ChatMessage.from_user("What's the capital of France?")])

        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert "Paris" in message.text

        assert "mistral-small-latest" in message.meta["model"]
        assert message.meta["finish_reason"] == "stop"

        assert counter > 1
        assert "Paris" in responses

    @pytest.mark.skipif(
        not os.environ.get("MISTRAL_API_KEY", None),
        reason="Export an env var called MISTRAL_API_KEY containing the OpenAI API key to run this test.",
    )
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_live_run_with_tools_and_response_async(self, tools):
        """
        Integration test that the MistralChatGenerator component can run with tools and get a response.
        """
        initial_messages = [ChatMessage.from_user("What's the weather like in Paris?")]
        component = MistralChatGenerator(tools=tools)
        results = await component.run_async(messages=initial_messages, generation_kwargs={"tool_choice": "any"})

        assert len(results["replies"]) > 0, "No replies received"

        # Find the message with tool calls
        tool_message = None
        for message in results["replies"]:
            if message.tool_call:
                tool_message = message
                break

        assert tool_message is not None, "No message with tool call found"
        assert isinstance(tool_message, ChatMessage), "Tool message is not a ChatMessage instance"
        assert ChatMessage.is_from(tool_message, ChatRole.ASSISTANT), "Tool message is not from the assistant"

        tool_call = tool_message.tool_call
        assert tool_call.id, "Tool call does not contain value for 'id' key"
        assert tool_call.tool_name == "weather"
        assert tool_call.arguments == {"city": "Paris"}
        assert tool_message.meta["finish_reason"] == "tool_calls"

        new_messages = [
            initial_messages[0],
            tool_message,
            ChatMessage.from_tool(tool_result="22° C", origin=tool_call),
        ]
        # Pass the tool result to the model to get the final response
        results = await component.run_async(new_messages)

        assert len(results["replies"]) == 1
        final_message = results["replies"][0]
        assert not final_message.tool_call
        assert len(final_message.text) > 0
        assert "paris" in final_message.text.lower()

    @pytest.mark.skipif(
        not os.environ.get("MISTRAL_API_KEY", None),
        reason="Export an env var called MISTRAL_API_KEY containing the OpenAI API key to run this test.",
    )
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_live_run_with_tools_streaming_async(self, tools):
        """
        Integration test that the MistralChatGenerator component can run with tools and streaming.
        """

        counter = 0
        tool_calls = []

        async def callback(chunk: StreamingChunk):
            nonlocal counter
            nonlocal tool_calls
            counter += 1
            if chunk.meta.get("tool_calls"):
                tool_calls.extend(chunk.meta["tool_calls"])

        component = MistralChatGenerator(tools=tools, streaming_callback=callback)
        results = await component.run_async(
            [ChatMessage.from_user("What's the weather like in Paris?")],
            generation_kwargs={"tool_choice": "any"},
        )

        assert len(results["replies"]) > 0, "No replies received"
        assert counter > 1, "Streaming callback was not called multiple times"
        assert tool_calls, "No tool calls received in streaming"

        # Find the message with tool calls
        tool_message = None
        for message in results["replies"]:
            if message.tool_call:
                tool_message = message
                break

        assert tool_message is not None, "No message with tool call found"
        assert isinstance(tool_message, ChatMessage), "Tool message is not a ChatMessage instance"
        assert ChatMessage.is_from(tool_message, ChatRole.ASSISTANT), "Tool message is not from the assistant"

        tool_call = tool_message.tool_call
        assert tool_call.id, "Tool call does not contain value for 'id' key"
        assert tool_call.tool_name == "weather"
        assert tool_call.arguments == {"city": "Paris"}
        assert tool_message.meta["finish_reason"] == "tool_calls"

    @pytest.mark.skipif(
        not os.environ.get("MISTRAL_API_KEY", None),
        reason="Export an env var called MISTRAL_API_KEY containing the Mistral API key to run this test.",
    )
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_live_run_async_with_reasoning(self):
        chat_messages = [ChatMessage.from_user("If x + 3 = 7, what is x?")]
        component = MistralChatGenerator(generation_kwargs={"reasoning_effort": "high"})
        results = await component.run_async(chat_messages)

        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert message.reasoning is not None
        assert message.reasoning.reasoning_text
        assert message.text
        assert "4" in message.text
        assert message.meta["finish_reason"] == "stop"

    @pytest.mark.asyncio
    async def test_run_async_with_reasoning(self, chat_messages, monkeypatch):
        monkeypatch.setenv("MISTRAL_API_KEY", "fake-api-key")

        mock_response = type("MockRawResponse", (), {})()
        mock_response.text = json.dumps(
            {
                "id": "test-reasoning-async",
                "model": "mistral-small-latest",
                "object": "chat.completion",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "thinking",
                                    "thinking": [{"type": "text", "text": "Async reasoning content."}],
                                },
                                {"type": "text", "text": "Async answer."},
                            ],
                        },
                    }
                ],
                "created": 1234567890,
                "usage": {"prompt_tokens": 10, "completion_tokens": 50, "total_tokens": 60},
            }
        )

        with patch(
            "openai.resources.chat.completions.AsyncCompletions.create",
            new_callable=AsyncMock,
        ) as mock_create:
            mock_create.return_value = mock_response
            component = MistralChatGenerator()
            response = await component.run_async(chat_messages)

        assert len(response["replies"]) == 1
        msg = response["replies"][0]
        assert msg.text == "Async answer."
        assert msg.reasoning is not None
        assert msg.reasoning.reasoning_text == "Async reasoning content."

    @pytest.mark.asyncio
    async def test_run_async_empty_messages(self, monkeypatch):
        monkeypatch.setenv("MISTRAL_API_KEY", "fake-api-key")
        component = MistralChatGenerator()
        response = await component.run_async([])
        assert response == {"replies": []}

    @pytest.mark.asyncio
    async def test_handle_async_stream_response_with_thinking_blocks(self):
        def make_chunk(content, role=None, finish_reason=None):
            # the OpenAI SDK builds stream chunks without validation, so Mistral's list `content` stays a list
            delta = ChoiceDelta.model_construct(role=role, content=content, tool_calls=None)
            choice = ChoiceChunk.model_construct(index=0, delta=delta, finish_reason=finish_reason, logprobs=None)
            return ChatCompletionChunk.model_construct(
                id="1", object="chat.completion.chunk", created=0, model="mistral-large-latest", choices=[choice]
            )

        async def stream():
            yield make_chunk("", role="assistant")
            # the switch from thinking to text arrives as both blocks in one delta
            yield make_chunk(
                [
                    {
                        "type": "thinking",
                        "thinking": [{"type": "text", "text": "The user says hello."}],
                        "closed": True,
                    },
                    {"type": "text", "text": "Hello"},
                ]
            )
            yield make_chunk("! How can I help?", finish_reason="stop")

        received: list[StreamingChunk] = []

        async def async_callback(chunk: StreamingChunk):
            received.append(chunk)

        llm = MistralChatGenerator(api_key=Secret.from_token("test-api-key"))
        result = (await llm._handle_async_stream_response(stream(), async_callback))[0]  # type: ignore

        assert [(c.content, c.reasoning, c.index, c.start) for c in received] == [
            ("", None, None, False),
            ("", ReasoningContent(reasoning_text="The user says hello."), 0, True),
            ("Hello", None, 1, True),
            ("! How can I help?", None, 1, False),
        ]
        assert result.text == "Hello! How can I help?"
        assert result.reasoning == ReasoningContent(reasoning_text="The user says hello.")
