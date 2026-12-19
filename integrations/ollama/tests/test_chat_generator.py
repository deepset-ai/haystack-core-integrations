import json
from typing import Annotated
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from haystack.components.generators.utils import print_streaming_chunk
from haystack.dataclasses import (
    ChatMessage,
    ChatRole,
    ComponentInfo,
    ImageContent,
    StreamingChunk,
    TextContent,
    ToolCall,
)
from haystack.tools import Tool, tool
from haystack.tools.toolset import Toolset
from ollama._types import ChatResponse, Message, ResponseError

from haystack_integrations.components.generators.ollama.chat.chat_generator import (
    OllamaChatGenerator,
    _build_chunk,
    _convert_chatmessage_to_ollama_format,
    _convert_chatmessages_to_ollama_format,
    _convert_ollama_response_to_chatmessage,
)


@tool
def weather(city: Annotated[str, "The city to get the weather for"]) -> str:
    """Get the weather in a given city."""
    return f"The weather in {city} is sunny"


@pytest.fixture
def tools():
    return [weather]


class TestUtils:
    def test_convert_chatmessage_to_ollama_format(self):
        message = ChatMessage.from_system("You are good assistant")
        assert _convert_chatmessage_to_ollama_format(message) == {
            "role": "system",
            "content": "You are good assistant",
        }

        message = ChatMessage.from_user("I have a question")
        assert _convert_chatmessage_to_ollama_format(message) == {
            "role": "user",
            "content": "I have a question",
        }

        message = ChatMessage.from_assistant(
            text="I have an answer", reasoning="I thought about it", meta={"finish_reason": "stop"}
        )
        assert _convert_chatmessage_to_ollama_format(message) == {
            "role": "assistant",
            "content": "I have an answer",
            "thinking": "I thought about it",
        }

        message = ChatMessage.from_assistant(
            tool_calls=[ToolCall(id="123", tool_name="weather", arguments={"city": "Paris"})]
        )
        assert _convert_chatmessage_to_ollama_format(message) == {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "weather", "arguments": {"city": "Paris"}},
                }
            ],
        }

        tool_result = json.dumps({"weather": "sunny", "temperature": "25"})
        message = ChatMessage.from_tool(
            tool_result=tool_result,
            origin=ToolCall(tool_name="weather", arguments={"city": "Paris"}),
        )
        assert _convert_chatmessage_to_ollama_format(message) == {
            "role": "tool",
            "content": tool_result,
            "tool_name": "weather",
        }

    def test_convert_chatmessage_to_ollama_format_tool_result_text_content(self):
        origin = ToolCall(tool_name="lookup", arguments={})

        single_block = ChatMessage.from_tool(tool_result=[TextContent(text="Paris")], origin=origin)
        assert _convert_chatmessage_to_ollama_format(single_block) == {
            "role": "tool",
            "content": "Paris",
            "tool_name": "lookup",
        }

        multi_block = ChatMessage.from_tool(
            tool_result=[TextContent(text="Pa"), TextContent(text="ris")],
            origin=origin,
        )
        assert _convert_chatmessage_to_ollama_format(multi_block) == {
            "role": "tool",
            "content": "Paris",
            "tool_name": "lookup",
        }

        empty_blocks = ChatMessage.from_tool(tool_result=[], origin=origin)
        assert _convert_chatmessage_to_ollama_format(empty_blocks) == {
            "role": "tool",
            "content": "",
            "tool_name": "lookup",
        }

    def test_convert_chatmessage_to_ollama_format_tool_result_non_text_raises(self):
        base64_image_string = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
        )
        origin = ToolCall(tool_name="lookup", arguments={})
        message = ChatMessage.from_tool(
            tool_result=[TextContent(text="Paris"), ImageContent(base64_image=base64_image_string)],
            origin=origin,
        )
        with pytest.raises(ValueError, match="TextContent"):
            _convert_chatmessage_to_ollama_format(message)

    def test_convert_chatmessage_to_ollama_format_image(self):
        base64_image_string = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
        )
        image_content = ImageContent(base64_image=base64_image_string)

        message = ChatMessage.from_user(
            content_parts=[
                "Describe the following images",
                image_content,
                image_content,
            ]
        )
        assert _convert_chatmessage_to_ollama_format(message) == {
            "role": "user",
            "content": "Describe the following images",
            "images": [base64_image_string, base64_image_string],
        }

    def test_convert_contentless_assistant_message_to_ollama_format(self):
        # A Chat Generator that discards a malformed tool call returns a reply with no content parts
        message = ChatMessage.from_assistant(text=None)
        assert _convert_chatmessage_to_ollama_format(message) == {"role": "assistant", "content": ""}

    def test_convert_reasoning_only_assistant_message_to_ollama_format(self):
        message = ChatMessage.from_assistant(reasoning="only reasoning")
        assert _convert_chatmessage_to_ollama_format(message) == {
            "role": "assistant",
            "content": "",
            "thinking": "only reasoning",
        }

    @pytest.mark.parametrize(
        "last_message",
        [ChatMessage.from_assistant(text=None), ChatMessage.from_assistant(reasoning="only reasoning")],
    )
    def test_convert_chatmessages_to_ollama_format_drops_trailing_empty_assistant(self, last_message):
        messages = [ChatMessage.from_user("Hi"), ChatMessage.from_assistant(text=None), last_message]
        assert _convert_chatmessages_to_ollama_format(messages=messages) == [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": ""},
        ]

    def test_convert_chatmessages_to_ollama_format_keeps_trailing_assistant_with_tool_calls(self):
        tool_call = ToolCall(tool_name="weather", arguments={"city": "Paris"})
        messages = [ChatMessage.from_user("Hi"), ChatMessage.from_assistant(tool_calls=[tool_call])]
        assert _convert_chatmessages_to_ollama_format(messages=messages)[-1] == {
            "role": "assistant",
            "tool_calls": [{"type": "function", "function": {"name": "weather", "arguments": {"city": "Paris"}}}],
        }

    def test_convert_chatmessage_to_ollama_invalid(self):
        message = ChatMessage(_role=ChatRole.USER, _content=[])
        with pytest.raises(ValueError):
            _convert_chatmessage_to_ollama_format(message)

        message = ChatMessage(
            _role=ChatRole.ASSISTANT,
            _content=[
                TextContent(text="I have an answer"),
                TextContent(text="I have another answer"),
            ],
        )
        with pytest.raises(ValueError):
            _convert_chatmessage_to_ollama_format(message)

    def test_convert_ollama_response_to_chatmessage(self):
        ollama_response = ChatResponse(
            model="some_model",
            created_at="2023-12-12T14:13:43.416799Z",
            message={"role": "assistant", "content": "Hello! How are you today?"},
            done=True,
            done_reason="stop",
            total_duration=5191566416,
            load_duration=2154458,
            prompt_eval_count=26,
            prompt_eval_duration=383809000,
            eval_count=298,
            eval_duration=4799921000,
        )

        observed = _convert_ollama_response_to_chatmessage(ollama_response)

        assert observed.role == "assistant"
        assert observed.text == "Hello! How are you today?"

        expected_data = {
            "finish_reason": "stop",
            "usage": {
                "completion_tokens": 298,
                "prompt_tokens": 26,
                "total_tokens": 324,
            },
            "completion_start_time": "2023-12-12T14:13:43.416799Z",
            "load_duration": 2154458,
            "total_duration": 5191566416,
            "eval_duration": 4799921000,
            "prompt_eval_duration": 383809000,
            "done": True,
            "model": "some_model",
        }

        if "logprobs" in observed.meta:
            expected_data["logprobs"] = None

        assert observed.meta == expected_data

    @pytest.mark.parametrize("counts", [{}, {"prompt_eval_count": 7}, {"eval_count": 3}])
    def test_response_with_incomplete_token_counts(self, counts):
        response = ChatResponse(
            message=Message(role="assistant", content="Hello"), done=True, done_reason="stop", **counts
        )

        reply = _convert_ollama_response_to_chatmessage(response)

        assert reply.text == "Hello"
        assert reply.meta["finish_reason"] == "stop"
        assert "usage" not in reply.meta
        for key, value in counts.items():
            assert reply.meta[key] == value

    def test_streaming_response_with_zero_completion_tokens(self):
        response = ChatResponse(
            message=Message(role="assistant", content=""), done=True, prompt_eval_count=7, eval_count=0
        )

        result = OllamaChatGenerator()._handle_streaming_response(iter([response]), None)

        assert result["replies"][0].meta["usage"] == {"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 7}

    def test_convert_ollama_response_to_chatmessage_with_tools(self):
        model = "some_model"

        ollama_response = ChatResponse(
            model=model,
            created_at="2023-12-12T14:13:43.416799Z",
            message={
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_current_weather",
                            "arguments": {"format": "celsius", "location": "Paris, FR"},
                        }
                    }
                ],
            },
            done=True,
            total_duration=5191566416,
            load_duration=2154458,
            prompt_eval_count=26,
            prompt_eval_duration=383809000,
            eval_count=298,
            eval_duration=4799921000,
        )

        observed = _convert_ollama_response_to_chatmessage(ollama_response)

        assert observed.role == "assistant"
        assert observed.text is None
        assert observed.tool_call == ToolCall(
            tool_name="get_current_weather",
            arguments={"format": "celsius", "location": "Paris, FR"},
        )

    def test_convert_ollama_response_to_chatmessage_with_repeated_tool(self):
        ollama_response = ChatResponse(
            model="some_model",
            created_at="2023-12-12T14:13:43.416799Z",
            message={
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "weather", "arguments": {"city": "Paris"}}},
                    {"function": {"name": "weather", "arguments": {"city": "London"}}},
                ],
            },
            done=True,
            total_duration=5191566416,
            load_duration=2154458,
            prompt_eval_count=26,
            prompt_eval_duration=383809000,
            eval_count=298,
            eval_duration=4799921000,
        )

        observed = _convert_ollama_response_to_chatmessage(ollama_response)

        assert len(observed.tool_calls) == 2
        assert observed.tool_calls[0] == ToolCall(tool_name="weather", arguments={"city": "Paris"})
        assert observed.tool_calls[1] == ToolCall(tool_name="weather", arguments={"city": "London"})

    def test_build_chunk(self):
        generator = OllamaChatGenerator()

        mock_chunk_response = Mock()
        mock_chunk_response.model_dump.return_value = {
            "message": {"role": "assistant", "content": "Hello world"},
            "model": "llama2",
            "created_at": "2023-12-12T14:13:43.416799Z",
            "done": False,
        }

        component_info = ComponentInfo.from_component(generator)

        chunk = _build_chunk(mock_chunk_response, component_info, index=1, tool_call_index=0)

        assert isinstance(chunk, StreamingChunk)
        assert chunk.content == "Hello world"
        assert chunk.component_info == component_info
        assert chunk.meta["role"] == "assistant"
        assert chunk.meta["model"] == "llama2"
        assert chunk.meta["created_at"] == "2023-12-12T14:13:43.416799Z"
        assert chunk.meta["done"] is False
        assert "tool_calls" not in chunk.meta

    @pytest.mark.parametrize(("done_reason", "expected"), [("stop", "stop"), ("length", "length"), ("load", None)])
    def test_finish_reason_mapping(self, done_reason, expected):
        ollama_response = ChatResponse(
            model="some_model",
            created_at="2023-12-12T14:13:43.416799Z",
            message={"role": "assistant", "content": "Hello"},
            done=True,
            done_reason=done_reason,
            prompt_eval_count=26,
            eval_count=298,
        )
        component_info = ComponentInfo.from_component(OllamaChatGenerator())

        message = _convert_ollama_response_to_chatmessage(ollama_response)
        chunk = _build_chunk(ollama_response, component_info, index=0, tool_call_index=0)

        assert message.meta["finish_reason"] == expected
        assert chunk.finish_reason == expected

    def test_handle_streaming_response(self):
        ollama_chunks = [
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T15:27:09.265818Z",
                done=False,
                message=Message(role="assistant", content="The capital"),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T15:27:09.265818Z",
                done=False,
                message=Message(role="assistant", content=" of Jordan is Amman."),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T15:27:09.355211Z",
                done=True,
                done_reason="stop",
                total_duration=1303416458,
                load_duration=953922333,
                prompt_eval_count=22,
                prompt_eval_duration=254166208,
                eval_count=3,
                eval_duration=92965792,
                message=Message(role="assistant", content=""),
            ),
        ]

        generator = OllamaChatGenerator()
        streaming_chunks = []

        def test_callback(chunk: StreamingChunk):
            streaming_chunks.append(chunk)

        response = generator._handle_streaming_response(ollama_chunks, test_callback)
        assert response["replies"][0].text == "The capital of Jordan is Amman."
        assert response["replies"][0].tool_calls == []
        assert response["replies"][0].meta["finish_reason"] == "stop"
        assert response["replies"][0].meta["model"] == "qwen3:0.6b"

        assert len(streaming_chunks) == 3
        assert streaming_chunks[0].content == "The capital"
        assert streaming_chunks[1].content == " of Jordan is Amman."
        assert streaming_chunks[2].content == ""
        assert streaming_chunks[0].start is True
        assert streaming_chunks[1].start is False
        assert streaming_chunks[2].start is False

    def test_handle_streaming_response_with_thinking(self):
        ollama_chunks = [
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T15:27:09.265818Z",
                done=False,
                message=Message(role="assistant", content="", thinking="Let me think"),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T15:27:09.265818Z",
                done=False,
                message=Message(role="assistant", content="", thinking=" about this."),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T15:27:09.265818Z",
                done=False,
                message=Message(role="assistant", content="The capital"),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T15:27:09.265818Z",
                done=False,
                message=Message(role="assistant", content=" is Amman."),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T15:27:09.355211Z",
                done=True,
                done_reason="stop",
                total_duration=1303416458,
                load_duration=953922333,
                prompt_eval_count=22,
                prompt_eval_duration=254166208,
                eval_count=3,
                eval_duration=92965792,
                message=Message(role="assistant", content=""),
            ),
        ]

        generator = OllamaChatGenerator()
        streaming_chunks = []

        def test_callback(chunk: StreamingChunk):
            streaming_chunks.append(chunk)

        response = generator._handle_streaming_response(ollama_chunks, test_callback)
        assert response["replies"][0].text == "The capital is Amman."
        assert response["replies"][0].reasoning.reasoning_text == "Let me think about this."

        assert len(streaming_chunks) == 5
        # First reasoning chunk: start=True
        assert streaming_chunks[0].start is True
        assert streaming_chunks[0].reasoning.reasoning_text == "Let me think"
        # Second reasoning chunk: start=False
        assert streaming_chunks[1].start is False
        # First content chunk after reasoning: start=True
        assert streaming_chunks[2].start is True
        assert streaming_chunks[2].content == "The capital"
        # Remaining content chunks: start=False
        assert streaming_chunks[3].start is False
        assert streaming_chunks[4].start is False

    def test_handle_streaming_response_tool_calls(self):
        ollama_chunks = [
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T14:48:03.471292Z",
                done=False,
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(
                                name="calculator", arguments={"expression": "7 * (4 + 2)"}
                            )
                        )
                    ],
                ),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T14:48:03.660179Z",
                done=False,
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(function=Message.ToolCall.Function(name="factorial", arguments={"n": 5}))
                    ],
                ),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T14:48:03.678729Z",
                done=True,
                done_reason="stop",
                total_duration=774786292,
                load_duration=43608375,
                prompt_eval_count=217,
                prompt_eval_duration=312974541,
                eval_count=46,
                eval_duration=417069750,
                message=Message(role="assistant", content=""),
            ),
        ]

        generator = OllamaChatGenerator()
        streaming_chunks = []

        def test_callback(chunk: StreamingChunk):
            streaming_chunks.append(chunk)

        result = generator._handle_streaming_response(ollama_chunks, test_callback)
        assert result["replies"][0].text is None
        assert result["replies"][0].tool_calls[0].tool_name == "calculator"
        assert result["replies"][0].tool_calls[0].arguments == {"expression": "7 * (4 + 2)"}
        assert result["replies"][0].tool_calls[0].id is None
        assert result["replies"][0].tool_calls[1].tool_name == "factorial"
        assert result["replies"][0].tool_calls[1].arguments == {"n": 5}
        assert result["replies"][0].tool_calls[1].id is None
        assert result["replies"][0].meta["finish_reason"] == "stop"
        assert result["replies"][0].meta["model"] == "qwen3:0.6b"

        assert len(streaming_chunks) == 3
        for chunk in streaming_chunks:
            assert len(chunk.content) == 0
        assert streaming_chunks[0].start is True
        assert streaming_chunks[1].start is True
        assert streaming_chunks[2].start is False
        expected = {
            "index": 1,
            "arguments": '{"expression": "7 * (4 + 2)"}',
            "id": None,
            "tool_name": "calculator",
            "extra": None,
        }
        assert streaming_chunks[0].tool_calls[0].to_dict() == expected

        expected = {
            "index": 2,
            "tool_name": "factorial",
            "arguments": '{"n": 5}',
            "id": None,
            "extra": None,
        }
        assert streaming_chunks[1].tool_calls[0].to_dict() == expected
        assert len(streaming_chunks[2].tool_calls) == 0

    def test_handle_streaming_response_repeated_tool_calls(self):
        ollama_chunks = [
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T14:48:03.471292Z",
                done=False,
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(name="weather", arguments={"city": "Paris"})
                        )
                    ],
                ),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T14:48:03.660179Z",
                done=False,
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(name="weather", arguments={"city": "London"})
                        )
                    ],
                ),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T14:48:03.678729Z",
                done=True,
                done_reason="stop",
                total_duration=774786292,
                load_duration=43608375,
                prompt_eval_count=217,
                prompt_eval_duration=312974541,
                eval_count=46,
                eval_duration=417069750,
                message=Message(role="assistant", content=""),
            ),
        ]

        generator = OllamaChatGenerator()
        result = generator._handle_streaming_response(ollama_chunks, None)

        assert len(result["replies"][0].tool_calls) == 2
        assert result["replies"][0].tool_calls[0].tool_name == "weather"
        assert result["replies"][0].tool_calls[0].arguments == {"city": "Paris"}
        assert result["replies"][0].tool_calls[0].id is None
        assert result["replies"][0].tool_calls[1].tool_name == "weather"
        assert result["replies"][0].tool_calls[1].arguments == {"city": "London"}
        assert result["replies"][0].tool_calls[1].id is None

    @pytest.mark.asyncio
    async def test_handle_streaming_response_async_repeated_tool_calls(self):
        ollama_chunks = [
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T14:48:03.471292Z",
                done=False,
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(name="weather", arguments={"city": "Paris"})
                        )
                    ],
                ),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T14:48:03.660179Z",
                done=False,
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(name="weather", arguments={"city": "London"})
                        )
                    ],
                ),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T14:48:03.678729Z",
                done=True,
                done_reason="stop",
                total_duration=774786292,
                load_duration=43608375,
                prompt_eval_count=217,
                prompt_eval_duration=312974541,
                eval_count=46,
                eval_duration=417069750,
                message=Message(role="assistant", content=""),
            ),
        ]

        async def async_chunks():
            for chunk in ollama_chunks:
                yield chunk

        generator = OllamaChatGenerator()
        result = await generator._handle_streaming_response_async(async_chunks(), None)

        assert len(result["replies"][0].tool_calls) == 2
        assert result["replies"][0].tool_calls[0].tool_name == "weather"
        assert result["replies"][0].tool_calls[0].arguments == {"city": "Paris"}
        assert result["replies"][0].tool_calls[0].id is None
        assert result["replies"][0].tool_calls[1].tool_name == "weather"
        assert result["replies"][0].tool_calls[1].arguments == {"city": "London"}
        assert result["replies"][0].tool_calls[1].id is None

    @staticmethod
    def _chunks_with_two_tool_calls_in_one_chunk() -> list[ChatResponse]:
        return [
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T14:48:03.471292Z",
                done=False,
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(name="weather", arguments={"city": "Paris"})
                        ),
                        Message.ToolCall(function=Message.ToolCall.Function(name="time", arguments={"tz": "UTC"})),
                    ],
                ),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-07-31T14:48:03.678729Z",
                done=True,
                done_reason="stop",
                prompt_eval_count=217,
                eval_count=46,
                message=Message(role="assistant", content=""),
            ),
        ]

    def test_handle_streaming_response_several_tool_calls_in_one_chunk(self):
        generator = OllamaChatGenerator()
        result = generator._handle_streaming_response(self._chunks_with_two_tool_calls_in_one_chunk(), None)

        tool_calls = result["replies"][0].tool_calls
        assert [(tc.tool_name, tc.arguments) for tc in tool_calls] == [
            ("weather", {"city": "Paris"}),
            ("time", {"tz": "UTC"}),
        ]

    def test_handle_streaming_response_tool_call_indices_across_chunks(self):
        chunks = self._chunks_with_two_tool_calls_in_one_chunk()
        third_call = ChatResponse(
            model="qwen3:0.6b",
            created_at="2025-07-31T14:48:03.600000Z",
            done=False,
            message=Message(
                role="assistant",
                content="",
                tool_calls=[
                    Message.ToolCall(function=Message.ToolCall.Function(name="weather", arguments={"city": "Rome"}))
                ],
            ),
        )
        chunks.insert(1, third_call)
        streamed: list[StreamingChunk] = []

        generator = OllamaChatGenerator()
        result = generator._handle_streaming_response(chunks, streamed.append)

        assert [[tc.index for tc in chunk.tool_calls or []] for chunk in streamed] == [[1, 2], [3], []]
        assert [(tc.tool_name, tc.arguments) for tc in result["replies"][0].tool_calls] == [
            ("weather", {"city": "Paris"}),
            ("time", {"tz": "UTC"}),
            ("weather", {"city": "Rome"}),
        ]

    @pytest.mark.asyncio
    async def test_handle_streaming_response_async_several_tool_calls_in_one_chunk(self):
        async def async_chunks():
            for chunk in self._chunks_with_two_tool_calls_in_one_chunk():
                yield chunk

        generator = OllamaChatGenerator()
        result = await generator._handle_streaming_response_async(async_chunks(), None)

        tool_calls = result["replies"][0].tool_calls
        assert [(tc.tool_name, tc.arguments) for tc in tool_calls] == [
            ("weather", {"city": "Paris"}),
            ("time", {"tz": "UTC"}),
        ]

    def test_handle_streaming_response_tool_call_without_arguments(self):
        call = Message.ToolCall(function=Message.ToolCall.Function(name="get_current_time", arguments={}))
        ollama_chunks = [
            ChatResponse(done=False, message=Message(role="assistant", content="", tool_calls=[call])),
            ChatResponse(
                done=True,
                done_reason="stop",
                prompt_eval_count=143,
                eval_count=17,
                message=Message(role="assistant", content=""),
            ),
        ]
        streaming_chunks = []
        result = OllamaChatGenerator()._handle_streaming_response(ollama_chunks, streaming_chunks.append)

        assert streaming_chunks[0].tool_calls[0].arguments == "{}"
        assert result["replies"][0].tool_calls == [ToolCall(tool_name="get_current_time", arguments={})]

    def test_handle_streaming_response_tool_calls_with_thinking(self):
        ollama_chunks = [
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.208685Z",
                done=False,
                message=Message(role="assistant", content="", thinking="Okay"),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.213461Z",
                done=False,
                message=Message(role="assistant", content="", thinking=","),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.218106Z",
                done=False,
                message=Message(role="assistant", content="", thinking=" the"),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.222886Z",
                done=False,
                message=Message(role="assistant", content="", thinking=" user"),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.227598Z",
                done=False,
                message=Message(role="assistant", content="", thinking=" is"),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.232151Z",
                done=False,
                message=Message(role="assistant", content="", thinking=" asking"),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.236876Z",
                done=False,
                message=Message(role="assistant", content="", thinking=" "),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.241698Z",
                done=False,
                message=Message(role="assistant", content="", thinking="2"),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.246285Z",
                done=False,
                message=Message(role="assistant", content="", thinking=" plus"),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.251031Z",
                done=False,
                message=Message(role="assistant", content="", thinking=" "),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.255837Z",
                done=False,
                message=Message(role="assistant", content="", thinking="2"),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.260543Z",
                done=False,
                message=Message(role="assistant", content="", thinking="."),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.842866Z",
                done=False,
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(name="add_two_numbers", arguments={"a": 2, "b": 2})
                        )
                    ],
                ),
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2025-08-22T13:18:06.852721Z",
                done=True,
                done_reason="stop",
                total_duration=754831167,
                load_duration=63878458,
                prompt_eval_count=159,
                prompt_eval_duration=31640625,
                eval_count=137,
                eval_duration=658888041,
                message=Message(role="assistant", content=""),
            ),
        ]

        generator = OllamaChatGenerator()
        streaming_chunks = []

        def test_callback(chunk: StreamingChunk):
            streaming_chunks.append(chunk)

        result = generator._handle_streaming_response(ollama_chunks, test_callback)

        assert result["replies"][0].text is None
        assert result["replies"][0].tool_calls[0].tool_name == "add_two_numbers"
        assert result["replies"][0].tool_calls[0].arguments == {"a": 2, "b": 2}
        assert result["replies"][0].tool_calls[0].id is None
        assert result["replies"][0].reasoning.reasoning_text == "Okay, the user is asking 2 plus 2."
        assert result["replies"][0].meta["finish_reason"] == "stop"
        assert result["replies"][0].meta["model"] == "qwen3:0.6b"

        assert len(streaming_chunks) == 14
        assert streaming_chunks[0].reasoning is not None
        assert streaming_chunks[0].reasoning.reasoning_text == "Okay"
        assert streaming_chunks[1].reasoning.reasoning_text == ","
        assert streaming_chunks[2].reasoning.reasoning_text == " the"
        assert streaming_chunks[3].reasoning.reasoning_text == " user"
        assert streaming_chunks[4].reasoning.reasoning_text == " is"
        assert streaming_chunks[5].reasoning.reasoning_text == " asking"
        assert streaming_chunks[6].reasoning.reasoning_text == " "
        assert streaming_chunks[7].reasoning.reasoning_text == "2"
        assert streaming_chunks[8].reasoning.reasoning_text == " plus"
        assert streaming_chunks[9].reasoning.reasoning_text == " "
        assert streaming_chunks[10].reasoning.reasoning_text == "2"
        assert streaming_chunks[11].reasoning.reasoning_text == "."

        for i, chunk in enumerate(streaming_chunks):
            if i in [0, 12]:
                assert chunk.start is True
            else:
                assert chunk.start is False

        expected = {
            "index": 1,
            "arguments": '{"a": 2, "b": 2}',
            "id": None,
            "tool_name": "add_two_numbers",
            "extra": None,
        }
        serialized_dict = streaming_chunks[12].tool_calls[0].to_dict()
        assert serialized_dict == expected


class TestInitialization:
    def test_init_default(self):
        component = OllamaChatGenerator()
        assert component.model == "qwen3:0.6b"
        assert component.url == "http://localhost:11434"
        assert component.generation_kwargs == {}
        assert component.timeout == 120
        assert component.max_retries == 0
        assert component.streaming_callback is None
        assert component.tools is None
        assert component.keep_alive is None
        assert component.response_format is None
        assert component._client is None
        assert component._async_client is None

    def test_init(self, tools):
        component = OllamaChatGenerator(
            model="llama2",
            url="http://my-custom-endpoint:11434",
            generation_kwargs={"temperature": 0.5},
            timeout=5,
            max_retries=2,
            keep_alive="10m",
            streaming_callback=print_streaming_chunk,
            tools=tools,
            response_format={"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "number"}}},
        )

        assert component.model == "llama2"
        assert component.url == "http://my-custom-endpoint:11434"
        assert component.generation_kwargs == {"temperature": 0.5}
        assert component.timeout == 5
        assert component.max_retries == 2
        assert component.keep_alive == "10m"
        assert component.streaming_callback is print_streaming_chunk
        assert component.tools == tools
        assert component.response_format == {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "number"}},
        }

    def test_init_fail_with_duplicate_tool_names(self, tools):
        duplicate_tools = [tools[0], tools[0]]
        with pytest.raises(ValueError):
            OllamaChatGenerator(tools=duplicate_tools)

    def test_init_with_toolset(self, tools):
        """Test that the OllamaChatGenerator can be initialized with a Toolset."""
        toolset = Toolset(tools)
        generator = OllamaChatGenerator(model="llama3", tools=toolset)
        assert generator.tools == toolset

    def test_init_with_mixed_tools(self, tools):
        """Test that the OllamaChatGenerator can be initialized with mixed Tool and Toolset objects."""

        @tool
        def population(city: Annotated[str, "The city to get the population for"]) -> str:
            """Get the population of a given city."""
            return f"The population of {city} is 1 million"

        population_toolset = Toolset([population])

        # Mix individual Tool and Toolset
        mixed_tools = [tools[0], population_toolset]
        generator = OllamaChatGenerator(model="qwen3", tools=mixed_tools)

        # The tools should be stored as the original ToolsType
        assert isinstance(generator.tools, list)
        assert len(generator.tools) == 2
        # Check that we have a Tool and a Toolset
        assert isinstance(generator.tools[0], Tool)
        assert isinstance(generator.tools[1], Toolset)
        assert generator.tools[0].name == "weather"
        # Check that the Toolset contains the population tool
        assert len(generator.tools[1]) == 1
        assert generator.tools[1][0].name == "population"


class TestSerialization:
    def test_to_dict_with_toolset(self, tools):
        """Test that the OllamaChatGenerator can be serialized to a dictionary with a Toolset."""
        toolset = Toolset(tools)
        generator = OllamaChatGenerator(model="qwen3", tools=toolset)
        data = generator.to_dict()

        assert data["init_parameters"]["tools"]["type"] == "haystack.tools.toolset.Toolset"
        assert "tools" in data["init_parameters"]["tools"]["data"]
        assert len(data["init_parameters"]["tools"]["data"]["tools"]) == len(tools)

    def test_from_dict_with_toolset(self, tools):
        """Test that the OllamaChatGenerator can be deserialized from a dictionary with a Toolset."""
        toolset = Toolset(tools)
        component = OllamaChatGenerator(model="qwen3", tools=toolset)
        data = component.to_dict()

        deserialized_component = OllamaChatGenerator.from_dict(data)

        assert isinstance(deserialized_component.tools, Toolset)
        assert len(deserialized_component.tools) == len(tools)
        assert all(isinstance(tool, Tool) for tool in deserialized_component.tools)

    def test_to_dict(self):
        tool = Tool(
            name="name",
            description="description",
            parameters={"x": {"type": "string"}},
            function=print,
        )

        component = OllamaChatGenerator(
            model="llama2",
            streaming_callback=print_streaming_chunk,
            url="custom_url",
            generation_kwargs={"max_tokens": 10, "some_test_param": "test-params"},
            tools=[tool],
            keep_alive="5m",
            response_format={"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "number"}}},
        )
        data = component.to_dict()

        # the Tool serialization format is owned by haystack-ai and varies across its versions; the
        # from_dict round-trip below covers the tools, so exclude them from the pinned-dict comparison
        tools_entries = data["init_parameters"].pop("tools")
        assert len(tools_entries) == 1

        expected_dict = {
            "type": "haystack_integrations.components.generators.ollama.chat.chat_generator.OllamaChatGenerator",
            "init_parameters": {
                "timeout": 120,
                "max_retries": 0,
                "model": "llama2",
                "url": "custom_url",
                "streaming_callback": "haystack.components.generators.utils.print_streaming_chunk",
                "keep_alive": "5m",
                "generation_kwargs": {
                    "max_tokens": 10,
                    "some_test_param": "test-params",
                },
                "response_format": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "age": {"type": "number"}},
                },
                "think": False,
            },
        }

        assert data == expected_dict

        # deserializing the serialized component must reproduce the original tool
        loaded = OllamaChatGenerator.from_dict(component.to_dict())
        assert loaded.tools == [tool]

    def test_to_dict_and_from_dict_preserves_think(self):
        """`think` enables a model's reasoning output and must survive a
        to_dict/from_dict round-trip; otherwise a reloaded generator silently
        falls back to think=False (reasoning disabled)."""
        component = OllamaChatGenerator(model="gpt-oss", think="high")

        data = component.to_dict()
        assert data["init_parameters"]["think"] == "high"

        restored = OllamaChatGenerator.from_dict(data)
        assert restored.think == "high"

    def test_from_dict(self):
        tool = Tool(
            name="name",
            description="description",
            parameters={"x": {"type": "string"}},
            function=print,
        )

        data = {
            "type": "haystack_integrations.components.generators.ollama.chat.chat_generator.OllamaChatGenerator",
            "init_parameters": {
                "timeout": 120,
                "max_retries": 0,
                "model": "llama2",
                "url": "custom_url",
                "keep_alive": "5m",
                "streaming_callback": "haystack.components.generators.utils.print_streaming_chunk",
                "generation_kwargs": {
                    "max_tokens": 10,
                    "some_test_param": "test-params",
                },
                "tools": [
                    {
                        "type": "haystack.tools.tool.Tool",
                        "data": {
                            "description": "description",
                            "function": "builtins.print",
                            "name": "name",
                            "parameters": {
                                "x": {
                                    "type": "string",
                                },
                            },
                        },
                    },
                ],
                "response_format": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "age": {"type": "number"}},
                },
            },
        }
        component = OllamaChatGenerator.from_dict(data)
        assert component.model == "llama2"
        assert component.streaming_callback is print_streaming_chunk
        assert component.url == "custom_url"
        assert component.keep_alive == "5m"
        assert component.generation_kwargs == {
            "max_tokens": 10,
            "some_test_param": "test-params",
        }
        assert component.timeout == 120
        assert component.max_retries == 0
        assert component.tools == [tool]
        assert component.response_format == {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "number"}},
        }


class TestComponentLifecycle:
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_sync_lifecycle(self, mock_client_cls):
        generator = OllamaChatGenerator()
        client = mock_client_cls.return_value

        generator.warm_up()
        assert generator._client is client
        assert generator._async_client is None

        generator.close()
        client.close.assert_called_once_with()
        assert generator._client is None

        generator.warm_up()
        assert mock_client_cls.call_count == 2

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.AsyncClient")
    async def test_async_lifecycle(self, mock_client_cls):
        generator = OllamaChatGenerator()
        client = mock_client_cls.return_value
        client.close = AsyncMock()

        await generator.warm_up_async()
        assert generator._async_client is client
        assert generator._client is None

        await generator.close_async()
        client.close.assert_awaited_once_with()
        assert generator._async_client is None

        await generator.warm_up_async()
        assert mock_client_cls.call_count == 2

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_warm_up_is_idempotent(self, mock_client_cls):
        generator = OllamaChatGenerator()
        generator.warm_up()
        generator.warm_up()
        mock_client_cls.assert_called_once_with(host=generator.url, timeout=generator.timeout)

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.AsyncClient")
    async def test_warm_up_async_is_idempotent(self, mock_client_cls):
        generator = OllamaChatGenerator()
        await generator.warm_up_async()
        await generator.warm_up_async()
        mock_client_cls.assert_called_once_with(host=generator.url, timeout=generator.timeout)

    async def test_close_is_safe_without_warm_up(self):
        generator = OllamaChatGenerator()
        generator.close()
        await generator.close_async()
        assert generator._client is None
        assert generator._async_client is None

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.AsyncClient")
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    async def test_close_and_close_async_are_independent(self, mock_sync_cls, mock_async_cls):
        generator = OllamaChatGenerator()
        mock_async_cls.return_value.close = AsyncMock()
        generator.warm_up()
        await generator.warm_up_async()

        generator.close()
        mock_sync_cls.return_value.close.assert_called_once_with()
        assert generator._client is None
        assert generator._async_client is mock_async_cls.return_value

        await generator.close_async()
        assert generator._async_client is None


class TestRun:
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run(self, mock_client):
        generator = OllamaChatGenerator()

        mock_response = ChatResponse(
            model="qwen3:0.6b",
            created_at="2023-12-12T14:13:43.416799Z",
            message={
                "role": "assistant",
                "content": "Fine. How can I help you today?",
            },
            done=True,
            total_duration=5191566416,
            load_duration=2154458,
            prompt_eval_count=26,
            prompt_eval_duration=383809000,
            eval_count=298,
            eval_duration=4799921000,
        )

        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.return_value = mock_response

        result = generator.run(messages=[ChatMessage.from_user("Hello! How are you today?")])

        mock_client_instance.chat.assert_called_once_with(
            model="qwen3:0.6b",
            messages=[{"role": "user", "content": "Hello! How are you today?"}],
            stream=False,
            tools=None,
            options={},
            keep_alive=None,
            format=None,
            think=False,
        )

        assert "replies" in result
        assert len(result["replies"]) == 1
        assert result["replies"][0].text == "Fine. How can I help you today?"
        assert result["replies"][0].role == "assistant"

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run_with_string_input(self, mock_client):
        generator = OllamaChatGenerator()

        mock_response = ChatResponse(
            model="qwen3:0.6b",
            created_at="2023-12-12T14:13:43.416799Z",
            message={"role": "assistant", "content": "Paris"},
            done=True,
            prompt_eval_count=1,
            eval_count=1,
        )

        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.return_value = mock_response

        result = generator.run("What's the capital of France?")

        _, kwargs = mock_client_instance.chat.call_args
        assert kwargs["messages"] == [{"role": "user", "content": "What's the capital of France?"}]

        assert isinstance(result["replies"], list)
        assert len(result["replies"]) == 1
        assert isinstance(result["replies"][0], ChatMessage)

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run_with_generation_kwargs(self, mock_client):
        generator = OllamaChatGenerator(generation_kwargs={"num_predict": 100, "temperature": 0.5})

        mock_response = ChatResponse(
            model="qwen3:0.6b",
            created_at="2023-12-12T14:13:43.416799Z",
            message={"role": "assistant", "content": "Paris"},
            done=True,
            prompt_eval_count=1,
            eval_count=1,
        )

        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.return_value = mock_response

        generator.run(messages=[ChatMessage.from_user("Hello")], generation_kwargs={"temperature": 0.9})

        _, kwargs = mock_client_instance.chat.call_args
        assert kwargs["options"] == {"num_predict": 100, "temperature": 0.9}

    @pytest.mark.asyncio
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.AsyncClient")
    async def test_run_async_with_generation_kwargs(self, mock_async_client):
        generator = OllamaChatGenerator(generation_kwargs={"num_predict": 100, "temperature": 0.5})

        mock_response = ChatResponse(
            model="qwen3:0.6b",
            created_at="2023-12-12T14:13:43.416799Z",
            message={"role": "assistant", "content": "Paris"},
            done=True,
            prompt_eval_count=1,
            eval_count=1,
        )

        mock_async_client_instance = mock_async_client.return_value
        mock_async_client_instance.chat = AsyncMock(return_value=mock_response)

        await generator.run_async(messages=[ChatMessage.from_user("Hello")], generation_kwargs={"temperature": 0.9})

        _, kwargs = mock_async_client_instance.chat.call_args
        assert kwargs["options"] == {"num_predict": 100, "temperature": 0.9}

    @pytest.mark.asyncio
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.AsyncClient")
    async def test_run_async_with_string_input(self, mock_async_client):
        generator = OllamaChatGenerator()

        mock_response = ChatResponse(
            model="qwen3:0.6b",
            created_at="2023-12-12T14:13:43.416799Z",
            message={"role": "assistant", "content": "Paris"},
            done=True,
            prompt_eval_count=1,
            eval_count=1,
        )

        mock_async_client_instance = mock_async_client.return_value
        mock_async_client_instance.chat = AsyncMock(return_value=mock_response)

        result = await generator.run_async("What's the capital of France?")

        _, kwargs = mock_async_client_instance.chat.call_args
        assert kwargs["messages"] == [{"role": "user", "content": "What's the capital of France?"}]

        assert isinstance(result["replies"], list)
        assert len(result["replies"]) == 1
        assert isinstance(result["replies"][0], ChatMessage)

    @pytest.mark.parametrize(
        "error", [ResponseError("temporary failure", status_code=500), httpx.ReadTimeout("timed out")]
    )
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run_retries_after_failure(self, mock_client, error):
        generator = OllamaChatGenerator(max_retries=1)

        mock_response = ChatResponse(
            model="qwen3:0.6b",
            created_at="2023-12-12T14:13:43.416799Z",
            message={"role": "assistant", "content": "Recovered after retry"},
            done=True,
            prompt_eval_count=1,
            eval_count=2,
        )

        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.side_effect = [error, mock_response]

        result = generator.run(messages=[ChatMessage.from_user("Hello!")])

        assert mock_client_instance.chat.call_count == 2
        assert result["replies"][0].text == "Recovered after retry"

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run_raises_after_retry_exhausted(self, mock_client):
        generator = OllamaChatGenerator(max_retries=1)
        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.side_effect = ResponseError("persistent failure", status_code=503)

        with pytest.raises(ResponseError, match="persistent failure"):
            generator.run(messages=[ChatMessage.from_user("Hello!")])

        assert mock_client_instance.chat.call_count == 2

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run_does_not_retry_non_retryable_error(self, mock_client):
        generator = OllamaChatGenerator(max_retries=2)
        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.side_effect = ResponseError("bad request", status_code=400)

        with pytest.raises(ResponseError, match="bad request"):
            generator.run(messages=[ChatMessage.from_user("Hello!")])

        assert mock_client_instance.chat.call_count == 1

    @pytest.mark.asyncio
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.AsyncClient")
    async def test_run_async_does_not_retry_non_retryable_error(self, mock_async_client):
        generator = OllamaChatGenerator(max_retries=2)
        mock_async_client_instance = mock_async_client.return_value
        mock_async_client_instance.chat = AsyncMock(side_effect=ResponseError("bad request", status_code=400))

        with pytest.raises(ResponseError, match="bad request"):
            await generator.run_async(messages=[ChatMessage.from_user("Hello!")])

        assert mock_async_client_instance.chat.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error", [ResponseError("temporary failure", status_code=500), httpx.ReadTimeout("timed out")]
    )
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.AsyncClient")
    async def test_run_async_retries_after_failure(self, mock_async_client, error):
        generator = OllamaChatGenerator(max_retries=1)

        mock_response = ChatResponse(
            model="qwen3:0.6b",
            created_at="2023-12-12T14:13:43.416799Z",
            message={"role": "assistant", "content": "Recovered after retry"},
            done=True,
            prompt_eval_count=1,
            eval_count=2,
        )

        mock_async_client_instance = mock_async_client.return_value
        mock_async_client_instance.chat = AsyncMock(side_effect=[error, mock_response])

        result = await generator.run_async(messages=[ChatMessage.from_user("Hello!")])

        assert mock_async_client_instance.chat.call_count == 2
        assert result["replies"][0].text == "Recovered after retry"

    @pytest.mark.asyncio
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.AsyncClient")
    async def test_run_async_raises_after_retry_exhausted(self, mock_async_client):
        generator = OllamaChatGenerator(max_retries=1)
        mock_async_client_instance = mock_async_client.return_value
        mock_async_client_instance.chat = AsyncMock(side_effect=ResponseError("persistent failure", status_code=503))

        with pytest.raises(ResponseError, match="persistent failure"):
            await generator.run_async(messages=[ChatMessage.from_user("Hello!")])

        assert mock_async_client_instance.chat.call_count == 2

    @staticmethod
    def _stream_chunks() -> list[ChatResponse]:
        return [
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2023-12-12T14:13:43.416799Z",
                message={"role": "assistant", "content": "Recovered "},
                done=False,
            ),
            ChatResponse(
                model="qwen3:0.6b",
                created_at="2023-12-12T14:13:43.416799Z",
                message={"role": "assistant", "content": "after retry"},
                done=True,
                done_reason="stop",
                prompt_eval_count=1,
                eval_count=2,
            ),
        ]

    @pytest.mark.parametrize(
        "error",
        [ResponseError("temporary failure", status_code=503), httpx.ConnectError("connection refused")],
    )
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run_streaming_retries_failure_before_first_chunk(self, mock_client, error):
        # ollama sends a streaming request, and raises its errors, only once the stream is iterated
        def failing_stream():
            raise error
            yield

        generator = OllamaChatGenerator(max_retries=1)
        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.side_effect = [failing_stream(), iter(self._stream_chunks())]
        collected_chunks = []

        result = generator.run(messages=[ChatMessage.from_user("Hello!")], streaming_callback=collected_chunks.append)

        assert mock_client_instance.chat.call_count == 2
        assert [chunk.content for chunk in collected_chunks] == ["Recovered ", "after retry"]
        assert result["replies"][0].text == "Recovered after retry"

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run_streaming_does_not_retry_failure_after_first_chunk(self, mock_client):
        error = ResponseError("temporary failure", status_code=503)

        def stream_failing_midway():
            yield self._stream_chunks()[0]
            raise error

        generator = OllamaChatGenerator(max_retries=1)
        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.side_effect = [stream_failing_midway(), iter(self._stream_chunks())]
        collected_chunks = []

        with pytest.raises(ResponseError, match="temporary failure"):
            generator.run(messages=[ChatMessage.from_user("Hello!")], streaming_callback=collected_chunks.append)

        assert mock_client_instance.chat.call_count == 1
        assert [chunk.content for chunk in collected_chunks] == ["Recovered "]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [ResponseError("temporary failure", status_code=503), httpx.ConnectError("connection refused")],
    )
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.AsyncClient")
    async def test_run_async_streaming_retries_failure_before_first_chunk(self, mock_async_client, error):
        async def failing_stream():
            raise error
            yield

        async def stream():
            for chunk in self._stream_chunks():
                yield chunk

        generator = OllamaChatGenerator(max_retries=1)
        mock_async_client_instance = mock_async_client.return_value
        mock_async_client_instance.chat = AsyncMock(side_effect=[failing_stream(), stream()])
        collected_chunks = []

        async def streaming_callback(chunk: StreamingChunk) -> None:
            collected_chunks.append(chunk)

        result = await generator.run_async(
            messages=[ChatMessage.from_user("Hello!")], streaming_callback=streaming_callback
        )

        assert mock_async_client_instance.chat.call_count == 2
        assert [chunk.content for chunk in collected_chunks] == ["Recovered ", "after retry"]
        assert result["replies"][0].text == "Recovered after retry"

    @pytest.mark.asyncio
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.AsyncClient")
    async def test_run_async_streaming_does_not_retry_failure_after_first_chunk(self, mock_async_client):
        error = ResponseError("temporary failure", status_code=503)

        async def stream_failing_midway():
            yield self._stream_chunks()[0]
            raise error

        generator = OllamaChatGenerator(max_retries=1)
        mock_async_client_instance = mock_async_client.return_value
        mock_async_client_instance.chat = AsyncMock(side_effect=[stream_failing_midway()])
        collected_chunks = []

        async def streaming_callback(chunk: StreamingChunk) -> None:
            collected_chunks.append(chunk)

        with pytest.raises(ResponseError, match="temporary failure"):
            await generator.run_async(messages=[ChatMessage.from_user("Hello!")], streaming_callback=streaming_callback)

        assert mock_async_client_instance.chat.call_count == 1
        assert [chunk.content for chunk in collected_chunks] == ["Recovered "]

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run_streaming(self, mock_client):
        collected_chunks = []

        def streaming_callback(chunk: StreamingChunk) -> None:
            collected_chunks.append(chunk)

        generator = OllamaChatGenerator(streaming_callback=streaming_callback)

        mock_response = iter(
            [
                ChatResponse(
                    model="qwen3:0.6b",
                    created_at="2023-12-12T14:13:43.416799Z",
                    message={"role": "assistant", "content": "first chunk "},
                    done=False,
                ),
                ChatResponse(
                    model="qwen3:0.6b",
                    created_at="2023-12-12T14:13:43.416799Z",
                    message={"role": "assistant", "content": "second chunk"},
                    done=True,
                    total_duration=4883583458,
                    load_duration=1334875,
                    prompt_eval_count=26,
                    prompt_eval_duration=342546000,
                    eval_count=282,
                    eval_duration=4535599000,
                ),
            ]
        )

        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.return_value = mock_response

        result = generator.run(messages=[ChatMessage.from_user("irrelevant")])

        assert len(collected_chunks) == 2
        assert collected_chunks[0].content == "first chunk "
        assert collected_chunks[1].content == "second chunk"

        for chunk in collected_chunks:
            assert (
                chunk.component_info.type
                == "haystack_integrations.components.generators.ollama.chat.chat_generator.OllamaChatGenerator"
            )
            assert chunk.component_info.name is None  # not in a pipeline

        assert "replies" in result
        assert len(result["replies"]) == 1
        assert result["replies"][0].text == "first chunk second chunk"
        assert result["replies"][0].role == "assistant"

        # Verify metadata is properly processed and includes usage information
        assert hasattr(result["replies"][0], "_meta")
        assert result["replies"][0]._meta["done"] is True
        assert "usage" in result["replies"][0]._meta
        assert result["replies"][0]._meta["usage"]["prompt_tokens"] == 26
        assert result["replies"][0]._meta["usage"]["completion_tokens"] == 282
        assert result["replies"][0]._meta["usage"]["total_tokens"] == 308

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run_with_thinking(self, mock_client):
        generator = OllamaChatGenerator(think=True)

        mock_response = ChatResponse(
            model="qwen3:0.6b",
            created_at="2023-12-12T14:13:43.416799Z",
            message={
                "role": "assistant",
                "content": "There are three 'r's in the word 'strawberry'",
                "thinking": "I'm tired of answering this question for the thousandth time.",
            },
            done=True,
            total_duration=5191566416,
            load_duration=2154458,
            prompt_eval_count=26,
            prompt_eval_duration=383809000,
            eval_count=298,
            eval_duration=4799921000,
        )

        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.return_value = mock_response

        result = generator.run(
            messages=[ChatMessage.from_user("How many times does the letter 'r' appear in the word 'strawberry'?")]
        )

        mock_client_instance.chat.assert_called_once_with(
            model="qwen3:0.6b",
            messages=[
                {"role": "user", "content": "How many times does the letter 'r' appear in the word 'strawberry'?"}
            ],
            stream=False,
            tools=None,
            options={},
            keep_alive=None,
            format=None,
            think=True,
        )

        assert "replies" in result
        assert len(result["replies"]) == 1
        assert result["replies"][0].text == "There are three 'r's in the word 'strawberry'"
        assert result["replies"][0].role == "assistant"
        assert (
            result["replies"][0].reasoning.reasoning_text
            == "I'm tired of answering this question for the thousandth time."
        )

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run_with_toolset(self, mock_client, tools):
        """Test that the OllamaChatGenerator can run with a Toolset."""
        toolset = Toolset(tools)
        generator = OllamaChatGenerator(model="qwen3", tools=toolset)

        mock_response = ChatResponse(
            model="qwen3",
            created_at="2023-12-12T14:13:43.416799Z",
            message={
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "weather",
                            "arguments": {"city": "Paris"},
                        }
                    }
                ],
            },
            done=True,
            total_duration=5191566416,
            load_duration=2154458,
            prompt_eval_count=26,
            prompt_eval_duration=383809000,
            eval_count=298,
            eval_duration=4799921000,
        )

        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.return_value = mock_response

        result = generator.run(messages=[ChatMessage.from_user("What's the weather in Paris?")])

        mock_client_instance.chat.assert_called_once()
        assert "replies" in result
        assert len(result["replies"]) == 1
        assert result["replies"][0].tool_call.tool_name == "weather"
        assert result["replies"][0].tool_call.arguments == {"city": "Paris"}

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run_with_empty_tools_override(self, mock_client, tools):
        generator = OllamaChatGenerator(model="qwen3", tools=tools)

        mock_response = ChatResponse(
            model="qwen3",
            created_at="2023-12-12T14:13:43.416799Z",
            message={"role": "assistant", "content": "Paris"},
            done=True,
            prompt_eval_count=1,
            eval_count=1,
        )

        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.return_value = mock_response

        generator.run(messages=[ChatMessage.from_user("What's the capital of France?")], tools=[])

        _, kwargs = mock_client_instance.chat.call_args
        assert kwargs["tools"] is None

    @pytest.mark.asyncio
    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.AsyncClient")
    async def test_run_async_with_empty_tools_override(self, mock_async_client, tools):
        generator = OllamaChatGenerator(model="qwen3", tools=tools)

        mock_response = ChatResponse(
            model="qwen3",
            created_at="2023-12-12T14:13:43.416799Z",
            message={"role": "assistant", "content": "Paris"},
            done=True,
            prompt_eval_count=1,
            eval_count=1,
        )

        mock_async_client_instance = mock_async_client.return_value
        mock_async_client_instance.chat = AsyncMock(return_value=mock_response)

        await generator.run_async(messages=[ChatMessage.from_user("What's the capital of France?")], tools=[])

        _, kwargs = mock_async_client_instance.chat.call_args
        assert kwargs["tools"] is None

    def test_run_with_text_content_tool_result(self):
        origin = ToolCall(tool_name="lookup", arguments={})
        messages = [
            ChatMessage.from_user("Find the city"),
            ChatMessage.from_assistant(tool_calls=[origin]),
            ChatMessage.from_tool(
                tool_result=[TextContent(text="Pa"), TextContent(text="ris")],
                origin=origin,
            ),
        ]
        response = httpx.Response(
            200,
            request=httpx.Request("POST", "http://127.0.0.1:1/api/chat"),
            json={
                "model": "test",
                "message": {"role": "assistant", "content": "Done"},
                "done": True,
                "done_reason": "stop",
                "eval_count": 1,
                "prompt_eval_count": 5,
            },
        )
        generator = OllamaChatGenerator(model="test", url="http://127.0.0.1:1")
        try:
            with patch.object(httpx.Client, "send", autospec=True, return_value=response) as mock_send:
                result = generator.run(messages=messages)
        finally:
            generator.close()

        assert result["replies"][0].text == "Done"
        payload = json.loads(mock_send.call_args.args[1].content)
        assert payload["messages"][-1] == {"role": "tool", "content": "Paris", "tool_name": "lookup"}

    async def test_run_async_with_text_content_tool_result(self):
        origin = ToolCall(tool_name="lookup", arguments={})
        messages = [
            ChatMessage.from_user("Find the city"),
            ChatMessage.from_assistant(tool_calls=[origin]),
            ChatMessage.from_tool(
                tool_result=[TextContent(text="Pa"), TextContent(text="ris")],
                origin=origin,
            ),
        ]
        response = httpx.Response(
            200,
            request=httpx.Request("POST", "http://127.0.0.1:1/api/chat"),
            json={
                "model": "test",
                "message": {"role": "assistant", "content": "Done"},
                "done": True,
                "done_reason": "stop",
                "eval_count": 1,
                "prompt_eval_count": 5,
            },
        )
        generator = OllamaChatGenerator(model="test", url="http://127.0.0.1:1")
        try:
            with patch.object(httpx.AsyncClient, "send", new_callable=AsyncMock, return_value=response) as mock_send:
                result = await generator.run_async(messages=messages)
        finally:
            await generator.close_async()

        assert result["replies"][0].text == "Done"
        payload = json.loads(mock_send.call_args.args[0].content)
        assert payload["messages"][-1] == {"role": "tool", "content": "Paris", "tool_name": "lookup"}

    @patch("haystack_integrations.components.generators.ollama.chat.chat_generator.Client")
    def test_run_streaming_at_runtime(self, mock_client):
        streaming_callback_called = False

        def streaming_callback(_: StreamingChunk) -> None:
            nonlocal streaming_callback_called
            streaming_callback_called = True

        generator = OllamaChatGenerator(streaming_callback=None)

        mock_response = iter(
            [
                ChatResponse(
                    model="qwen3:0.6b",
                    created_at="2023-12-12T14:13:43.416799Z",
                    message={"role": "assistant", "content": "first chunk "},
                    done=False,
                ),
                ChatResponse(
                    model="qwen3:0.6b",
                    created_at="2023-12-12T14:13:43.416799Z",
                    message={"role": "assistant", "content": "second chunk"},
                    done=True,
                    total_duration=4883583458,
                    load_duration=1334875,
                    prompt_eval_count=26,
                    prompt_eval_duration=342546000,
                    eval_count=282,
                    eval_duration=4535599000,
                ),
            ]
        )

        mock_client_instance = mock_client.return_value
        mock_client_instance.chat.return_value = mock_response

        result = generator.run(messages=[ChatMessage.from_user("irrelevant")], streaming_callback=streaming_callback)

        assert streaming_callback_called

        assert "replies" in result
        assert len(result["replies"]) == 1
        assert result["replies"][0].text == "first chunk second chunk"
        assert result["replies"][0].role == "assistant"

        # Verify metadata is properly processed and includes usage information
        assert hasattr(result["replies"][0], "_meta")
        assert result["replies"][0]._meta["done"] is True
        assert "usage" in result["replies"][0]._meta
        assert result["replies"][0]._meta["usage"]["prompt_tokens"] == 26
        assert result["replies"][0]._meta["usage"]["completion_tokens"] == 282
        assert result["replies"][0]._meta["usage"]["total_tokens"] == 308


@pytest.mark.integration
class TestIntegration:
    def test_live_run_model_unavailable(self):
        component = OllamaChatGenerator(model="unknown_model")

        with pytest.raises(ResponseError):
            message = ChatMessage.from_user("irrelevant")
            component.run([message])

    @pytest.mark.parametrize("streaming_callback", [None, Mock()])
    def test_live_run_with_chat_history(self, streaming_callback):
        chat_generator = OllamaChatGenerator(model="qwen3:0.6b", streaming_callback=streaming_callback)

        # The contentless assistant message mimics a reply whose only tool call was discarded
        chat_messages = [
            ChatMessage.from_user("What is the largest city in the United Kingdom by population?"),
            ChatMessage.from_assistant(text=None),
            ChatMessage.from_assistant("London is the largest city in the United Kingdom by population"),
            ChatMessage.from_user("And what is the second largest?"),
        ]

        response = chat_generator.run(chat_messages)

        assert isinstance(response, dict)
        assert isinstance(response["replies"], list)

        assert any(
            city.lower() in response["replies"][-1].text.lower() for city in ["Manchester", "Birmingham", "Glasgow"]
        )

        if streaming_callback:
            streaming_callback.assert_called()

    @pytest.mark.parametrize("streaming_callback", [None, Mock()])
    def test_live_run_after_contentless_assistant_message(self, streaming_callback):
        # After a discarded tool call, the Agent calls the LLM again with the contentless reply as the last message
        chat_generator = OllamaChatGenerator(model="qwen3:0.6b", streaming_callback=streaming_callback)
        chat_messages = [
            ChatMessage.from_user("What is the capital of France? Answer in one short sentence."),
            ChatMessage.from_assistant(text=None),
        ]

        reply = chat_generator.run(chat_messages)["replies"][0]

        assert "paris" in reply.text.lower()
        assert "<think>" not in reply.text

    def test_live_run_with_images(self, test_files_path):
        chat_generator = OllamaChatGenerator(model="moondream:1.8b")
        image_content = ImageContent.from_file_path(test_files_path / "apple.jpg", size=(100, 100))
        message = ChatMessage.from_user(content_parts=["Describe the image in max 5 words.", image_content])
        response = chat_generator.run([message])

        first_reply = response["replies"][0]
        assert isinstance(first_reply, ChatMessage)
        assert ChatMessage.is_from(first_reply, ChatRole.ASSISTANT)
        assert first_reply.text
        assert "apple" in first_reply.text.lower()

    @pytest.mark.parametrize("streaming_callback", [None, Mock()])
    def test_live_run_with_tools(self, tools, streaming_callback):
        component = OllamaChatGenerator(model="qwen3:0.6b", tools=tools, streaming_callback=streaming_callback)

        message = ChatMessage.from_user("What is the weather in Paris?")
        response = component.run([message])

        assert len(response["replies"]) == 1
        message = response["replies"][0]

        assert message.tool_calls
        tool_call = message.tool_call
        assert isinstance(tool_call, ToolCall)
        assert tool_call.tool_name == "weather"
        assert tool_call.arguments == {"city": "Paris"}

        if streaming_callback:
            streaming_callback.assert_called()

    @pytest.mark.parametrize("streaming_callback", [None, Mock()])
    def test_live_run_with_thinking(self, streaming_callback):
        chat_generator = OllamaChatGenerator(model="qwen3:0.6b", think=True, streaming_callback=streaming_callback)

        message = ChatMessage.from_user("2+3?")
        response = chat_generator.run([message])["replies"][0]

        assert isinstance(response, ChatMessage)
        assert response.text and len(response.text) > 0
        assert response.reasoning is not None
        assert len(response.reasoning.reasoning_text) > 0

        new_message = ChatMessage.from_user("Now multiply the result by 10.")
        new_response = chat_generator.run([message, response, new_message])["replies"][0]
        assert isinstance(new_response, ChatMessage)
        assert new_response.text and len(new_response.text) > 0
        assert new_response.reasoning is not None
        assert len(new_response.reasoning.reasoning_text) > 0

        if streaming_callback:
            streaming_callback.assert_called()

    @pytest.mark.parametrize("streaming_callback", [None, Mock()])
    def test_live_run_with_response_format(self, streaming_callback):
        response_format = {
            "type": "object",
            "properties": {"capital": {"type": "string"}, "population": {"type": "number"}},
            "required": ["capital", "population"],
        }
        chat_generator = OllamaChatGenerator(
            model="qwen3:0.6b", response_format=response_format, streaming_callback=streaming_callback
        )

        message = ChatMessage.from_user("What's the capital of France and its population? Respond in JSON format.")
        response = chat_generator.run([message])

        assert isinstance(response, dict)
        assert isinstance(response["replies"], list)

        # Parse the response text as JSON and verify its structure
        response_data = json.loads(response["replies"][0].text)
        assert isinstance(response_data, dict)
        assert "capital" in response_data
        assert isinstance(response_data["capital"], str)
        assert "population" in response_data
        assert isinstance(response_data["population"], (int, float))
        assert response_data["capital"].lower() == "paris"

        if streaming_callback:
            streaming_callback.assert_called()

    def test_live_run_with_thinking_and_tools(self):
        @tool
        def add(a: int, b: int) -> int:
            """Add two numbers together."""
            return a + b

        @tool
        def multiply(a: int, b: int) -> int:
            """Multiply two numbers together."""
            return a * b

        chat_generator = OllamaChatGenerator(model="qwen3:0.6b", think=True, tools=[add, multiply])

        sys_message = ChatMessage.from_system("Use the tools to answer the question.")
        message = ChatMessage.from_user("2+3?")
        response = chat_generator.run([sys_message, message])["replies"][0]

        assert isinstance(response, ChatMessage)
        assert response.reasoning is not None
        assert len(response.reasoning.reasoning_text) > 0
        assert response.tool_calls
        assert response.tool_calls[0].tool_name == "add"
        assert response.tool_calls[0].arguments == {"a": 2, "b": 3}

        tool_call = response.tool_calls[0]
        tool_result = ChatMessage.from_tool(tool_result=str(add.invoke(**tool_call.arguments)), origin=tool_call)

        new_message = ChatMessage.from_user("Now multiply the result by 10.")
        new_response = chat_generator.run([sys_message, message, response, tool_result, new_message])["replies"][0]
        assert isinstance(new_response, ChatMessage)
        assert new_response.reasoning is not None
        assert len(new_response.reasoning.reasoning_text) > 0
        assert new_response.tool_calls
        assert new_response.tool_calls[0].tool_name == "multiply"
        assert new_response.tool_calls[0].arguments == {"a": 5, "b": 10}

    @pytest.mark.parametrize("streaming_callback", [None, print_streaming_chunk])
    def test_live_run_with_repeated_tool_calls(self, tools, streaming_callback):
        component = OllamaChatGenerator(model="qwen3:0.6b", tools=tools, streaming_callback=streaming_callback)

        messages = [
            ChatMessage.from_system("Use the tools to answer the question."),
            ChatMessage.from_user("What is the weather in Paris and London?"),
        ]
        response = component.run(messages)

        assert len(response["replies"]) == 1
        assistant_msg = response["replies"][0]

        assert assistant_msg.tool_calls
        assert len(assistant_msg.tool_calls) == 2
        for tc in assistant_msg.tool_calls:
            assert isinstance(tc, ToolCall)
            assert tc.tool_name == "weather"
            assert "city" in tc.arguments

        cities = {tc.arguments["city"].lower() for tc in assistant_msg.tool_calls}
        assert any("paris" in c for c in cities)
        assert any("london" in c for c in cities)

        tools_by_name = {tool.name: tool for tool in tools}
        tool_messages = [
            ChatMessage.from_tool(
                tool_result=str(tools_by_name[tool_call.tool_name].invoke(**tool_call.arguments)), origin=tool_call
            )
            for tool_call in assistant_msg.tool_calls
        ]
        final_response = component.run([*messages, assistant_msg, *tool_messages])
        assert len(final_response["replies"]) == 1
        assert final_response["replies"][0].text

    def test_live_run_with_tools_and_format(self, tools):
        response_format = {
            "type": "object",
            "properties": {"capital": {"type": "string"}, "population": {"type": "number"}},
            "required": ["capital", "population"],
        }
        chat_generator = OllamaChatGenerator(model="qwen3:0.6b", tools=tools, response_format=response_format)
        messages = [
            ChatMessage.from_system("Use the tools to answer the question."),
            ChatMessage.from_user("What's the weather in Paris?"),
        ]

        result = chat_generator.run(messages)

        assert isinstance(result, dict)
        assert isinstance(result["replies"], list)

        # Parse the response text as JSON and verify its structure
        response_data = json.loads(result["replies"][0].text)
        assert isinstance(response_data, dict)
        assert "capital" in response_data
        assert isinstance(response_data["capital"], str)
        assert "population" in response_data
        assert isinstance(response_data["population"], (int, float))
        assert response_data["capital"].lower() == "paris"

    @pytest.mark.parametrize("streaming_callback", [None, Mock()])
    def test_live_run_with_mixed_tools(self, tools, streaming_callback):
        """Test live run with mixed Tool and Toolset objects."""

        @tool
        def population(city: Annotated[str, "The city to get the population for"]) -> str:
            """Get the population of a given city."""
            return f"The population of {city} is 1 million"

        population_toolset = Toolset([population])

        # Mix individual Tool and Toolset
        mixed_tools = [tools[0], population_toolset]
        component = OllamaChatGenerator(model="qwen3:0.6b", tools=mixed_tools, streaming_callback=streaming_callback)

        messages = [
            ChatMessage.from_system("Use the tools to answer the question."),
            ChatMessage.from_user("What is the weather and population in Paris?"),
        ]
        response = component.run(messages)

        assert len(response["replies"]) == 1
        message = response["replies"][0]

        assert message.tool_calls
        tool_call = message.tool_call
        assert isinstance(tool_call, ToolCall)
        assert tool_call.tool_name in ["weather", "population"]
        assert tool_call.arguments == {"city": "Paris"}

        if streaming_callback:
            streaming_callback.assert_called()


@pytest.mark.asyncio
@pytest.mark.integration
class TestAsyncIntegration:
    async def test_run_async_basic(self):
        """Test basic async functionality."""
        chat_generator = OllamaChatGenerator(model="qwen3:0.6b")
        messages = [ChatMessage.from_user("What's 2+2?")]

        response = await chat_generator.run_async(messages)

        assert "replies" in response
        assert len(response["replies"]) == 1
        assert response["replies"][0].role == ChatRole.ASSISTANT
        assert response["replies"][0].text  # Has some text

    async def test_run_async_with_streaming(self):
        """Test async with streaming callback."""
        collected_chunks = []

        async def async_callback(chunk: StreamingChunk) -> None:
            collected_chunks.append(chunk)

        chat_generator = OllamaChatGenerator(model="qwen3:0.6b", streaming_callback=async_callback)
        messages = [ChatMessage.from_user("What's 2+2?")]

        response = await chat_generator.run_async(messages)

        assert len(collected_chunks) > 0
        assert "replies" in response
        assert response["replies"][0].text

    async def test_run_async_with_tools(self, tools):
        """Test async with tool calls."""
        chat_generator = OllamaChatGenerator(model="qwen3:0.6b", tools=tools)
        messages = [
            ChatMessage.from_system("Use the tools to answer the question."),
            ChatMessage.from_user("What's the weather in Paris?"),
        ]

        response = await chat_generator.run_async(messages)

        assert "replies" in response
        reply = response["replies"][0]
        assert reply.tool_calls
        assert reply.tool_call.tool_name == "weather"
        assert reply.tool_call.arguments == {"city": "Paris"}

    async def test_run_async_with_conversation_history(self):
        """Test async with past conversation."""
        chat_generator = OllamaChatGenerator(model="qwen3:0.6b")
        messages = [
            ChatMessage.from_user("Remember the number 42"),
            ChatMessage.from_assistant("I'll remember the number 42"),
            ChatMessage.from_user("What number did I ask you to remember?"),
        ]

        response = await chat_generator.run_async(messages)

        assert "replies" in response
        assert "42" in response["replies"][0].text

    async def test_run_async_streaming_with_tools(self, tools):
        """Test async streaming with tool calls."""
        chunks_received = False

        async def callback(_chunk: StreamingChunk) -> None:
            nonlocal chunks_received
            chunks_received = True

        chat_generator = OllamaChatGenerator(model="qwen3:0.6b", tools=tools, streaming_callback=callback)
        messages = [
            ChatMessage.from_system("Use the tools to answer the question."),
            ChatMessage.from_user("What's the weather in Berlin?"),
        ]

        response = await chat_generator.run_async(messages)

        assert chunks_received
        assert response["replies"][0].tool_calls
        assert response["replies"][0].tool_call.tool_name == "weather"
