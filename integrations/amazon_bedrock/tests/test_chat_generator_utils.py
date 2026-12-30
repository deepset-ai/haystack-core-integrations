import base64
import json
from unittest.mock import ANY

import pytest
from haystack.dataclasses import (
    ChatMessage,
    ChatRole,
    ComponentInfo,
    FileContent,
    ImageContent,
    ReasoningContent,
    StreamingChunk,
    TextContent,
    ToolCall,
    ToolCallDelta,
)
from haystack.tools import Tool

from haystack_integrations.components.generators.amazon_bedrock.chat.utils import (
    _convert_event_to_streaming_chunk,
    _convert_file_content_to_bedrock_format,
    _convert_streaming_chunks_to_chat_message,
    _format_cache_point,
    _format_messages,
    _format_textual_assistant_message,
    _format_tool_result_message,
    _format_tools,
    _format_user_message,
    _make_schema_strict,
    _parse_completion_response,
    _parse_streaming_response,
    _parse_streaming_response_async,
    _validate_cache_point,
    _validate_guardrail_config,
)


def weather(city: str):
    """Get weather for a given city."""
    return f"The weather in {city} is sunny and 32°C"


def addition(a: int, b: int):
    """Add two numbers."""
    return a + b


@pytest.fixture
def tools():
    weather_tool = Tool(
        name="weather",
        description="useful to determine the weather in a given location",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
        function=weather,
    )
    addition_tool = Tool(
        name="addition",
        description="useful to add two numbers",
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
        function=addition,
    )
    return [weather_tool, addition_tool]


class TestAmazonBedrockChatGeneratorUtils:
    def test_format_tools(self, tools):
        formatted_tool = _format_tools(tools, tools_cachepoint_config={"cachePoint": {"type": "default"}})
        assert formatted_tool == {
            "tools": [
                {
                    "toolSpec": {
                        "name": "weather",
                        "description": "useful to determine the weather in a given location",
                        "inputSchema": {
                            "json": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            }
                        },
                    }
                },
                {
                    "toolSpec": {
                        "name": "addition",
                        "description": "useful to add two numbers",
                        "inputSchema": {
                            "json": {
                                "type": "object",
                                "properties": {
                                    "a": {"type": "integer"},
                                    "b": {"type": "integer"},
                                },
                                "required": ["a", "b"],
                            }
                        },
                    }
                },
                {"cachePoint": {"type": "default"}},
            ],
        }

    def test_format_tools_strict_marks_every_tool_spec(self, tools):
        formatted = _format_tools(tools, tools_cachepoint_config={"cachePoint": {"type": "default"}}, strict=True)

        specs = [entry["toolSpec"] for entry in formatted["tools"] if "toolSpec" in entry]
        assert [spec["strict"] for spec in specs] == [True, True]
        assert specs[0]["inputSchema"]["json"]["additionalProperties"] is False
        assert formatted["tools"][-1] == {"cachePoint": {"type": "default"}}

    def test_make_schema_strict_closes_nested_objects_and_drops_unsupported_formats(self):
        schema = {
            "type": "object",
            "properties": {
                "raw": {"type": "object", "properties": {"data": {"type": "string", "format": "binary"}}},
                "when": {"type": "string", "format": "date-time"},
                "docs": {"type": "array", "items": {"$ref": "#/$defs/Doc"}},
            },
            "$defs": {"Doc": {"type": "object", "properties": {"content": {"type": "string"}}}},
        }

        strict = _make_schema_strict(schema)

        assert strict["additionalProperties"] is False
        assert strict["properties"]["raw"]["additionalProperties"] is False
        assert "format" not in strict["properties"]["raw"]["properties"]["data"]
        assert strict["properties"]["when"]["format"] == "date-time"
        assert strict["$defs"]["Doc"]["additionalProperties"] is False
        assert "additionalProperties" not in schema  # the input is not mutated

    def test_make_schema_strict_does_not_treat_property_names_as_keywords(self):
        schema = {
            "type": "object",
            "properties": {
                "properties": {"type": "string"},
                "type": {"type": "string", "format": "binary"},
                "choice": {"anyOf": [{"type": "object", "properties": {"a": {"type": "string"}}}, {"type": "null"}]},
            },
        }

        strict = _make_schema_strict(schema)

        assert set(strict["properties"]) == {"properties", "type", "choice"}
        assert strict["additionalProperties"] is False
        assert "additionalProperties" not in strict["properties"]["properties"]
        assert "format" not in strict["properties"]["type"]
        assert strict["properties"]["choice"]["anyOf"][0]["additionalProperties"] is False

    def test_format_tools_is_not_strict_by_default(self, tools):
        formatted = _format_tools(tools)

        assert all("strict" not in entry["toolSpec"] for entry in formatted["tools"])

    def test_format_tools_does_not_double_wrap_cachepoint(self, tools):
        # Regression test for https://github.com/deepset-ai/haystack-core-integrations/issues/3181
        # the generator formats tools_cachepoint_config via _format_cache_point before calling _format_tools,
        # so _format_tools must append it as-is without an extra cachePoint wrapper.

        formatted_config = _format_cache_point({"type": "default"})
        assert formatted_config == {"cachePoint": {"type": "default"}}

        result = _format_tools(tools, tools_cachepoint_config=formatted_config)
        cache_entries = [e for e in result["tools"] if "cachePoint" in e]
        assert len(cache_entries) == 1
        assert cache_entries[0] == {"cachePoint": {"type": "default"}}

    def test_convert_file_content_to_bedrock_format_no_mime_type(self):
        file_content = FileContent(
            base64_data=base64.b64encode(b"This is a test file content."),
            mime_type=None,
            validation=False,
        )
        with pytest.raises(ValueError, match="MIME type is required"):
            _convert_file_content_to_bedrock_format(file_content)

    def test_convert_file_content_to_bedrock_format_document(self, test_files_path):
        file_path = test_files_path / "sample_pdf_1.pdf"
        file_content = FileContent.from_file_path(
            file_path,
            extra={"context": "Example context.", "citations": {"enabled": True}},
        )
        formatted_file_content = _convert_file_content_to_bedrock_format(file_content)
        assert formatted_file_content == {
            "document": {
                "format": "pdf",
                "source": {"bytes": base64.b64decode(file_content.base64_data)},
                "name": "samplepdf1",  # sanitized name
                "context": "Example context.",
                "citations": {"enabled": True},
            }
        }

        file_content.filename = None
        formatted_file_content = _convert_file_content_to_bedrock_format(file_content)
        assert formatted_file_content == {
            "document": {
                "format": "pdf",
                "source": {"bytes": base64.b64decode(file_content.base64_data)},
                "name": "filename",  # placeholder name
                "context": "Example context.",
                "citations": {"enabled": True},
            }
        }

    def test_convert_file_content_to_bedrock_format_document_empty_sanitized_name(self, test_files_path):
        file_content = FileContent(
            base64_data=base64.b64encode(b"This is a test file content."),
            mime_type="application/pdf",
            validation=False,
            filename=",.?<>@.pdf",
        )

        formatted_file_content = _convert_file_content_to_bedrock_format(file_content)
        assert formatted_file_content == {
            "document": {
                "format": "pdf",
                "source": {"bytes": base64.b64decode(file_content.base64_data)},
                "name": "filename",  # empty sanitized name is replaced with a placeholder
            }
        }

    def test_convert_file_content_to_bedrock_format_video(self, test_files_path):
        file_path = test_files_path / "video.mp4"
        file_content = FileContent.from_file_path(file_path)
        formatted_file_content = _convert_file_content_to_bedrock_format(file_content)
        assert formatted_file_content == {
            "video": {
                "format": "mp4",
                "source": {"bytes": base64.b64decode(file_content.base64_data)},
            }
        }

    def test_convert_file_content_to_bedrock_format_unsupported_mime_type(self):
        file_content = FileContent(
            base64_data=base64.b64encode(b"This is a test file content."),
            mime_type="image/tiff",
            validation=False,
        )
        with pytest.raises(ValueError, match="Unsupported file content MIME type"):
            _convert_file_content_to_bedrock_format(file_content)

    def test_format_messages(self):
        messages = [
            ChatMessage.from_system("\\nYou are a helpful assistant, be super brief in your responses."),
            ChatMessage.from_user("What's the capital of France?"),
            ChatMessage.from_assistant("The capital of France is Paris."),
            ChatMessage.from_user("What is the weather in Paris?"),
            ChatMessage.from_assistant(
                tool_calls=[ToolCall(id="123", tool_name="weather", arguments={"city": "Paris"})]
            ),
            ChatMessage.from_tool(
                tool_result="Sunny and 25°C",
                origin=ToolCall(id="123", tool_name="weather", arguments={"city": "Paris"}),
            ),
            ChatMessage.from_assistant("The weather in Paris is sunny and 25°C."),
        ]
        formatted_system_prompts, formatted_messages = _format_messages(messages)
        assert formatted_system_prompts == [
            {"text": "\\nYou are a helpful assistant, be super brief in your responses."}
        ]
        assert formatted_messages == [
            {"role": "user", "content": [{"text": "What's the capital of France?"}]},
            {
                "role": "assistant",
                "content": [{"text": "The capital of France is Paris."}],
            },
            {"role": "user", "content": [{"text": "What is the weather in Paris?"}]},
            {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "123",
                            "name": "weather",
                            "input": {"city": "Paris"},
                        }
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": "123",
                            "content": [{"text": "Sunny and 25°C"}],
                        }
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [{"text": "The weather in Paris is sunny and 25°C."}],
            },
        ]

    def test_format_tool_result_message_json_object(self):
        # a tool result string that parses as a JSON object is sent as a Bedrock "json" content block
        message = ChatMessage.from_tool(
            tool_result='{"city": "Paris", "temperature": 25}',
            origin=ToolCall(id="123", tool_name="weather", arguments={"city": "Paris"}),
        )
        formatted_message = _format_tool_result_message(message)
        assert formatted_message == {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "123",
                        "content": [{"json": {"city": "Paris", "temperature": 25}}],
                    }
                }
            ],
        }

    @pytest.mark.parametrize("tool_result", ["42", "true", "null", "[1, 2, 3]"])
    def test_format_tool_result_message_non_object_json_falls_back_to_text(self, tool_result):
        # Bedrock's toolResult.content[].json field requires a JSON object; a string that parses to a
        # non-object JSON value (number, bool, null, array) must fall back to a "text" content block,
        # otherwise Bedrock rejects the request with a ValidationException.
        message = ChatMessage.from_tool(
            tool_result=tool_result,
            origin=ToolCall(id="123", tool_name="weather", arguments={"city": "Paris"}),
        )
        formatted_message = _format_tool_result_message(message)
        assert formatted_message == {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "123",
                        "content": [{"text": tool_result}],
                    }
                }
            ],
        }

    def test_format_messages_with_cache_point(self):
        meta = {"cachePoint": {"type": "default"}}

        messages = [
            ChatMessage.from_system(
                "\\nYou are a helpful assistant, be super brief in your responses.",
                meta=meta,
            ),
            ChatMessage.from_user("What is the weather in Paris?", meta=meta),
            ChatMessage.from_assistant(
                tool_calls=[ToolCall(id="123", tool_name="weather", arguments={"city": "Paris"})],
                meta=meta,
            ),
            ChatMessage.from_tool(
                tool_result="Sunny and 25°C",
                origin=ToolCall(id="123", tool_name="weather", arguments={"city": "Paris"}),
                meta=meta,
            ),
            ChatMessage.from_assistant("The weather in Paris is sunny and 25°C.", meta=meta),
        ]
        formatted_system_prompts, formatted_messages = _format_messages(messages)
        assert formatted_system_prompts == [
            {"text": "\\nYou are a helpful assistant, be super brief in your responses."},
            {"cachePoint": {"type": "default"}},
        ]
        assert formatted_messages == [
            {
                "role": "user",
                "content": [
                    {"text": "What is the weather in Paris?"},
                    {"cachePoint": {"type": "default"}},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "123",
                            "name": "weather",
                            "input": {"city": "Paris"},
                        }
                    },
                    {"cachePoint": {"type": "default"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": "123",
                            "content": [{"text": "Sunny and 25°C"}],
                        }
                    },
                    {"cachePoint": {"type": "default"}},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"text": "The weather in Paris is sunny and 25°C."},
                    {"cachePoint": {"type": "default"}},
                ],
            },
        ]

    def test_format_messages_tool_result_cache_point_stays_in_its_own_turn(self):
        call_a = ToolCall(id="A", tool_name="weather", arguments={"city": "Paris"})
        call_b = ToolCall(id="B", tool_name="weather", arguments={"city": "Rome"})
        call_c = ToolCall(id="C", tool_name="weather", arguments={"city": "Berlin"})
        messages = [
            ChatMessage.from_user("What is the weather?"),
            ChatMessage.from_assistant(tool_calls=[call_a]),
            ChatMessage.from_tool("sunny", origin=call_a),
            # Parallel calls whose results arrive in separate messages, the first one carrying the cache point
            ChatMessage.from_assistant(tool_calls=[call_b, call_c]),
            ChatMessage.from_tool("rainy", origin=call_b, meta={"cachePoint": {"type": "default"}}),
            ChatMessage.from_tool("cloudy", origin=call_c),
        ]
        _, formatted_messages = _format_messages(messages)
        tool_result_turns = [m["content"] for m in formatted_messages if any("toolResult" in c for c in m["content"])]
        assert tool_result_turns == [
            [{"toolResult": {"toolUseId": "A", "content": [{"text": "sunny"}]}}],
            [
                {"toolResult": {"toolUseId": "B", "content": [{"text": "rainy"}]}},
                {"toolResult": {"toolUseId": "C", "content": [{"text": "cloudy"}]}},
                {"cachePoint": {"type": "default"}},
            ],
        ]

    def test_format_messages_with_system_cachepoint_config(self):
        system_cachepoint_config = {"cachePoint": {"type": "default"}}
        messages = [
            ChatMessage.from_system("You are a helpful assistant."),
            ChatMessage.from_user("Hello"),
        ]
        formatted_system_prompts, formatted_messages = _format_messages(
            messages, system_cachepoint_config=system_cachepoint_config
        )
        assert formatted_system_prompts == [
            {"text": "You are a helpful assistant."},
            {"cachePoint": {"type": "default"}},
        ]
        assert formatted_messages == [
            {"role": "user", "content": [{"text": "Hello"}]},
        ]

    def test_format_messages_system_cachepoint_config_does_not_double_append_when_per_message_cache_point_set(self):
        system_cachepoint_config = {"cachePoint": {"type": "default"}}
        # per-message cache point (raw, before _format_cache_point wrapping)
        messages = [
            ChatMessage.from_system("You are a helpful assistant.", meta={"cachePoint": {"type": "default"}}),
            ChatMessage.from_user("Hello"),
        ]
        formatted_system_prompts, _ = _format_messages(messages, system_cachepoint_config=system_cachepoint_config)
        # per-message cache point takes priority; system_cachepoint_config is not also appended
        assert formatted_system_prompts == [
            {"text": "You are a helpful assistant."},
            {"cachePoint": {"type": "default"}},
        ]

    def test_format_messages_tool_result_with_image(self):
        base64_image = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        )

        messages = [
            ChatMessage.from_user("Retrieve the image and describe it in max 5 words."),
            ChatMessage.from_assistant(
                tool_calls=[
                    ToolCall(
                        id="123",
                        tool_name="image_retriever",
                        arguments={"query": "random query"},
                    )
                ]
            ),
            ChatMessage.from_tool(
                tool_result=[
                    TextContent("Here's the retrieved image"),
                    ImageContent(base64_image=base64_image, mime_type="image/png"),
                ],
                origin=ToolCall(
                    id="123",
                    tool_name="image_retriever",
                    arguments={"query": "random query"},
                ),
            ),
            ChatMessage.from_assistant("Beautiful landscape with mountains"),
        ]
        formatted_system_prompts, formatted_messages = _format_messages(messages)
        assert formatted_system_prompts == []
        assert formatted_messages == [
            {
                "role": "user",
                "content": [{"text": "Retrieve the image and describe it in max 5 words."}],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "123",
                            "name": "image_retriever",
                            "input": {"query": "random query"},
                        }
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": "123",
                            "content": [
                                {"text": "Here's the retrieved image"},
                                {
                                    "image": {
                                        "format": "png",
                                        "source": {"bytes": base64.b64decode(base64_image)},
                                    }
                                },
                            ],
                        }
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [{"text": "Beautiful landscape with mountains"}],
            },
        ]

    def test_format_tool_result_message_with_file_content(self):
        file_content = FileContent(
            base64_data=base64.b64encode(b"This is a test document."),
            mime_type="application/pdf",
            filename="test document.pdf",
            validation=False,
        )
        message = ChatMessage.from_tool(
            tool_result=[TextContent("Here's the retrieved document"), file_content],
            origin=ToolCall(id="123", tool_name="file_retriever", arguments={"path": "test document.pdf"}),
        )

        formatted_message = _format_tool_result_message(message)

        assert formatted_message == {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "123",
                        "content": [
                            {"text": "Here's the retrieved document"},
                            {
                                "document": {
                                    "format": "pdf",
                                    "source": {"bytes": b"This is a test document."},
                                    "name": "test document",
                                }
                            },
                        ],
                    }
                }
            ],
        }

    def test_format_messages_makes_document_names_unique(self):
        def pdf(filename: str | None) -> FileContent:
            return FileContent(
                base64_data=base64.b64encode(b"doc").decode(), mime_type="application/pdf", filename=filename
            )

        tool_call = ToolCall(id="123", tool_name="file_retriever", arguments={})
        messages = [
            ChatMessage.from_user(content_parts=["Compare these", pdf("report.pdf"), pdf(None), pdf(None)]),
            ChatMessage.from_assistant("Done"),
            # sanitized to the same name as "report.pdf"
            ChatMessage.from_user(content_parts=["And this one", pdf("rep_ort.pdf"), pdf("report (2).pdf")]),
            ChatMessage.from_assistant(tool_calls=[tool_call]),
            ChatMessage.from_tool(tool_result=[TextContent("Found it"), pdf("report.pdf")], origin=tool_call),
        ]

        def document_names(formatted_messages: list[dict]) -> list[str]:
            blocks = [block for message in formatted_messages for block in message["content"]]
            nested = [content for block in blocks for content in block.get("toolResult", {}).get("content", [block])]
            return [content["document"]["name"] for content in nested if "document" in content]

        _, formatted_messages = _format_messages(messages)

        assert document_names(formatted_messages) == [
            "report",
            "filename",
            "filename (2)",
            "report (2)",
            "report (2) (2)",
            "report (3)",
        ]

        # the names of earlier documents don't depend on later messages, so cached prefixes stay valid
        _, formatted_first_message = _format_messages(messages[:1])
        assert formatted_first_message == formatted_messages[:1]

    def test_format_tool_result_message_with_unsupported_list_item_raises(self):
        message = ChatMessage.from_tool(
            tool_result=[TextContent("This is supported"), 256],
            origin=ToolCall(id="123", tool_name="test_tool", arguments={}),
        )

        with pytest.raises(
            ValueError,
            match=(
                r"Unsupported content type in tool call result list. "
                "Only TextContent, ImageContent, and FileContent are supported."
            ),
        ):
            _format_tool_result_message(message)

    def test_format_message_thinking(self):
        assistant_message = ChatMessage.from_assistant(
            "This is a test message.",
            reasoning=ReasoningContent(
                reasoning_text="This is the reasoning behind the message.",
                extra={
                    "signature": "reasoning_signature",
                },
            ),
        )
        formatted_message = _format_messages([assistant_message])[1][0]
        assert formatted_message == {
            "role": "assistant",
            "content": [
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": "This is the reasoning behind the message.",
                            "signature": "reasoning_signature",
                        }
                    }
                },
                {"text": "This is a test message."},
            ],
        }

        tool_call_message = ChatMessage.from_assistant(
            "This is a test message with a tool call.",
            tool_calls=[ToolCall(id="123", tool_name="test_tool", arguments={"key": "value"})],
            reasoning=ReasoningContent(
                reasoning_text="This is the reasoning behind the tool call.",
                extra={
                    "signature": "reasoning_signature",
                },
            ),
        )
        formatted_message = _format_messages([tool_call_message])[1][0]
        assert formatted_message == {
            "role": "assistant",
            "content": [
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": "This is the reasoning behind the tool call.",
                            "signature": "reasoning_signature",
                        }
                    }
                },
                {"text": "This is a test message with a tool call."},
                {
                    "toolUse": {
                        "toolUseId": "123",
                        "name": "test_tool",
                        "input": {"key": "value"},
                    }
                },
            ],
        }

    @pytest.mark.parametrize(
        "reasoning_extra",
        [
            {},
            # reasoning produced by OpenAIResponsesChatGenerator
            {"id": "rs_123", "type": "reasoning", "encrypted_content": "gAAAA...", "status": "completed"},
        ],
    )
    def test_format_messages_drops_reasoning_without_signature(self, reasoning_extra):
        reasoning = ReasoningContent(reasoning_text="Reasoning from another provider.", extra=reasoning_extra)
        text_message = ChatMessage.from_assistant("This is a test message.", reasoning=reasoning)
        tool_call_message = ChatMessage.from_assistant(
            "This is a test message with a tool call.",
            tool_calls=[ToolCall(id="123", tool_name="test_tool", arguments={"key": "value"})],
            reasoning=reasoning,
        )

        formatted_messages = _format_messages([text_message, tool_call_message])[1]

        assert formatted_messages == [
            {"role": "assistant", "content": [{"text": "This is a test message."}]},
            {
                "role": "assistant",
                "content": [
                    {"text": "This is a test message with a tool call."},
                    {"toolUse": {"toolUseId": "123", "name": "test_tool", "input": {"key": "value"}}},
                ],
            },
        ]

    def test_format_user_message(self):
        plain_user_message = ChatMessage.from_user("This is a test message.")
        formatted_message = _format_user_message(plain_user_message)
        assert formatted_message == {
            "role": "user",
            "content": [{"text": "This is a test message."}],
        }

        base64_image = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
        image_content = ImageContent(base64_image)
        image_message = ChatMessage.from_user(content_parts=["This is a test message.", image_content])
        formatted_message = _format_user_message(image_message)
        assert formatted_message == {
            "role": "user",
            "content": [
                {"text": "This is a test message."},
                {
                    "image": {
                        "format": "png",
                        "source": {"bytes": base64.b64decode(base64_image)},
                    }
                },
            ],
        }

    def test_format_user_message_errors(self):
        base64_image = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="

        image_content_unsupported_format = ImageContent(base64_image, mime_type="image/tiff")
        image_message = ChatMessage.from_user(
            content_parts=["This is a test message.", image_content_unsupported_format]
        )
        with pytest.raises(ValueError):
            _format_user_message(image_message)

    def test_format_textual_assistant_message(self):
        assistant_message = ChatMessage.from_assistant(
            "This is a test message.",
            reasoning=ReasoningContent(
                reasoning_text="This is the reasoning behind the message.",
                extra={
                    "signature": "reasoning_signature",
                },
            ),
        )
        formatted_message = _format_textual_assistant_message(assistant_message)
        assert formatted_message == {
            "role": "assistant",
            "content": [
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": "This is the reasoning behind the message.",
                            "signature": "reasoning_signature",
                        }
                    }
                },
                {"text": "This is a test message."},
            ],
        }

    def test_format_messages_multi_tool(self):
        messages = [
            ChatMessage.from_user("What is the weather in Berlin and Paris?"),
            ChatMessage.from_assistant(
                text="To provide you with the weather information for both Berlin and Paris, I'll need to use the "
                "weather tool for each city. I'll make two separate calls to the weather_tool function to get "
                "this information for you.",
                tool_calls=[
                    ToolCall(
                        tool_name="weather_tool",
                        arguments={"location": "Berlin"},
                        id="tooluse_evFtOFYeSiG_TQ0cAAgy4Q",
                    ),
                    ToolCall(
                        tool_name="weather_tool",
                        arguments={"location": "Paris"},
                        id="tooluse_Oc0n2we2RvquHwuPEflaQA",
                    ),
                ],
                name=None,
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "index": 0,
                    "finish_reason": "tool_use",
                    "usage": {
                        "prompt_tokens": 366,
                        "completion_tokens": 134,
                        "total_tokens": 500,
                    },
                },
            ),
            ChatMessage.from_tool(
                tool_result="Mostly sunny",
                origin=ToolCall(
                    tool_name="weather_tool",
                    arguments={"location": "Berlin"},
                    id="tooluse_evFtOFYeSiG_TQ0cAAgy4Q",
                ),
            ),
            ChatMessage.from_tool(
                tool_result="Mostly cloudy",
                origin=ToolCall(
                    tool_name="weather_tool",
                    arguments={"location": "Paris"},
                    id="tooluse_Oc0n2we2RvquHwuPEflaQA",
                ),
            ),
        ]
        formatted_system_prompts, formatted_messages = _format_messages(messages)
        assert formatted_system_prompts == []
        assert formatted_messages == [
            {
                "role": "user",
                "content": [{"text": "What is the weather in Berlin and Paris?"}],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "text": "To provide you with the weather information for both Berlin and Paris, I'll need to "
                        "use the weather tool for each city. I'll make two separate calls to the weather_tool "
                        "function to get this information for you."
                    },
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_evFtOFYeSiG_TQ0cAAgy4Q",
                            "name": "weather_tool",
                            "input": {"location": "Berlin"},
                        }
                    },
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_Oc0n2we2RvquHwuPEflaQA",
                            "name": "weather_tool",
                            "input": {"location": "Paris"},
                        }
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": "tooluse_evFtOFYeSiG_TQ0cAAgy4Q",
                            "content": [{"text": "Mostly sunny"}],
                        }
                    },
                    {
                        "toolResult": {
                            "toolUseId": "tooluse_Oc0n2we2RvquHwuPEflaQA",
                            "content": [{"text": "Mostly cloudy"}],
                        }
                    },
                ],
            },
        ]

    def test_extract_replies_from_text_response(self):
        model = "global.anthropic.claude-sonnet-4-6"
        text_response = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "This is a test response"}],
                }
            },
            "stopReason": "end_turn",
            "usage": {
                "inputTokens": 10,
                "outputTokens": 20,
                "totalTokens": 30,
                "cacheReadInputTokens": 1000,
                "cacheWriteInputTokens": 1500,
                "cacheDetails": [{"ttl": "5m", "inputTokens": 500}, {"ttl": "1h", "inputTokens": 1000}],
            },
        }

        replies = _parse_completion_response(text_response, model)
        assert len(replies) == 1
        assert replies[0].text == "This is a test response"
        assert replies[0].role == ChatRole.ASSISTANT
        assert replies[0].meta == {
            "model": model,
            "finish_reason": "stop",
            "usage": {
                "prompt_tokens": 2510,  # inputTokens + cacheRead + cacheWrite
                "completion_tokens": 20,
                "total_tokens": 2530,  # prompt_tokens + completion_tokens, not Converse's `totalTokens`
                "cache_read_input_tokens": 1000,
                "cache_write_input_tokens": 1500,
                "cache_details": [{"ttl": "5m", "inputTokens": 500}, {"ttl": "1h", "inputTokens": 1000}],
            },
            "index": 0,
        }

    def test_extract_replies_from_tool_response(self):
        model = "global.anthropic.claude-sonnet-4-6"
        tool_response = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "123",
                                "name": "test_tool",
                                "input": {"key": "value"},
                            }
                        }
                    ],
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 15, "outputTokens": 25, "totalTokens": 40},
        }

        replies = _parse_completion_response(tool_response, model)
        assert len(replies) == 1
        tool_content = replies[0].tool_call
        assert tool_content.id == "123"
        assert tool_content.tool_name == "test_tool"
        assert tool_content.arguments == {"key": "value"}
        assert replies[0].role == ChatRole.ASSISTANT
        assert replies[0].meta == {
            "model": model,
            "finish_reason": "tool_calls",
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 25,
                "total_tokens": 40,
                "cache_read_input_tokens": 0,
                "cache_write_input_tokens": 0,
                "cache_details": [],
            },
            "index": 0,
        }

    def test_extract_replies_from_text_mixed_response(self):
        model = "global.anthropic.claude-sonnet-4-6"
        mixed_response = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"text": "Let me help you with that. I'll use the search tool to find the answer."},
                        {
                            "toolUse": {
                                "toolUseId": "456",
                                "name": "search_tool",
                                "input": {"query": "test"},
                            }
                        },
                    ],
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 25, "outputTokens": 35, "totalTokens": 60},
        }

        replies = _parse_completion_response(mixed_response, model)
        assert len(replies) == 1
        assert replies[0].text == "Let me help you with that. I'll use the search tool to find the answer."
        tool_content = replies[0].tool_call
        assert tool_content.id == "456"
        assert tool_content.tool_name == "search_tool"
        assert tool_content.arguments == {"query": "test"}
        assert replies[0].role == ChatRole.ASSISTANT
        assert replies[0].meta == {
            "model": model,
            "finish_reason": "stop",
            "usage": {
                "prompt_tokens": 25,
                "completion_tokens": 35,
                "total_tokens": 60,
                "cache_read_input_tokens": 0,
                "cache_write_input_tokens": 0,
                "cache_details": [],
            },
            "index": 0,
        }

    def test_extract_replies_from_multi_tool_response(self):
        model = "global.anthropic.claude-sonnet-4-6"
        response_body = {
            "ResponseMetadata": {
                "RequestId": "0ba58797-2194-4779-9a53-597c24ce337a",
                "HTTPStatusCode": 200,
                "HTTPHeaders": {
                    "date": "Tue, 06 May 2025 20:47:24 GMT",
                    "content-type": "application/json",
                    "content-length": "616",
                    "connection": "keep-alive",
                    "x-amzn-requestid": "0ba58797-2194-4779-9a53-597c24ce337a",
                },
                "RetryAttempts": 0,
            },
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "text": "To provide you with the weather information for both Berlin and Paris, I'll need "
                            "to use the weather tool for each city. I'll make two separate calls to the "
                            "weather_tool function to get this information for you."
                        },
                        {
                            "toolUse": {
                                "toolUseId": "tooluse_evFtOFYeSiG_TQ0cAAgy4Q",
                                "name": "weather_tool",
                                "input": {"location": "Berlin"},
                            }
                        },
                        {
                            "toolUse": {
                                "toolUseId": "tooluse_Oc0n2we2RvquHwuPEflaQA",
                                "name": "weather_tool",
                                "input": {"location": "Paris"},
                            }
                        },
                    ],
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 366, "outputTokens": 134, "totalTokens": 500},
            "metrics": {"latencyMs": 3726},
        }
        replies = _parse_completion_response(response_body, model)

        expected_message = ChatMessage.from_assistant(
            text="To provide you with the weather information for both Berlin and Paris, I'll need to use the weather "
            "tool for each city. I'll make two separate calls to the weather_tool function to get this "
            "information for you.",
            tool_calls=[
                ToolCall(
                    tool_name="weather_tool",
                    arguments={"location": "Berlin"},
                    id="tooluse_evFtOFYeSiG_TQ0cAAgy4Q",
                ),
                ToolCall(
                    tool_name="weather_tool",
                    arguments={"location": "Paris"},
                    id="tooluse_Oc0n2we2RvquHwuPEflaQA",
                ),
            ],
            name=None,
            meta={
                "model": "global.anthropic.claude-sonnet-4-6",
                "index": 0,
                "finish_reason": "tool_calls",
                "usage": {
                    "prompt_tokens": 366,
                    "completion_tokens": 134,
                    "total_tokens": 500,
                    "cache_read_input_tokens": 0,
                    "cache_write_input_tokens": 0,
                    "cache_details": [],
                },
            },
        )
        assert replies[0] == expected_message

    def test_extract_replies_from_one_tool_response_with_thinking(self):
        model = "arn:aws:bedrock:us-east-1::inference-profile/us.anthropic.claude-3-7-sonnet-20250219-v1:0"
        response_body = {
            "ResponseMetadata": {
                "RequestId": "d7be81a1-5d37-40fe-936a-7c96e850cdda",
                "HTTPStatusCode": 200,
                "HTTPHeaders": {
                    "date": "Tue, 15 Jul 2025 12:49:56 GMT",
                    "content-type": "application/json",
                    "content-length": "1107",
                    "connection": "keep-alive",
                    "x-amzn-requestid": "d7be81a1-5d37-40fe-936a-7c96e850cdda",
                },
                "RetryAttempts": 0,
            },
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "reasoningContent": {
                                "reasoningText": {
                                    "text": "The user wants to know the weather in Paris. I have a `weather` function "
                                    "available that can provide this information. \n\nRequired parameters for "
                                    "the weather function:\n- city: The city to get the weather for\n\nIn this "
                                    'case, the user has clearly specified "Paris" as the city, so I have all '
                                    "the required information to make the function call.",
                                    "signature": "...",
                                }
                            }
                        },
                        {"text": "I'll check the current weather in Paris for you."},
                        {
                            "toolUse": {
                                "toolUseId": "tooluse_iUqy8-ypSByLK5zFkka8uA",
                                "name": "weather",
                                "input": {"city": "Paris"},
                            }
                        },
                    ],
                }
            },
            "stopReason": "tool_use",
            "usage": {
                "inputTokens": 412,
                "outputTokens": 146,
                "totalTokens": 558,
                "cacheReadInputTokens": 0,
                "cacheWriteInputTokens": 0,
                "cacheDetails": [],
            },
            "metrics": {"latencyMs": 4811},
        }
        replies = _parse_completion_response(response_body, model)

        expected_message = ChatMessage.from_assistant(
            text="I'll check the current weather in Paris for you.",
            tool_calls=[
                ToolCall(
                    tool_name="weather",
                    arguments={"city": "Paris"},
                    id="tooluse_iUqy8-ypSByLK5zFkka8uA",
                )
            ],
            reasoning=ReasoningContent(
                reasoning_text="The user wants to know the weather in Paris. I have a `weather` function available "
                "that can provide this information. \n\nRequired parameters for the weather function:\n- city: The "
                'city to get the weather for\n\nIn this case, the user has clearly specified "Paris" as the city, so '
                "I have all the required information to make the function call.",
                extra={
                    "signature": "...",
                },
            ),
            meta={
                "model": "arn:aws:bedrock:us-east-1::inference-profile/us.anthropic.claude-3-7-sonnet-20250219-v1:0",
                "index": 0,
                "finish_reason": "tool_calls",
                "usage": {
                    "prompt_tokens": 412,
                    "completion_tokens": 146,
                    "total_tokens": 558,
                    "cache_read_input_tokens": 0,
                    "cache_write_input_tokens": 0,
                    "cache_details": [],
                },
            },
        )
        assert replies[0] == expected_message

    def test_extract_replies_with_guardrail(self):
        model = "global.anthropic.claude-sonnet-4-6"

        trace = {
            "guardrail": {
                "inputAssessment": {
                    "test_guardrail_id": {
                        "topicPolicy": {
                            "topics": [
                                {
                                    "name": "Investments topic",
                                    "type": "DENY",
                                    "action": "BLOCKED",
                                    "detected": True,
                                }
                            ]
                        },
                        "invocationMetrics": {
                            "guardrailProcessingLatency": 273,
                            "usage": {
                                "topicPolicyUnits": 1,
                                "contentPolicyUnits": 0,
                                "wordPolicyUnits": 0,
                                "sensitiveInformationPolicyUnits": 0,
                                "sensitiveInformationPolicyFreeUnits": 0,
                                "contextualGroundingPolicyUnits": 0,
                                "contentPolicyImageUnits": 0,
                            },
                            "guardrailCoverage": {"textCharacters": {"guarded": 48, "total": 48}},
                        },
                    }
                },
                "actionReason": "Guardrail blocked.",
            }
        }

        response_body = {
            "ResponseMetadata": {
                "RequestId": "7f2b43ef-fb52-40e4-ab14-8cc1edaf5013",
                "HTTPStatusCode": 200,
                "HTTPHeaders": {
                    "date": "Thu, 18 Sep 2025 09:14:48 GMT",
                    "content-type": "application/json",
                    "content-length": "835",
                    "connection": "keep-alive",
                    "x-amzn-requestid": "7f2b43ef-fb52-40e4-ab14-8cc1edaf5013",
                },
                "RetryAttempts": 0,
            },
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "Sorry, the model cannot answer this question."}],
                }
            },
            "stopReason": "guardrail_intervened",
            "usage": {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0},
            "metrics": {"latencyMs": 316},
            "trace": trace,
        }

        replies = _parse_completion_response(response_body, model)
        assert len(replies) == 1
        assert replies[0].text == "Sorry, the model cannot answer this question."
        assert replies[0].role == ChatRole.ASSISTANT
        assert replies[0].meta == {
            "model": model,
            "finish_reason": "content_filter",
            "index": 0,
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_write_input_tokens": 0,
                "cache_details": [],
            },
            "trace": trace,
        }

    def test_parse_completion_response_with_citations(self):
        model = "anthropic.claude-4-6-sonnet"

        response_body = {
            "ResponseMetadata": {
                "RequestId": "7f2b43ef-fb52-40e4-ab14-8cc1edaf5013",
                "HTTPStatusCode": 200,
                "HTTPHeaders": {
                    "date": "Thu, 18 Sep 2025 09:14:48 GMT",
                    "content-type": "application/json",
                    "content-length": "835",
                    "connection": "keep-alive",
                    "x-amzn-requestid": "7f2b43ef-fb52-40e4-ab14-8cc1edaf5013",
                },
                "RetryAttempts": 0,
            },
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"text": "No, this is not a paper on Large Language Models. "},
                        {
                            "citationsContent": {
                                "content": [
                                    {
                                        "text": (
                                            "It is a sample PDF file covering the history and standardization of "
                                            "the PDF format by Adobe Systems."
                                        )
                                    }
                                ],
                                "citations": [
                                    {
                                        "title": "samplepdf1",
                                        "sourceContent": [
                                            {
                                                "text": (
                                                    "A sample PDF file \r\nHistory and standardization\r\nFormat (PDF) "
                                                    "Adobe Systems made the PDF specification available free of \r\n"
                                                    "charge in 1993. "
                                                )
                                            }
                                        ],
                                        "location": {
                                            "documentPage": {
                                                "documentIndex": 0,
                                                "start": 1,
                                                "end": 2,
                                            }
                                        },
                                    }
                                ],
                            }
                        },
                    ],
                }
            },
        }

        replies = _parse_completion_response(response_body, model)
        assert len(replies) == 1
        assert replies[0].text == (
            "No, this is not a paper on Large Language Models. It is a sample PDF file covering the history and "
            "standardization of the PDF format by Adobe Systems."
        )
        assert replies[0].role == ChatRole.ASSISTANT
        assert replies[0].meta["citations"] == {
            "content": [
                {
                    "text": (
                        "It is a sample PDF file covering the history and standardization of the PDF format by "
                        "Adobe Systems."
                    )
                }
            ],
            "citations": [
                {
                    "title": "samplepdf1",
                    "sourceContent": [
                        {
                            "text": (
                                "A sample PDF file \r\nHistory and standardization\r\nFormat (PDF) Adobe Systems "
                                "made the PDF specification available free of \r\ncharge in 1993. "
                            )
                        }
                    ],
                    "location": {"documentPage": {"documentIndex": 0, "start": 1, "end": 2}},
                }
            ],
        }

    def test_parse_completion_response_with_multiple_citation_blocks(self):
        first_block = {
            "content": [{"text": "revenue grew 10%"}],
            "citations": [
                {
                    "title": "report",
                    "sourceContent": [{"text": "Revenue grew 10%."}],
                    "location": {"documentPage": {"documentIndex": 0, "start": 2, "end": 3}},
                }
            ],
        }
        second_block = {
            "content": [{"text": "costs fell 3%"}],
            "citations": [
                {
                    "title": "report",
                    "sourceContent": [{"text": "Costs fell 3%."}],
                    "location": {"documentPage": {"documentIndex": 0, "start": 7, "end": 8}},
                }
            ],
        }
        response_body = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"text": "According to the report, "},
                        {"citationsContent": first_block},
                        {"text": " and "},
                        {"citationsContent": second_block},
                        {"text": "."},
                    ],
                }
            },
        }

        replies = _parse_completion_response(response_body, "global.anthropic.claude-sonnet-4-6")

        assert replies[0].text == "According to the report, revenue grew 10% and costs fell 3%."
        assert replies[0].meta["citations"] == {
            "content": first_block["content"] + second_block["content"],
            "citations": first_block["citations"] + second_block["citations"],
        }
        # The response itself is left as it was
        assert len(first_block["citations"]) == 1

    def test_process_streaming_response_one_tool_call(self):
        """
        Test that process_streaming_response correctly handles streaming events and accumulates responses
        """
        model = "global.anthropic.claude-sonnet-4-6"
        type_ = (
            "haystack_integrations.components.generators.amazon_bedrock.chat.chat_generator.AmazonBedrockChatGenerator"
        )
        base_meta = {"model": model, "received_at": ANY}
        streaming_chunks = []

        def test_callback(chunk: StreamingChunk):
            streaming_chunks.append(chunk)

        # Simulate a stream of events for both text and tool use
        events = [
            {"messageStart": {"role": "assistant"}},
            {
                "contentBlockDelta": {
                    "delta": {"text": "Certainly! I can"},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"text": " help you find out"},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"text": " the weather"},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"text": " in Berlin. To"},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"text": " get this information, I'll"},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"text": " use the weather tool available"},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"text": " to me."},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"text": " Let me fetch"},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"text": " that data for"},
                    "contentBlockIndex": 0,
                }
            },
            {"contentBlockDelta": {"delta": {"text": " you."}, "contentBlockIndex": 0}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {
                "contentBlockStart": {
                    "start": {
                        "toolUse": {
                            "toolUseId": "tooluse_pLGRAmK7TNKoZQ_rntVN_Q",
                            "name": "weather_tool",
                        }
                    },
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": ""}},
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": '{"'}},
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": 'location": '}},
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": '"B'}},
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": 'erlin"}'}},
                    "contentBlockIndex": 1,
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 1}},
            {"messageStop": {"stopReason": "tool_use"}},
            {
                "metadata": {
                    "usage": {
                        "inputTokens": 364,
                        "outputTokens": 71,
                        "totalTokens": 435,
                    },
                    "metrics": {"latencyMs": 2449},
                }
            },
        ]

        c_info = ComponentInfo(type=type_)

        replies = _parse_streaming_response(events, test_callback, model, c_info)
        # Pop completion_start_time since it will always change
        replies[0].meta.pop("completion_start_time")
        expected_messages = [
            ChatMessage.from_assistant(
                text="Certainly! I can help you find out the weather in Berlin. To get this information, I'll use the "
                "weather tool available to me. Let me fetch that data for you.",
                name=None,
                tool_calls=[
                    ToolCall(
                        tool_name="weather_tool",
                        arguments={"location": "Berlin"},
                        id="tooluse_pLGRAmK7TNKoZQ_rntVN_Q",
                    )
                ],
                meta={
                    "model": model,
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "usage": {
                        "prompt_tokens": 364,
                        "completion_tokens": 71,
                        "total_tokens": 435,
                        "cache_read_input_tokens": 0,
                        "cache_write_input_tokens": 0,
                        "cache_details": [],
                    },
                },
            )
        ]

        expected_chunks = [
            StreamingChunk(content="", meta=base_meta, component_info=c_info),
            StreamingChunk(
                content="Certainly! I can",
                meta=base_meta,
                component_info=c_info,
                index=0,
                start=True,
            ),
            StreamingChunk(
                content=" help you find out",
                meta=base_meta,
                component_info=c_info,
                index=0,
            ),
            StreamingChunk(content=" the weather", meta=base_meta, component_info=c_info, index=0),
            StreamingChunk(content=" in Berlin. To", meta=base_meta, component_info=c_info, index=0),
            StreamingChunk(
                content=" get this information, I'll",
                meta=base_meta,
                component_info=c_info,
                index=0,
            ),
            StreamingChunk(
                content=" use the weather tool available",
                meta=base_meta,
                component_info=c_info,
                index=0,
            ),
            StreamingChunk(content=" to me.", meta=base_meta, component_info=c_info, index=0),
            StreamingChunk(content=" Let me fetch", meta=base_meta, component_info=c_info, index=0),
            StreamingChunk(content=" that data for", meta=base_meta, component_info=c_info, index=0),
            StreamingChunk(content=" you.", meta=base_meta, component_info=c_info, index=0),
            StreamingChunk(content="", meta=base_meta, component_info=c_info),
            StreamingChunk(
                content="",
                meta=base_meta,
                component_info=c_info,
                index=1,
                tool_calls=[
                    ToolCallDelta(
                        index=1,
                        tool_name="weather_tool",
                        id="tooluse_pLGRAmK7TNKoZQ_rntVN_Q",
                    )
                ],
                start=True,
            ),
            StreamingChunk(
                content="",
                meta=base_meta,
                component_info=c_info,
                index=1,
                tool_calls=[ToolCallDelta(index=1, arguments="")],
            ),
            StreamingChunk(
                content="",
                meta=base_meta,
                component_info=c_info,
                index=1,
                tool_calls=[ToolCallDelta(index=1, arguments='{"')],
            ),
            StreamingChunk(
                content="",
                meta=base_meta,
                component_info=c_info,
                index=1,
                tool_calls=[ToolCallDelta(index=1, arguments='location": ')],
            ),
            StreamingChunk(
                content="",
                meta=base_meta,
                component_info=c_info,
                index=1,
                tool_calls=[ToolCallDelta(index=1, arguments='"B')],
            ),
            StreamingChunk(
                content="",
                meta=base_meta,
                component_info=c_info,
                index=1,
                tool_calls=[ToolCallDelta(index=1, arguments='erlin"}')],
            ),
            StreamingChunk(content="", meta=base_meta, component_info=c_info),
            StreamingChunk(
                content="",
                meta=base_meta,
                component_info=c_info,
                finish_reason="tool_calls",
            ),
            StreamingChunk(
                content="",
                meta={
                    "model": model,
                    "received_at": ANY,
                    "usage": {
                        "prompt_tokens": 364,
                        "completion_tokens": 71,
                        "total_tokens": 435,
                        "cache_read_input_tokens": 0,
                        "cache_write_input_tokens": 0,
                        "cache_details": [],
                    },
                },
                component_info=c_info,
            ),
        ]
        # Verify streaming chunks were received for all content
        assert len(streaming_chunks) == 21
        for idx, chunk in enumerate(streaming_chunks):
            assert chunk == expected_chunks[idx]

        # Verify final replies
        assert len(replies) == 1
        assert replies == expected_messages

    def test_process_streaming_response_one_tool_call_with_thinking(self):
        model = "arn:aws:bedrock:us-east-1::inference-profile/us.anthropic.claude-sonnet-4-20250514-v1:0"
        type_ = (
            "haystack_integrations.components.generators.amazon_bedrock.chat.chat_generator.AmazonBedrockChatGenerator"
        )
        streaming_chunks = []

        def test_callback(chunk: StreamingChunk):
            streaming_chunks.append(chunk)

        events = [
            {"messageStart": {"role": "assistant"}},
            {
                "contentBlockDelta": {
                    "delta": {"reasoningContent": {"text": "The user is asking about the weather"}},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"reasoningContent": {"text": " in Paris. I have"}},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"reasoningContent": {"text": " access to a"}},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"reasoningContent": {"text": " weather function that takes"}},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"reasoningContent": {"text": " a city parameter. Paris"}},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"reasoningContent": {"text": " is clearly specifie"}},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"reasoningContent": {"text": "d as the city, so I have all"}},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"reasoningContent": {"text": " the required parameters to make the"}},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"reasoningContent": {"text": " function call."}},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"reasoningContent": {"signature": "..."}},
                    "contentBlockIndex": 0,
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {
                "contentBlockStart": {
                    "start": {
                        "toolUse": {
                            "toolUseId": "tooluse_1gPhO4A1RNWgzKbt1PXWLg",
                            "name": "weather",
                        }
                    },
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": ""}},
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": '{"ci'}},
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": "ty"}},
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": '": "P'}},
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": "aris"}},
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": '"}'}},
                    "contentBlockIndex": 1,
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 1}},
            {"messageStop": {"stopReason": "tool_use"}},
            {
                "metadata": {
                    "usage": {
                        "inputTokens": 412,
                        "outputTokens": 104,
                        "totalTokens": 516,
                    },
                    "metrics": {"latencyMs": 2134},
                }
            },
        ]

        replies = _parse_streaming_response(events, test_callback, model, ComponentInfo(type=type_))

        expected_messages = [
            ChatMessage.from_assistant(
                tool_calls=[
                    ToolCall(
                        tool_name="weather",
                        arguments={"city": "Paris"},
                        id="tooluse_1gPhO4A1RNWgzKbt1PXWLg",
                    )
                ],
                reasoning=ReasoningContent(
                    reasoning_text="The user is asking about the weather in Paris. I have access to a weather function "
                    "that takes a city parameter. Paris is clearly specified as the city, so I have all the required "
                    "parameters to make the function call.",
                    extra={
                        "signature": "...",
                    },
                ),
                meta={
                    "model": "arn:aws:bedrock:us-east-1::inference-profile/us.anthropic.claude-sonnet-4-20250514-v1:0",
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "usage": {
                        "prompt_tokens": 412,
                        "completion_tokens": 104,
                        "total_tokens": 516,
                        "cache_read_input_tokens": 0,
                        "cache_write_input_tokens": 0,
                        "cache_details": [],
                    },
                    "completion_start_time": ANY,
                },
            )
        ]
        assert replies == expected_messages

        # Verify streaming chunks carry reasoning in the reasoning field, not in meta
        reasoning_chunks = [c for c in streaming_chunks if c.reasoning is not None]
        assert len(reasoning_chunks) > 0
        for chunk in reasoning_chunks:
            assert "reasoning_contents" not in chunk.meta

    def test_parse_streaming_response_with_two_tool_calls(self):
        model = "global.anthropic.claude-sonnet-4-6"
        type_ = (
            "haystack_integrations.components.generators.amazon_bedrock.chat.chat_generator.AmazonBedrockChatGenerator"
        )
        streaming_chunks = []

        def test_callback(chunk: StreamingChunk):
            streaming_chunks.append(chunk)

        events = [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"delta": {"text": "To"}, "contentBlockIndex": 0}},
            {
                "contentBlockDelta": {
                    "delta": {"text": " answer your question about the"},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"text": " weather in Berlin and Paris, I'll"},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"text": " need to use the weather_tool"},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"text": " for each city. Let"},
                    "contentBlockIndex": 0,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"text": " me fetch that information for"},
                    "contentBlockIndex": 0,
                }
            },
            {"contentBlockDelta": {"delta": {"text": " you."}, "contentBlockIndex": 0}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {
                "contentBlockStart": {
                    "start": {
                        "toolUse": {
                            "toolUseId": "tooluse_A0jTtaiQTFmqD_cIq8I1BA",
                            "name": "weather_tool",
                        }
                    },
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": ""}},
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": '{"location":'}},
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": ' "Be'}},
                    "contentBlockIndex": 1,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": 'rlin"}'}},
                    "contentBlockIndex": 1,
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 1}},
            {
                "contentBlockStart": {
                    "start": {
                        "toolUse": {
                            "toolUseId": "tooluse_LTc2TUMgTRiobK5Z5CCNSw",
                            "name": "weather_tool",
                        }
                    },
                    "contentBlockIndex": 2,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": ""}},
                    "contentBlockIndex": 2,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": '{"l'}},
                    "contentBlockIndex": 2,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": "ocati"}},
                    "contentBlockIndex": 2,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": 'on": "P'}},
                    "contentBlockIndex": 2,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": "ari"}},
                    "contentBlockIndex": 2,
                }
            },
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": 's"}'}},
                    "contentBlockIndex": 2,
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 2}},
            {"messageStop": {"stopReason": "tool_use"}},
            {
                "metadata": {
                    "usage": {
                        "inputTokens": 366,
                        "outputTokens": 83,
                        "totalTokens": 449,
                    },
                    "metrics": {"latencyMs": 3194},
                }
            },
        ]

        replies = _parse_streaming_response(events, test_callback, model, ComponentInfo(type=type_))
        expected_messages = [
            ChatMessage.from_assistant(
                text="To answer your question about the weather in Berlin and Paris, I'll need to use the "
                "weather_tool for each city. Let me fetch that information for you.",
                name=None,
                tool_calls=[
                    ToolCall(
                        tool_name="weather_tool",
                        arguments={"location": "Berlin"},
                        id="tooluse_A0jTtaiQTFmqD_cIq8I1BA",
                    ),
                    ToolCall(
                        tool_name="weather_tool",
                        arguments={"location": "Paris"},
                        id="tooluse_LTc2TUMgTRiobK5Z5CCNSw",
                    ),
                ],
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "usage": {
                        "prompt_tokens": 366,
                        "completion_tokens": 83,
                        "total_tokens": 449,
                        "cache_read_input_tokens": 0,
                        "cache_write_input_tokens": 0,
                        "cache_details": [],
                    },
                    "completion_start_time": ANY,
                },
            )
        ]
        assert replies == expected_messages

    def test_parse_streaming_response_with_guardrail(self):
        model = "global.anthropic.claude-sonnet-4-6"
        type_ = (
            "haystack_integrations.components.generators.amazon_bedrock.chat.chat_generator.AmazonBedrockChatGenerator"
        )
        streaming_chunks = []

        trace = {
            "guardrail": {
                "inputAssessment": {
                    "vodp82dpe5xv": {
                        "test_guardrail_id": {
                            "topicPolicy": {
                                "topics": [
                                    {
                                        "name": "Investments topic",
                                        "type": "DENY",
                                        "action": "BLOCKED",
                                        "detected": True,
                                    }
                                ]
                            },
                            "invocationMetrics": {
                                "guardrailProcessingLatency": 299,
                                "usage": {
                                    "topicPolicyUnits": 1,
                                    "contentPolicyUnits": 0,
                                    "wordPolicyUnits": 0,
                                    "sensitiveInformationPolicyUnits": 0,
                                    "sensitiveInformationPolicyFreeUnits": 0,
                                    "contextualGroundingPolicyUnits": 0,
                                    "contentPolicyImageUnits": 0,
                                },
                                "guardrailCoverage": {"textCharacters": {"guarded": 48, "total": 48}},
                            },
                        }
                    },
                    "actionReason": "Guardrail blocked.",
                }
            }
        }

        events = [
            {"messageStart": {"role": "assistant"}},
            {
                "contentBlockDelta": {
                    "delta": {"text": "Sorry, the model cannot answer this question."},
                    "contentBlockIndex": 0,
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "guardrail_intervened"}},
            {
                "metadata": {
                    "usage": {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0},
                    "metrics": {"latencyMs": 334},
                    "trace": trace,
                }
            },
        ]

        def test_callback(chunk: StreamingChunk):
            streaming_chunks.append(chunk)

        replies = _parse_streaming_response(events, test_callback, model, ComponentInfo(type=type_))

        expected_messages = [
            ChatMessage.from_assistant(
                text="Sorry, the model cannot answer this question.",
                meta={
                    "completion_start_time": ANY,
                    "model": model,
                    "index": 0,
                    "finish_reason": "content_filter",
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "cache_write_input_tokens": 0,
                        "cache_details": [],
                    },
                    "trace": trace,
                },
            )
        ]
        assert replies == expected_messages

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_async_callback", [True, False])
    async def test_parse_streaming_response_async_with_sync_and_async_callback(self, use_async_callback):
        model = "anthropic.claude-3-5-sonnet-20240620-v1:0"
        events = [
            {"contentBlockDelta": {"delta": {"text": "Hello"}, "contentBlockIndex": 0}},
            {"contentBlockDelta": {"delta": {"text": " world"}, "contentBlockIndex": 0}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "end_turn"}},
        ]

        async def event_stream():
            for event in events:
                yield event

        collected = []

        async def async_callback(chunk: StreamingChunk) -> None:
            collected.append(chunk)

        def sync_callback(chunk: StreamingChunk) -> None:
            collected.append(chunk)

        callback = async_callback if use_async_callback else sync_callback

        replies = await _parse_streaming_response_async(event_stream(), callback, model, ComponentInfo(type="test"))

        assert len(collected) == len(events)
        assert "".join(chunk.content for chunk in collected) == "Hello world"
        assert len(replies) == 1
        assert replies[0].text == "Hello world"
        assert replies[0].meta["finish_reason"] == "stop"

    def test_convert_streaming_chunks_to_chat_message_tool_call_with_empty_arguments(
        self,
    ):
        chunks = [
            StreamingChunk(
                content="Certainly! I",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.072764+00:00",
                },
                index=0,
                start=True,
            ),
            StreamingChunk(
                content=" can help",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.111264+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content=" you print",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.162575+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content=' "Hello World"',
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.215535+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content=" using the available",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.270642+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content=' "',
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.349415+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content='hello_world" tool',
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.426891+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content=". This tool is",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.495910+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content=' designed to print "',
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.527426+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content='Hello World" an',
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.590629+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content="d doesn't require any parameters",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.682261+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content=". Let",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.790526+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content="'s go ahead an",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.845332+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content="d use",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.990588+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content=" it.",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:07.994309+00:00",
                },
                index=0,
            ),
            StreamingChunk(
                content="",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:08.359127+00:00",
                },
            ),
            StreamingChunk(
                content="",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:08.359912+00:00",
                },
                index=1,
                tool_calls=[
                    ToolCallDelta(
                        index=1,
                        id="tooluse_QZlUqTveTwyUaCQGQbWP6g",
                        tool_name="hello_world",
                        arguments="",
                    )
                ],
            ),
            StreamingChunk(
                content="",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:08.361612+00:00",
                },
                index=1,
                tool_calls=[ToolCallDelta(index=1, arguments="")],
            ),
            StreamingChunk(
                content="",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:08.592175+00:00",
                },
            ),
            StreamingChunk(
                content="",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:08.592175+00:00",
                },
                finish_reason="tool_calls",
            ),
            StreamingChunk(
                content="",
                meta={
                    "model": "global.anthropic.claude-sonnet-4-6",
                    "received_at": "2025-07-31T08:46:08.596700+00:00",
                    "usage": {
                        "prompt_tokens": 349,
                        "completion_tokens": 84,
                        "total_tokens": 433,
                    },
                },
            ),
        ]

        message = _convert_streaming_chunks_to_chat_message(chunks)

        # Verify the message content
        assert message.text == (
            'Certainly! I can help you print "Hello World" using the available "hello_world" tool. This tool is '
            "designed to print \"Hello World\" and doesn't require any parameters. Let's go ahead and use it."
        )

        # Verify tool calls
        assert len(message.tool_calls) == 1
        tool_call = message.tool_calls[0]
        assert tool_call.id == "tooluse_QZlUqTveTwyUaCQGQbWP6g"
        assert tool_call.tool_name == "hello_world"
        assert tool_call.arguments == {}

        # Verify meta information
        assert message._meta["model"] == "global.anthropic.claude-sonnet-4-6"
        assert message._meta["index"] == 0
        assert message._meta["finish_reason"] == "tool_calls"
        assert message._meta["usage"] == {
            "completion_tokens": 84,
            "prompt_tokens": 349,
            "total_tokens": 433,
        }

    def test_validate_guardrail_config_with_valid_configs(self):
        _validate_guardrail_config(guardrail_config=None, streaming=False)
        _validate_guardrail_config(
            guardrail_config={
                "guardrailIdentifier": "test",
                "guardrailVersion": "test",
            },
            streaming=False,
        )
        _validate_guardrail_config(
            guardrail_config={
                "guardrailIdentifier": "test",
                "guardrailVersion": "test",
            },
            streaming=True,
        )
        _validate_guardrail_config(
            guardrail_config={
                "guardrailIdentifier": "test",
                "guardrailVersion": "test",
                "streamProcessingMode": "enabled",
            },
            streaming=True,
        )

    def test_validate_guardrail_config_with_invalid_configs(self):
        with pytest.raises(
            ValueError,
            match="`guardrailIdentifier` and `guardrailVersion` fields are required",
        ):
            _validate_guardrail_config(guardrail_config={"guardrailIdentifier": "test"}, streaming=False)
        with pytest.raises(
            ValueError,
            match="`guardrailIdentifier` and `guardrailVersion` fields are required",
        ):
            _validate_guardrail_config(guardrail_config={"guardrailVersion": "test"}, streaming=False)
        with pytest.raises(
            ValueError,
            match="`streamProcessingMode` field is only supported for streaming",
        ):
            _validate_guardrail_config(
                guardrail_config={
                    "guardrailIdentifier": "test",
                    "guardrailVersion": "test",
                    "streamProcessingMode": "test",
                },
                streaming=False,
            )

    def test_format_cache_point(self):
        assert _format_cache_point(None) is None
        assert _format_cache_point({}) is None
        assert _format_cache_point({"type": "default"}) == {"cachePoint": {"type": "default"}}
        assert _format_cache_point({"type": "default", "ttl": "5m"}) == {"cachePoint": {"type": "default", "ttl": "5m"}}

    def test_validate_cache_point(self):
        _validate_cache_point(None)
        _validate_cache_point({})
        _validate_cache_point({"type": "default", "ttl": "5m"})

        with pytest.raises(
            ValueError,
            match=r"Cache point must have a 'type' key with value 'default'.",
        ):
            _validate_cache_point({"invalid": "config"})

        with pytest.raises(
            ValueError,
            match=r"Cache point must have a 'type' key with value 'default'.",
        ):
            _validate_cache_point({"type": "invalid"})

        with pytest.raises(ValueError, match=r"Cache point can only contain 'type' and 'ttl' keys."):
            _validate_cache_point({"type": "default", "invalid": "config"})

    def test_convert_event_to_streaming_chunk_tool_use_input_int(self):
        model = "global.anthropic.claude-sonnet-4-6"
        component_info = ComponentInfo(
            type="haystack_integrations.components.generators.amazon_bedrock.chat.chat_generator.AmazonBedrockChatGenerator"
        )

        # boto3 may return an int for toolUse input — must be cast to str
        event_int = {
            "contentBlockDelta": {
                "delta": {"toolUse": {"input": 42}},
                "contentBlockIndex": 1,
            }
        }
        chunk = _convert_event_to_streaming_chunk(event_int, model, component_info)
        assert chunk.tool_calls is not None
        assert chunk.tool_calls[0].arguments == "42"

        # None input should stay None
        event_none = {
            "contentBlockDelta": {
                "delta": {"toolUse": {"input": None}},
                "contentBlockIndex": 1,
            }
        }
        chunk = _convert_event_to_streaming_chunk(event_none, model, component_info)
        assert chunk.tool_calls is not None
        assert chunk.tool_calls[0].arguments is None

        # Normal string input should pass through unchanged
        event_str = {
            "contentBlockDelta": {
                "delta": {"toolUse": {"input": '{"city": "Berlin"}'}},
                "contentBlockIndex": 1,
            }
        }
        chunk = _convert_event_to_streaming_chunk(event_str, model, component_info)
        assert chunk.tool_calls is not None
        assert chunk.tool_calls[0].arguments == '{"city": "Berlin"}'

    def test_convert_event_to_streaming_chunk_prompt_tokens_include_cache(self):
        model = "global.anthropic.claude-sonnet-4-6"
        component_info = ComponentInfo(
            type="haystack_integrations.components.generators.amazon_bedrock.chat.chat_generator.AmazonBedrockChatGenerator"
        )
        event = {
            "metadata": {
                "usage": {
                    "inputTokens": 28,
                    "outputTokens": 294,
                    "totalTokens": 322,
                    "cacheReadInputTokens": 1898,
                    "cacheWriteInputTokens": 0,
                }
            }
        }
        chunk = _convert_event_to_streaming_chunk(event, model, component_info)
        # AWS: total input = inputTokens + cacheReadInputTokens + cacheWriteInputTokens
        assert chunk.meta["usage"] == {
            "prompt_tokens": 1926,
            "completion_tokens": 294,
            "total_tokens": 2220,
            "cache_read_input_tokens": 1898,
            "cache_write_input_tokens": 0,
            "cache_details": [],
        }

    @pytest.mark.parametrize("texts", [("Look it up.", "Checking Paris."), ("", "")])
    @pytest.mark.parametrize("streaming", [True, False])
    def test_multiple_reasoning_blocks_are_all_replayed(self, texts, streaming):
        # Claude rejects a reasoning block if the one that preceded it is missing from the request
        model = "global.anthropic.claude-sonnet-5-6"
        reasoning_blocks = [
            {"reasoningContent": {"reasoningText": {"text": text, "signature": f"sig_{i}"}}}
            for i, text in enumerate(texts)
        ]
        tool_use = {"toolUse": {"toolUseId": "123", "name": "weather", "input": {"city": "Paris"}}}
        if streaming:
            # Bedrock streams consecutive reasoning blocks under the same contentBlockIndex
            events = [{"messageStart": {"role": "assistant"}}]
            for i, text in enumerate(texts):
                deltas = [{"text": text[:5]}, {"text": text[5:]}] if text else []
                events += [
                    {"contentBlockDelta": {"delta": {"reasoningContent": delta}, "contentBlockIndex": 0}}
                    for delta in [*deltas, {"signature": f"sig_{i}"}]
                ]
            events += [
                {"contentBlockStop": {"contentBlockIndex": 0}},
                {
                    "contentBlockStart": {
                        "start": {"toolUse": {"toolUseId": "123", "name": "weather"}},
                        "contentBlockIndex": 1,
                    }
                },
                {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"city": "Paris"}'}}, "contentBlockIndex": 1}},
                {"contentBlockStop": {"contentBlockIndex": 1}},
                {"messageStop": {"stopReason": "tool_use"}},
            ]
            replies = _parse_streaming_response(events, lambda chunk: None, model, ComponentInfo(type="test"))
        else:
            response = {
                "output": {"message": {"role": "assistant", "content": [*reasoning_blocks, tool_use]}},
                "stopReason": "tool_use",
            }
            replies = _parse_completion_response(response, model)

        assert replies[0].reasoning.reasoning_text == "".join(texts)
        # the history can be serialized between two turns
        message = ChatMessage.from_dict(json.loads(json.dumps(replies[0].to_dict())))
        assert _format_messages([message])[1] == [{"role": "assistant", "content": [*reasoning_blocks, tool_use]}]

    def test_parse_streaming_response_redacted_reasoning_is_not_replayed(self):
        # OpenAI models on Bedrock (e.g. GPT-6) stream reasoning only as redactedContent
        model = "us.openai.gpt-6-sol"
        type_ = (
            "haystack_integrations.components.generators.amazon_bedrock.chat.chat_generator.AmazonBedrockChatGenerator"
        )
        events = [
            {"messageStart": {"role": "assistant"}},
            {
                "contentBlockDelta": {
                    "delta": {"reasoningContent": {"redactedContent": b"rsn_abc"}},
                    "contentBlockIndex": 0,
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"contentBlockDelta": {"delta": {"text": "No."}, "contentBlockIndex": 1}},
            {"contentBlockStop": {"contentBlockIndex": 1}},
            {"messageStop": {"stopReason": "end_turn"}},
        ]

        replies = _parse_streaming_response(events, lambda chunk: None, model, ComponentInfo(type=type_))

        assert replies[0].text == "No."
        assert replies[0].reasoning is None
        formatted_message = _format_messages([replies[0]])[1][0]
        assert formatted_message == {"role": "assistant", "content": [{"text": "No."}]}
