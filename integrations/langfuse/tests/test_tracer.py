# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import datetime as dt
import logging
import sys
from unittest.mock import MagicMock, Mock, patch

import pytest
from haystack.dataclasses import ChatMessage, ChatRole, FileContent, ImageContent, TextContent, ToolCall
from haystack.tools import Tool, Toolset
from haystack.tracing import utils as tracing_utils
from langfuse import LangfuseAgent, LangfuseGeneration, LangfuseTool
from langfuse import LangfuseSpan as LangfuseClientSpan

from haystack_integrations.tracing.langfuse.tracer import (
    _COMPONENT_OUTPUT_KEY,
    DefaultSpanHandler,
    LangfuseSpan,
    LangfuseTracer,
    SpanContext,
    _sanitize_usage_data,
    tracing_context_var,
)


def mock_get_client():
    mock_client = Mock()
    mock_client.start_as_current_observation = Mock(return_value=MockContextManager())
    mock_client.get_current_trace_id = Mock(return_value="mock_trace_id_123")
    return mock_client


class MockContextManager:
    """Mock context manager that simulates Langfuse v4 context managers"""

    def __init__(self, name="mock_span", span=None):
        self._span = span or MockSpan(name)

    def __enter__(self):
        return self._span

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class MockSpan:
    def __init__(self, name="mock_span"):
        self._data = {}
        self.operation_name = name
        self._name = name
        # Make update a Mock so we can assert on it, but also make it actually work
        self.update = Mock(side_effect=self._update_data)

    def _update_data(self, **kwargs):
        """Helper method to actually update _data when update is called"""
        self._data.update(kwargs)

    def raw_span(self):
        return self

    def span(self, name=None):
        # Return a new mock span for child spans
        return MockSpan(name=name or "child_span")

    def set_trace_as_public(self):
        self._data["public"] = True

    def generation(self, name=None):
        # Return a new mock span for generation spans
        return MockSpan(name=name or "generation_span")

    def end(self):
        pass


class MockTracer:
    def trace(self, name, **kwargs):  # noqa: ARG002
        # Return a unique mock span for each trace call
        return MockSpan(name=name)

    def flush(self):
        pass


class MockLangfuseClient:
    """Mock Langfuse client that has all the required methods"""

    def __init__(self):
        self._mock_context_manager = MockContextManager()

    def start_as_current_observation(self, _name=None, _as_type=None, **_kwargs):
        return self._mock_context_manager

    def get_current_trace_id(self):
        return "mock_trace_id_123"

    def get_current_observation_id(self):
        return "mock_observation_id_123"

    def flush(self):
        pass


class CustomSpanHandler(DefaultSpanHandler):
    def handle(self, span: LangfuseSpan, component_type: str | None) -> None:
        if component_type == "OpenAIChatGenerator":
            output = span.get_data().get(_COMPONENT_OUTPUT_KEY, {})
            replies = output.get("replies", [])
            if len(replies[0].text) > 10:
                span.raw_span().update(level="WARNING", status_message="Response too long (> 10 chars)")


class TestLangfuseSpan:
    #  LangfuseSpan can be initialized with a span object
    def test_initialized_with_span_object(self):
        mock_context_manager = MockContextManager()
        span = LangfuseSpan(mock_context_manager)
        assert span.raw_span() == mock_context_manager._span

    #  set_tag method can update metadata of the span object
    def test_set_tag_updates_metadata(self):
        mock_context_manager = MockContextManager()
        span = LangfuseSpan(mock_context_manager)

        span.set_tag("key", "value")
        mock_context_manager._span.update.assert_called_once_with(metadata={"key": "value"})
        assert span._data["key"] == "value"

    #  set_content_tag method can update input and output of the span object
    def test_set_content_tag_updates_input_and_output(self):
        mock_context_manager = MockContextManager()
        span = LangfuseSpan(mock_context_manager)

        with patch("haystack_integrations.tracing.langfuse.tracer.proxy_tracer.is_content_tracing_enabled", True):
            span.set_content_tag("test.input", "input_value")
            mock_context_manager._span.update.assert_called_with(input="input_value")

            mock_context_manager._span.update.reset_mock()
            span.set_content_tag("test.output", "output_value")
            mock_context_manager._span.update.assert_called_with(output="output_value")

    # set_content_tag method can update input and output of the span object with messages/replies
    @pytest.mark.parametrize("observation_class", [LangfuseGeneration, LangfuseAgent])
    def test_set_content_tag_updates_input_and_output_with_messages(self, observation_class):
        mock_context_manager = MockContextManager(span=Mock(spec=observation_class))
        span = LangfuseSpan(mock_context_manager)

        with patch("haystack_integrations.tracing.langfuse.tracer.proxy_tracer.is_content_tracing_enabled", True):
            span.set_content_tag("key.input", {"messages": [ChatMessage.from_user("message")]})
            assert mock_context_manager._span.update.call_count == 1
            # check we converted ChatMessage to OpenAI format
            assert mock_context_manager._span.update.call_args_list[0][1] == {
                "input": [{"role": "user", "content": "message"}]
            }

            # test generation_kwargs are captured
            mock_context_manager._span.update.reset_mock()
            span.set_content_tag(
                "key.input",
                {"messages": [ChatMessage.from_user("message")], "generation_kwargs": {"n": 2, "temperature": 0.7}},
            )
            assert mock_context_manager._span.update.call_count == 1
            assert mock_context_manager._span.update.call_args_list[0][1] == {
                "input": {
                    "messages": [{"role": "user", "content": "message"}],
                    "generation_kwargs": {"n": 2, "temperature": 0.7},
                }
            }
            # test replies ChatMessage list
            mock_context_manager._span.update.reset_mock()
            span.set_content_tag("key.output", {"replies": [ChatMessage.from_system("reply")]})
            assert mock_context_manager._span.update.call_count == 1
            # check we converted ChatMessage to OpenAI format
            assert mock_context_manager._span.update.call_args_list[0][1] == {
                "output": [{"role": "system", "content": "reply"}]
            }

            # test replies string list
            mock_context_manager._span.update.reset_mock()
            span.set_content_tag("key.output", {"replies": ["reply1", "reply2"]})
            assert mock_context_manager._span.update.call_count == 1
            # check we handle properly string list replies
            assert mock_context_manager._span.update.call_args_list[0][1] == {"output": ["reply1", "reply2"]}

    def test_set_content_tag_input_with_tools(self):
        mock_context_manager = MockContextManager(span=Mock(spec=LangfuseGeneration))
        span = LangfuseSpan(mock_context_manager)
        weather = Tool(
            name="weather",
            description="Get the weather",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}},
            function=lambda city: city,
        )

        with patch("haystack_integrations.tracing.langfuse.tracer.proxy_tracer.is_content_tracing_enabled", True):
            span.set_content_tag(
                "haystack.agent.step.llm.input",
                {"messages": [ChatMessage.from_user("message")], "tools": Toolset([weather])},
            )

        mock_context_manager._span.update.assert_called_once_with(
            input={
                "messages": [{"role": "user", "content": "message"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "weather",
                            "description": "Get the weather",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                        },
                    }
                ],
            }
        )

    def test_set_content_tag_messages_none_does_not_raise(self):
        mock_context_manager = MockContextManager(span=Mock(spec=LangfuseGeneration))
        span = LangfuseSpan(mock_context_manager)

        with patch("haystack_integrations.tracing.langfuse.tracer.proxy_tracer.is_content_tracing_enabled", True):
            span.set_content_tag("key.input", {"messages": None})
            assert mock_context_manager._span.update.call_count == 1
            assert mock_context_manager._span.update.call_args_list[0][1] == {"input": []}

    def test_set_content_tag_replies_none_does_not_raise(self):
        mock_context_manager = MockContextManager(span=Mock(spec=LangfuseGeneration))
        span = LangfuseSpan(mock_context_manager)

        with patch("haystack_integrations.tracing.langfuse.tracer.proxy_tracer.is_content_tracing_enabled", True):
            span.set_content_tag("key.output", {"replies": None})
            assert mock_context_manager._span.update.call_count == 1
            assert mock_context_manager._span.update.call_args_list[0][1] == {"output": []}

    @pytest.mark.parametrize(
        "key,value,expected",
        [
            ("haystack.agent.step.tool.input", {"messages": ["hi", "there"]}, '{"messages": ["hi", "there"]}'),
            ("haystack.agent.step.tool.output", None, ""),
            ("haystack.agent.step.tool.output", 42, 42),
            ("haystack.agent.step.tool.output", "No replies found", "No replies found"),
            ("haystack.agent.step.tool.output", {"replies": 5}, '{"replies": 5}'),
            ("haystack.component.input", {"messages": ["hi", "there"]}, '{"messages": ["hi", "there"]}'),
        ],
    )
    def test_set_content_tag_non_chat_span_coerces_value(self, key, value, expected):
        span_spec = LangfuseTool if key.startswith("haystack.agent.step.tool") else LangfuseClientSpan
        mock_context_manager = MockContextManager(span=Mock(spec=span_spec))
        span = LangfuseSpan(mock_context_manager)

        with patch("haystack_integrations.tracing.langfuse.tracer.proxy_tracer.is_content_tracing_enabled", True):
            span.set_content_tag(key, value)

        field = "input" if key.endswith(".input") else "output"
        mock_context_manager._span.update.assert_called_once_with(**{field: expected})

    def test_set_content_tag_tool_result_with_image_and_file(self):
        mock_context_manager = MockContextManager(span=Mock(spec=LangfuseGeneration))
        span = LangfuseSpan(mock_context_manager)
        png = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
        pdf = base64.b64encode(b"%PDF-1.4").decode()
        tool_message = ChatMessage.from_tool(
            tool_result=[
                TextContent("chart"),
                ImageContent(base64_image=png, mime_type="image/png"),
                FileContent(base64_data=pdf, mime_type="application/pdf", filename="report.pdf"),
            ],
            origin=ToolCall(tool_name="plot", arguments={}, id="call_1"),
        )

        with patch("haystack_integrations.tracing.langfuse.tracer.proxy_tracer.is_content_tracing_enabled", True):
            span.set_content_tag("haystack.agent.step.llm.input", {"messages": [tool_message]})

        mock_context_manager._span.update.assert_called_once_with(
            input=[
                {
                    "role": "tool",
                    "content": [
                        {"type": "text", "text": "chart"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}},
                        {
                            "type": "file",
                            "file": {"file_data": f"data:application/pdf;base64,{pdf}", "filename": "report.pdf"},
                        },
                    ],
                    "tool_call_id": "call_1",
                }
            ]
        )

    def test_set_content_tag_tool_output_with_image(self):
        mock_context_manager = MockContextManager(span=Mock(spec=LangfuseTool))
        span = LangfuseSpan(mock_context_manager)
        png = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()

        with patch("haystack_integrations.tracing.langfuse.tracer.proxy_tracer.is_content_tracing_enabled", True):
            span.set_content_tag(
                "haystack.agent.step.tool.output",
                [TextContent("chart"), ImageContent(base64_image=png, mime_type="image/png")],
            )

        mock_context_manager._span.update.assert_called_once_with(
            output=[
                {"type": "text", "text": "chart"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}},
            ]
        )

    def test_set_content_tag_messages_without_openai_format_are_coerced(self):
        mock_context_manager = MockContextManager(span=Mock(spec=LangfuseGeneration))
        span = LangfuseSpan(mock_context_manager)
        # A user message without content has no OpenAI format
        messages = [ChatMessage.from_user("hi"), ChatMessage(_role=ChatRole.USER, _content=[])]

        with patch("haystack_integrations.tracing.langfuse.tracer.proxy_tracer.is_content_tracing_enabled", True):
            span.set_content_tag("haystack.agent.step.llm.input", {"messages": messages})

        mock_context_manager._span.update.assert_called_once_with(input=tracing_utils.coerce_tag_value(messages))


class TestSpanContext:
    def test_post_init(self):
        with pytest.raises(ValueError):
            SpanContext(name=None, operation_name="operation_name", component_type=None, tags={}, parent_span=None)
        with pytest.raises(ValueError):
            SpanContext(name="name", operation_name=None, component_type=None, tags={}, parent_span=None)
        with pytest.raises(ValueError):
            SpanContext(
                name="name",
                operation_name="operation_name",
                component_type=None,
                tags={},
                parent_span=None,
                trace_name=None,
            )


class TestSanitizeUsageData:
    def test_anthropic_usage_flattens_and_filters(self):
        """Test Anthropic's nested dict with None and strings gets flattened and filtered"""
        usage = {
            "cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 0},
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "server_tool_use": None,  # Should be filtered
            "service_tier": "standard",  # Should be filtered
            "prompt_tokens": 25,
            "completion_tokens": 449,
        }
        result = _sanitize_usage_data(usage)
        assert result["input_tokens"] == 25
        assert result["output_tokens"] == 449

    def test_openai_usage_preserved(self):
        """Test OpenAI/Cohere flat dict with only numeric values works unchanged"""
        usage = {"prompt_tokens": 29, "completion_tokens": 267, "total_tokens": 296}
        result = _sanitize_usage_data(usage)
        assert result["input_tokens"] == 29
        assert result["output_tokens"] == 267
        assert result["total_tokens"] == 296

    def test_empty_and_invalid_input(self):
        """Test edge cases return empty dict"""
        assert _sanitize_usage_data({}) == {}
        assert _sanitize_usage_data(None) == {}
        assert _sanitize_usage_data({"only_strings": "value", "only_none": None}) == {}


class TestDefaultSpanHandler:
    def test_create_span_root_trace(self):
        """Test creating a root span (no parent)."""
        mock_client = Mock()
        mock_client.start_as_current_observation = Mock(return_value=MockContextManager())

        handler = DefaultSpanHandler()
        handler.init_tracer(mock_client)

        context = MagicMock(spec=SpanContext)
        context.parent_span = None
        context.trace_name = "test_trace"
        context.operation_name = "haystack.pipeline.run"
        context.public = False

        # Set up tracing context
        token = tracing_context_var.set(
            {"user_id": "test_user", "session_id": "test_session", "trace_id": "test_trace_id"}
        )
        try:
            result = handler.create_span(context)

            # Assert tracer was called with correct parameters
            handler.tracer.start_as_current_observation.assert_called_once_with(
                trace_context={"trace_id": "test_trace_id"},
                name="test_trace",
                version=None,
                as_type="span",
            )
            call_kwargs = handler.tracer.start_as_current_observation.call_args[1]
            assert "test_trace" == call_kwargs["name"]
            assert "span" == call_kwargs["as_type"]

            # Assert result is a LangfuseSpan
            assert isinstance(result, LangfuseSpan)
        finally:
            tracing_context_var.reset(token)

    def test_create_span_root_trace_public(self):
        """Test that public=True calls set_trace_as_public on the span."""
        mock_client = Mock()
        mock_client.start_as_current_observation = Mock(return_value=MockContextManager())

        handler = DefaultSpanHandler()
        handler.init_tracer(mock_client)

        context = MagicMock(spec=SpanContext)
        context.parent_span = None
        context.trace_name = "public_trace"
        context.operation_name = "haystack.pipeline.run"
        context.public = True

        result = handler.create_span(context)

        assert result.raw_span()._data.get("public") is True

    def test_handle_generator(self):
        mock_span = Mock()
        mock_span.raw_span.return_value = mock_span
        mock_span.get_data.return_value = {
            "haystack.component.type": "OpenAIGenerator",
            "haystack.component.output": {"replies": ["This the LLM's response"], "meta": [{"model": "test_model"}]},
        }

        handler = DefaultSpanHandler()
        handler.handle(mock_span, component_type="OpenAIGenerator")

        assert mock_span.update.call_count == 1
        assert mock_span.update.call_args_list[0][1] == {"usage_details": None, "model": "test_model"}

    def test_handle_chat_generator(self):
        mock_span = Mock()
        mock_span.raw_span.return_value = mock_span
        mock_span.get_data.return_value = {
            "haystack.component.type": "OpenAIChatGenerator",
            "haystack.component.output": {
                "replies": [
                    ChatMessage.from_assistant(
                        "This the LLM's response",
                        meta={"model": "test_model", "completion_start_time": "2021-07-27T16:02:08.012345"},
                    )
                ]
            },
        }

        handler = DefaultSpanHandler()
        handler.handle(mock_span, component_type="OpenAIChatGenerator")

        assert mock_span.update.call_count == 1
        assert mock_span.update.call_args_list[0][1] == {
            "usage_details": None,
            "model": "test_model",
            "completion_start_time": dt.datetime(  # noqa: DTZ001
                2021, 7, 27, 16, 2, 8, 12345
            ),
        }

    def test_handle_agent_step_llm(self):
        mock_span = Mock()
        mock_span.raw_span.return_value = mock_span
        mock_span.get_data.return_value = {
            "haystack.agent.step.llm.output": {
                "replies": [
                    ChatMessage.from_assistant(
                        "This the LLM's response",
                        meta={"model": "test_model", "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
                    )
                ]
            },
        }

        handler = DefaultSpanHandler()
        handler.handle(mock_span, component_type=None)

        mock_span.update.assert_called_once_with(
            usage_details={"input_tokens": 10, "output_tokens": 5}, model="test_model", completion_start_time=None
        )

    def test_handle_agent_step_llm_model_parameters(self):
        mock_span = Mock()
        mock_span.raw_span.return_value = mock_span
        mock_span.get_data.return_value = {
            "haystack.agent.step.llm.input": {
                "messages": [ChatMessage.from_user("message")],
                "generation_kwargs": {"temperature": 0.2, "response_format": {"type": "json_object"}},
            },
            "haystack.agent.step.llm.output": {"replies": [ChatMessage.from_assistant("reply")]},
        }

        handler = DefaultSpanHandler()
        handler.handle(mock_span, component_type=None)

        mock_span.update.assert_called_once_with(
            usage_details=None,
            model=None,
            completion_start_time=None,
            model_parameters={"temperature": 0.2, "response_format": '{"type": "json_object"}'},
        )

    def test_handle_bad_completion_start_time(self, caplog):
        mock_span = Mock()
        mock_span.raw_span.return_value = mock_span
        mock_span.get_data.return_value = {
            "haystack.component.type": "OpenAIChatGenerator",
            "haystack.component.output": {
                "replies": [
                    ChatMessage.from_assistant(
                        "This the LLM's response",
                        meta={"model": "test_model", "completion_start_time": "2021-07-32"},
                    )
                ]
            },
        }

        handler = DefaultSpanHandler()
        with caplog.at_level(logging.ERROR):
            handler.handle(mock_span, component_type="OpenAIChatGenerator")
            assert "Failed to parse completion_start_time" in caplog.text

        assert mock_span.update.call_count == 1
        assert mock_span.update.call_args_list[0][1] == {
            "usage_details": None,
            "model": "test_model",
            "completion_start_time": None,
        }

    def test_create_span_custom_chat_generator(self):
        """Test that custom chat generators create 'generation' span type."""
        mock_client = Mock()
        mock_client.start_as_current_observation = Mock(return_value=MockContextManager())

        handler = DefaultSpanHandler()
        handler.init_tracer(mock_client)

        context = SpanContext(
            name="MistralChatGenerator",
            operation_name="haystack.component.run",
            component_type="MistralChatGenerator",
            tags={},
            parent_span=LangfuseSpan(mock_client.start_as_current_observation()),
        )
        mock_client.start_as_current_observation.reset_mock()

        span = handler.create_span(context)
        assert isinstance(span, LangfuseSpan)
        mock_client.start_as_current_observation.assert_called_once_with(
            name="MistralChatGenerator", as_type="generation"
        )

    def test_create_span_custom_generator(self):
        """Test that custom generators create 'generation' span type."""
        mock_client = Mock()
        mock_client.start_as_current_observation = Mock(return_value=MockContextManager())

        handler = DefaultSpanHandler()
        handler.init_tracer(mock_client)

        context = SpanContext(
            name="CustomAPIGenerator",
            operation_name="haystack.component.run",
            component_type="CustomAPIGenerator",
            tags={},
            parent_span=LangfuseSpan(mock_client.start_as_current_observation()),
        )
        mock_client.start_as_current_observation.reset_mock()

        span = handler.create_span(context)
        assert isinstance(span, LangfuseSpan)
        mock_client.start_as_current_observation.assert_called_once_with(
            name="CustomAPIGenerator", as_type="generation"
        )

    def test_create_span_retriever(self):
        """Test that retrievers create 'retriever' span type."""
        mock_client = Mock()
        mock_client.start_as_current_observation = Mock(return_value=MockContextManager())

        handler = DefaultSpanHandler()
        handler.init_tracer(mock_client)

        context = SpanContext(
            name="InMemoryBM25Retriever",
            operation_name="haystack.component.run",
            component_type="InMemoryBM25Retriever",
            tags={},
            parent_span=LangfuseSpan(mock_client.start_as_current_observation()),
        )
        mock_client.start_as_current_observation.reset_mock()

        span = handler.create_span(context)
        assert isinstance(span, LangfuseSpan)
        mock_client.start_as_current_observation.assert_called_once_with(
            name="InMemoryBM25Retriever", as_type="retriever"
        )

    def test_create_span_embedder(self):
        """Test that embedders create 'embedding' span type."""
        mock_client = Mock()
        mock_client.start_as_current_observation = Mock(return_value=MockContextManager())

        handler = DefaultSpanHandler()
        handler.init_tracer(mock_client)

        context = SpanContext(
            name="SentenceTransformersDocumentEmbedder",
            operation_name="haystack.component.run",
            component_type="SentenceTransformersDocumentEmbedder",
            tags={},
            parent_span=LangfuseSpan(mock_client.start_as_current_observation()),
        )
        mock_client.start_as_current_observation.reset_mock()

        span = handler.create_span(context)
        assert isinstance(span, LangfuseSpan)
        mock_client.start_as_current_observation.assert_called_once_with(
            name="SentenceTransformersDocumentEmbedder", as_type="embedding"
        )

    @pytest.mark.parametrize(
        "operation_name,tags,expected_name,expected_type",
        [
            ("haystack.agent.step", {"haystack.agent.step": 1}, "agent step 1", "chain"),
            ("haystack.agent.step.llm", {}, "llm", "generation"),
            ("haystack.agent.step.tool", {"haystack.tool.name": "weather_tool"}, "tool - weather_tool", "tool"),
        ],
    )
    def test_create_span_agent_operations(self, operation_name, tags, expected_name, expected_type):
        mock_client = Mock()
        mock_client.start_as_current_observation = Mock(return_value=MockContextManager())

        handler = DefaultSpanHandler()
        handler.init_tracer(mock_client)

        context = SpanContext(
            name=operation_name,
            operation_name=operation_name,
            component_type=None,
            tags=tags,
            parent_span=LangfuseSpan(mock_client.start_as_current_observation()),
        )
        mock_client.start_as_current_observation.reset_mock()

        handler.create_span(context)
        mock_client.start_as_current_observation.assert_called_once_with(name=expected_name, as_type=expected_type)

    def test_create_span_non_component(self):
        """Test that non-matching components create default span type."""
        mock_client = Mock()
        mock_client.start_as_current_observation = Mock(return_value=MockContextManager())

        handler = DefaultSpanHandler()
        handler.init_tracer(mock_client)

        context = SpanContext(
            name="DocumentJoiner",
            operation_name="haystack.component.run",
            component_type="DocumentJoiner",
            tags={},
            parent_span=LangfuseSpan(mock_client.start_as_current_observation()),
        )
        mock_client.start_as_current_observation.reset_mock()

        span = handler.create_span(context)
        assert isinstance(span, LangfuseSpan)
        # Non-matching components use start_as_current_observation without explicit as_type
        mock_client.start_as_current_observation.assert_called_once_with(name="DocumentJoiner")

    def test_handle_embedder_with_openai_format(self):
        """Test that embedder usage is extracted in OpenAI format."""
        mock_span = Mock()
        mock_span.raw_span.return_value = mock_span
        mock_span.get_data.return_value = {
            "haystack.component.type": "OpenAITextEmbedder",
            "haystack.component.output": {
                "embedding": [0.1, 0.2, 0.3],
                "meta": {"model": "custom-model", "usage": {"prompt_tokens": 15, "total_tokens": 15}},
            },
        }

        handler = DefaultSpanHandler()
        handler.handle(mock_span, component_type="OpenAITextEmbedder")

        assert mock_span.update.call_count == 1
        update_args = mock_span.update.call_args_list[0][1]
        assert update_args["model"] == "custom-model"
        assert update_args["usage_details"] == {"input_tokens": 15, "total_tokens": 15}

    def test_handle_embedder_with_cohere_format(self):
        """Test that embedder usage is extracted in Cohere billed_units format."""
        mock_span = Mock()
        mock_span.raw_span.return_value = mock_span
        mock_span.get_data.return_value = {
            "haystack.component.type": "CohereTextEmbedder",
            "haystack.component.output": {
                "embedding": [0.1, 0.2, 0.3],
                "meta": {"api_version": {"version": "1"}, "billed_units": {"input_tokens": 4}},
            },
        }

        handler = DefaultSpanHandler()
        handler.handle(mock_span, component_type="CohereTextEmbedder")

        assert mock_span.update.call_count == 1
        assert mock_span.update.call_args_list[0][1] == {"usage_details": {"input_tokens": 4}}

    def test_handle_embedder_without_usage(self):
        """Test that embedders without usage data are handled gracefully."""
        mock_span = Mock()
        mock_span.raw_span.return_value = mock_span
        mock_span.get_data.return_value = {
            "haystack.component.type": "SentenceTransformersTextEmbedder",
            "haystack.component.output": {
                "embedding": [0.1, 0.2, 0.3],
                "meta": {},  # No usage data
            },
        }

        handler = DefaultSpanHandler()
        handler.handle(mock_span, component_type="SentenceTransformersTextEmbedder")

        # Should not call update when no usage data is available
        assert mock_span.update.call_count == 0

    def test_handle_embedder_with_nested_usage(self):
        """Test that embedders with nested usage data are sanitized correctly."""
        mock_span = Mock()
        mock_span.raw_span.return_value = mock_span
        mock_span.get_data.return_value = {
            "haystack.component.type": "CustomEmbedder",
            "haystack.component.output": {
                "embedding": [0.1, 0.2, 0.3],
                "meta": {
                    "model": "custom-model",
                    "usage": {
                        "cache_creation": {"input_tokens": 10},
                        "cache_read": {"input_tokens": 5},
                        "total_tokens": 15,
                    },
                },
            },
        }

        handler = DefaultSpanHandler()
        handler.handle(mock_span, component_type="CustomEmbedder")

        assert mock_span.update.call_count == 1
        # Only adds total_tokens as Langfuse standard key (no prompt_tokens/completion_tokens to convert)
        assert mock_span.update.call_args_list[0][1] == {
            "usage_details": {"total_tokens": 15},
            "model": "custom-model",
        }


class TestLangfusePromptLinking:
    @staticmethod
    def _chat_generator_span(messages):
        mock_span = Mock()
        mock_span.raw_span.return_value = mock_span
        mock_span.get_data.return_value = {
            "haystack.component.type": "OpenAIChatGenerator",
            "haystack.component.input": {"messages": messages},
            "haystack.component.output": {"replies": [ChatMessage.from_assistant("reply", meta={"model": "m"})]},
        }
        return mock_span

    @staticmethod
    def _handler():
        handler = DefaultSpanHandler()
        handler.tracer = Mock()
        handler.tracer.get_prompt.return_value = "prompt_client"
        return handler

    def test_links_prompt_by_version(self):
        messages = [
            ChatMessage.from_system(
                "You are helpful", meta={"langfuse_prompt": {"name": "support-agent", "version": 3}}
            ),
            ChatMessage.from_user("Hi"),
        ]
        mock_span = self._chat_generator_span(messages)
        handler = self._handler()

        handler.handle(mock_span, component_type="OpenAIChatGenerator")

        handler.tracer.get_prompt.assert_called_once_with("support-agent", version=3, label=None)
        assert mock_span.update.call_args[1]["prompt"] == "prompt_client"

    def test_links_prompt_by_label(self):
        reference = {"name": "support-agent", "label": "staging"}
        messages = [ChatMessage.from_user("Hi", meta={"langfuse_prompt": reference})]
        mock_span = self._chat_generator_span(messages)
        handler = self._handler()

        handler.handle(mock_span, component_type="OpenAIChatGenerator")

        handler.tracer.get_prompt.assert_called_once_with("support-agent", version=None, label="staging")
        assert mock_span.update.call_args[1]["prompt"] == "prompt_client"

    def test_first_reference_wins(self):
        messages = [
            ChatMessage.from_system("system", meta={"langfuse_prompt": {"name": "first"}}),
            ChatMessage.from_user("user", meta={"langfuse_prompt": {"name": "second"}}),
        ]
        handler = self._handler()

        handler.handle(self._chat_generator_span(messages), component_type="OpenAIChatGenerator")

        handler.tracer.get_prompt.assert_called_once_with("first", version=None, label=None)

    def test_no_reference_does_not_fetch_prompt(self):
        mock_span = self._chat_generator_span([ChatMessage.from_user("Hi")])
        handler = self._handler()

        handler.handle(mock_span, component_type="OpenAIChatGenerator")

        handler.tracer.get_prompt.assert_not_called()
        assert "prompt" not in mock_span.update.call_args[1]

    def test_fetch_error_logs_warning_and_keeps_other_details(self, caplog):
        messages = [ChatMessage.from_user("Hi", meta={"langfuse_prompt": {"name": "missing"}})]
        mock_span = self._chat_generator_span(messages)
        handler = self._handler()
        handler.tracer.get_prompt.side_effect = RuntimeError("not found")

        with caplog.at_level(logging.WARNING):
            handler.handle(mock_span, component_type="OpenAIChatGenerator")

        assert "Failed to fetch Langfuse prompt 'missing'" in caplog.text
        assert "prompt" not in mock_span.update.call_args[1]
        assert mock_span.update.call_args[1]["model"] == "m"

    @pytest.mark.parametrize("reference", ["support-agent", {"version": 3}, {"name": ""}])
    def test_invalid_reference_is_ignored(self, reference, caplog):
        mock_span = self._chat_generator_span([ChatMessage.from_user("Hi", meta={"langfuse_prompt": reference})])
        handler = self._handler()

        with caplog.at_level(logging.WARNING):
            handler.handle(mock_span, component_type="OpenAIChatGenerator")

        handler.tracer.get_prompt.assert_not_called()
        assert "Ignoring 'langfuse_prompt'" in caplog.text
        assert "prompt" not in mock_span.update.call_args[1]

    def test_links_prompt_for_agent_llm_step(self):
        mock_span = Mock()
        mock_span.raw_span.return_value = mock_span
        mock_span.get_data.return_value = {
            "haystack.agent.step.llm.input": {
                "messages": [
                    ChatMessage.from_system("system", meta={"langfuse_prompt": {"name": "agent", "version": 1}})
                ]
            },
            "haystack.agent.step.llm.output": {"replies": [ChatMessage.from_assistant("reply")]},
        }
        handler = self._handler()

        handler.handle(mock_span, component_type=None)

        handler.tracer.get_prompt.assert_called_once_with("agent", version=1, label=None)
        assert mock_span.update.call_args[1]["prompt"] == "prompt_client"

    def test_no_tracer_skips_prompt_link(self):
        messages = [ChatMessage.from_user("Hi", meta={"langfuse_prompt": {"name": "support-agent"}})]
        mock_span = self._chat_generator_span(messages)

        DefaultSpanHandler().handle(mock_span, component_type="OpenAIChatGenerator")

        assert "prompt" not in mock_span.update.call_args[1]


class TestCustomSpanHandler:
    def test_handle(self):
        mock_span = Mock()
        mock_span.raw_span.return_value = mock_span
        mock_span.get_data.return_value = {
            "haystack.component.type": "OpenAIChatGenerator",
            "haystack.component.output": {
                "replies": [
                    ChatMessage.from_assistant(
                        "This the LLM's response",
                        meta={"model": "test_model", "completion_start_time": "2021-07-32"},
                    )
                ]
            },
        }

        handler = CustomSpanHandler()
        handler.handle(mock_span, component_type="OpenAIChatGenerator")

        assert mock_span.update.call_count == 1
        assert mock_span.update.call_args_list[0][1] == {
            "level": "WARNING",
            "status_message": "Response too long (> 10 chars)",
        }


class TestLangfuseTracer:
    def test_initialization(self):
        langfuse_instance = Mock()
        tracer = LangfuseTracer(tracer=langfuse_instance, name="Haystack", public=True)
        assert tracer._tracer == langfuse_instance
        # Check behavioral state instead of internal _context list
        assert tracer.current_span() is None
        assert tracer._name == "Haystack"
        assert tracer._public

    def test_create_new_span(self):
        mock_raw_span = Mock()
        mock_raw_span.operation_name = "operation_name"
        mock_raw_span.metadata = {"tag1": "value1", "tag2": "value2"}

        with patch("haystack_integrations.tracing.langfuse.tracer.LangfuseSpan") as mock_langfuse_span:
            mock_context_manager = MockContextManager()
            mock_context_manager._span = mock_raw_span

            mock_span_instance = mock_langfuse_span.return_value
            mock_span_instance.raw_span.return_value = mock_raw_span
            # Return a proper dict to prevent MagicMock from being truthy in handle() checks.
            # When get_data() returns a MagicMock, `span.get_data().get(key) is not None` is True
            # because MagicMock().get() returns another MagicMock (truthy). This triggers
            # tracing_utils.coerce_tag_value() with MagicMock objects, which can hang on
            # Linux Python 3.9/3.13 due to platform-specific MagicMock iteration behavior.
            mock_span_instance.get_data.return_value = {}
            mock_span_instance._context_manager = mock_context_manager

            mock_tracer = Mock()
            mock_tracer.start_as_current_observation.return_value = mock_context_manager

            tracer = LangfuseTracer(tracer=mock_tracer, name="Haystack", public=False)

            # check that the trace method is called on the tracer instance with the provided operation name and tags
            with tracer.trace("operation_name", tags={"tag1": "value1", "tag2": "value2"}) as span:
                # Check that there is a current active span during tracing
                assert tracer.current_span() is not None, "There should be an active span during tracing"
                assert tracer.current_span() == span, "The current span should be the active span"
                assert span.raw_span().operation_name == "operation_name"
                assert span.raw_span().metadata == {"tag1": "value1", "tag2": "value2"}

            # Check that the span is cleaned up after tracing
            assert tracer.current_span() is None, "There should be no active span after tracing completes"

    def test_pipeline_input_output_written_to_root_observation(self):
        tracer = LangfuseTracer(tracer=MockLangfuseClient(), name="Haystack", public=False)
        with tracer.trace(
            operation_name="operation_name",
            tags={
                "haystack.pipeline.input_data": "hello",
                "haystack.pipeline.output_data": "bye",
            },
        ) as span:
            pass

        # MockSpan._update_data mirrors kwargs into _data, so after the context exits
        # we can verify update(input=..., output=...) was actually called.
        assert span.raw_span()._data["input"] == "hello"
        assert span.raw_span()._data["output"] == "bye"

    def test_propagate_attributes_called_with_tracing_ctx_vars(self):
        token = tracing_context_var.set(
            {"user_id": "user123", "session_id": "sess456", "version": "v1", "tags": ["tag1"]}
        )
        try:
            with patch("haystack_integrations.tracing.langfuse.tracer.propagate_attributes") as mock_propagate:
                mock_propagate.return_value.__enter__ = Mock(return_value=None)
                mock_propagate.return_value.__exit__ = Mock(return_value=False)
                tracer = LangfuseTracer(tracer=MockLangfuseClient(), name="MyPipeline", public=False)
                with tracer.trace(operation_name="haystack.pipeline.run"):
                    pass
                mock_propagate.assert_called_once_with(
                    trace_name="MyPipeline",
                    user_id="user123",
                    session_id="sess456",
                    version="v1",
                    tags=["tag1"],
                )
        finally:
            tracing_context_var.reset(token)

    def test_trace_generation(self):
        with patch("haystack_integrations.tracing.langfuse.tracer.langfuse.get_client"):
            tracer = LangfuseTracer(tracer=MockLangfuseClient(), name="Haystack", public=False)
            tags = {
                "haystack.component.type": "OpenAIChatGenerator",
                "haystack.component.output": {
                    "replies": [
                        ChatMessage.from_assistant(
                            "", meta={"completion_start_time": "2021-07-27T16:02:08.012345", "model": "test_model"}
                        )
                    ]
                },
            }
            with tracer.trace(operation_name="operation_name", tags=tags) as span:
                ...
            assert span.raw_span()._data["usage_details"] is None
            assert span.raw_span()._data["model"] == "test_model"
            assert span.raw_span()._data["completion_start_time"] == dt.datetime(2021, 7, 27, 16, 2, 8, 12345)  # noqa: DTZ001

    def test_trace_generation_invalid_start_time(self):
        with patch("haystack_integrations.tracing.langfuse.tracer.langfuse.get_client"):
            tracer = LangfuseTracer(tracer=MockLangfuseClient(), name="Haystack", public=False)
            tags = {
                "haystack.component.type": "OpenAIChatGenerator",
                "haystack.component.output": {
                    "replies": [
                        ChatMessage.from_assistant("", meta={"completion_start_time": "foobar", "model": "test_model"}),
                    ]
                },
            }
            with tracer.trace(operation_name="operation_name", tags=tags) as span:
                ...
            assert span.raw_span()._data["usage_details"] is None
            assert span.raw_span()._data["model"] == "test_model"
            assert span.raw_span()._data["completion_start_time"] is None

    def test_update_span_gets_flushed_by_default(self):
        tracer_mock = MockLangfuseClient()
        tracer_mock.flush = Mock()  # Make flush a mock for assertions

        tracer = LangfuseTracer(tracer=tracer_mock, name="Haystack", public=False)
        with tracer.trace(operation_name="operation_name", tags={"haystack.pipeline.input_data": "hello"}):
            pass

        tracer_mock.flush.assert_called_once()

    def test_update_span_flush_disable(self, monkeypatch):
        monkeypatch.setenv("HAYSTACK_LANGFUSE_ENFORCE_FLUSH", "false")
        tracer_mock = MockLangfuseClient()
        tracer_mock.flush = Mock()  # Make flush a mock for assertions

        # Re-import LangfuseTracer to ensure it picks up the new environment variable
        from haystack_integrations.tracing.langfuse.tracer import LangfuseTracer  # noqa: PLC0415

        tracer = LangfuseTracer(tracer=tracer_mock, name="Haystack", public=False)
        with tracer.trace(operation_name="operation_name", tags={"haystack.pipeline.input_data": "hello"}):
            pass

        tracer_mock.flush.assert_not_called()

    def test_context_is_empty_after_tracing(self):
        tracer_mock = MockLangfuseClient()

        tracer = LangfuseTracer(tracer=tracer_mock, name="Haystack", public=False)
        with tracer.trace(operation_name="operation_name", tags={"haystack.pipeline.input_data": "hello"}):
            pass

        # Check behavioral state instead of internal _context list
        assert tracer.current_span() is None

    def test_init_with_tracing_disabled(self, monkeypatch, caplog):
        # Clear haystack modules because ProxyTracer is initialized whenever haystack is imported
        modules_to_clear = [name for name in sys.modules if name.startswith("haystack")]
        for name in modules_to_clear:
            sys.modules.pop(name, None)

        # Re-import LangfuseTracer and instantiate it with tracing disabled
        with caplog.at_level(logging.WARNING):
            monkeypatch.setenv("HAYSTACK_CONTENT_TRACING_ENABLED", "false")
            from haystack_integrations.tracing.langfuse import LangfuseTracer  # noqa: PLC0415

            LangfuseTracer(tracer=MockLangfuseClient(), name="Haystack", public=False)
            assert "tracing is disabled" in caplog.text

    def test_async_concurrency_span_isolation(self):
        """
        Test that concurrent async traces maintain isolated span contexts.

        This test verifies that the context-local span stack prevents cross-request
        span interleaving in concurrent environments like FastAPI servers.
        """
        tracer = LangfuseTracer(tracer=MockLangfuseClient(), name="Haystack", public=False)

        # Track spans from each task for verification
        task1_spans = []
        task2_spans = []

        async def trace_task(task_id: str, spans_list: list):
            """Simulate a request with nested tracing operations"""
            with tracer.trace(f"outer_operation_{task_id}") as outer_span:
                spans_list.append(("outer", outer_span, tracer.current_span()))

                # Simulate some async work
                await asyncio.sleep(0.01)

                with tracer.trace(f"inner_operation_{task_id}") as inner_span:
                    spans_list.append(("inner", inner_span, tracer.current_span()))

                    # Simulate more async work
                    await asyncio.sleep(0.01)

                    # Verify nested relationship within this task
                    assert tracer.current_span() == inner_span

                # After inner span, outer should be current again
                spans_list.append(("after_inner", None, tracer.current_span()))
                assert tracer.current_span() == outer_span

            # After all spans, should be None
            spans_list.append(("after_outer", None, tracer.current_span()))
            assert tracer.current_span() is None

        async def run_concurrent_traces():
            """Run two concurrent tracing tasks"""
            await asyncio.gather(trace_task("task1", task1_spans), trace_task("task2", task2_spans))

        # Run the concurrent test
        asyncio.run(run_concurrent_traces())

        # Verify both tasks completed successfully
        assert len(task1_spans) == 4
        assert len(task2_spans) == 4

        # Verify each task had proper span isolation
        # Task 1 spans should be different from Task 2 spans
        task1_outer = task1_spans[0][1]  # outer span from task1
        task2_outer = task2_spans[0][1]  # outer span from task2
        assert task1_outer != task2_outer

        task1_inner = task1_spans[1][1]  # inner span from task1
        task2_inner = task2_spans[1][1]  # inner span from task2
        assert task1_inner != task2_inner

        # Verify proper nesting within each task
        # Task 1: outer -> inner -> outer -> None
        assert task1_spans[0][2] == task1_outer  # current_span during outer
        assert task1_spans[1][2] == task1_inner  # current_span during inner
        assert task1_spans[2][2] == task1_outer  # current_span after inner
        assert task1_spans[3][2] is None  # current_span after outer

        # Task 2: outer -> inner -> outer -> None
        assert task2_spans[0][2] == task2_outer  # current_span during outer
        assert task2_spans[1][2] == task2_inner  # current_span during inner
        assert task2_spans[2][2] == task2_outer  # current_span after inner
        assert task2_spans[3][2] is None  # current_span after outer

    def test_trace_exception_handling(self):
        """
        Test that exceptions are properly captured and passed to span __exit__.

        This verifies the new exception handling behavior where:
        - Exception case: __exit__() receives (exc_type, exc_val, exc_tb)
        - Success case: __exit__() receives (None, None, None)
        """
        # Create a mock context manager that tracks how __exit__ was called
        mock_exit_calls = []

        class TrackingContextManager:
            def __init__(self):
                self._span = MockSpan()

            def __enter__(self):
                return self._span

            def __exit__(self, exc_type, exc_val, exc_tb):
                # Track what was passed to __exit__
                mock_exit_calls.append((exc_type, exc_val, exc_tb))
                return False  # Don't suppress exceptions

        mock_client = MockLangfuseClient()
        mock_client._mock_context_manager = TrackingContextManager()

        tracer = LangfuseTracer(tracer=mock_client, name="Test", public=False)

        # Test 1: Exception case - __exit__ should receive exception info
        mock_exit_calls.clear()
        error_msg = "test error"
        with pytest.raises(ValueError, match="test error"):
            with tracer.trace("test_operation"):
                raise ValueError(error_msg)

        assert len(mock_exit_calls) == 1
        assert mock_exit_calls[0][0] is ValueError  # exc_type
        assert str(mock_exit_calls[0][1]) == error_msg  # exc_val
        assert mock_exit_calls[0][2] is not None  # exc_tb (traceback)

        # Test 2: Success case - __exit__ should receive (None, None, None)
        mock_exit_calls.clear()
        with tracer.trace("test_operation"):
            pass  # No exception

        assert len(mock_exit_calls) == 1
        assert mock_exit_calls[0] == (None, None, None)

        # Test 3: Verify span stack is cleaned up after exception
        assert tracer.current_span() is None
