import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cohere.core import ApiError
from haystack import Pipeline
from haystack.components.agents import Agent
from haystack.components.generators.utils import print_streaming_chunk
from haystack.dataclasses import ChatMessage, ChatRole, ImageContent, ReasoningContent, ToolCall
from haystack.dataclasses.streaming_chunk import StreamingChunk
from haystack.tools import Tool, Toolset
from haystack.utils import Secret

from haystack_integrations.components.generators.cohere import CohereChatGenerator
from haystack_integrations.components.generators.cohere.chat.chat_generator import (
    _format_message,
)


def weather(city: str) -> str:
    return f"The weather in {city} is sunny and 32°C"


def stock_price(ticker: str):
    return f"The current price of {ticker} is $100"


def population(city: str) -> str:
    return f"The population of {city} is 2.2 million"


class TestFormatMessage:
    def test_format_message_empty_message_raises_error(self):
        message = ChatMessage.from_user("")

        with pytest.raises(ValueError):
            _format_message(message)

    def test_format_message_tool_call_result_with_none_id_raises_error(self):
        tool_call = ToolCall(id=None, tool_name="test_tool", arguments={})

        message = ChatMessage.from_tool(tool_result="test result", origin=tool_call, error=False)

        with pytest.raises(ValueError):
            _format_message(message)

    def test_format_message_tool_call_with_none_id_raises_error(self):
        tool_call = ToolCall(id=None, tool_name="test_tool", arguments={})

        message = ChatMessage.from_assistant("", tool_calls=[tool_call])

        with pytest.raises(ValueError):
            _format_message(message)

    def test_format_message_with_image(self):
        """Test that a ChatMessage with ImageContent is converted to Cohere format correctly."""
        base64_image = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        )
        image_content = ImageContent(base64_image=base64_image, mime_type="image/png")
        message = ChatMessage.from_user(content_parts=["What's in this image?", image_content])

        formatted_message = _format_message(message)

        assert isinstance(formatted_message, dict)
        assert formatted_message["role"] == "user"
        assert isinstance(formatted_message["content"], list)
        assert len(formatted_message["content"]) == 2

        # Check text content
        assert formatted_message["content"][0]["type"] == "text"
        assert formatted_message["content"][0]["text"] == "What's in this image?"

        # Check image content
        assert formatted_message["content"][1]["type"] == "image_url"
        assert formatted_message["content"][1]["image_url"]["url"] == f"data:image/png;base64,{base64_image}"

    def test_format_message_with_unsupported_mime_type(self):
        """Test that a ChatMessage with unsupported mime type raises ValueError."""
        base64_image = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        )
        image_content = ImageContent(base64_image=base64_image, mime_type="image/bmp")
        message = ChatMessage.from_user(content_parts=["What's in this image?", image_content])

        with pytest.raises(ValueError, match="Unsupported image format: image/bmp"):
            _format_message(message)

    def test_format_message_with_none_mime_type(self):
        """Test that a ChatMessage with None mime type raises ValueError."""
        base64_image = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        )
        image_content = ImageContent(base64_image=base64_image, mime_type="image/png")
        # Manually set mime_type to None to test the edge case
        image_content.mime_type = None
        message = ChatMessage.from_user(content_parts=["What's in this image?", image_content])

        with pytest.raises(ValueError, match="Unsupported image format: None"):
            _format_message(message)

    def test_format_message_image_in_non_user_message(self):
        """Test that images in non-user messages raise ValueError."""
        base64_image = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        )
        image_content = ImageContent(base64_image=base64_image, mime_type="image/png")
        # Create assistant message with both text and image (should fail because image in assistant message)
        message = ChatMessage.from_assistant(text="Here's an image.")
        message._content.append(image_content)  # Add image to assistant message

        with pytest.raises(ValueError, match=r"`ImageContent` is only supported for user messages\."):
            _format_message(message)

    def test_supported_image_formats(self):
        """Test that all supported image formats work correctly."""
        supported_formats = ["image/png", "image/jpeg", "image/webp", "image/gif"]
        base64_image = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        )

        for mime_type in supported_formats:
            image_content = ImageContent(base64_image=base64_image, mime_type=mime_type)
            message = ChatMessage.from_user(content_parts=["Test image", image_content])

            # Should not raise any exception
            formatted_message = _format_message(message)
            assert formatted_message is not None
            assert isinstance(formatted_message, dict)

    def test_multiple_images_in_single_message(self):
        """Test handling multiple images in a single message."""
        base64_image = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        )
        image1 = ImageContent(base64_image=base64_image, mime_type="image/png")
        image2 = ImageContent(base64_image=base64_image, mime_type="image/jpeg")

        message = ChatMessage.from_user(content_parts=["Compare these images:", image1, image2])

        formatted_message = _format_message(message)

        assert isinstance(formatted_message, dict)
        assert len(formatted_message["content"]) == 3  # 1 text + 2 images
        assert formatted_message["content"][0]["type"] == "text"
        assert formatted_message["content"][1]["type"] == "image_url"
        assert formatted_message["content"][2]["type"] == "image_url"


class TestInitializationAndSerialization:
    def test_supported_models(self) -> None:
        """SUPPORTED_MODELS is a non-empty list of strings."""
        models = CohereChatGenerator.SUPPORTED_MODELS
        assert isinstance(models, list)
        assert len(models) > 0
        assert all(isinstance(m, str) for m in models)

    def test_init_default(self, monkeypatch):
        monkeypatch.setenv("COHERE_API_KEY", "test-api-key")

        component = CohereChatGenerator()
        assert component.api_key == Secret.from_env_var(["COHERE_API_KEY", "CO_API_KEY"])
        assert component.model == "command-a-03-2025"
        assert component.streaming_callback is None
        assert component.api_base_url == "https://api.cohere.com"
        assert not component.generation_kwargs
        assert component.timeout is None
        assert component.max_retries is None
        assert component.client is None
        assert component.async_client is None

    def test_init_with_parameters(self):
        component = CohereChatGenerator(
            api_key=Secret.from_token("test-api-key"),
            model="command-nightly",
            streaming_callback=print_streaming_chunk,
            api_base_url="test-base-url",
            generation_kwargs={
                "max_tokens": 10,
                "some_test_param": "test-params",
            },
            timeout=30.0,
            max_retries=5,
        )
        assert component.api_key == Secret.from_token("test-api-key")
        assert component.model == "command-nightly"
        assert component.streaming_callback is print_streaming_chunk
        assert component.api_base_url == "test-base-url"
        assert component.generation_kwargs == {
            "max_tokens": 10,
            "some_test_param": "test-params",
        }
        assert component.timeout == 30.0
        assert component.max_retries == 5

    def test_to_dict_default(self, monkeypatch):
        monkeypatch.setenv("COHERE_API_KEY", "test-api-key")
        component = CohereChatGenerator()
        data = component.to_dict()
        assert data == {
            "type": "haystack_integrations.components.generators.cohere.chat.chat_generator.CohereChatGenerator",
            "init_parameters": {
                "model": "command-a-03-2025",
                "streaming_callback": None,
                "api_key": {
                    "env_vars": ["COHERE_API_KEY", "CO_API_KEY"],
                    "strict": True,
                    "type": "env_var",
                },
                "api_base_url": "https://api.cohere.com",
                "generation_kwargs": {},
                "tools": None,
                "timeout": None,
                "max_retries": None,
            },
        }

    def test_to_dict_with_parameters(self, monkeypatch):
        monkeypatch.setenv("COHERE_API_KEY", "test-api-key")
        monkeypatch.setenv("CO_API_KEY", "fake-api-key")
        component = CohereChatGenerator(
            api_key=Secret.from_env_var("ENV_VAR", strict=False),
            model="command-nightly",
            streaming_callback=print_streaming_chunk,
            api_base_url="test-base-url",
            generation_kwargs={
                "max_tokens": 10,
                "some_test_param": "test-params",
            },
        )
        data = component.to_dict()
        assert data == {
            "type": "haystack_integrations.components.generators.cohere.chat.chat_generator.CohereChatGenerator",
            "init_parameters": {
                "model": "command-nightly",
                "api_key": {
                    "env_vars": ["ENV_VAR"],
                    "strict": False,
                    "type": "env_var",
                },
                "streaming_callback": "haystack.components.generators.utils.print_streaming_chunk",
                "api_base_url": "test-base-url",
                "generation_kwargs": {
                    "max_tokens": 10,
                    "some_test_param": "test-params",
                },
                "tools": None,
                "timeout": None,
                "max_retries": None,
            },
        }

    def test_from_dict(self, monkeypatch):
        monkeypatch.setenv("COHERE_API_KEY", "fake-api-key")
        monkeypatch.setenv("CO_API_KEY", "fake-api-key")
        data = {
            "type": "haystack_integrations.components.generators.cohere.chat.chat_generator.CohereChatGenerator",
            "init_parameters": {
                "model": "command-a-03-2025",
                "api_base_url": "test-base-url",
                "api_key": {
                    "env_vars": ["ENV_VAR"],
                    "strict": False,
                    "type": "env_var",
                },
                "streaming_callback": "haystack.components.generators.utils.print_streaming_chunk",
                "generation_kwargs": {
                    "max_tokens": 10,
                    "some_test_param": "test-params",
                },
                "timeout": None,
                "max_retries": None,
            },
        }
        component = CohereChatGenerator.from_dict(data)
        assert component.model == "command-a-03-2025"
        assert component.streaming_callback is print_streaming_chunk
        assert component.api_base_url == "test-base-url"
        assert component.generation_kwargs == {
            "max_tokens": 10,
            "some_test_param": "test-params",
        }
        assert component.timeout is None
        assert component.max_retries is None

    def test_serde_in_pipeline(self, monkeypatch):
        """
        Test serialization/deserialization of CohereChatGenerator in a Pipeline,
        including detailed dictionary validation
        """
        monkeypatch.setenv("COHERE_API_KEY", "test-api-key")

        tool = Tool(
            name="weather",
            description="useful to determine the weather in a given location",
            parameters={"city": {"type": "string"}},
            function=weather,
        )

        generator = CohereChatGenerator(
            generation_kwargs={"temperature": 0.7},
            streaming_callback=print_streaming_chunk,
            tools=[tool],
        )

        pipeline = Pipeline()
        pipeline.add_component("generator", generator)

        pipeline_dict = pipeline.to_dict()

        # the Tool serialization format is owned by haystack-ai and varies across its versions; the
        # dumps/loads round-trip below covers the tools, so exclude them from the pinned-dict comparison
        tools_entries = pipeline_dict["components"]["generator"]["init_parameters"].pop("tools")
        assert len(tools_entries) == 1

        expected_dict = {
            "metadata": {},
            "max_runs_per_component": 100,
            "connection_type_validation": True,
            "components": {
                "generator": {
                    "type": "haystack_integrations.components.generators.cohere.chat.chat_generator.CohereChatGenerator",  # noqa: E501
                    "init_parameters": {
                        "model": "command-a-03-2025",
                        "api_key": {"type": "env_var", "env_vars": ["COHERE_API_KEY", "CO_API_KEY"], "strict": True},
                        "streaming_callback": "haystack.components.generators.utils.print_streaming_chunk",
                        "api_base_url": "https://api.cohere.com",
                        "generation_kwargs": {"temperature": 0.7},
                        "timeout": None,
                        "max_retries": None,
                    },
                }
            },
            "connections": [],
        }

        assert pipeline_dict == expected_dict

        # Test YAML serialization/deserialization
        pipeline_yaml = pipeline.dumps()
        new_pipeline = Pipeline.loads(pipeline_yaml)
        assert new_pipeline == pipeline

        # Verify the loaded pipeline's generator has the same configuration
        loaded_generator = new_pipeline.get_component("generator")
        assert loaded_generator.model == generator.model
        assert loaded_generator.generation_kwargs == generator.generation_kwargs
        assert loaded_generator.streaming_callback == generator.streaming_callback
        assert len(loaded_generator.tools) == len(generator.tools)
        assert loaded_generator.tools[0].name == generator.tools[0].name
        assert loaded_generator.tools[0].description == generator.tools[0].description
        assert loaded_generator.tools[0].parameters == generator.tools[0].parameters

    def test_init_with_mixed_tools_and_toolsets(self, monkeypatch):
        """Test initialization with a mixed list of Tools and Toolsets."""
        monkeypatch.setenv("COHERE_API_KEY", "test-api-key")

        tool1 = Tool(
            name="tool1",
            description="First tool",
            parameters={"type": "object", "properties": {"param1": {"type": "string"}}},
            function=weather,
        )
        tool2 = Tool(
            name="tool2",
            description="Second tool",
            parameters={"type": "object", "properties": {"param2": {"type": "string"}}},
            function=stock_price,
        )
        toolset1 = Toolset([tool2])
        tool3 = Tool(
            name="tool3",
            description="Third tool",
            parameters={"type": "object", "properties": {"param3": {"type": "string"}}},
            function=weather,
        )

        generator = CohereChatGenerator(tools=[tool1, toolset1, tool3])

        assert generator.tools == [tool1, toolset1, tool3]
        assert isinstance(generator.tools, list)
        assert len(generator.tools) == 3

    def test_serde_with_mixed_tools_and_toolsets(self, monkeypatch):
        """Test serialization/deserialization with mixed Tools and Toolsets."""
        monkeypatch.setenv("COHERE_API_KEY", "test-api-key")

        tool1 = Tool(
            name="tool1",
            description="First tool",
            parameters={"type": "object", "properties": {"param1": {"type": "string"}}},
            function=weather,
        )
        tool2 = Tool(
            name="tool2",
            description="Second tool",
            parameters={"type": "object", "properties": {"param2": {"type": "string"}}},
            function=stock_price,
        )
        toolset1 = Toolset([tool2])

        generator = CohereChatGenerator(tools=[tool1, toolset1])
        data = generator.to_dict()

        # Verify serialization preserves structure
        assert isinstance(data["init_parameters"]["tools"], list)
        assert len(data["init_parameters"]["tools"]) == 2
        assert data["init_parameters"]["tools"][0]["type"] == "haystack.tools.tool.Tool"
        assert data["init_parameters"]["tools"][1]["type"] == "haystack.tools.toolset.Toolset"

        # Verify deserialization
        restored = CohereChatGenerator.from_dict(data)
        assert isinstance(restored.tools, list)
        assert len(restored.tools) == 2
        assert isinstance(restored.tools[0], Tool)
        assert isinstance(restored.tools[1], Toolset)
        assert restored.tools[0].name == "tool1"
        assert len(list(restored.tools[1])) == 1


class TestComponentLifecycle:
    def test_key_resolved_at_warm_up_not_init(self, monkeypatch):
        monkeypatch.delenv("MISSING_COHERE_API_KEY", raising=False)
        component = CohereChatGenerator(api_key=Secret.from_env_var("MISSING_COHERE_API_KEY"))

        with pytest.raises(ValueError, match="MISSING_COHERE_API_KEY"):
            component.warm_up()

    @pytest.mark.parametrize("options", [{"max_retries": 0}, {"timeout": 10.0}], ids=["zero_retries", "timeout"])
    @patch("haystack_integrations.components.generators.cohere.chat.chat_generator.ClientV2")
    def test_warm_up_passes_only_explicit_timeout_and_max_retries_to_client(self, mock_client_cls, options):
        component = CohereChatGenerator(api_key=Secret.from_token("test-api-key"), **options)

        component.warm_up()

        mock_client_cls.assert_called_once_with(
            api_key="test-api-key",
            base_url="https://api.cohere.com",
            client_name="haystack",
            **options,
        )

    @patch("haystack_integrations.components.generators.cohere.chat.chat_generator.ClientV2")
    def test_warm_up_is_idempotent(self, mock_client_cls):
        component = CohereChatGenerator(api_key=Secret.from_token("test-api-key"), max_retries=2)

        component.warm_up()
        component.warm_up()

        mock_client_cls.assert_called_once_with(
            api_key="test-api-key",
            base_url="https://api.cohere.com",
            client_name="haystack",
            max_retries=2,
        )
        assert component.client is mock_client_cls.return_value
        assert component.async_client is None

    @patch("haystack_integrations.components.generators.cohere.chat.chat_generator.AsyncClientV2")
    async def test_warm_up_async_is_idempotent(self, mock_client_cls):
        component = CohereChatGenerator(api_key=Secret.from_token("test-api-key"), max_retries=2)

        await component.warm_up_async()
        await component.warm_up_async()

        mock_client_cls.assert_called_once_with(
            api_key="test-api-key",
            base_url="https://api.cohere.com",
            client_name="haystack",
            max_retries=2,
        )
        assert component.async_client is mock_client_cls.return_value
        assert component.client is None


class TestRun:
    @patch("haystack_integrations.components.generators.cohere.chat.chat_generator.ClientV2")
    def test_run_image(self, mock_client_cls):
        """Test multimodal message processing with mocked client."""
        base64_image = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        )
        image_content = ImageContent(base64_image=base64_image, mime_type="image/png")
        messages = [ChatMessage.from_user(content_parts=["What's in this image?", image_content])]

        generator = CohereChatGenerator(api_key=Secret.from_token("test-api-key"))

        # Mock the client's chat method
        mock_response = MagicMock()
        mock_response.message.content = [MagicMock()]
        mock_response.message.content[0].text = "This is a test image response"
        mock_response.message.content[0].type = "text"
        mock_response.message.tool_calls = None
        mock_response.finish_reason = "COMPLETE"
        mock_response.usage = None

        client = mock_client_cls.return_value
        client.chat.return_value = mock_response

        result = generator.run(messages=messages)

        # Verify the multimodal message was processed correctly
        assert "replies" in result
        assert len(result["replies"]) == 1
        assert result["replies"][0].text == "This is a test image response"

        # Verify the client was called with the correct format
        client.chat.assert_called_once()
        call_args = client.chat.call_args
        formatted_messages = call_args[1]["messages"]

        assert len(formatted_messages) == 1
        # The multimodal message should be passed as a dict
        multimodal_msg = formatted_messages[0]

        assert isinstance(multimodal_msg, dict)
        assert multimodal_msg["role"] == "user"
        assert len(multimodal_msg["content"]) == 2
        assert multimodal_msg["content"][0]["type"] == "text"
        assert multimodal_msg["content"][1]["type"] == "image_url"

    @patch("haystack_integrations.components.generators.cohere.chat.chat_generator.ClientV2")
    def test_run_with_string_input(self, mock_client_cls):
        """Test that a string input is converted to a user ChatMessage before sending to the API."""
        generator = CohereChatGenerator(api_key=Secret.from_token("test-api-key"))

        mock_response = MagicMock()
        mock_response.message.content = [MagicMock()]
        mock_response.message.content[0].text = "Paris"
        mock_response.message.content[0].type = "text"
        mock_response.message.tool_calls = None
        mock_response.finish_reason = "COMPLETE"
        mock_response.usage = None

        client = mock_client_cls.return_value
        client.chat.return_value = mock_response

        result = generator.run("What's the capital of France?")

        client.chat.assert_called_once()
        call_args = client.chat.call_args
        sent_messages = call_args[1]["messages"]

        assert len(sent_messages) == 1
        assert sent_messages[0]["role"] == "user"
        assert isinstance(result["replies"], list)
        assert len(result["replies"]) == 1
        assert isinstance(result["replies"][0], ChatMessage)

    @pytest.mark.asyncio
    @patch("haystack_integrations.components.generators.cohere.chat.chat_generator.AsyncClientV2")
    async def test_run_async_with_string_input(self, mock_client_cls):
        """Test that a string input is converted to a user ChatMessage before sending to the async API."""
        generator = CohereChatGenerator(api_key=Secret.from_token("test-api-key"))

        mock_response = MagicMock()
        mock_response.message.content = [MagicMock()]
        mock_response.message.content[0].text = "Paris"
        mock_response.message.content[0].type = "text"
        mock_response.message.tool_calls = None
        mock_response.finish_reason = "COMPLETE"
        mock_response.usage = None

        client = mock_client_cls.return_value
        client.chat = AsyncMock(return_value=mock_response)

        result = await generator.run_async("What's the capital of France?")

        client.chat.assert_called_once()
        call_args = client.chat.call_args
        sent_messages = call_args[1]["messages"]

        assert len(sent_messages) == 1
        assert sent_messages[0]["role"] == "user"
        assert isinstance(result["replies"], list)
        assert len(result["replies"]) == 1
        assert isinstance(result["replies"][0], ChatMessage)

    @patch("haystack_integrations.components.generators.cohere.chat.chat_generator.ClientV2")
    def test_run_with_generation_kwargs(self, mock_client_cls):
        generator = CohereChatGenerator(
            api_key=Secret.from_token("test-api-key"),
            generation_kwargs={"max_tokens": 100, "temperature": 0.5},
        )

        mock_response = MagicMock()
        mock_response.message.content = [MagicMock()]
        mock_response.message.content[0].text = "Paris"
        mock_response.message.content[0].type = "text"
        mock_response.message.tool_calls = None
        mock_response.finish_reason = "COMPLETE"
        mock_response.usage = None

        client = mock_client_cls.return_value
        client.chat.return_value = mock_response

        generator.run([ChatMessage.from_user("Hello")], generation_kwargs={"temperature": 0.9})

        _, kwargs = client.chat.call_args
        assert kwargs["max_tokens"] == 100
        assert kwargs["temperature"] == 0.9

    @pytest.mark.asyncio
    @patch("haystack_integrations.components.generators.cohere.chat.chat_generator.AsyncClientV2")
    async def test_run_async_with_generation_kwargs(self, mock_client_cls):
        generator = CohereChatGenerator(
            api_key=Secret.from_token("test-api-key"),
            generation_kwargs={"max_tokens": 100, "temperature": 0.5},
        )

        mock_response = MagicMock()
        mock_response.message.content = [MagicMock()]
        mock_response.message.content[0].text = "Paris"
        mock_response.message.content[0].type = "text"
        mock_response.message.tool_calls = None
        mock_response.finish_reason = "COMPLETE"
        mock_response.usage = None

        client = mock_client_cls.return_value
        client.chat = AsyncMock(return_value=mock_response)

        await generator.run_async([ChatMessage.from_user("Hello")], generation_kwargs={"temperature": 0.9})

        _, kwargs = client.chat.call_args
        assert kwargs["max_tokens"] == 100
        assert kwargs["temperature"] == 0.9

    @patch("haystack_integrations.components.generators.cohere.chat.chat_generator.ClientV2")
    def test_run_with_empty_tools_override(self, mock_client_cls):
        weather_tool = Tool(
            name="weather",
            description="Get the weather in a city",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            function=weather,
        )
        generator = CohereChatGenerator(api_key=Secret.from_token("test-api-key"), tools=[weather_tool])

        mock_response = MagicMock()
        mock_response.message.content = [MagicMock()]
        mock_response.message.content[0].text = "Paris"
        mock_response.message.content[0].type = "text"
        mock_response.message.tool_calls = None
        mock_response.finish_reason = "COMPLETE"
        mock_response.usage = None

        client = mock_client_cls.return_value
        client.chat.return_value = mock_response

        generator.run([ChatMessage.from_user("Hello")])
        _, kwargs = client.chat.call_args
        assert len(kwargs["tools"]) == 1

        generator.run([ChatMessage.from_user("Hello")], tools=[])
        _, kwargs = client.chat.call_args
        assert "tools" not in kwargs

    @pytest.mark.asyncio
    @patch("haystack_integrations.components.generators.cohere.chat.chat_generator.AsyncClientV2")
    async def test_run_async_with_empty_tools_override(self, mock_client_cls):
        weather_tool = Tool(
            name="weather",
            description="Get the weather in a city",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            function=weather,
        )
        generator = CohereChatGenerator(api_key=Secret.from_token("test-api-key"), tools=[weather_tool])

        mock_response = MagicMock()
        mock_response.message.content = [MagicMock()]
        mock_response.message.content[0].text = "Paris"
        mock_response.message.content[0].type = "text"
        mock_response.message.tool_calls = None
        mock_response.finish_reason = "COMPLETE"
        mock_response.usage = None

        client = mock_client_cls.return_value
        client.chat = AsyncMock(return_value=mock_response)

        await generator.run_async([ChatMessage.from_user("Hello")])
        _, kwargs = client.chat.call_args
        assert len(kwargs["tools"]) == 1

        await generator.run_async([ChatMessage.from_user("Hello")], tools=[])
        _, kwargs = client.chat.call_args
        assert "tools" not in kwargs


@pytest.mark.skipif(
    not os.environ.get("COHERE_API_KEY", None) and not os.environ.get("CO_API_KEY", None),
    reason="Export an env var called COHERE_API_KEY/CO_API_KEY containing the Cohere API key to run this test.",
)
@pytest.mark.integration
class TestCohereChatGeneratorInference:
    def test_live_run(self):
        chat_messages = [ChatMessage.from_user("What's the capital of France")]
        component = CohereChatGenerator(model="command-r7b-12-2024", generation_kwargs={"temperature": 0.8})
        results = component.run(chat_messages)
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert "Paris" in message.text
        assert "usage" in message.meta
        assert "prompt_tokens" in message.meta["usage"]
        assert "completion_tokens" in message.meta["usage"]

    def test_live_run_wrong_model(self):
        component = CohereChatGenerator(model="something-obviously-wrong")
        with pytest.raises(ApiError):
            component.run([ChatMessage.from_assistant("What's the capital of France")])

    def test_live_run_streaming(self):
        class Callback:
            def __init__(self):
                self.responses = ""
                self.counter = 0

            def __call__(self, chunk: StreamingChunk) -> None:
                assert chunk.component_info is not None
                self.counter += 1
                self.responses += chunk.content if chunk.content else ""

        callback = Callback()
        component = CohereChatGenerator(model="command-r7b-12-2024", streaming_callback=callback)
        results = component.run([ChatMessage.from_user("What's the capital of France? answer in a word")])

        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert "Paris" in message.text
        assert message.meta["finish_reason"] == "stop"
        assert callback.counter > 1
        assert "Paris" in callback.responses
        assert "usage" in message.meta
        assert "prompt_tokens" in message.meta["usage"]
        assert "completion_tokens" in message.meta["usage"]

    def test_tools_use_old_way(self):
        # See https://docs.cohere.com/docs/structured-outputs-json for more information
        tools_schema = [
            {
                "type": "function",
                "function": {
                    "name": "get_stock_price",
                    "description": "Retrieves the current stock price for a given ticker symbol.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ticker": {
                                "type": "string",
                                "description": "The stock ticker symbol, e.g. AAPL for Apple Inc.",
                            }
                        },
                        "required": ["ticker"],
                    },
                },
            }
        ]
        client = CohereChatGenerator(model="command-r7b-12-2024")
        response = client.run(
            messages=[ChatMessage.from_user("What is the current price of AAPL?")],
            generation_kwargs={"tools": tools_schema},
        )
        replies = response["replies"]
        assert isinstance(replies, list), "Replies is not a list"
        assert len(replies) > 0, "No replies received"

        first_reply = replies[0]
        assert isinstance(first_reply, ChatMessage), "First reply is not a ChatMessage instance"
        assert first_reply.text, "First reply text should be a tool plan"
        assert ChatMessage.is_from(first_reply, ChatRole.ASSISTANT), "First reply is not from the assistant"

        assert first_reply.tool_calls, "First reply has no tool calls"
        assert len(first_reply.tool_calls) == 1, "First reply has more than one tool call"
        assert first_reply.tool_calls[0].tool_name == "get_stock_price", "First tool call is not get_stock_price"
        assert first_reply.tool_calls[0].arguments == {"ticker": "AAPL"}, "First tool call arguments are not correct"

    def test_tools_use_with_tools(self):
        stock_price_tool = Tool(
            name="get_stock_price",
            description="Retrieves the current stock price for a given ticker symbol.",
            parameters={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "The stock ticker symbol, e.g. AAPL for Apple Inc.",
                    }
                },
                "required": ["ticker"],
            },
            function=stock_price,
        )
        initial_messages = [ChatMessage.from_user("What is the current price of AAPL?")]
        client = CohereChatGenerator(model="command-r7b-12-2024")
        response = client.run(
            messages=initial_messages,
            tools=[stock_price_tool],
        )
        replies = response["replies"]
        assert isinstance(replies, list), "Replies is not a list"
        assert len(replies) > 0, "No replies received"

        first_reply = replies[0]
        assert isinstance(first_reply, ChatMessage), "First reply is not a ChatMessage instance"
        assert first_reply.text, "First reply text should be a tool plan"
        assert ChatMessage.is_from(first_reply, ChatRole.ASSISTANT), "First reply is not from the assistant"

        assert first_reply.tool_calls, "First reply has no tool calls"
        assert len(first_reply.tool_calls) == 1, "First reply has more than one tool call"
        assert first_reply.tool_calls[0].tool_name == "get_stock_price", "First tool call is not get_stock_price"
        assert first_reply.tool_calls[0].arguments == {"ticker": "AAPL"}, "First tool call arguments are not correct"

        # Test with tool result
        new_messages = [
            initial_messages[0],
            first_reply,
            ChatMessage.from_tool(tool_result="150.23", origin=first_reply.tool_calls[0]),
        ]
        results = client.run(new_messages)

        assert len(results["replies"]) == 1
        final_message = results["replies"][0]
        assert not final_message.tool_calls
        assert len(final_message.text) > 0
        assert "150.23" in final_message.text

    def test_live_run_with_tools_streaming(self):
        """
        Test that the CohereChatGenerator can run with tools and streaming callback.
        """
        weather_tool = Tool(
            name="weather",
            description="useful to determine the weather in a given location",
            parameters={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city to get weather for, e.g. Paris, London",
                    }
                },
                "required": ["city"],
            },
            function=weather,
        )

        initial_messages = [ChatMessage.from_user("What's the weather like in Paris?")]
        component = CohereChatGenerator(
            model="command-r7b-12-2024",
            tools=[weather_tool],
            streaming_callback=print_streaming_chunk,
        )
        results = component.run(messages=initial_messages)

        assert len(results["replies"]) > 0, "No replies received"
        first_reply = results["replies"][0]

        assert isinstance(first_reply, ChatMessage), "Reply is not a ChatMessage instance"
        assert ChatMessage.is_from(first_reply, ChatRole.ASSISTANT), "Reply is not from the assistant"
        assert first_reply.tool_calls, "No tool calls in the reply"

        tool_call = first_reply.tool_calls[0]
        assert tool_call.tool_name == "weather"
        assert tool_call.arguments == {"city": "Paris"}

        # Test with tool result
        new_messages = [
            initial_messages[0],
            first_reply,
            ChatMessage.from_tool(tool_result="22° C", origin=tool_call),
        ]
        results = component.run(new_messages)

        assert len(results["replies"]) == 1
        final_message = results["replies"][0]
        assert not final_message.tool_calls
        assert len(final_message.text) > 0
        assert "paris" in final_message.text.lower()

    def test_agent_with_cohere_chat_generator(self):
        """
        Test that the CohereChatGenerator component can drive tool calls in an Agent
        """
        weather_tool = Tool(
            name="weather",
            description="useful to determine the weather in a given location",
            parameters={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city to get weather for, e.g. Paris, London",
                    }
                },
                "required": ["city"],
            },
            function=weather,
        )

        agent = Agent(chat_generator=CohereChatGenerator(model="command-r7b-12-2024"), tools=[weather_tool])
        result = agent.run(messages=[ChatMessage.from_user("What's the weather like in Paris?")])

        tool_results = [msg.tool_call_result.result for msg in result["messages"] if msg.tool_call_result]
        assert "The weather in Paris is sunny and 32°C" in tool_results

    def test_live_run_multimodal(self):
        generator = CohereChatGenerator(
            model="command-a-vision-07-2025",  # Use a vision model
        )

        image_content = ImageContent.from_file_path("tests/test_files/apple.jpg")

        messages = [
            ChatMessage.from_user(
                content_parts=[
                    "What do you see in this image? Be concise.",
                    image_content,
                ]
            )
        ]

        results = generator.run(messages=messages)

        assert isinstance(results, dict)
        assert "replies" in results
        assert isinstance(results["replies"], list)
        assert len(results["replies"]) == 1
        assert isinstance(results["replies"][0], ChatMessage)
        assert len(results["replies"][0].text) > 0

    def test_reasoning_with_command_a_reasoning_model(self):
        """Test reasoning extraction with Command A Reasoning model."""
        generator = CohereChatGenerator(
            model="command-a-reasoning-111b-2024-10-03",
            generation_kwargs={"thinking": True},  # Enable reasoning
        )

        messages = [
            ChatMessage.from_user("Solve this math problem step by step: What is the area of a circle with radius 7?")
        ]

        result = generator.run(messages=messages)

        assert "replies" in result
        assert len(result["replies"]) == 1

        reply = result["replies"][0]
        assert isinstance(reply, ChatMessage)
        assert reply.role == ChatRole.ASSISTANT

        # Check if reasoning was extracted
        if reply.reasoning:
            assert isinstance(reply.reasoning, ReasoningContent)
            assert len(reply.reasoning.reasoning_text) > 50  # Should have substantial reasoning

            # The reasoning should contain mathematical thinking
            reasoning_lower = reply.reasoning.reasoning_text.lower()
            assert any(word in reasoning_lower for word in ["area", "circle", "radius", "formula", "π", "pi"])

        # Check the main response content
        assert len(reply.text) > 0
        response_lower = reply.text.lower()
        assert any(word in response_lower for word in ["area", "153.94", "154", "square"])

    def test_reasoning_with_mock_response(self):
        """Test reasoning extraction with mocked Cohere response using native API."""
        generator = CohereChatGenerator(
            model="command-a-reasoning-111b-2024-10-03", api_key=Secret.from_token("fake-api-key")
        )

        # Mock the Cohere client response using native API structure
        mock_response = MagicMock()

        # Create mock content items with thinking and text types
        thinking_content = MagicMock()
        thinking_content.type = "thinking"
        thinking_content.thinking = """I need to solve for the area of a circle.
The formula is A = πr²
With radius 7: A = π * 7² = π * 49 ≈ 153.94"""

        text_content = MagicMock()
        text_content.type = "text"
        text_content.text = "The area of a circle with radius 7 is approximately 153.94 square units."

        mock_response.message.content = [thinking_content, text_content]
        mock_response.message.tool_calls = None
        mock_response.message.citations = None
        mock_response.finish_reason = "COMPLETE"
        mock_response.usage = None

        generator.client.chat = MagicMock(return_value=mock_response)

        messages = [ChatMessage.from_user("What is the area of a circle with radius 7?")]
        result = generator.run(messages=messages)

        assert "replies" in result
        assert len(result["replies"]) == 1

        reply = result["replies"][0]
        assert isinstance(reply, ChatMessage)
        assert reply.role == ChatRole.ASSISTANT

        # Check reasoning extraction via native API
        assert reply.reasoning is not None
        assert isinstance(reply.reasoning, ReasoningContent)
        assert "formula is A = πr²" in reply.reasoning.reasoning_text
        assert "π * 49 ≈ 153.94" in reply.reasoning.reasoning_text

        # Check text content
        assert reply.text.strip() == "The area of a circle with radius 7 is approximately 153.94 square units."

    def test_reasoning_with_tool_calls_compatibility(self):
        """Test that reasoning works with tool calls."""
        weather_tool = Tool(
            name="weather",
            description="Get weather for a city",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
            function=weather,
        )

        generator = CohereChatGenerator(
            model="command-a-reasoning-111b-2024-10-03", tools=[weather_tool], api_key=Secret.from_token("fake-api-key")
        )

        # Mock response with both reasoning and tool calls using native API
        mock_response = MagicMock()

        # Create mock content items with thinking type
        thinking_content = MagicMock()
        thinking_content.type = "thinking"
        thinking_content.thinking = (
            "The user is asking about weather in Paris. I should use the weather tool to get accurate information."
        )

        mock_response.message.content = [thinking_content]

        # Mock tool call
        mock_tool_call = MagicMock()
        mock_tool_call.function.name = "weather"
        mock_tool_call.function.arguments = '{"city": "Paris"}'
        mock_tool_call.id = "call_123"
        mock_response.message.tool_calls = [mock_tool_call]
        mock_response.message.tool_plan = "I'll check the weather in Paris for you."
        mock_response.message.citations = None
        mock_response.finish_reason = "TOOL_CALLS"
        mock_response.usage = None

        generator.client.chat = MagicMock(return_value=mock_response)

        messages = [ChatMessage.from_user("What's the weather like in Paris?")]
        result = generator.run(messages=messages)

        assert "replies" in result
        assert len(result["replies"]) == 1

        reply = result["replies"][0]
        assert isinstance(reply, ChatMessage)

        # Check reasoning extraction via native API
        assert reply.reasoning is not None
        assert isinstance(reply.reasoning, ReasoningContent)
        assert "weather tool" in reply.reasoning.reasoning_text

        # Check tool calls are preserved
        assert reply.tool_calls is not None
        assert len(reply.tool_calls) == 1
        assert reply.tool_calls[0].tool_name == "weather"

        # Check tool plan is used as text
        assert "I'll check the weather in Paris" in reply.text

    def test_streaming_reasoning_with_mock_chunks(self):
        """Test that reasoning content is captured during streaming."""
        generator = CohereChatGenerator(
            model="command-a-reasoning-111b-2024-10-03", api_key=Secret.from_token("fake-api-key")
        )

        # Mock streaming chunks with thinking content
        thinking_chunk = MagicMock()
        thinking_chunk.type = "content-delta"
        thinking_chunk.delta.message.content.thinking = "Let me calculate the area step by step. "
        thinking_chunk.delta.message.content.text = None

        thinking_chunk2 = MagicMock()
        thinking_chunk2.type = "content-delta"
        thinking_chunk2.delta.message.content.thinking = "Using formula A = πr²."
        thinking_chunk2.delta.message.content.text = None

        text_chunk = MagicMock()
        text_chunk.type = "content-delta"
        text_chunk.delta.message.content.text = "The area is "
        text_chunk.delta.message.content.thinking = None

        text_chunk2 = MagicMock()
        text_chunk2.type = "content-delta"
        text_chunk2.delta.message.content.text = "78.54 square units."
        text_chunk2.delta.message.content.thinking = None

        end_chunk = MagicMock()
        end_chunk.type = "message-end"
        end_chunk.delta.finish_reason = "COMPLETE"
        end_chunk.delta.usage = None

        mock_stream = iter([thinking_chunk, thinking_chunk2, text_chunk, text_chunk2, end_chunk])

        generator.client.chat_stream = MagicMock(return_value=mock_stream)

        messages = [ChatMessage.from_user("What is the area of a circle with radius 5?")]
        streaming_chunks = []

        def callback(chunk: StreamingChunk):
            streaming_chunks.append(chunk)

        result = generator.run(messages=messages, streaming_callback=callback)

        # Verify streaming chunks include reasoning
        thinking_chunks = [c for c in streaming_chunks if c.reasoning is not None]
        assert len(thinking_chunks) == 2
        assert "step by step" in thinking_chunks[0].reasoning.reasoning_text
        assert "formula" in thinking_chunks[1].reasoning.reasoning_text.lower()

        # Verify final message has reasoning
        assert "replies" in result
        reply = result["replies"][0]
        assert reply.reasoning is not None
        assert "step by step" in reply.reasoning.reasoning_text
        assert "formula" in reply.reasoning.reasoning_text.lower()
        assert reply.text == "The area is 78.54 square units."

    def test_live_run_with_mixed_tools(self):
        """
        Integration test that verifies CohereChatGenerator works with mixed Tool and Toolset.
        This tests that the LLM can correctly invoke tools from both a standalone Tool and a Toolset.
        """
        weather_tool = Tool(
            name="weather",
            description="useful to determine the weather in a given location",
            parameters={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city to get weather for, e.g. Paris, London",
                    }
                },
                "required": ["city"],
            },
            function=weather,
        )

        population_tool = Tool(
            name="population",
            description="useful to determine the population of a given city",
            parameters={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city to get population for, e.g. Paris, Berlin",
                    }
                },
                "required": ["city"],
            },
            function=population,
        )

        # Create a toolset with the population tool
        population_toolset = Toolset([population_tool])

        # Mix standalone tool with toolset
        mixed_tools = [weather_tool, population_toolset]

        initial_messages = [
            ChatMessage.from_user("What's the weather like in Paris and what is the population of Berlin?")
        ]
        component = CohereChatGenerator(model="command-r7b-12-2024", tools=mixed_tools)
        results = component.run(messages=initial_messages)

        assert len(results["replies"]) > 0, "No replies received"

        first_reply = results["replies"][0]
        assert isinstance(first_reply, ChatMessage), "First reply is not a ChatMessage instance"
        assert ChatMessage.is_from(first_reply, ChatRole.ASSISTANT), "First reply is not from the assistant"
        assert first_reply.tool_calls, "First reply has no tool calls"

        tool_calls = first_reply.tool_calls
        assert len(tool_calls) == 2, f"Expected 2 tool calls, got {len(tool_calls)}"

        # Verify we got calls to both weather and population tools
        tool_names = {tc.tool_name for tc in tool_calls}
        assert "weather" in tool_names, "Expected 'weather' tool call"
        assert "population" in tool_names, "Expected 'population' tool call"

        # Verify tool call details
        for tool_call in tool_calls:
            assert tool_call.id, "Tool call does not contain value for 'id' key"
            assert tool_call.tool_name in ["weather", "population"]
            assert "city" in tool_call.arguments
            assert tool_call.arguments["city"] in ["Paris", "Berlin"]

        # Mock the response we'd get from ToolInvoker
        tool_result_messages = []
        for tool_call in tool_calls:
            if tool_call.tool_name == "weather":
                result = "The weather in Paris is sunny and 32°C"
            else:  # population
                result = "The population of Berlin is 2.2 million"
            tool_result_messages.append(ChatMessage.from_tool(tool_result=result, origin=tool_call))

        new_messages = [*initial_messages, first_reply, *tool_result_messages]
        results = component.run(new_messages)

        assert len(results["replies"]) == 1
        final_message = results["replies"][0]
        assert not final_message.tool_calls
        assert len(final_message.text) > 0
        assert "paris" in final_message.text.lower()
        assert "berlin" in final_message.text.lower()
