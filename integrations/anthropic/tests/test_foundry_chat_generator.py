import os
from unittest.mock import AsyncMock, patch

import anthropic
import pytest
from haystack.components.generators.utils import print_streaming_chunk
from haystack.dataclasses import ChatMessage, ChatRole
from haystack.utils import Secret

from haystack_integrations.components.generators.anthropic import AnthropicFoundryChatGenerator


class TestUnit:
    def test_supported_models(self):
        assert isinstance(AnthropicFoundryChatGenerator.SUPPORTED_MODELS, list)
        assert len(AnthropicFoundryChatGenerator.SUPPORTED_MODELS) > 0
        assert all(isinstance(m, str) for m in AnthropicFoundryChatGenerator.SUPPORTED_MODELS)
        # No old claude-3 models
        assert not any("claude-3" in m for m in AnthropicFoundryChatGenerator.SUPPORTED_MODELS)

    def test_tools_strict_marks_every_tool_strict(self, monkeypatch, tools):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
        component = AnthropicFoundryChatGenerator(resource="my-resource", tools=tools, tools_strict=True)

        *_, anthropic_tools = component._prepare_request_params([ChatMessage.from_user("hi")])

        assert [tool["strict"] for tool in anthropic_tools] == [True] * len(tools)

    def test_init_with_api_key_and_resource(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
        component = AnthropicFoundryChatGenerator(resource="my-resource")
        assert component.resource == "my-resource"
        assert component.endpoint is None
        assert component.model == "claude-sonnet-5-5"
        assert component.streaming_callback is None
        assert not component.generation_kwargs
        assert component.ignore_tools_thinking_messages
        assert component.timeout is None
        assert component.max_retries is None
        assert component.azure_ad_token_provider is None
        # Clients are not created until warm_up
        assert component.client is None
        assert component.async_client is None

    def test_init_with_endpoint(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
        component = AnthropicFoundryChatGenerator(endpoint="https://my-resource.openai.azure.com/anthropic")
        assert component.resource is None
        assert component.endpoint == "https://my-resource.openai.azure.com/anthropic"

    def test_init_resource_from_env(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "env-resource")
        component = AnthropicFoundryChatGenerator()
        assert component.resource == "env-resource"

    def test_init_with_azure_ad_token_provider_no_api_key(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        token_provider = lambda: "my-token"  # noqa: E731
        component = AnthropicFoundryChatGenerator(
            resource="my-resource",
            azure_ad_token_provider=token_provider,
        )
        assert component.azure_ad_token_provider is token_provider

    def test_init_no_auth_raises(self):
        with pytest.raises(ValueError, match="Please provide an API key or an azure_ad_token_provider"):
            AnthropicFoundryChatGenerator(api_key=None, resource="my-resource")

    def test_init_missing_resource_and_endpoint_raises(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_RESOURCE", raising=False)
        with pytest.raises(ValueError, match="Either 'resource' or 'endpoint' must be provided"):
            AnthropicFoundryChatGenerator()

    def test_to_dict_default(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
        component = AnthropicFoundryChatGenerator(resource="my-resource")
        data = component.to_dict()
        assert data == {
            "type": (
                "haystack_integrations.components.generators."
                "anthropic.chat.foundry_chat_generator.AnthropicFoundryChatGenerator"
            ),
            "init_parameters": {
                "api_key": {"env_vars": ["ANTHROPIC_FOUNDRY_API_KEY"], "strict": True, "type": "env_var"},
                "resource": "my-resource",
                "endpoint": None,
                "model": "claude-sonnet-5-5",
                "streaming_callback": None,
                "generation_kwargs": {},
                "ignore_tools_thinking_messages": True,
                "tools": None,
                "anthropic_server_tools": None,
                "timeout": None,
                "max_retries": None,
                "azure_ad_token_provider": None,
                "tools_strict": False,
            },
        }

    def test_to_dict_with_parameters(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
        component = AnthropicFoundryChatGenerator(
            resource="my-resource",
            model="claude-opus-4-6",
            streaming_callback=print_streaming_chunk,
            generation_kwargs={"max_tokens": 10, "some_test_param": "test-params"},
            ignore_tools_thinking_messages=False,
            anthropic_server_tools=[{"type": "web_search_20250305", "name": "web_search"}],
            timeout=10.0,
            max_retries=1,
        )
        data = component.to_dict()
        assert data == {
            "type": (
                "haystack_integrations.components.generators."
                "anthropic.chat.foundry_chat_generator.AnthropicFoundryChatGenerator"
            ),
            "init_parameters": {
                "api_key": {"env_vars": ["ANTHROPIC_FOUNDRY_API_KEY"], "strict": True, "type": "env_var"},
                "resource": "my-resource",
                "endpoint": None,
                "model": "claude-opus-4-6",
                "streaming_callback": "haystack.components.generators.utils.print_streaming_chunk",
                "generation_kwargs": {"max_tokens": 10, "some_test_param": "test-params"},
                "ignore_tools_thinking_messages": False,
                "tools": None,
                "anthropic_server_tools": [{"type": "web_search_20250305", "name": "web_search"}],
                "timeout": 10.0,
                "max_retries": 1,
                "azure_ad_token_provider": None,
                "tools_strict": False,
            },
        }

    def test_from_dict(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
        data = {
            "type": (
                "haystack_integrations.components.generators."
                "anthropic.chat.foundry_chat_generator.AnthropicFoundryChatGenerator"
            ),
            "init_parameters": {
                "api_key": {"env_vars": ["ANTHROPIC_FOUNDRY_API_KEY"], "strict": True, "type": "env_var"},
                "resource": "my-resource",
                "endpoint": None,
                "model": "claude-sonnet-4-5",
                "streaming_callback": "haystack.components.generators.utils.print_streaming_chunk",
                "generation_kwargs": {"max_tokens": 10, "some_test_param": "test-params"},
                "ignore_tools_thinking_messages": True,
                "tools": None,
                "anthropic_server_tools": None,
                "timeout": None,
                "max_retries": None,
                "azure_ad_token_provider": None,
            },
        }
        component = AnthropicFoundryChatGenerator.from_dict(data)
        assert component.model == "claude-sonnet-4-5"
        assert component.resource == "my-resource"
        assert component.endpoint is None
        assert component.streaming_callback is print_streaming_chunk
        assert component.generation_kwargs == {"max_tokens": 10, "some_test_param": "test-params"}
        assert component.ignore_tools_thinking_messages is True
        assert component.timeout is None
        assert component.max_retries is None
        assert component.azure_ad_token_provider is None
        assert component.anthropic_server_tools is None

    def test_to_dict_from_dict_roundtrip(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
        original = AnthropicFoundryChatGenerator(
            resource="my-resource",
            model="claude-sonnet-4-6",
            streaming_callback=print_streaming_chunk,
            generation_kwargs={"max_tokens": 500},
            timeout=15.0,
            max_retries=2,
        )
        restored = AnthropicFoundryChatGenerator.from_dict(original.to_dict())
        assert restored.model == original.model
        assert restored.resource == original.resource
        assert restored.streaming_callback is original.streaming_callback
        assert restored.generation_kwargs == original.generation_kwargs
        assert restored.timeout == original.timeout
        assert restored.max_retries == original.max_retries

    def test_run_triggers_warm_up(self, chat_messages, mock_chat_completion, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
        component = AnthropicFoundryChatGenerator(resource="my-resource")
        assert component.client is None
        response = component.run(chat_messages)
        assert component.client is not None
        assert component.async_client is None
        assert isinstance(response, dict)
        assert "replies" in response
        assert isinstance(response["replies"], list)
        assert len(response["replies"]) == 1
        assert all(isinstance(reply, ChatMessage) for reply in response["replies"])

    def test_run_with_params(self, chat_messages, mock_chat_completion, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
        component = AnthropicFoundryChatGenerator(
            resource="my-resource",
            generation_kwargs={"max_tokens": 10, "temperature": 0.5},
        )
        response = component.run(chat_messages)

        _, kwargs = mock_chat_completion.call_args
        assert kwargs["max_tokens"] == 10
        assert kwargs["extra_body"] == {"temperature": 0.5}

        assert isinstance(response, dict)
        assert "replies" in response
        assert all(isinstance(reply, ChatMessage) for reply in response["replies"])

    async def test_run_async_triggers_warm_up(self, mock_anthropic_completion_async, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
        component = AnthropicFoundryChatGenerator(resource="my-resource")
        assert component.async_client is None
        response = await component.run_async([ChatMessage.from_user("hi")])
        assert component.async_client is not None
        assert component.client is None
        assert "replies" in response


class TestComponentLifecycle:
    def test_key_resolved_at_warm_up_not_init(self, monkeypatch):
        monkeypatch.delenv("MISSING_ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        component = AnthropicFoundryChatGenerator(
            api_key=Secret.from_env_var("MISSING_ANTHROPIC_FOUNDRY_API_KEY"), resource="my-resource"
        )

        with pytest.raises(ValueError, match="MISSING_ANTHROPIC_FOUNDRY_API_KEY"):
            component.warm_up()

    @patch("haystack_integrations.components.generators.anthropic.chat.foundry_chat_generator.AnthropicFoundry")
    def test_sync_lifecycle(self, mock_client_cls):
        component = AnthropicFoundryChatGenerator(api_key=Secret.from_token("test-key"), resource="my-resource")
        client = mock_client_cls.return_value

        component.warm_up()
        assert component.client is client
        assert component.async_client is None
        component.close()
        client.close.assert_called_once_with()
        assert component.client is None
        component.warm_up()
        assert mock_client_cls.call_count == 2

    @patch("haystack_integrations.components.generators.anthropic.chat.foundry_chat_generator.AsyncAnthropicFoundry")
    async def test_async_lifecycle(self, mock_client_cls):
        component = AnthropicFoundryChatGenerator(api_key=Secret.from_token("test-key"), resource="my-resource")
        client = mock_client_cls.return_value
        client.close = AsyncMock()

        await component.warm_up_async()
        assert component.async_client is client
        assert component.client is None
        await component.close_async()
        client.close.assert_awaited_once_with()
        assert component.async_client is None
        await component.warm_up_async()
        assert mock_client_cls.call_count == 2

    @patch("haystack_integrations.components.generators.anthropic.chat.foundry_chat_generator.AnthropicFoundry")
    def test_warm_up_is_idempotent(self, mock_client_cls):
        component = AnthropicFoundryChatGenerator(
            api_key=Secret.from_token("test-key"), resource="my-resource", timeout=10.0, max_retries=1
        )
        component.warm_up()
        component.warm_up()
        mock_client_cls.assert_called_once_with(api_key="test-key", resource="my-resource", timeout=10.0, max_retries=1)

    @patch("haystack_integrations.components.generators.anthropic.chat.foundry_chat_generator.AsyncAnthropicFoundry")
    async def test_warm_up_async_is_idempotent(self, mock_client_cls):
        component = AnthropicFoundryChatGenerator(api_key=Secret.from_token("test-key"), resource="my-resource")
        await component.warm_up_async()
        await component.warm_up_async()
        mock_client_cls.assert_called_once_with(api_key="test-key", resource="my-resource")


@pytest.mark.integration
@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_FOUNDRY_API_KEY") or not os.environ.get("ANTHROPIC_FOUNDRY_RESOURCE"),
    reason="Set ANTHROPIC_FOUNDRY_API_KEY and ANTHROPIC_FOUNDRY_RESOURCE env variables to run this test.",
)
class TestIntegration:
    def test_live_run_wrong_model(self, chat_messages):
        component = AnthropicFoundryChatGenerator(
            model="something-obviously-wrong",
            resource=os.environ.get("ANTHROPIC_FOUNDRY_RESOURCE"),
        )
        with pytest.raises(anthropic.NotFoundError):
            component.run(chat_messages)

    def test_live_run(self, chat_messages):
        client = AnthropicFoundryChatGenerator(
            resource=os.environ.get("ANTHROPIC_FOUNDRY_RESOURCE"), model="claude-sonnet-5-5"
        )
        response = client.run(chat_messages)

        assert "replies" in response
        replies = response["replies"]
        assert isinstance(replies, list)
        assert len(replies) > 0

        first_reply = replies[0]
        assert isinstance(first_reply, ChatMessage)
        assert first_reply.text
        assert ChatMessage.is_from(first_reply, ChatRole.ASSISTANT)
        assert "paris" in first_reply.text.lower()
        assert first_reply.meta

    async def test_live_run_async(self):
        component = AnthropicFoundryChatGenerator(
            resource=os.environ.get("ANTHROPIC_FOUNDRY_RESOURCE"),
            model="claude-sonnet-5-5",
        )
        results = await component.run_async(messages=[ChatMessage.from_user("What's the capital of France?")])
        assert len(results["replies"]) == 1
        message: ChatMessage = results["replies"][0]
        assert "Paris" in message.text
        assert message.meta["finish_reason"] == "end_turn"
