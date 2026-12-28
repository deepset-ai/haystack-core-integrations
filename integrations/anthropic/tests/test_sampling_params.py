# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import inspect

import anthropic
from haystack.utils import Secret

from haystack_integrations.components.generators.anthropic import AnthropicChatGenerator

SAMPLING = {"temperature": 0.3, "top_p": 0.9, "top_k": 20}


def _bind_to_sdk(create, kwargs):
    # A mock accepts any keyword, so bind the recorded call to the installed SDK's real signature.
    inspect.signature(create).bind(None, **kwargs)


def test_sampling_params_are_sent_in_extra_body(chat_messages, mock_chat_completion):
    component = AnthropicChatGenerator(
        api_key=Secret.from_token("test-api-key"), generation_kwargs={"max_tokens": 10, **SAMPLING}
    )
    component.run(chat_messages)

    kwargs = mock_chat_completion.call_args.kwargs
    assert kwargs["extra_body"] == SAMPLING
    assert not set(SAMPLING) & set(kwargs)
    _bind_to_sdk(anthropic.resources.messages.Messages.create, kwargs)


def test_sampling_params_passed_at_runtime(chat_messages, mock_chat_completion):
    component = AnthropicChatGenerator(api_key=Secret.from_token("test-api-key"))
    component.run(chat_messages, generation_kwargs={"temperature": 0.0})

    kwargs = mock_chat_completion.call_args.kwargs
    assert kwargs["extra_body"] == {"temperature": 0.0}
    _bind_to_sdk(anthropic.resources.messages.Messages.create, kwargs)


def test_no_extra_body_without_sampling_params(chat_messages, mock_chat_completion):
    component = AnthropicChatGenerator(api_key=Secret.from_token("test-api-key"))
    component.run(chat_messages)

    assert "extra_body" not in mock_chat_completion.call_args.kwargs


async def test_sampling_params_are_sent_in_extra_body_async(chat_messages, mock_anthropic_completion_async):
    component = AnthropicChatGenerator(
        api_key=Secret.from_token("test-api-key"), generation_kwargs={"max_tokens": 10, **SAMPLING}
    )
    await component.run_async(chat_messages)

    kwargs = mock_anthropic_completion_async.call_args.kwargs
    assert kwargs["extra_body"] == SAMPLING
    assert not set(SAMPLING) & set(kwargs)
    _bind_to_sdk(anthropic.resources.messages.AsyncMessages.create, kwargs)
