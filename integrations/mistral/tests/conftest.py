# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice as ChoiceChunk
from openai.types.chat.chat_completion_chunk import ChoiceDelta


@pytest.fixture(autouse=True)
def allow_deserialization_of_test_modules(monkeypatch):
    """
    haystack-ai >= 3.0 refuses to deserialize classes and callables from modules outside its
    trusted-module allowlist. Tools and callbacks defined in the test modules live outside that
    allowlist, so trust them explicitly; haystack-ai 2.x ignores this environment variable.
    """
    monkeypatch.setenv("HAYSTACK_DESERIALIZATION_ALLOWLIST", "tests,test_*")


@pytest.fixture
def make_chunk():
    """Return a builder for stream chunks that skips validation, so a list `content` stays a list."""

    def _make_chunk(content, role=None, finish_reason=None, tool_calls=None):
        delta = ChoiceDelta.model_construct(role=role, content=content, tool_calls=tool_calls)
        choice = ChoiceChunk.model_construct(index=0, delta=delta, finish_reason=finish_reason, logprobs=None)
        return ChatCompletionChunk.model_construct(
            id="1", object="chat.completion.chunk", created=0, model="mistral-large-latest", choices=[choice]
        )

    return _make_chunk
