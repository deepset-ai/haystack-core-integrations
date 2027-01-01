# SPDX-FileCopyrightText: 2025-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import types
from datetime import datetime
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import litellm
import pytest
from haystack.dataclasses import ChatMessage, StreamingChunk
from haystack.tools import Tool
from haystack.utils.auth import Secret
from litellm.types.utils import Usage

from haystack_integrations.components.generators.litellm import LiteLLMChatGenerator


def _make_mock_response(content="Hello!", model="openai/gpt-6.1-terra", tool_calls=None):
    """Build a mock litellm ModelResponse."""
    msg = MagicMock()
    msg.content = content
    msg.role = "assistant"
    msg.tool_calls = tool_calls

    choice = MagicMock()
    choice.message = msg
    choice.index = 0
    choice.finish_reason = "stop"

    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    resp.model = model
    return resp


def _delta(content=None, role=None, tool_calls=None):
    """Build a litellm-like streaming delta with explicit attributes.

    We use SimpleNamespace rather than MagicMock so that unset attributes behave
    like a real litellm delta (absent/None) instead of returning truthy mocks.
    """
    return SimpleNamespace(content=content, role=role, tool_calls=tool_calls)


def _stream_chunk(choices, model="openai/gpt-6.1-terra", usage=None):
    return SimpleNamespace(choices=choices, model=model, usage=usage)


def _stream_choice(delta, finish_reason=None, index=0):
    return SimpleNamespace(delta=delta, finish_reason=finish_reason, index=index)


def _make_mock_stream_chunks(content="Hello!", usage=None):
    """Build mock streaming chunks for a plain text completion."""
    chunks = [_stream_chunk([_stream_choice(_delta(role="assistant", content=None))])]
    for char in content:
        chunks.append(_stream_chunk([_stream_choice(_delta(content=char))]))
    # Final content chunk carrying the finish reason.
    chunks.append(_stream_chunk([_stream_choice(_delta(content=None), finish_reason="stop")]))
    if usage is not None:
        # Providers commonly send a trailing usage-only chunk with empty choices.
        chunks.append(_stream_chunk([], usage=usage))
    return chunks


def _tool_call_chunk_delta(index, call_id=None, name=None, arguments=None):
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(index=index, id=call_id, function=function)


class TestLiteLLMChatGeneratorInit:
    def test_default_init(self):
        gen = LiteLLMChatGenerator()
        assert gen.model == "openai/gpt-6.1-terra"
        assert gen.api_key is None
        assert gen.streaming_callback is None
        assert gen.api_base_url is None
        assert gen.generation_kwargs == {}

    def test_init_with_params(self):
        gen = LiteLLMChatGenerator(
            model="anthropic/claude-sonnet-4-20250514",
            api_key=Secret.from_token("sk-test"),
            api_base_url="https://proxy.local",
            timeout=2.5,
            generation_kwargs={"temperature": 0.5, "max_tokens": 100},
        )
        assert gen.model == "anthropic/claude-sonnet-4-20250514"
        assert gen.api_key.resolve_value() == "sk-test"
        assert gen.api_base_url == "https://proxy.local"
        assert gen.timeout == 2.5
        assert gen.generation_kwargs["temperature"] == 0.5


class TestSerialization:
    def test_to_dict(self):
        gen = LiteLLMChatGenerator(
            model="openai/gpt-6.1-terra",
            timeout=2.5,
            generation_kwargs={"temperature": 0.7},
        )
        d = gen.to_dict()
        assert d["init_parameters"]["model"] == "openai/gpt-6.1-terra"
        assert d["init_parameters"]["timeout"] == 2.5
        assert d["init_parameters"]["generation_kwargs"]["temperature"] == 0.7

    def test_from_dict(self):
        d = {
            "type": "haystack_integrations.components.generators.litellm.chat.chat_generator.LiteLLMChatGenerator",
            "init_parameters": {
                "model": "anthropic/claude-sonnet-4-20250514",
                "api_key": None,
                "streaming_callback": None,
                "api_base_url": None,
                "generation_kwargs": {"max_tokens": 200},
                "tools": None,
            },
        }
        gen = LiteLLMChatGenerator.from_dict(d)
        assert gen.model == "anthropic/claude-sonnet-4-20250514"
        assert gen.generation_kwargs["max_tokens"] == 200


@pytest.mark.unit
class TestRun:
    def test_basic_completion(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        mock_resp = _make_mock_response("The capital is Paris.")

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            messages = [ChatMessage.from_user("What's the capital of France?")]
            result = gen.run(messages=messages)

            assert len(result["replies"]) == 1
            assert result["replies"][0].text == "The capital is Paris."
            fake_litellm.completion.assert_called_once()

    def test_run_with_string_input(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        mock_resp = _make_mock_response("Paris")

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = gen.run("What's the capital of France?")
            call_kwargs = fake_litellm.completion.call_args
            assert call_kwargs.kwargs["messages"] == [{"role": "user", "content": "What's the capital of France?"}]
            assert isinstance(result["replies"], list)
            assert len(result["replies"]) == 1
            assert isinstance(result["replies"][0], ChatMessage)

    def test_drop_params_always_set(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        mock_resp = _make_mock_response()

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            gen.run(messages=[ChatMessage.from_user("hi")])
            call_kwargs = fake_litellm.completion.call_args
            assert call_kwargs.kwargs["drop_params"] is True

    def test_api_key_forwarded(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra", api_key=Secret.from_token("sk-test123"))
        mock_resp = _make_mock_response()

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            gen.run(messages=[ChatMessage.from_user("hi")])
            call_kwargs = fake_litellm.completion.call_args
            assert call_kwargs.kwargs["api_key"] == "sk-test123"

    def test_api_key_omitted_when_none(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        mock_resp = _make_mock_response()

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            gen.run(messages=[ChatMessage.from_user("hi")])
            call_kwargs = fake_litellm.completion.call_args
            assert "api_key" not in call_kwargs.kwargs

    def test_base_url_forwarded(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra", api_base_url="https://proxy.local")
        mock_resp = _make_mock_response()

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            gen.run(messages=[ChatMessage.from_user("hi")])
            call_kwargs = fake_litellm.completion.call_args
            assert call_kwargs.kwargs["api_base"] == "https://proxy.local"

    @pytest.mark.parametrize("timeout", [2.5, None])
    def test_timeout_forwarded_when_set(self, timeout):
        gen = LiteLLMChatGenerator(timeout=timeout)
        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=_make_mock_response())

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            gen.run(messages=[ChatMessage.from_user("hi")])

        kwargs = fake_litellm.completion.call_args.kwargs
        if timeout is None:
            assert "timeout" not in kwargs
        else:
            assert kwargs["timeout"] == timeout

    def test_run_with_generation_kwargs(self):
        gen = LiteLLMChatGenerator(
            model="openai/gpt-6.1-terra", generation_kwargs={"temperature": 0.5, "max_completion_tokens": 100}
        )
        mock_resp = _make_mock_response()

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            gen.run(messages=[ChatMessage.from_user("hi")], generation_kwargs={"temperature": 0.9})
            call_kwargs = fake_litellm.completion.call_args
            assert call_kwargs.kwargs["temperature"] == 0.9
            assert call_kwargs.kwargs["max_completion_tokens"] == 100

    def test_empty_messages_returns_empty(self):
        gen = LiteLLMChatGenerator()
        result = gen.run(messages=[])
        assert result == {"replies": []}

    def test_usage_in_meta(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        mock_resp = _make_mock_response()

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = gen.run(messages=[ChatMessage.from_user("hi")])
            meta = result["replies"][0].meta
            assert meta["usage"]["prompt_tokens"] == 10
            assert meta["usage"]["completion_tokens"] == 5
            assert set(meta["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens"}

    def test_cache_tokens_in_meta(self):
        gen = LiteLLMChatGenerator(model="anthropic/claude-sonnet-4-20250514")
        mock_resp = _make_mock_response(model="anthropic/claude-sonnet-4-20250514")
        mock_resp.usage = Usage(
            prompt_tokens=2010,
            completion_tokens=5,
            total_tokens=2015,
            cache_creation_input_tokens=1200,
            cache_read_input_tokens=800,
        )

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            usage = gen.run(messages=[ChatMessage.from_user("hi")])["replies"][0].meta["usage"]
            assert usage["cache_creation_input_tokens"] == 1200
            assert usage["cache_read_input_tokens"] == 800
            assert usage["prompt_tokens"] == 2010
            # litellm also normalizes cache counts into the OpenAI-style nested breakdown
            assert usage["prompt_tokens_details"]["cached_tokens"] == 800
            assert usage["prompt_tokens_details"]["cache_creation_tokens"] == 1200

    def test_tool_calls_parsed(self):
        tc = MagicMock()
        tc.id = "call_123"
        tc.function.name = "get_weather"
        tc.function.arguments = '{"city": "Paris"}'

        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        mock_resp = _make_mock_response(content="", tool_calls=[tc])

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = gen.run(messages=[ChatMessage.from_user("weather?")])
            reply = result["replies"][0]
            assert reply.tool_calls is not None
            assert len(reply.tool_calls) == 1
            assert reply.tool_calls[0].tool_name == "get_weather"
            assert reply.tool_calls[0].arguments == {"city": "Paris"}

    def test_streaming_content_accumulated(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        chunks = _make_mock_stream_chunks("Hi!", usage=usage)

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=iter(chunks))

        collected = []

        def callback(chunk: StreamingChunk) -> None:
            collected.append(chunk)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = gen.run(messages=[ChatMessage.from_user("hi")], streaming_callback=callback)
            assert len(collected) > 0
            assert len(result["replies"]) == 1

            full_text = "".join(c.content for c in collected)
            assert "Hi!" in full_text

            # finish_reason and usage must survive aggregation, not just the streamed text.
            reply = result["replies"][0]
            assert reply.text == "Hi!"
            assert reply.meta["finish_reason"] == "stop"
            assert reply.meta["usage"]["prompt_tokens"] == 10
            assert reply.meta["usage"]["total_tokens"] == 15

            # Every chunk records when it arrived, including the trailing usage-only one.
            assert all(datetime.fromisoformat(c.meta["received_at"]) for c in collected)
            assert reply.meta["completion_start_time"] == collected[0].meta["received_at"]

    def test_streaming_tool_calls_reconstructed(self):
        # Tool call arguments stream across multiple chunks and must be reassembled.
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        chunks = [
            _stream_chunk([_stream_choice(_delta(role="assistant", content=None))]),
            _stream_chunk(
                [
                    _stream_choice(
                        _delta(tool_calls=[_tool_call_chunk_delta(index=0, call_id="call_1", name="get_weather")])
                    )
                ]
            ),
            _stream_chunk(
                [_stream_choice(_delta(tool_calls=[_tool_call_chunk_delta(index=0, arguments='{"city": ')]))]
            ),
            _stream_chunk([_stream_choice(_delta(tool_calls=[_tool_call_chunk_delta(index=0, arguments='"Paris"}')]))]),
            _stream_chunk([_stream_choice(_delta(content=None), finish_reason="tool_calls")]),
        ]

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=iter(chunks))

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = gen.run(messages=[ChatMessage.from_user("weather in Paris?")], streaming_callback=lambda _c: None)
            reply = result["replies"][0]
            assert reply.tool_calls is not None
            assert len(reply.tool_calls) == 1
            assert reply.tool_calls[0].id == "call_1"
            assert reply.tool_calls[0].tool_name == "get_weather"
            assert reply.tool_calls[0].arguments == {"city": "Paris"}
            assert reply.meta["finish_reason"] == "tool_calls"

    def test_generation_kwargs_runtime_overrides_init(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra", generation_kwargs={"temperature": 0.5})
        mock_resp = _make_mock_response()
        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            gen.run(messages=[ChatMessage.from_user("hi")], generation_kwargs={"temperature": 0.9})
            call_kwargs = fake_litellm.completion.call_args
            assert call_kwargs.kwargs["temperature"] == 0.9

    def test_none_content_in_response(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        mock_resp = _make_mock_response(content=None)
        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = gen.run(messages=[ChatMessage.from_user("hi")])
            # None content yields no text block (matching the OpenAI generator), not an empty string.
            assert result["replies"][0].text is None

    def test_malformed_tool_call_arguments_skipped(self):
        tc = MagicMock()
        tc.id = "call_bad"
        tc.function.name = "get_weather"
        tc.function.arguments = "{not valid json"

        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        mock_resp = _make_mock_response(content=None, tool_calls=[tc])

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = gen.run(messages=[ChatMessage.from_user("weather?")])
            # A tool call with unparseable arguments is dropped rather than passed through.
            assert not result["replies"][0].tool_calls

    def test_tools_sent_to_litellm(self):
        def weather(city: str) -> str:
            """Get weather."""
            return f"Sunny in {city}"

        tool = Tool(
            function=weather,
            name="weather",
            description="Get weather",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        )
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra", tools=[tool])
        mock_resp = _make_mock_response()

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = MagicMock(return_value=mock_resp)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            gen.run(messages=[ChatMessage.from_user("weather in Paris?")])
            call_kwargs = fake_litellm.completion.call_args
            assert call_kwargs.kwargs["tools"] is not None
            assert len(call_kwargs.kwargs["tools"]) == 1
            assert call_kwargs.kwargs["tools"][0]["function"]["name"] == "weather"

    def test_empty_tools_overrides_init_tools(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra", tools=[_weather_tool()])
        # an empty list must disable tools for this call, not fall back to the init tools
        kwargs = gen._build_litellm_kwargs(
            messages=[ChatMessage.from_user("weather in Paris?")],
            streaming_callback=None,
            generation_kwargs=None,
            tools=[],
        )

        assert kwargs["tools"] is None
        assert "reasoning_effort" not in kwargs

    @pytest.mark.parametrize(
        ("model", "generation_kwargs", "expected_effort", "expected_allowed"),
        [
            ("openai/gpt-6.1-terra", None, "none", ["reasoning_effort"]),
            ("gpt-6.1-terra", None, "none", ["reasoning_effort"]),
            ("openai/gpt-6.1-terra", {"reasoning_effort": "low"}, "low", ["reasoning_effort"]),
            ("openai/gpt-6.1-terra", {"allowed_openai_params": ["foo"]}, "none", ["foo", "reasoning_effort"]),
            ("anthropic/claude-sonnet-4-20250514", None, None, None),
        ],
    )
    def test_reasoning_effort_with_tools(self, model, generation_kwargs, expected_effort, expected_allowed):
        gen = LiteLLMChatGenerator(model=model, tools=[_weather_tool()])
        kwargs = gen._build_litellm_kwargs(
            messages=[ChatMessage.from_user("weather in Paris?")],
            streaming_callback=None,
            generation_kwargs=generation_kwargs,
            tools=None,
        )

        assert kwargs.get("reasoning_effort") == expected_effort
        assert kwargs.get("allowed_openai_params") == expected_allowed

    def test_reasoning_effort_reaches_openai_request(self):
        gen = LiteLLMChatGenerator(api_key=Secret.from_token("test-key"), tools=[_weather_tool()])
        kwargs = gen._build_litellm_kwargs(
            messages=[ChatMessage.from_user("weather in Paris?")],
            streaming_callback=None,
            generation_kwargs=None,
            tools=None,
        )

        with mock.patch("openai.resources.chat.completions.Completions.with_raw_response") as raw:
            raw.create.side_effect = RuntimeError("stop before the network call")
            with pytest.raises(Exception, match="stop before the network call"):
                litellm.completion(**kwargs)

        assert raw.create.call_args.kwargs["reasoning_effort"] == "none"
        assert raw.create.call_args.kwargs["tools"]


class TestSerializationRoundTrip:
    def test_round_trip_basic(self):
        gen = LiteLLMChatGenerator(
            model="anthropic/claude-sonnet-4-20250514",
            api_base_url="https://proxy.local",
            timeout=2.5,
            generation_kwargs={"temperature": 0.8, "max_tokens": 200},
        )
        restored = LiteLLMChatGenerator.from_dict(gen.to_dict())
        assert restored.model == gen.model
        assert restored.api_base_url == gen.api_base_url
        assert restored.timeout == 2.5
        assert restored.generation_kwargs == gen.generation_kwargs

    def test_round_trip_with_secret(self):
        gen = LiteLLMChatGenerator(
            model="openai/gpt-6.1-terra",
            api_key=Secret.from_env_var("MY_TEST_KEY"),
        )
        d = gen.to_dict()
        assert d["init_parameters"]["api_key"]["type"] == "env_var"
        restored = LiteLLMChatGenerator.from_dict(d)
        assert restored.api_key is not None


@pytest.mark.unit
class TestAsync:
    @pytest.mark.asyncio
    async def test_run_async_basic(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        mock_resp = _make_mock_response("async reply")

        fake_litellm = types.ModuleType("litellm")

        async def _acompletion(**_kwargs):
            return mock_resp

        fake_litellm.acompletion = _acompletion

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = await gen.run_async(messages=[ChatMessage.from_user("hi")])
            assert len(result["replies"]) == 1
            assert result["replies"][0].text == "async reply"

    @pytest.mark.asyncio
    async def test_run_async_with_string_input(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        mock_resp = _make_mock_response("Paris")

        fake_litellm = types.ModuleType("litellm")
        captured_kwargs = {}

        async def _acompletion(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_resp

        fake_litellm.acompletion = _acompletion

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = await gen.run_async("What's the capital of France?")
            assert captured_kwargs["messages"] == [{"role": "user", "content": "What's the capital of France?"}]
            assert isinstance(result["replies"], list)
            assert len(result["replies"]) == 1
            assert isinstance(result["replies"][0], ChatMessage)

    @pytest.mark.asyncio
    async def test_run_async_with_generation_kwargs(self):
        gen = LiteLLMChatGenerator(
            model="openai/gpt-6.1-terra", generation_kwargs={"temperature": 0.5, "max_completion_tokens": 100}
        )
        mock_resp = _make_mock_response()

        fake_litellm = types.ModuleType("litellm")
        captured_kwargs = {}

        async def _acompletion(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_resp

        fake_litellm.acompletion = _acompletion

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            await gen.run_async(messages=[ChatMessage.from_user("hi")], generation_kwargs={"temperature": 0.9})
            assert captured_kwargs["temperature"] == 0.9
            assert captured_kwargs["max_completion_tokens"] == 100

    @pytest.mark.asyncio
    async def test_run_async_empty_messages(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        result = await gen.run_async(messages=[])
        assert result == {"replies": []}

    @pytest.mark.asyncio
    async def test_run_async_streaming(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra")
        usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        chunks = _make_mock_stream_chunks("Hi!", usage=usage)

        async def _aiter():
            for chunk in chunks:
                yield chunk

        fake_litellm = types.ModuleType("litellm")

        async def _acompletion(**_kwargs):
            return _aiter()

        fake_litellm.acompletion = _acompletion

        collected = []

        async def callback(chunk: StreamingChunk) -> None:
            collected.append(chunk)

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = await gen.run_async(messages=[ChatMessage.from_user("hi")], streaming_callback=callback)
            assert len(collected) > 0
            reply = result["replies"][0]
            assert reply.text == "Hi!"
            assert reply.meta["finish_reason"] == "stop"
            assert reply.meta["usage"]["total_tokens"] == 15
            assert reply.meta["completion_start_time"] == collected[0].meta["received_at"]


def _weather_tool():
    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        return f"Sunny in {city}"

    return Tool(
        function=get_weather,
        name="get_weather",
        description="Get the current weather for a given city.",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    )


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
class TestLiveIntegration:
    def test_live_completion(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra", generation_kwargs={"max_completion_tokens": 512})
        result = gen.run(messages=[ChatMessage.from_user("Reply with the single word: OK")])
        assert len(result["replies"]) == 1
        assert result["replies"][0].text
        assert result["replies"][0].meta["usage"]["total_tokens"] > 0

    def test_live_streaming(self):
        collected = []

        def callback(chunk: StreamingChunk) -> None:
            collected.append(chunk)

        gen = LiteLLMChatGenerator(
            model="openai/gpt-6.1-terra",
            streaming_callback=callback,
            # Ask OpenAI to emit a trailing usage-only chunk so the no-choices branch is exercised.
            generation_kwargs={"max_completion_tokens": 512, "stream_options": {"include_usage": True}},
        )
        result = gen.run(messages=[ChatMessage.from_user("Count from 1 to 5, comma-separated.")])

        assert len(collected) > 1  # genuinely streamed in multiple chunks
        reply = result["replies"][0]
        assert reply.text.strip()
        assert reply.meta["finish_reason"] == "stop"
        assert reply.meta["usage"]["total_tokens"] > 0

    def test_live_tool_call(self):
        gen = LiteLLMChatGenerator(model="openai/gpt-6.1-terra", tools=[_weather_tool()])
        result = gen.run(messages=[ChatMessage.from_user("What's the weather in Paris? Use the get_weather tool.")])
        reply = result["replies"][0]
        assert reply.tool_calls, "expected the model to request a tool call"
        assert reply.tool_calls[0].tool_name == "get_weather"
        assert reply.tool_calls[0].arguments.get("city")
        assert reply.meta["finish_reason"] == "tool_calls"

    def test_live_streaming_tool_call(self):
        collected = []

        def callback(chunk: StreamingChunk) -> None:
            collected.append(chunk)

        gen = LiteLLMChatGenerator(
            model="openai/gpt-6.1-terra",
            tools=[_weather_tool()],
            streaming_callback=callback,
        )
        result = gen.run(messages=[ChatMessage.from_user("What's the weather in Paris? Use the get_weather tool.")])

        assert len(collected) > 0
        reply = result["replies"][0]
        # The streamed tool-call deltas must be reassembled into a single parsed ToolCall.
        assert reply.tool_calls, "expected the streamed response to contain a tool call"
        assert reply.tool_calls[0].tool_name == "get_weather"
        assert reply.tool_calls[0].arguments.get("city")
        assert reply.meta["finish_reason"] == "tool_calls"
