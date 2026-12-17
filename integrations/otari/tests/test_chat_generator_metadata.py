# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
from haystack.utils.auth import Secret

from haystack_integrations.components.generators.otari import OtariChatGenerator

ROUTE = {"request_id": "req-42", "provider": "openai", "model": "backup", "attempt_count": 2, "fallback": True}
COST = {"cost_usd": "0.001234", "tool_cost_usd": "0.000000", "pricing_source": "defaults"}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("mode", ["standard", "structured", "finish_usage", "separate_usage"])
async def test_response_metadata(use_async, mode):
    def respond(request):
        assert request.headers["Otari-Conversation-Id"] == "run-42"
        assert request.headers["Otari-Tags"] == "team=docs"
        assert request.headers["Otari-Region"] == "eu"
        assert not {"otari_tags", "conversation_id"} & json.loads(request.content).keys()
        headers = {
            "Otari-Provider": "openai",
            "Otari-Model": "backup",
            "Otari-Attempt-Count": "2",
            "Otari-Fallback": "true",
            "Otari-Request-ID": "req-42",
            "Otari-Unknown": "hidden",
            "Set-Cookie": "hidden",
        }
        base = {"id": "chatcmpl-1", "model": "alias", "created": 1}
        usage = {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3, **COST}
        message = {"role": "assistant", "content": '{"answer":"ok"}'}
        if json.loads(request.content).get("stream"):
            chunks = [
                {"choices": [{"index": 0, "delta": message, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ]
            if mode == "separate_usage":
                chunks.append({"choices": []})
            chunks[-1]["usage"] = usage
            events = "".join(
                f"data: {json.dumps({**base, 'object': 'chat.completion.chunk', **chunk})}\n\n" for chunk in chunks
            )
            headers["content-type"] = "text/event-stream"
            return httpx.Response(200, headers=headers, text=events + "data: [DONE]\n\n")
        choice = {"message": message, "index": 0, "finish_reason": "stop"}
        return httpx.Response(
            200, headers=headers, json={**base, "object": "chat.completion", "choices": [choice], "usage": usage}
        )

    generator = OtariChatGenerator(
        api_key=Secret.from_token("test"), model="alias", http_client_kwargs={"transport": httpx.MockTransport(respond)}
    )
    chunks = []

    async def callback(chunk):
        chunks.append(chunk)

    streaming = mode in ("finish_usage", "separate_usage")
    kwargs = {"response_format": {"type": "json_object"}} if mode == "structured" else {}
    kwargs["extra_headers"] = {"Otari-Region": "eu"}
    params = {"conversation_id": "run-42", "otari_tags": {"team": "docs"}, "generation_kwargs": kwargs}
    if use_async:
        result = await generator.run_async("hi", streaming_callback=callback if streaming else None, **params)
    else:
        result = generator.run("hi", streaming_callback=chunks.append if streaming else None, **params)

    reply = result["replies"][0]
    assert reply.meta["otari"] == {**ROUTE, **COST}
    assert reply.meta["usage"]["total_tokens"] == 3
    assert reply.meta["model"] == "alias"
    assert "hidden" not in str(reply.meta)
    if streaming:
        assert chunks[0].meta["otari"] == ROUTE
        assert chunks[-1].meta["otari"] == COST
        assert all("hidden" not in str(chunk.meta) for chunk in chunks)
