# SPDX-FileCopyrightText: 2024-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import httpx
import openai
import pytest
import requests

from haystack_integrations.utils.nvidia import DEFAULT_API_URL, NimBackend

from .provider_outage import get_outage_reason

DEGRADED_BODY = {
    "status": 400,
    "title": "Bad Request",
    "detail": "Function id 'x': DEGRADED function cannot be invoked",
}


def _embed_error(requests_mock, monkeypatch, **response) -> BaseException:
    monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
    requests_mock.post(f"{DEFAULT_API_URL}/embeddings", **response)
    backend = NimBackend(model_type="embedding", api_url=DEFAULT_API_URL, client="NvidiaTextEmbedder")
    with pytest.raises((ValueError, requests.RequestException)) as exc_info:
        backend.embed(["text"])
    return exc_info.value


def _openai_error(status_code: int, body: dict) -> openai.APIStatusError:
    response = httpx.Response(status_code, json=body, request=httpx.Request("POST", DEFAULT_API_URL))
    return openai.APIStatusError("error", response=response, body=body)


@pytest.mark.parametrize(
    "response, reason",
    [
        ({"status_code": 400, "json": DEGRADED_BODY}, "DEGRADED function cannot be invoked"),
        ({"status_code": 503}, "server error 503"),
        ({"exc": requests.ReadTimeout}, "request timed out"),
        ({"status_code": 400, "json": {"detail": "invalid input"}}, None),
        ({"status_code": 403}, None),
        ({"status_code": 410}, None),
    ],
)
def test_outage_reason_nim_backend(requests_mock, monkeypatch, response, reason):
    assert get_outage_reason(_embed_error(requests_mock, monkeypatch, **response)) == reason


@pytest.mark.parametrize(
    "error, reason",
    [
        (_openai_error(400, DEGRADED_BODY), "DEGRADED function cannot be invoked"),
        (_openai_error(502, {}), "server error 502"),
        (openai.APITimeoutError(httpx.Request("POST", DEFAULT_API_URL)), "request timed out"),
        (_openai_error(401, {}), None),
        (_openai_error(404, {}), None),
        (AssertionError("wrong answer"), None),
    ],
)
def test_outage_reason_openai_client(error, reason):
    assert get_outage_reason(error) == reason
