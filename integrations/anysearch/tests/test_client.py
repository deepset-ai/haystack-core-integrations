# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import httpx
import pytest
from haystack import Pipeline
from haystack.utils import Secret

from haystack_integrations.common.anysearch import AnySearchError, _client
from haystack_integrations.components.websearch.anysearch import AnySearchWebSearch


@pytest.mark.parametrize(
    ("status", "envelope", "error_code"),
    [
        (200, {"code": -1, "error_code": "INVALID", "request_id": "business-id"}, "INVALID"),
        (401, {"code": -1, "error_code": "AUTH"}, "AUTH"),
        (402, {"code": -1, "error_code": "QUOTA_EXHAUSTED"}, "QUOTA_EXHAUSTED"),
        (429, {"code": -1, "error_code": "RATE_LIMITED"}, "RATE_LIMITED"),
        (200, {"code": 0, "data": []}, None),
        (502, None, None),
    ],
)
def test_errors_report_safe_diagnostics(monkeypatch, status, envelope, error_code):
    def request(**kwargs):
        assert kwargs["headers"]["Authorization"] == "Bearer personal-key"
        response = httpx.Response(
            status,
            json=envelope,
            headers={"X-Request-ID": "wire-id"},
            request=httpx.Request("POST", kwargs["url"]),
        )
        response.raise_for_status()
        return response

    monkeypatch.setattr(_client, "request_with_retry", request)
    search = AnySearchWebSearch(api_key=Secret.from_token("personal-key"))
    with pytest.raises(AnySearchError) as caught:
        search.run("test")
    assert caught.value.status_code == status
    assert caught.value.error_code == error_code
    assert caught.value.request_id == ("business-id" if error_code == "INVALID" else "wire-id")
    assert "personal-key" not in str(caught.value)


@pytest.mark.asyncio
async def test_timeout_is_an_error(monkeypatch):
    async def request(**kwargs):
        assert kwargs["attempts"] == 1
        msg = "transport error"
        raise httpx.ReadTimeout(msg)

    monkeypatch.setattr(_client, "async_request_with_retry", request)
    with pytest.raises(AnySearchError, match="ReadTimeout"):
        await AnySearchWebSearch().run_async("test")


def test_secret_and_settings_round_trip(monkeypatch):
    monkeypatch.setenv("ANYSEARCH_API_KEY", "optional-key")
    pipeline = Pipeline()
    pipeline.add_component("search", AnySearchWebSearch(top_k=4, timeout=14, max_retries=2))
    dumped = pipeline.dumps()
    assert "optional-key" not in dumped
    assert "ANYSEARCH_API_KEY" in dumped
    assert Pipeline.loads(dumped).dumps() == dumped

    def request(**kwargs):
        assert kwargs["timeout"] == 14
        assert kwargs["attempts"] == 3
        assert kwargs["headers"]["Authorization"] == "Bearer optional-key"
        assert kwargs["json"] == {"query": "test", "max_results": 4}
        return httpx.Response(200, json={"code": 0, "data": {"results": []}})

    monkeypatch.setattr(_client, "request_with_retry", request)
    result = Pipeline.loads(dumped).run({"search": {"query": "test"}})
    assert result["search"] == {"documents": [], "links": []}


def test_blank_key_omits_auth(monkeypatch):
    monkeypatch.setenv("ANYSEARCH_API_KEY", "  ")

    def request(**kwargs):
        assert "Authorization" not in kwargs["headers"]
        return httpx.Response(200, json={"code": 0, "data": {"results": []}})

    monkeypatch.setattr(_client, "request_with_retry", request)
    AnySearchWebSearch().run("test")
