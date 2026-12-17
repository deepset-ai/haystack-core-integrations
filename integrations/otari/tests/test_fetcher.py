# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from haystack import Document
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.utils import Secret

from haystack_integrations.components.fetchers.otari import OtariFetcher

MODULE = "haystack_integrations.components.fetchers.otari.fetcher"
PAGE = {"title": "Page", "final_url": "https://example.com/final", "text": "longer", "truncated": False}


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def request_mock(request):
    helper, mock = ("async_request_with_retry", AsyncMock()) if request.param else ("request_with_retry", Mock())
    with patch(f"{MODULE}.{helper}", mock):
        yield mock


def run(fetcher, request_mock, urls):
    if isinstance(request_mock, AsyncMock):
        return asyncio.run(fetcher.run_async(urls=urls))
    return fetcher.run(urls=urls)


def test_run_returns_documents_and_failures(request_mock, caplog):
    fetcher = OtariFetcher(
        max_chars=4,
        api_key=Secret.from_token("secret"),
        api_base_url="https://gateway.example/api/v1/",
        user="id",
        end_user_budget_id="budget",
        timeout=10,
        max_retries=2,
    )
    request_mock.side_effect = [httpx.ReadTimeout("private"), httpx.Response(200, json=PAGE)]
    result = run(fetcher, request_mock, ["https://slow.example", "https://example.com"])

    assert result == {
        "documents": [
            Document(content="long", meta={"title": "Page", "url": "https://example.com/final", "truncated": True})
        ],
        "meta": {"failures": [{"url": "https://slow.example", "error": "Otari fetch request failed (ReadTimeout)."}]},
    }
    assert "Could not fetch https://slow.example" in caplog.text
    request_mock.assert_called_with(
        method="POST",
        url="https://gateway.example/api/v1/fetch",
        headers={"Authorization": "Bearer secret", "Otari-End-User-Budget": "budget"},
        json={"url": "https://example.com", "max_chars": 4, "user": "id"},
        timeout=10,
        attempts=3,
        follow_redirects=False,
    )


def test_run_raises_if_no_page_was_fetched(request_mock, monkeypatch):
    fetcher = OtariFetcher(api_key=Secret.from_env_var("CUSTOM_KEY"))
    assert run(fetcher, request_mock, []) == {"documents": [], "meta": {"failures": []}}
    with pytest.raises(ValueError, match="CUSTOM_KEY"):
        run(fetcher, request_mock, ["https://example.com/1", "https://example.com/2"])
    monkeypatch.setenv("CUSTOM_KEY", "secret")
    request_mock.side_effect = [httpx.Response(200, json={"error": "x"}), httpx.ReadTimeout("private")]
    with pytest.raises(RuntimeError, match="Invalid Otari fetch response"):
        run(fetcher, request_mock, ["https://example.com/1", "https://example.com/2"])


def test_serialization(monkeypatch):
    monkeypatch.setenv("CUSTOM_KEY", "secret")
    fetcher = OtariFetcher(
        max_chars=100,
        api_key=Secret.from_env_var("CUSTOM_KEY"),
        api_base_url="https://gateway.example/api/v1",
        user="id",
        end_user_budget_id="budget",
        timeout=10,
        max_retries=2,
    )
    data = component_to_dict(fetcher, "fetcher")
    assert data == {
        "type": f"{MODULE}.OtariFetcher",
        "init_parameters": {
            "max_chars": 100,
            "api_key": {"type": "env_var", "env_vars": ["CUSTOM_KEY"], "strict": True},
            "api_base_url": "https://gateway.example/api/v1",
            "user": "id",
            "end_user_budget_id": "budget",
            "timeout": 10,
            "max_retries": 2,
        },
    }
    assert component_to_dict(component_from_dict(OtariFetcher, data, "fetcher"), "fetcher") == data
