# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from haystack import Document, Pipeline
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.utils import Secret

from haystack_integrations.components.websearch.otari import OtariWebSearch

MODULE = "haystack_integrations.components.websearch.otari.websearch"
ITEMS = [
    {"title": "First", "url": "https://example.com/1", "snippet": "x" * 2000},
    {"title": "", "url": "https://example.com/2", "snippet": "two"},
    {"title": "Third", "url": "https://example.com/3", "snippet": "three"},
]


@pytest.mark.parametrize("use_async", [False, True])
def test_run(use_async):
    websearch = OtariWebSearch(
        top_k=2,
        api_key=Secret.from_token("secret"),
        api_base_url="https://gateway.example/api/v1/",
        user="id",
        end_user_budget_id="budget",
        timeout=10,
        max_retries=2,
    )
    response = httpx.Response(200, json={"results": ITEMS})
    if use_async:
        with patch(f"{MODULE}.async_request_with_retry", new=AsyncMock(return_value=response)) as request:
            result = asyncio.run(websearch.run_async(query="otari"))
    else:
        with patch(f"{MODULE}.request_with_retry", return_value=response) as request:
            result = websearch.run(query="otari")

    assert result == {
        "documents": [
            Document(content="x" * 2000, meta={"title": "First", "url": "https://example.com/1"}),
            Document(content="two", meta={"title": "", "url": "https://example.com/2"}),
        ],
        "links": ["https://example.com/1", "https://example.com/2"],
    }
    request.assert_called_once_with(
        method="POST",
        url="https://gateway.example/api/v1/search",
        headers={"Authorization": "Bearer secret", "Otari-End-User-Budget": "budget"},
        json={"query": "otari", "max_results": 2, "user": "id"},
        timeout=10,
        attempts=3,
        follow_redirects=False,
    )


def test_invalid_response():
    with patch(f"{MODULE}.request_with_retry", return_value=httpx.Response(200, json={"error": "x"})):
        with pytest.raises(RuntimeError, match="Invalid Otari search response"):
            OtariWebSearch(api_key=Secret.from_token("secret")).run(query="otari")


def test_serialization_in_pipeline(monkeypatch):
    monkeypatch.setenv("CUSTOM_KEY", "secret")
    websearch = OtariWebSearch(
        top_k=3,
        api_key=Secret.from_env_var("CUSTOM_KEY"),
        api_base_url="https://gateway.example/api/v1",
        user="id",
        end_user_budget_id="budget",
        timeout=10,
        max_retries=2,
    )
    data = component_to_dict(websearch, "websearch")
    assert data == {
        "type": f"{MODULE}.OtariWebSearch",
        "init_parameters": {
            "top_k": 3,
            "api_key": {"type": "env_var", "env_vars": ["CUSTOM_KEY"], "strict": True},
            "api_base_url": "https://gateway.example/api/v1",
            "user": "id",
            "end_user_budget_id": "budget",
            "timeout": 10,
            "max_retries": 2,
        },
    }
    assert component_to_dict(component_from_dict(OtariWebSearch, data, "websearch"), "websearch") == data
    pipeline = Pipeline()
    pipeline.add_component("websearch", websearch)
    restored = Pipeline.loads(pipeline.dumps()).get_component("websearch")
    assert restored.api_key.resolve_value() == "secret"
