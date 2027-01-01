# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
import os

import httpx
import pytest
from haystack import Document
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.utils import Secret

from haystack_integrations.components.websearch.parallel import ParallelWebFetch
from haystack_integrations.components.websearch.parallel.parallel_webfetch import PARALLEL_EXTRACT_URL

SAMPLE_ERRORS = [
    {
        "url": "https://failed.example.com",
        "error_type": "fetch_error",
        "http_status_code": 500,
        "content": "The page could not be fetched.",
    }
]
SAMPLE_RESPONSE = {
    "extract_id": "extract_abc123",
    "results": [
        {
            "url": "https://example.com",
            "title": "Example Title",
            "publish_date": "2026-01-01",
            "excerpts": ["First excerpt.", "Second excerpt."],
        },
        {
            "url": "https://redirect.example.com",
            "title": "Redirected page",
            "excerpts": [],
            "full_content": "# Full page",
            "final_url": "https://example.org/page",
        },
    ],
    "errors": SAMPLE_ERRORS,
    "session_id": "session_xyz",
}


def _make_transport(captured: list[httpx.Request], response: dict | None = None, status_code: int = 200):
    payload = response if response is not None else SAMPLE_RESPONSE

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(status_code=status_code, json=payload)

    return httpx.MockTransport(handler)


def _component_with_transport(
    captured: list[httpx.Request],
    response: dict | None = None,
    status_code: int = 200,
) -> ParallelWebFetch:
    component = ParallelWebFetch(api_key=Secret.from_token("test-api-key"))
    transport = _make_transport(captured, response, status_code)
    component._client = httpx.Client(transport=transport)
    return component


class TestParallelWebFetch:
    def test_init_default(self, monkeypatch):
        monkeypatch.setenv("PARALLEL_API_KEY", "test-api-key")
        component = ParallelWebFetch()

        assert component.api_key == Secret.from_env_var("PARALLEL_API_KEY")
        assert component.timeout == 30.0

    def test_to_dict_round_trip(self, monkeypatch):
        monkeypatch.setenv("PARALLEL_API_KEY", "test-api-key")
        component = ParallelWebFetch(timeout=10.0)

        data = component_to_dict(component, name="webfetch")
        deserialized = component_from_dict(ParallelWebFetch, data, name="webfetch")

        assert deserialized.timeout == 10.0

    def test_declares_output_sockets(self):
        sockets = ParallelWebFetch(api_key=Secret.from_token("test-api-key")).__haystack_output__

        assert sockets.get("documents") is not None
        assert sockets.get("session_id").type is str
        assert sockets.get("errors") is not None

    def test_run_sends_options_and_returns_documents_and_errors(self):
        captured: list[httpx.Request] = []
        component = _component_with_transport(captured)

        result = component.run(
            urls=["https://example.com", "https://failed.example.com"],
            objective="Find current information",
            search_queries=["current facts", "recent updates"],
            session_id="search-session",
        )

        assert len(captured) == 1
        request = captured[0]
        assert str(request.url) == PARALLEL_EXTRACT_URL
        assert request.headers["x-api-key"] == "test-api-key"
        assert request.headers["x-parallel-integration"].startswith("haystack/")
        assert json.loads(request.content) == {
            "urls": ["https://example.com", "https://failed.example.com"],
            "objective": "Find current information",
            "search_queries": ["current facts", "recent updates"],
            "session_id": "search-session",
        }

        documents = result["documents"]
        assert len(documents) == 2
        assert isinstance(documents[0], Document)
        assert documents[0].content == "First excerpt. ... Second excerpt."
        assert documents[0].meta == {
            "url": "https://example.com",
            "title": "Example Title",
            "excerpts": ["First excerpt.", "Second excerpt."],
            "publish_date": "2026-01-01",
        }
        assert documents[1].content == "# Full page"
        assert documents[1].meta["url"] == "https://redirect.example.com"
        assert documents[1].meta["final_url"] == "https://example.org/page"
        assert result["session_id"] == "session_xyz"
        assert result["errors"] == SAMPLE_ERRORS
        component.close()

    def test_run_omits_unspecified_options(self):
        captured: list[httpx.Request] = []
        component = _component_with_transport(captured, response={**SAMPLE_RESPONSE, "errors": []})

        component.run(urls=["https://example.com"])

        assert json.loads(captured[0].content) == {"urls": ["https://example.com"]}
        assert component._client is not None
        component.close()

    def test_run_raises_on_http_error(self):
        captured: list[httpx.Request] = []
        component = _component_with_transport(captured, response={"error": "unauthorized"}, status_code=401)

        with pytest.raises(httpx.HTTPStatusError):
            component.run(urls=["https://example.com"])

        component.close()

    @pytest.mark.asyncio
    async def test_run_async_sends_options_and_preserves_partial_errors(self):
        captured: list[httpx.Request] = []
        component = ParallelWebFetch(api_key=Secret.from_token("test-api-key"))
        component._async_client = httpx.AsyncClient(transport=_make_transport(captured))

        result = await component.run_async(
            urls=["https://example.com", "https://failed.example.com"],
            objective="Find current information",
            search_queries=["current facts"],
            session_id="search-session",
        )

        assert len(captured) == 1
        assert str(captured[0].url) == PARALLEL_EXTRACT_URL
        assert json.loads(captured[0].content)["session_id"] == "search-session"
        assert len(result["documents"]) == 2
        assert result["session_id"] == "session_xyz"
        assert result["errors"] == SAMPLE_ERRORS

        await component.close_async()
        component.close()

    @pytest.mark.asyncio
    async def test_run_async_raises_on_http_error(self):
        captured: list[httpx.Request] = []
        component = ParallelWebFetch(api_key=Secret.from_token("test-api-key"))
        component._async_client = httpx.AsyncClient(
            transport=_make_transport(captured, response={"error": "unauthorized"}, status_code=401)
        )

        with pytest.raises(httpx.HTTPStatusError):
            await component.run_async(urls=["https://example.com"])

        await component.close_async()


@pytest.mark.skipif(
    not os.environ.get("PARALLEL_API_KEY"),
    reason="Export PARALLEL_API_KEY to run integration tests.",
)
@pytest.mark.integration
class TestParallelWebFetchInference:
    def test_live_run(self):
        component = ParallelWebFetch()
        result = component.run(urls=["https://example.com"], objective="Describe this page")

        assert len(result["documents"]) == 1
        assert result["documents"][0].content
        assert result["session_id"]
        assert result["errors"] == []
        component.close()
