# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from haystack import Document, Pipeline
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.utils import Secret
from web_router import ConfigurationError, SearchResponse, SearchResult, WebRouterError

from haystack_integrations.components.fetchers.webrouter import WebRouterFetcher
from haystack_integrations.components.websearch.webrouter import WebRouterWebSearch

MODULE = "haystack_integrations.components.websearch.webrouter.webrouter_websearch"


@pytest.fixture
def search_response():
    return SearchResponse(
        provider="tavily",
        query="haystack",
        results=[
            SearchResult(
                url="https://haystack.deepset.ai",
                title="Haystack",
                description="Short snippet",
                content="Full page text",
                score=0.9,
                published_date="2026-01-01",
            ),
            SearchResult(url="https://example.com", title="Example", description="Only a snippet"),
        ],
    )


class TestInitializationAndSerialization:
    def test_init_default(self):
        ws = WebRouterWebSearch()
        assert ws.top_k == 10
        assert ws.provider is None
        assert ws.search_params is None
        assert ws._router is None
        assert ws._async_router is None

    def test_to_dict_from_dict_round_trip(self):
        ws = WebRouterWebSearch(top_k=3, provider="exa", search_params={"include_domains": ["python.org"]})
        data = component_to_dict(ws, "websearch")
        assert data == {
            "type": f"{MODULE}.WebRouterWebSearch",
            "init_parameters": {
                "top_k": 3,
                "provider": "exa",
                "search_params": {"include_domains": ["python.org"]},
                "provider_keys": None,
            },
        }
        restored = component_from_dict(WebRouterWebSearch, data, "websearch")
        assert restored.top_k == 3
        assert restored.provider == "exa"
        assert restored.search_params == {"include_domains": ["python.org"]}


class TestComponentLifecycle:
    @patch(f"{MODULE}.WebRouter")
    def test_sync_lifecycle(self, mock_router_cls):
        ws = WebRouterWebSearch(provider="exa")
        router = mock_router_cls.return_value

        ws.warm_up()
        ws.warm_up()
        mock_router_cls.assert_called_once_with("exa", use_environment=False, provider_config={})
        assert ws._router is router

        ws.close()
        router.close.assert_called_once_with()
        assert ws._router is None

    @patch(f"{MODULE}.AsyncWebRouter")
    @pytest.mark.asyncio
    async def test_async_lifecycle(self, mock_router_cls):
        ws = WebRouterWebSearch()
        router = mock_router_cls.return_value
        router.aclose = AsyncMock()

        await ws.warm_up_async()
        await ws.warm_up_async()
        mock_router_cls.assert_called_once_with("auto", use_environment=False, provider_config={})

        await ws.close_async()
        router.aclose.assert_awaited_once_with()
        assert ws._async_router is None

    @pytest.mark.asyncio
    async def test_close_is_safe_without_warm_up(self):
        ws = WebRouterWebSearch()
        ws.close()
        await ws.close_async()


class TestRun:
    @patch(f"{MODULE}.WebRouter")
    def test_run_returns_documents_and_links(self, mock_router_cls, search_response):
        mock_router_cls.return_value.search.return_value = search_response

        result = WebRouterWebSearch().run(query="haystack")

        assert result["links"] == ["https://haystack.deepset.ai", "https://example.com"]
        assert result["documents"] == [
            Document(
                content="Full page text",
                meta={
                    "title": "Haystack",
                    "url": "https://haystack.deepset.ai",
                    "provider": "tavily",
                    "published_date": "2026-01-01",
                },
                score=0.9,
            ),
            Document(
                content="Only a snippet",
                meta={"title": "Example", "url": "https://example.com", "provider": "tavily"},
            ),
        ]

    @pytest.mark.parametrize(
        ("init_kwargs", "run_params", "expected"),
        [
            ({}, None, {"max_results": 10, "data_apis": False}),
            ({"top_k": None}, None, {"data_apis": False}),
            (
                {"top_k": 5, "search_params": {"recency": "week"}},
                None,
                {"recency": "week", "max_results": 5, "data_apis": False},
            ),
            (
                {"top_k": 5, "search_params": {"recency": "week"}},
                {"max_results": 2, "include_domains": ["python.org"]},
                {"max_results": 2, "include_domains": ["python.org"], "data_apis": False},
            ),
        ],
    )
    @patch(f"{MODULE}.WebRouter")
    def test_run_passes_search_params(self, mock_router_cls, init_kwargs, run_params, expected, search_response):
        search = mock_router_cls.return_value.search
        search.return_value = search_response

        WebRouterWebSearch(**init_kwargs).run(query="haystack", search_params=run_params)

        search.assert_called_once_with("haystack", **expected)

    @patch(f"{MODULE}.WebRouter")
    def test_run_propagates_errors(self, mock_router_cls):
        mock_router_cls.return_value.search.side_effect = WebRouterError("no provider")
        with pytest.raises(WebRouterError, match="no provider"):
            WebRouterWebSearch().run(query="haystack")

    @patch(f"{MODULE}.AsyncWebRouter")
    @pytest.mark.asyncio
    async def test_run_async(self, mock_router_cls, search_response):
        search = AsyncMock(return_value=search_response)
        mock_router_cls.return_value.search = search

        result = await WebRouterWebSearch(top_k=2).run_async(query="haystack")

        search.assert_awaited_once_with("haystack", max_results=2, data_apis=False)
        assert len(result["documents"]) == 2
        assert result["links"][0] == "https://haystack.deepset.ai"


class TestCredentials:
    def test_secret_mapping_round_trip(self, monkeypatch):
        monkeypatch.setenv("HAYSTACK_EXA_KEY", "synthetic-explicit")
        original = WebRouterWebSearch(provider="exa", provider_keys={"exa": Secret.from_env_var("HAYSTACK_EXA_KEY")})
        data = json.loads(json.dumps(component_to_dict(original, "component")))
        assert "synthetic-explicit" not in json.dumps(data)
        restored = component_from_dict(WebRouterWebSearch, data, "component")
        assert restored.provider_keys["exa"].resolve_value() == "synthetic-explicit"
        assert component_to_dict(restored, "component") == data
        # Reusing serialized pipeline data must not mutate nested Secret dictionaries.
        assert component_from_dict(WebRouterWebSearch, data, "component").provider_keys["exa"].resolve_value()

    def test_secret_is_resolved_only_during_warm_up(self, monkeypatch):
        monkeypatch.delenv("HAYSTACK_EXA_KEY", raising=False)
        component = WebRouterWebSearch(provider="exa", provider_keys={"exa": Secret.from_env_var("HAYSTACK_EXA_KEY")})
        assert component._router is None
        with pytest.raises(ValueError, match="HAYSTACK_EXA_KEY"):
            component.warm_up()

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.asyncio
    async def test_environment_key_is_not_an_auto_member(self, monkeypatch, tmp_path, asynchronous):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("EXA_API_KEY", "synthetic-ambient")
        component = WebRouterWebSearch()
        try:
            if asynchronous:
                await component.warm_up_async()
                router = component._async_router
            else:
                component.warm_up()
                router = component._router
            assert "exa" not in router.get_provider().members
        finally:
            component.close()
            await component.close_async()

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("explicit", [False, True])
    @pytest.mark.asyncio
    async def test_selected_provider_credentials(self, monkeypatch, tmp_path, asynchronous, explicit):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("EXA_API_KEY", "synthetic-ambient")
        requests = []

        def respond(request):
            requests.append(request)
            assert request.headers["x-api-key"] == "synthetic-explicit"
            assert "synthetic-ambient" not in str(request.headers) + request.content.decode()
            return httpx.Response(
                200, json={"results": [{"url": "https://example.com", "title": "Example", "text": "Example"}]}
            )

        transport = httpx.MockTransport(respond)
        monkeypatch.setattr(
            httpx.HTTPTransport, "handle_request", lambda _self, request: transport.handle_request(request)
        )

        async def handle_async(_self, request):
            return await transport.handle_async_request(request)

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async)
        component = WebRouterWebSearch(
            provider="exa",
            provider_keys={"exa": Secret.from_token("synthetic-explicit")} if explicit else None,
        )
        try:
            if explicit:
                result = (
                    await component.run_async(query="example")
                    if asynchronous
                    else await asyncio.to_thread(component.run, query="example")
                )
                assert result["documents"][0].content == "Example"
                assert len(requests) == 1
            else:
                with pytest.raises(ConfigurationError):
                    if asynchronous:
                        await component.run_async(query="example")
                    else:
                        await asyncio.to_thread(component.run, query="example")
                assert requests == []
        finally:
            component.close()
            await component.close_async()


@pytest.mark.integration
class TestWebRouterWebSearchIntegration:
    def test_run(self):
        result = WebRouterWebSearch(top_k=3).run(query="What is Haystack by deepset?")
        assert result["documents"]
        assert all(doc.meta["url"] and doc.meta["provider"] for doc in result["documents"])
        assert result["links"]

    @pytest.mark.asyncio
    async def test_run_async(self):
        ws = WebRouterWebSearch(top_k=3)
        result = await ws.run_async(query="What is Haystack by deepset?")
        await ws.close_async()
        assert result["documents"]

    def test_search_and_fetch_pipeline(self):
        pipeline = Pipeline()
        pipeline.add_component("search", WebRouterWebSearch(top_k=2, search_params={"include_domains": ["python.org"]}))
        pipeline.add_component("fetcher", WebRouterFetcher())
        pipeline.connect("search.links", "fetcher.urls")

        result = pipeline.run({"search": {"query": "python asyncio documentation"}})

        assert result["fetcher"]["documents"]
        assert all(doc.content for doc in result["fetcher"]["documents"])
