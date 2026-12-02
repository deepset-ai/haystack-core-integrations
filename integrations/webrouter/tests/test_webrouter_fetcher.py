# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from unittest.mock import AsyncMock, patch

import pytest
from haystack import Document
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.utils import Secret
from web_router import ConfigurationError, ExtractedDocument, ExtractFailure, ExtractResponse, WebRouterError

from haystack_integrations.components.fetchers.webrouter import WebRouterFetcher

MODULE = "haystack_integrations.components.fetchers.webrouter.webrouter_fetcher"


@pytest.fixture
def extract_response():
    return ExtractResponse(
        provider="firecrawl",
        documents=[
            ExtractedDocument(
                url="https://haystack.deepset.ai",
                title="Haystack",
                content="# Haystack",
                published_date="2026-01-01",
            ),
            ExtractedDocument(url="https://example.com", content="Example Domain"),
        ],
        failures=[ExtractFailure(url="https://example.com/missing", error="HTTP 404")],
    )


class TestInitializationAndSerialization:
    def test_init_default(self):
        fetcher = WebRouterFetcher()
        assert fetcher.provider is None
        assert fetcher.content_format == "markdown"
        assert fetcher.extract_params is None
        assert fetcher._router is None
        assert fetcher._async_router is None

    def test_to_dict_from_dict_round_trip(self, monkeypatch):
        monkeypatch.setenv("HAYSTACK_PROVIDER_KEY", "synthetic-explicit")
        fetcher = WebRouterFetcher(
            provider="firecrawl",
            content_format="text",
            extract_params={"timeout": 30},
            provider_keys={"firecrawl": Secret.from_env_var("HAYSTACK_PROVIDER_KEY")},
        )
        data = json.loads(json.dumps(component_to_dict(fetcher, "fetcher")))
        assert "synthetic-explicit" not in json.dumps(data)
        assert data == {
            "type": f"{MODULE}.WebRouterFetcher",
            "init_parameters": {
                "provider": "firecrawl",
                "content_format": "text",
                "extract_params": {"timeout": 30},
                "provider_keys": {"firecrawl": Secret.from_env_var("HAYSTACK_PROVIDER_KEY").to_dict()},
            },
        }
        restored = component_from_dict(WebRouterFetcher, data, "fetcher")
        assert restored.provider == "firecrawl"
        assert restored.content_format == "text"
        assert restored.extract_params == {"timeout": 30}
        assert restored.provider_keys["firecrawl"].resolve_value() == "synthetic-explicit"
        assert component_to_dict(restored, "component") == data
        assert component_from_dict(WebRouterFetcher, data, "component").provider_keys["firecrawl"].resolve_value()


class TestComponentLifecycle:
    @patch(f"{MODULE}.WebRouter")
    def test_sync_lifecycle(self, mock_router_cls):
        fetcher = WebRouterFetcher(provider="exa", provider_keys={"exa": Secret.from_token("synthetic-explicit")})
        router = mock_router_cls.return_value

        fetcher.warm_up()
        fetcher.warm_up()
        mock_router_cls.assert_called_once_with(
            "exa", use_environment=False, provider_config={"exa": {"api_key": "synthetic-explicit"}}
        )

        fetcher.close()
        router.close.assert_called_once_with()
        assert fetcher._router is None

    @patch(f"{MODULE}.AsyncWebRouter")
    @pytest.mark.asyncio
    async def test_async_lifecycle(self, mock_router_cls):
        fetcher = WebRouterFetcher(provider="exa", provider_keys={"exa": Secret.from_token("synthetic-explicit")})
        router = mock_router_cls.return_value
        router.aclose = AsyncMock()

        await fetcher.warm_up_async()
        await fetcher.warm_up_async()
        mock_router_cls.assert_called_once_with(
            "exa", use_environment=False, provider_config={"exa": {"api_key": "synthetic-explicit"}}
        )

        await fetcher.close_async()
        router.aclose.assert_awaited_once_with()
        assert fetcher._async_router is None

    @pytest.mark.asyncio
    async def test_close_is_safe_without_warm_up(self):
        fetcher = WebRouterFetcher()
        fetcher.close()
        await fetcher.close_async()


class TestRun:
    @patch(f"{MODULE}.WebRouter")
    def test_run_returns_documents_and_failures(self, mock_router_cls, extract_response, caplog):
        mock_router_cls.return_value.extract.return_value = extract_response

        with caplog.at_level(logging.WARNING):
            result = WebRouterFetcher().run(urls=["https://haystack.deepset.ai", "https://example.com"])

        assert result["documents"] == [
            Document(
                content="# Haystack",
                meta={
                    "url": "https://haystack.deepset.ai",
                    "title": "Haystack",
                    "provider": "firecrawl",
                    "published_date": "2026-01-01",
                },
            ),
            Document(
                content="Example Domain", meta={"url": "https://example.com", "title": "", "provider": "firecrawl"}
            ),
        ]
        assert result["meta"] == {
            "provider": "firecrawl",
            "failures": [{"url": "https://example.com/missing", "error": "HTTP 404"}],
        }
        assert "https://example.com/missing" in caplog.text

    @pytest.mark.parametrize(
        ("init_kwargs", "run_params", "expected"),
        [
            ({}, None, {"format": "markdown", "data_apis": False}),
            (
                {"content_format": "text", "extract_params": {"timeout": 30}},
                None,
                {"timeout": 30, "format": "text", "data_apis": False},
            ),
            (
                {"extract_params": {"timeout": 30}},
                {"format": "html"},
                {"format": "html", "data_apis": False},
            ),
        ],
    )
    @patch(f"{MODULE}.WebRouter")
    def test_run_passes_extract_params(self, mock_router_cls, init_kwargs, run_params, expected, extract_response):
        extract = mock_router_cls.return_value.extract
        extract.return_value = extract_response

        WebRouterFetcher(**init_kwargs).run(urls=["https://haystack.deepset.ai"], extract_params=run_params)

        extract.assert_called_once_with(["https://haystack.deepset.ai"], **expected)

    @patch(f"{MODULE}.WebRouter")
    def test_run_without_urls_makes_no_call(self, mock_router_cls):
        result = WebRouterFetcher().run(urls=[])
        assert result == {"documents": [], "meta": {"provider": None, "failures": []}}
        mock_router_cls.assert_not_called()

    @patch(f"{MODULE}.WebRouter")
    def test_run_propagates_errors(self, mock_router_cls):
        mock_router_cls.return_value.extract.side_effect = WebRouterError("nothing came back")
        with pytest.raises(WebRouterError, match="nothing came back"):
            WebRouterFetcher().run(urls=["https://example.com"])

    @patch(f"{MODULE}.AsyncWebRouter")
    @pytest.mark.asyncio
    async def test_run_async(self, mock_router_cls, extract_response):
        extract = AsyncMock(return_value=extract_response)
        mock_router_cls.return_value.extract = extract

        result = await WebRouterFetcher().run_async(urls=["https://haystack.deepset.ai"])

        extract.assert_awaited_once_with(["https://haystack.deepset.ai"], format="markdown", data_apis=False)
        assert len(result["documents"]) == 2
        assert result["meta"]["provider"] == "firecrawl"

    @pytest.mark.asyncio
    async def test_run_async_without_urls(self):
        result = await WebRouterFetcher().run_async(urls=[])
        assert result["documents"] == []

    @patch(f"{MODULE}.WebRouter")
    def test_configuration_error_points_to_provider_keys(self, mock_router_cls):
        error = ConfigurationError("SDK configuration detail")
        mock_router_cls.return_value.extract.side_effect = error
        with pytest.raises(ConfigurationError, match="provider_keys") as caught:
            WebRouterFetcher(provider="tavily").run(urls=["https://example.com"])
        assert caught.value.__cause__ is error

    @patch(f"{MODULE}.AsyncWebRouter")
    @pytest.mark.asyncio
    async def test_async_configuration_error_points_to_provider_keys(self, mock_router_cls):
        error = ConfigurationError("SDK configuration detail")
        mock_router_cls.return_value.extract = AsyncMock(side_effect=error)
        with pytest.raises(ConfigurationError, match="provider_keys") as caught:
            await WebRouterFetcher(provider="tavily").run_async(urls=["https://example.com"])
        assert caught.value.__cause__ is error


class TestCredentials:
    def test_secret_is_resolved_only_during_warm_up(self, monkeypatch):
        monkeypatch.delenv("HAYSTACK_EXA_KEY", raising=False)
        component = WebRouterFetcher(provider="exa", provider_keys={"exa": Secret.from_env_var("HAYSTACK_EXA_KEY")})
        assert component._router is None
        with pytest.raises(ValueError, match="HAYSTACK_EXA_KEY"):
            component.warm_up()


@pytest.mark.integration
class TestWebRouterFetcherIntegration:
    def test_run(self):
        result = WebRouterFetcher().run(urls=["https://docs.python.org/3/library/asyncio.html"])
        assert len(result["documents"]) == 1
        assert "asyncio" in result["documents"][0].content
        assert result["meta"]["failures"] == []

    @pytest.mark.asyncio
    async def test_run_async_with_a_failing_url(self):
        fetcher = WebRouterFetcher()
        result = await fetcher.run_async(
            urls=["https://docs.python.org/3/library/asyncio.html", "https://docs.python.org/3/no-such-page.html"]
        )
        await fetcher.close_async()
        assert len(result["documents"]) == 1
        assert [failure["url"] for failure in result["meta"]["failures"]] == [
            "https://docs.python.org/3/no-such-page.html"
        ]
