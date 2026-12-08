# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
from unittest.mock import AsyncMock, patch

import pytest
from haystack import Document
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.dataclasses import GeneratedAnswer
from haystack.utils import Secret
from web_router import AnswerResponse, Citation, ConfigurationError, NoAnswerProviderError, WebRouterError

from haystack_integrations.components.websearch.webrouter import WebRouterAnswer

MODULE = "haystack_integrations.components.websearch.webrouter.webrouter_answer"


@pytest.fixture
def answer_response():
    return AnswerResponse(
        provider="perplexity",
        query="haystack",
        answer="Haystack is an open-source framework for building LLM applications [1].",
        citations=[
            Citation(url="https://haystack.deepset.ai", title="Haystack", snippet="Open-source AI framework"),
            Citation(url="https://example.com", field="[1]"),
        ],
        request_id="req-1",
    )


def _no_answer_provider_error():
    return NoAnswerProviderError("auto", available=["perplexity"], configured=[], env_vars=["PERPLEXITY_API_KEY"])


class TestInitializationAndSerialization:
    def test_init_default(self):
        answerer = WebRouterAnswer()
        assert answerer.provider is None
        assert answerer.answer_params is None
        assert answerer.provider_keys is None
        assert answerer._router is None
        assert answerer._async_router is None

    def test_to_dict_from_dict_round_trip(self, monkeypatch):
        monkeypatch.setenv("HAYSTACK_PROVIDER_KEY", "synthetic-explicit")
        answerer = WebRouterAnswer(
            provider="perplexity",
            answer_params={"recency": "week"},
            provider_keys={"perplexity": Secret.from_env_var("HAYSTACK_PROVIDER_KEY")},
        )
        data = json.loads(json.dumps(component_to_dict(answerer, "answer")))
        assert "synthetic-explicit" not in json.dumps(data)
        assert data == {
            "type": f"{MODULE}.WebRouterAnswer",
            "init_parameters": {
                "provider": "perplexity",
                "answer_params": {"recency": "week"},
                "provider_keys": {"perplexity": Secret.from_env_var("HAYSTACK_PROVIDER_KEY").to_dict()},
            },
        }
        restored = component_from_dict(WebRouterAnswer, data, "answer")
        assert restored.provider == "perplexity"
        assert restored.answer_params == {"recency": "week"}
        assert restored.provider_keys["perplexity"].resolve_value() == "synthetic-explicit"
        assert component_to_dict(restored, "component") == data


class TestComponentLifecycle:
    @patch(f"{MODULE}.WebRouter")
    def test_sync_lifecycle(self, mock_router_cls):
        answerer = WebRouterAnswer(provider="exa", provider_keys={"exa": Secret.from_token("synthetic-explicit")})
        router = mock_router_cls.return_value

        answerer.warm_up()
        answerer.warm_up()
        mock_router_cls.assert_called_once_with(
            "exa", use_environment=False, provider_config={"exa": {"api_key": "synthetic-explicit"}}
        )
        assert answerer._router is router

        answerer.close()
        router.close.assert_called_once_with()
        assert answerer._router is None

    @patch(f"{MODULE}.AsyncWebRouter")
    @pytest.mark.asyncio
    async def test_async_lifecycle(self, mock_router_cls):
        answerer = WebRouterAnswer(provider_keys={"exa": Secret.from_token("synthetic-explicit")})
        router = mock_router_cls.return_value
        router.aclose = AsyncMock()

        await answerer.warm_up_async()
        await answerer.warm_up_async()
        mock_router_cls.assert_called_once_with(
            "auto", use_environment=False, provider_config={"exa": {"api_key": "synthetic-explicit"}}
        )

        await answerer.close_async()
        router.aclose.assert_awaited_once_with()
        assert answerer._async_router is None

    @pytest.mark.asyncio
    async def test_close_is_safe_without_warm_up(self):
        answerer = WebRouterAnswer()
        answerer.close()
        await answerer.close_async()


class TestRun:
    @patch(f"{MODULE}.WebRouter")
    def test_run_returns_generated_answer(self, mock_router_cls, answer_response):
        mock_router_cls.return_value.answer.return_value = answer_response

        result = WebRouterAnswer().run(query="haystack")

        assert result == {
            "answers": [
                GeneratedAnswer(
                    data="Haystack is an open-source framework for building LLM applications [1].",
                    query="haystack",
                    documents=[
                        Document(
                            content="Open-source AI framework",
                            meta={
                                "url": "https://haystack.deepset.ai",
                                "title": "Haystack",
                                "provider": "perplexity",
                                "source_index": 1,
                                "referenced": True,
                            },
                        ),
                        Document(
                            content=None,
                            meta={
                                "url": "https://example.com",
                                "title": "",
                                "provider": "perplexity",
                                "source_index": 2,
                                "referenced": True,
                                "field": "[1]",
                            },
                        ),
                    ],
                    meta={"provider": "perplexity", "outcome": "complete", "request_id": "req-1"},
                )
            ]
        }

    @patch(f"{MODULE}.WebRouter")
    def test_run_returns_empty_answer_as_empty_string(self, mock_router_cls):
        mock_router_cls.return_value.answer.return_value = AnswerResponse(provider="exa", query="q", answer="")

        result = WebRouterAnswer().run(query="q")

        assert result == {
            "answers": [
                GeneratedAnswer(data="", query="q", documents=[], meta={"provider": "exa", "outcome": "complete"})
            ]
        }

    @pytest.mark.parametrize(
        ("init_params", "run_params", "expected"),
        [
            (None, None, {}),
            ({"recency": "week"}, None, {"recency": "week"}),
            ({"recency": "week"}, {"include_domains": ["python.org"]}, {"include_domains": ["python.org"]}),
        ],
    )
    @patch(f"{MODULE}.WebRouter")
    def test_run_passes_answer_params(self, mock_router_cls, init_params, run_params, expected, answer_response):
        answer = mock_router_cls.return_value.answer
        answer.return_value = answer_response

        WebRouterAnswer(answer_params=init_params).run(query="haystack", answer_params=run_params)

        answer.assert_called_once_with("haystack", **expected)

    @patch(f"{MODULE}.WebRouter")
    def test_run_propagates_errors(self, mock_router_cls):
        mock_router_cls.return_value.answer.side_effect = WebRouterError("backend failed")
        with pytest.raises(WebRouterError, match="backend failed"):
            WebRouterAnswer().run(query="haystack")

    @patch(f"{MODULE}.AsyncWebRouter")
    @pytest.mark.asyncio
    async def test_run_async(self, mock_router_cls, answer_response):
        answer = AsyncMock(return_value=answer_response)
        mock_router_cls.return_value.answer = answer

        result = await WebRouterAnswer(answer_params={"country": "US"}).run_async(query="haystack")

        answer.assert_awaited_once_with("haystack", country="US")
        (generated,) = result["answers"]
        assert generated.data.startswith("Haystack")
        assert generated.query == "haystack"
        assert [document.meta["source_index"] for document in generated.documents] == [1, 2]

    @pytest.mark.parametrize(
        "error", [ConfigurationError("SDK configuration detail"), _no_answer_provider_error()], ids=["config", "none"]
    )
    @patch(f"{MODULE}.WebRouter")
    def test_configuration_error_points_to_provider_keys(self, mock_router_cls, error):
        mock_router_cls.return_value.answer.side_effect = error
        with pytest.raises(ConfigurationError, match="provider_keys") as caught:
            WebRouterAnswer().run(query="example")
        assert caught.value.__cause__ is error
        assert str(error) in str(caught.value)

    @pytest.mark.parametrize(
        "error", [ConfigurationError("SDK configuration detail"), _no_answer_provider_error()], ids=["config", "none"]
    )
    @patch(f"{MODULE}.AsyncWebRouter")
    @pytest.mark.asyncio
    async def test_async_configuration_error_points_to_provider_keys(self, mock_router_cls, error):
        mock_router_cls.return_value.answer = AsyncMock(side_effect=error)
        with pytest.raises(ConfigurationError, match="provider_keys") as caught:
            await WebRouterAnswer().run_async(query="example")
        assert caught.value.__cause__ is error
        assert str(error) in str(caught.value)

    def test_several_configured_providers_error_names_them(self):
        # A provider that can't answer plus two keyed answer providers: the error names both, not "not configured".
        answerer = WebRouterAnswer(
            provider="tavily",
            provider_keys={
                "perplexity": Secret.from_token("synthetic-explicit"),
                "exa": Secret.from_token("synthetic-explicit"),
            },
        )
        with pytest.raises(ConfigurationError, match="provider_keys") as caught:
            answerer.run(query="example")
        answerer.close()
        assert isinstance(caught.value.__cause__, NoAnswerProviderError)
        assert "exa" in str(caught.value)
        assert "perplexity" in str(caught.value)

    def test_environment_keys_are_not_discovered(self, monkeypatch):
        # A key only in the environment must not be picked up; the real router fails before any request.
        monkeypatch.setenv("PERPLEXITY_API_KEY", "synthetic-environment-only")
        answerer = WebRouterAnswer()
        with pytest.raises(ConfigurationError, match="provider_keys"):
            answerer.run(query="example")
        answerer.close()


@pytest.mark.skipif(
    not os.environ.get("PERPLEXITY_API_KEY"),
    reason="Export PERPLEXITY_API_KEY to run the WebRouterAnswer integration tests.",
)
@pytest.mark.integration
class TestWebRouterAnswerIntegration:
    @staticmethod
    def _answerer():
        return WebRouterAnswer(
            provider="perplexity", provider_keys={"perplexity": Secret.from_env_var("PERPLEXITY_API_KEY")}
        )

    def test_run(self):
        answerer = self._answerer()
        try:
            result = answerer.run(query="What is Haystack by deepset?")
        finally:
            answerer.close()
        (generated,) = result["answers"]
        assert generated.data
        assert generated.meta["provider"] == "perplexity"
        assert all(document.meta["url"].startswith("http") for document in generated.documents)

    @pytest.mark.asyncio
    async def test_run_async(self):
        answerer = self._answerer()
        try:
            result = await answerer.run_async(query="What is Haystack by deepset?")
        finally:
            await answerer.close_async()
        (generated,) = result["answers"]
        assert generated.data
        assert generated.meta["provider"] == "perplexity"
