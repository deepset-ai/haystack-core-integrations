# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.genai._gaos.types.decisions.createdecisionresponse import CreateDecisionResponse
from haystack import Pipeline
from haystack.utils import Secret

from haystack_integrations.components.routers.google_genai import GoogleGenAIDecisionsTextRouter

# Read before the autouse fixture replaces GOOGLE_API_KEY with a fake value for unit tests
LIVE_API_KEY = os.environ.get("GOOGLE_API_KEY")
SKIP_REASON = "Export an env var called GOOGLE_API_KEY containing the Google API key to run this test."

LABELS = {"billing": "Payments and refunds", "technical": "Bugs and errors"}


def _response(choice: str = "billing", confidence: float = 0.9) -> CreateDecisionResponse:
    other = "technical" if choice == "billing" else "billing"
    return CreateDecisionResponse.model_validate(
        {
            "answers": {
                "route": {
                    "type": "choice",
                    "choice": choice,
                    "confidence": confidence,
                    "probabilities": {choice: confidence, other: 1 - confidence},
                }
            }
        }
    )


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-api-key")


class TestGoogleGenAIDecisionsTextRouter:
    def test_init_default(self):
        router = GoogleGenAIDecisionsTextRouter(labels=["billing", "technical"])
        assert router.model == "gemini-decision-1"
        assert router.min_confidence is None
        assert set(router.__haystack_output__._sockets_dict) == {"billing", "technical", "refused"}

    def test_init_with_min_confidence_adds_low_confidence_output(self):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS, min_confidence=0.6)
        assert set(router.__haystack_output__._sockets_dict) == {"billing", "technical", "refused", "low_confidence"}

    def test_init_builds_choice_question(self):
        router = GoogleGenAIDecisionsTextRouter(labels=["billing", "technical"], instructions="Which team?")
        assert router._question == {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": {"billing": "", "technical": ""},
        }

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"labels": ["only-one"]},
            {"labels": ["billing", "billing"]},
            {"labels": ["billing", ""]},
            {"labels": ["a", "low_confidence"]},
            {"labels": ["a", "refused"]},
            {"labels": ["a", "b"], "min_confidence": 1.5},
            {"labels": ["a", "b"], "min_confidence": -0.1},
        ],
    )
    def test_init_invalid(self, kwargs):
        with pytest.raises(ValueError):
            GoogleGenAIDecisionsTextRouter(**kwargs)

    def test_to_dict(self):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS, min_confidence=0.5, timeout=10, max_retries=2)
        data = router.to_dict()
        assert data["type"].endswith("GoogleGenAIDecisionsTextRouter")
        params = data["init_parameters"]
        assert params["labels"] == LABELS
        assert params["model"] == "gemini-decision-1"
        assert params["min_confidence"] == 0.5
        assert params["timeout"] == 10
        assert params["max_retries"] == 2
        assert params["api_key"] == {
            "type": "env_var",
            "env_vars": ["GOOGLE_API_KEY", "GEMINI_API_KEY"],
            "strict": False,
        }

    def test_pipeline_serialization_round_trip(self, monkeypatch):
        monkeypatch.setenv("CUSTOM_API_KEY", "custom-key")
        router = GoogleGenAIDecisionsTextRouter(
            labels=LABELS,
            instructions="Which team?",
            model="custom-model",
            api_key=Secret.from_env_var("CUSTOM_API_KEY", strict=False),
            min_confidence=0.5,
            timeout=10,
            max_retries=2,
        )
        pipeline = Pipeline()
        pipeline.add_component("router", router)
        loaded = Pipeline.loads(pipeline.dumps()).get_component("router")
        assert loaded.to_dict() == router.to_dict()
        assert loaded.api_key.resolve_value() == "custom-key"

    def test_run_unexpected_label_raises(self):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS)
        router._client = MagicMock()
        router._client.decisions.create.return_value = _response("sales")
        with pytest.raises(ValueError, match="unexpected answer"):
            router.run(text="hi")

    def test_close(self):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS)
        client = router._client = MagicMock()
        router.close()
        client.close.assert_called_once()
        assert router._client is None

    async def test_close_async(self):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS)
        client = router._async_client = MagicMock()
        client.aclose = AsyncMock()
        await router.close_async()
        client.aclose.assert_awaited_once()
        assert router._async_client is None

    def test_run_routes_to_label(self):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS)
        router._client = MagicMock()
        router._client.decisions.create.return_value = _response("technical")

        assert router.run(text="App crashes") == {"technical": "App crashes"}
        kwargs = router._client.decisions.create.call_args.kwargs
        assert kwargs["model"] == "models/gemini-decision-1"
        assert kwargs["api_version"] == "v1beta"
        assert kwargs["input"] == "App crashes"
        assert kwargs["questions"] == {"route": router._question}

    def test_run_keeps_models_prefix(self):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS, model="models/gemini-decision-1")
        router._client = MagicMock()
        router._client.decisions.create.return_value = _response()
        router.run(text="hi")
        assert router._client.decisions.create.call_args.kwargs["model"] == "models/gemini-decision-1"

    def test_run_low_confidence(self):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS, min_confidence=0.8)
        router._client = MagicMock()
        router._client.decisions.create.return_value = _response(confidence=0.55)
        assert router.run(text="unclear") == {"low_confidence": "unclear"}

    def test_run_confidence_at_threshold_is_routed_to_label(self):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS, min_confidence=0.8)
        router._client = MagicMock()
        router._client.decisions.create.return_value = _response(confidence=0.8)
        assert router.run(text="ok") == {"billing": "ok"}

    @pytest.mark.parametrize("min_confidence", [None, 0.9])
    def test_run_blocked_prompt_goes_to_refused(self, min_confidence):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS, min_confidence=min_confidence)
        router._client = MagicMock()
        router._client.decisions.create.return_value = CreateDecisionResponse.model_validate(
            {"prompt_feedback": {"block_reason": "safety"}}
        )
        assert router.run(text="blocked") == {"refused": "blocked"}

    def test_run_no_answer_without_block_reason_raises(self):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS)
        router._client = MagicMock()
        router._client.decisions.create.return_value = CreateDecisionResponse.model_validate({})
        with pytest.raises(ValueError, match="no answer"):
            router.run(text="hi")

    async def test_run_async_blocked_prompt_goes_to_refused(self):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS)
        router._async_client = MagicMock()
        router._async_client.decisions.create = AsyncMock(
            return_value=CreateDecisionResponse.model_validate({"prompt_feedback": {"block_reason": "safety"}})
        )
        assert await router.run_async(text="blocked") == {"refused": "blocked"}

    def test_run_invalid_input(self):
        with pytest.raises(TypeError):
            GoogleGenAIDecisionsTextRouter(labels=LABELS).run(text=123)

    @pytest.mark.asyncio
    async def test_run_async(self):
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS)
        router._async_client = MagicMock()
        router._async_client.decisions.create = AsyncMock(return_value=_response("technical"))
        assert await router.run_async(text="App crashes") == {"technical": "App crashes"}

    @pytest.mark.skipif(not LIVE_API_KEY, reason=SKIP_REASON)
    @pytest.mark.integration
    def test_live_run(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", LIVE_API_KEY)
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS)
        result = router.run(text="I was charged twice for my subscription.")
        assert result == {"billing": "I was charged twice for my subscription."}

    @pytest.mark.skipif(not LIVE_API_KEY, reason=SKIP_REASON)
    @pytest.mark.integration
    async def test_live_run_async(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", LIVE_API_KEY)
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS)
        result = await router.run_async(text="The app crashes with an error every time I open it.")
        assert result == {"technical": "The app crashes with an error every time I open it."}

    @pytest.mark.skipif(not LIVE_API_KEY, reason=SKIP_REASON)
    @pytest.mark.integration
    def test_live_run_impossible_threshold_goes_to_low_confidence(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", LIVE_API_KEY)
        # Confidence is at most 1.0, so a threshold of exactly 1 can't be met by a calibrated answer
        router = GoogleGenAIDecisionsTextRouter(labels=LABELS, min_confidence=1.0)
        result = router.run(text="Hello")
        assert result == {"low_confidence": "Hello"}
