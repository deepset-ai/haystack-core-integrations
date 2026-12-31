# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from google.genai._gaos.types.decisions.createdecisionresponse import CreateDecisionResponse
from google.genai._interactions_errors import GeminiNextGenAPIClientError, NotFoundError
from haystack import Document, Pipeline
from haystack.utils import Secret

from haystack_integrations.components.classifiers.google_genai import GoogleGenAIDecisionsDocumentClassifier

# Read before the autouse fixture replaces GOOGLE_API_KEY with a fake value for unit tests
LIVE_API_KEY = os.environ.get("GOOGLE_API_KEY")
SKIP_REASON = "Export an env var called GOOGLE_API_KEY containing the Google API key to run this test."

QUESTIONS = {
    "department": {
        "type": "choice",
        "instructions": "Which department?",
        "criteria": {"billing": "Payments", "technical": None},
    },
    "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["later", "today"]},
    "refund": {"type": "noul", "instructions": "Asks for a refund?"},
}

ANSWERS = {
    "answers": {
        "department": {
            "type": "choice",
            "choice": "billing",
            "confidence": 0.95,
            "probabilities": {"billing": 0.95, "technical": 0.05},
        },
        "urgency": {
            "type": "score",
            "score": 0.9,
            "confidence": 0.9,
            "legend": {"0": "later", "1": "today"},
            "probabilities": {"0": 0.1, "1": 0.9},
        },
        "refund": {"type": "noul", "noul": 0.97, "confidence": 0.97},
    }
}


def _error(message: str = "boom") -> NotFoundError:
    # The error the Decisions API raises for an unknown model
    return NotFoundError(
        message,
        response=httpx.Response(404, text=message, request=httpx.Request("POST", "https://example.com")),
        body=None,
    )


def _response(data: dict | None = None) -> CreateDecisionResponse:
    return CreateDecisionResponse.model_validate(ANSWERS if data is None else data)


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-api-key")


@pytest.fixture
def classifier():
    clf = GoogleGenAIDecisionsDocumentClassifier(questions=QUESTIONS)
    clf._client = MagicMock()
    clf._client.decisions.create.return_value = _response()
    return clf


class TestGoogleGenAIDecisionsDocumentClassifier:
    def test_init_default(self):
        clf = GoogleGenAIDecisionsDocumentClassifier(questions=QUESTIONS)
        assert clf.model == "gemini-decision-1"
        assert clf.metadata_field == "google_genai_decisions"
        assert clf.max_workers == 3
        assert clf.raise_on_failure is False

    def test_init_normalizes_choice_criteria_for_the_api(self):
        clf = GoogleGenAIDecisionsDocumentClassifier(
            questions={"d": {"type": "choice", "instructions": "x", "criteria": ["a", "b"]}}
        )
        assert clf._api_questions["d"]["criteria"] == {"a": "", "b": ""}
        # the user's questions stay untouched so that they serialize as given
        assert clf.questions["d"]["criteria"] == ["a", "b"]

    @pytest.mark.parametrize(
        "questions",
        [
            {},
            {"q": {"type": "box", "instructions": "x"}},
            {"q": {"instructions": "x"}},
            {"q": {"type": "choice", "instructions": "x"}},
            {"q": {"type": "score", "instructions": "x", "criteria": []}},
        ],
    )
    def test_init_invalid_questions(self, questions):
        with pytest.raises(ValueError):
            GoogleGenAIDecisionsDocumentClassifier(questions=questions)

    def test_init_invalid_max_workers(self):
        with pytest.raises(ValueError, match="max_workers"):
            GoogleGenAIDecisionsDocumentClassifier(questions=QUESTIONS, max_workers=0)

    def test_to_dict(self):
        data = GoogleGenAIDecisionsDocumentClassifier(questions=QUESTIONS, max_workers=5).to_dict()
        params = data["init_parameters"]
        assert params["questions"] == QUESTIONS
        assert params["max_workers"] == 5
        assert params["metadata_field"] == "google_genai_decisions"

    def test_pipeline_serialization_round_trip(self, monkeypatch):
        monkeypatch.setenv("CUSTOM_API_KEY", "custom-key")
        clf = GoogleGenAIDecisionsDocumentClassifier(
            questions=QUESTIONS,
            model="custom-model",
            api_key=Secret.from_env_var("CUSTOM_API_KEY", strict=False),
            classification_field="summary",
            metadata_field="answers",
            timeout=10,
            max_retries=2,
            max_workers=5,
            raise_on_failure=True,
        )
        pipeline = Pipeline()
        pipeline.add_component("clf", clf)
        loaded = Pipeline.loads(pipeline.dumps()).get_component("clf")
        assert loaded.to_dict() == clf.to_dict()
        assert loaded.api_key.resolve_value() == "custom-key"

    def test_run_stores_answers_in_meta(self, classifier):
        doc = Document(content="Charged twice, refund please", meta={"source": "a"})
        result = classifier.run(documents=[doc])

        assert result["failed_documents"] == []
        meta = result["documents"][0].meta
        assert meta["source"] == "a"
        assert meta["google_genai_decisions"]["department"]["choice"] == "billing"
        assert meta["google_genai_decisions"]["urgency"]["legend"] == {"0": "later", "1": "today"}
        assert meta["google_genai_decisions"]["refund"]["noul"] == 0.97
        assert "classification_error" not in meta
        assert doc.meta == {"source": "a"}  # the input is not mutated

    def test_run_sends_all_questions_in_one_request(self, classifier):
        classifier.run(documents=[Document(content="text")])
        kwargs = classifier._client.decisions.create.call_args.kwargs
        assert classifier._client.decisions.create.call_count == 1
        assert kwargs["model"] == "models/gemini-decision-1"
        assert kwargs["api_version"] == "v1beta"
        assert kwargs["input"] == "text"
        assert set(kwargs["questions"]) == set(QUESTIONS)
        assert kwargs["questions"]["department"]["criteria"] == {"billing": "Payments", "technical": ""}

    def test_run_classification_field(self):
        clf = GoogleGenAIDecisionsDocumentClassifier(questions=QUESTIONS, classification_field="summary")
        clf._client = MagicMock()
        clf._client.decisions.create.return_value = _response()
        result = clf.run(documents=[Document(content="ignored", meta={"summary": "from meta"})])
        assert clf._client.decisions.create.call_args.kwargs["input"] == "from meta"
        assert len(result["documents"]) == 1

    def test_run_non_string_classification_field_is_failed(self):
        clf = GoogleGenAIDecisionsDocumentClassifier(questions=QUESTIONS, classification_field="n")
        clf._client = MagicMock()
        result = clf.run(documents=[Document(content="ignored", meta={"n": 3})])
        assert len(result["failed_documents"]) == 1
        clf._client.decisions.create.assert_not_called()

    def test_close(self, classifier):
        client = classifier._client
        classifier.close()
        client.close.assert_called_once()
        assert classifier._client is None

    async def test_close_async(self):
        clf = GoogleGenAIDecisionsDocumentClassifier(questions=QUESTIONS)
        client = clf._async_client = MagicMock()
        client.aclose = AsyncMock()
        await clf.close_async()
        client.aclose.assert_awaited_once()
        assert clf._async_client is None

    def test_run_document_without_text_is_failed(self, classifier):
        result = classifier.run(documents=[Document(content=None), Document(content="ok")])
        assert len(result["documents"]) == 1
        assert result["failed_documents"][0].meta["classification_error"] == "Document has no text to classify."
        assert classifier._client.decisions.create.call_count == 1

    def test_run_request_error_goes_to_failed_documents(self, classifier):
        classifier._client.decisions.create.side_effect = _error()
        result = classifier.run(documents=[Document(content="text")])
        assert result["documents"] == []
        assert "boom" in result["failed_documents"][0].meta["classification_error"]

    def test_run_request_error_raises_when_requested(self):
        clf = GoogleGenAIDecisionsDocumentClassifier(questions=QUESTIONS, raise_on_failure=True)
        clf._client = MagicMock()
        clf._client.decisions.create.side_effect = _error()
        with pytest.raises(GeminiNextGenAPIClientError):
            clf.run(documents=[Document(content="text")])

    def test_run_blocked_prompt_goes_to_failed_documents(self, classifier):
        classifier._client.decisions.create.return_value = _response({"prompt_feedback": {"block_reason": "safety"}})
        result = classifier.run(documents=[Document(content="text")])
        assert result["documents"] == []
        assert "safety" in result["failed_documents"][0].meta["classification_error"]

    def test_run_clears_error_from_earlier_run(self, classifier):
        doc = Document(content="text", meta={"classification_error": "old"})
        result = classifier.run(documents=[doc])
        assert "classification_error" not in result["documents"][0].meta

    @pytest.mark.asyncio
    async def test_run_async(self):
        clf = GoogleGenAIDecisionsDocumentClassifier(questions=QUESTIONS)
        clf._async_client = MagicMock()
        clf._async_client.decisions.create = AsyncMock(return_value=_response())
        result = await clf.run_async(documents=[Document(content="a"), Document(content="b")])
        assert len(result["documents"]) == 2
        assert clf._async_client.decisions.create.await_count == 2

    @pytest.mark.asyncio
    async def test_run_async_error_goes_to_failed_documents(self):
        clf = GoogleGenAIDecisionsDocumentClassifier(questions=QUESTIONS)
        clf._async_client = MagicMock()
        clf._async_client.decisions.create = AsyncMock(side_effect=_error())
        result = await clf.run_async(documents=[Document(content="a")])
        assert len(result["failed_documents"]) == 1

    @pytest.mark.skipif(not LIVE_API_KEY, reason=SKIP_REASON)
    @pytest.mark.integration
    def test_live_run(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", LIVE_API_KEY)
        clf = GoogleGenAIDecisionsDocumentClassifier(questions=QUESTIONS)
        result = clf.run(documents=[Document(content="I was charged twice, please refund me today.")])
        answers = result["documents"][0].meta["google_genai_decisions"]
        assert answers["department"]["choice"] == "billing"

    @pytest.mark.skipif(not LIVE_API_KEY, reason=SKIP_REASON)
    @pytest.mark.integration
    async def test_live_run_async(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", LIVE_API_KEY)
        clf = GoogleGenAIDecisionsDocumentClassifier(questions=QUESTIONS)
        result = await clf.run_async(
            documents=[Document(content="I was charged twice, please refund me today."), Document(content="")]
        )
        assert len(result["documents"]) == 1
        answers = result["documents"][0].meta["google_genai_decisions"]
        assert answers["department"]["choice"] == "billing"
        assert answers["urgency"]["type"] == "score"
        assert answers["refund"]["noul"] > 0.5
        # The empty document never reaches the API
        assert len(result["failed_documents"]) == 1
