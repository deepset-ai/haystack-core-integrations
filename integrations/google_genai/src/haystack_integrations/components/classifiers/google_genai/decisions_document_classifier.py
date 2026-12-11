# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

from google.genai import Client
from google.genai.client import AsyncClient

# The Decisions API raises its own errors, which the SDK doesn't export publicly yet
from google.genai._interactions_errors import GeminiNextGenAPIClientError  # isort: skip
from haystack import Document, component, default_to_dict, logging
from haystack.utils import Secret

from haystack_integrations.common.google_genai.utils import (
    _DECISIONS_API_VERSION,
    _decisions_model_name,
    _get_client,
)

logger = logging.getLogger(__name__)

_QUESTION_TYPES = ("choice", "score", "noul")
_ERROR_FIELD = "classification_error"


def _prepare_question(question: dict[str, Any]) -> dict[str, Any]:
    """
    Converts a question to the format the Decisions API expects.

    A `choice` question's `criteria` given as a list of labels becomes a dict of label to description, and missing
    descriptions become empty strings.
    """
    if question["type"] != "choice":
        return question
    criteria = question["criteria"]
    criteria = dict.fromkeys(criteria) if isinstance(criteria, list) else criteria
    return {**question, "criteria": {label: description or "" for label, description in criteria.items()}}


@component
class GoogleGenAIDecisionsDocumentClassifier:
    """
    Answers typed questions about each document with a Gemini Decision model and stores the answers in its metadata.

    Gemini Decision models don't generate text: they answer all questions about a text in one request with the Gemini
    Decisions API and return calibrated probabilities. Each question has one of three types:
    - `choice`: picks one label from `criteria`, a dict of label to description (or `None`) or a list of labels.
    - `score`: rates the text on the ordered levels in `criteria`, a list of level descriptions.
    - `noul`: returns the probability that the yes/no question in `instructions` is true.

    Answers are stored under `meta[metadata_field]`, keyed by question ID. See the
    [Decisions API documentation](https://ai.google.dev/gemini-api/docs/decisions) for the full question and answer
    format.

    Documents without text to classify are returned in `failed_documents` with the reason in
    `meta["classification_error"]`. So are documents whose request failed, unless `raise_on_failure` is `True`.

    ### Usage example

    ```python
    from haystack import Document

    from haystack_integrations.components.classifiers.google_genai import GoogleGenAIDecisionsDocumentClassifier

    # export the environment variable (GOOGLE_API_KEY or GEMINI_API_KEY)
    classifier = GoogleGenAIDecisionsDocumentClassifier(
        questions={
            "department": {
                "type": "choice",
                "instructions": "Which department should handle this ticket?",
                "criteria": {"billing": None, "technical": None, "sales": None},
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgent is this ticket?",
                "criteria": ["can wait", "this week", "today"],
            },
            "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
        }
    )

    result = classifier.run(documents=[Document(content="I was charged twice, please refund me today.")])
    print(result["documents"][0].meta["google_genai_decisions"])
    # {'department': {'type': 'choice', 'choice': 'billing', 'confidence': 0.95, 'probabilities': {...}},
    #  'urgency': {'type': 'score', 'score': 1.95, 'confidence': 0.94, 'legend': {...}, 'probabilities': {...}},
    #  'refund': {'type': 'noul', 'noul': 0.95, 'confidence': 0.95}}
    print(result["failed_documents"])
    # []
    ```
    """

    def __init__(
        self,
        questions: dict[str, dict[str, Any]],
        *,
        model: str = "gemini-decision-1",
        api_key: Secret = Secret.from_env_var(["GOOGLE_API_KEY", "GEMINI_API_KEY"], strict=False),
        classification_field: str | None = None,
        metadata_field: str = "google_genai_decisions",
        timeout: float | None = None,
        max_retries: int | None = None,
        max_workers: int = 3,
        raise_on_failure: bool = False,
    ) -> None:
        """
        Creates a GoogleGenAIDecisionsDocumentClassifier.

        :param questions:
            Questions to answer for every document, keyed by question ID. Each value is a dict with a `type`
            (`choice`, `score` or `noul`), `instructions`, and for `choice` and `score` questions, `criteria`.
        :param model:
            Name of the Gemini Decision model to use.
        :param api_key:
            Google API key. Defaults to the `GOOGLE_API_KEY` and `GEMINI_API_KEY` environment variables.
        :param classification_field:
            Name of the document's metadata field to classify. If `None`, `Document.content` is classified.
        :param metadata_field:
            Name of the metadata field the answers are written to.
        :param timeout:
            Timeout in seconds for Google GenAI client calls. If `None`, the SDK default is used.
        :param max_retries:
            Maximum number of retries after a failed request. If `None`, the SDK default is used.
        :param max_workers:
            Maximum number of worker threads in `run` and of concurrent requests in `run_async`. Must be at least 1.
        :param raise_on_failure:
            If `True`, the first failed request raises its error. If `False`, documents whose request failed are
            returned in `failed_documents`.
        :raises ValueError:
            If `questions` is empty, a question has an unknown `type`, a `choice` or `score` question has no
            `criteria`, or `max_workers` is smaller than 1.
        """
        if not questions:
            msg = "`questions` must contain at least one question."
            raise ValueError(msg)
        for question_id, question in questions.items():
            if question.get("type") not in _QUESTION_TYPES:
                msg = f"Question '{question_id}' has type {question.get('type')!r}; use one of {_QUESTION_TYPES}."
                raise ValueError(msg)
            if question["type"] != "noul" and not question.get("criteria"):
                msg = f"Question '{question_id}' of type '{question['type']}' needs `criteria`."
                raise ValueError(msg)
        if max_workers < 1:
            msg = f"`max_workers` must be at least 1, got {max_workers}."
            raise ValueError(msg)

        self.questions = questions
        self.model = model
        self.api_key = api_key
        self.classification_field = classification_field
        self.metadata_field = metadata_field
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_workers = max_workers
        self.raise_on_failure = raise_on_failure
        self._client: Client | None = None
        self._async_client: AsyncClient | None = None
        self._api_questions: dict[str, Any] = {
            question_id: _prepare_question(question) for question_id, question in questions.items()
        }

    def warm_up(self) -> None:
        """
        Creates the synchronous Google GenAI client.
        """
        if self._client is None:
            self._client = _get_client(
                api_key=self.api_key,
                api="gemini",
                vertex_ai_project=None,
                vertex_ai_location=None,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )

    async def warm_up_async(self) -> None:
        """
        Creates the asynchronous Google GenAI client.
        """
        if self._async_client is None:
            self._async_client = _get_client(
                api_key=self.api_key,
                api="gemini",
                vertex_ai_project=None,
                vertex_ai_location=None,
                timeout=self.timeout,
                max_retries=self.max_retries,
                async_client=True,
            )

    def close(self) -> None:
        """
        Closes the synchronous Google GenAI client.
        """
        if self._client is not None:
            self._client.close()
            self._client = None

    async def close_async(self) -> None:
        """
        Closes the asynchronous Google GenAI client.
        """
        if self._async_client is not None:
            await self._async_client.aclose()
            self._async_client = None

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            questions=self.questions,
            model=self.model,
            api_key=self.api_key,
            classification_field=self.classification_field,
            metadata_field=self.metadata_field,
            timeout=self.timeout,
            max_retries=self.max_retries,
            max_workers=self.max_workers,
            raise_on_failure=self.raise_on_failure,
        )

    def _succeed(self, document: Document, response: Any) -> tuple[Document, bool]:
        """
        Adds the answers from a Decisions API response to a copy of the document.

        :param document:
            The classified document.
        :param response:
            The Decisions API response for the document.
        :returns:
            A copy of the document with the answers under `meta[metadata_field]` and no `classification_error`, and
            `True` to mark it as classified. If the response has no answers, for example because the prompt was
            blocked, a copy with the reason under `meta["classification_error"]` and `False`.
        """
        answers = response.answers or {}
        if not answers:
            feedback = response.prompt_feedback
            reason = f" (block reason: {feedback.block_reason})" if feedback and feedback.block_reason else ""
            error = f"The Decisions API returned no answers{reason}."
            return replace(document, meta={**document.meta, _ERROR_FIELD: error}), False
        # JSON mode keeps the metadata JSON-serializable
        serialized = {question_id: answer.model_dump(mode="json") for question_id, answer in answers.items()}
        # Drop the error left by an earlier failed run
        meta = {key: value for key, value in document.meta.items() if key != _ERROR_FIELD}
        return replace(document, meta={**meta, self.metadata_field: serialized}), True

    def _text_to_classify(self, document: Document) -> str | None:
        """
        Returns `content`, or `meta[classification_field]` if set; `None` if missing, empty, or not a string.
        """
        text = document.content if self.classification_field is None else document.meta.get(self.classification_field)
        return text if isinstance(text, str) and text else None

    def _classify(self, client: Client, document: Document) -> tuple[Document, bool]:
        """
        Sends one document to the Decisions API and adds the answers to a copy of it.

        :param client:
            The synchronous Google GenAI client.
        :param document:
            The document to classify.
        :returns:
            A copy of the document with the answers under `meta[metadata_field]` and `True`, or a copy with the reason
            under `meta["classification_error"]` and `False` if the document has no text or its request failed.
        :raises GeminiNextGenAPIClientError:
            If the request fails and `raise_on_failure` is `True`.
        """
        text = self._text_to_classify(document)
        if text is None:
            return replace(document, meta={**document.meta, _ERROR_FIELD: "Document has no text to classify."}), False
        try:
            response = client.decisions.create(
                model=_decisions_model_name(self.model),
                api_version=_DECISIONS_API_VERSION,
                input=text,
                questions=self._api_questions,
            )
        except GeminiNextGenAPIClientError as error:
            if self.raise_on_failure:
                raise
            logger.warning("Classifying document {document_id} failed: {error}", document_id=document.id, error=error)
            return replace(document, meta={**document.meta, _ERROR_FIELD: str(error)}), False
        return self._succeed(document=document, response=response)

    async def _classify_async(
        self, client: AsyncClient, document: Document, semaphore: asyncio.Semaphore
    ) -> tuple[Document, bool]:
        """
        Asynchronously sends one document to the Decisions API and adds the answers to a copy of it.

        :param client:
            The asynchronous Google GenAI client.
        :param document:
            The document to classify.
        :param semaphore:
            Limits how many requests run at once.
        :returns:
            A copy of the document with the answers under `meta[metadata_field]` and `True`, or a copy with the reason
            under `meta["classification_error"]` and `False` if the document has no text or its request failed.
        :raises GeminiNextGenAPIClientError:
            If the request fails and `raise_on_failure` is `True`.
        """
        text = self._text_to_classify(document)
        if text is None:
            return replace(document, meta={**document.meta, _ERROR_FIELD: "Document has no text to classify."}), False
        try:
            async with semaphore:
                response = await client.decisions.create(
                    model=_decisions_model_name(self.model),
                    api_version=_DECISIONS_API_VERSION,
                    input=text,
                    questions=self._api_questions,
                )
        except GeminiNextGenAPIClientError as error:
            if self.raise_on_failure:
                raise
            logger.warning("Classifying document {document_id} failed: {error}", document_id=document.id, error=error)
            return replace(document, meta={**document.meta, _ERROR_FIELD: str(error)}), False
        return self._succeed(document=document, response=response)

    @component.output_types(documents=list[Document], failed_documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        """
        Answers the questions for each document and adds the answers to its metadata.

        Each document is sent as its own request, with up to `max_workers` requests running at once.

        :param documents:
            Documents to classify.
        :returns:
            A dictionary with the following keys:
            - `documents`: The classified documents. Each has a `metadata_field` entry mapping each question ID to its
              answer.
            - `failed_documents`: The documents that have no text to classify or whose request failed, with the
              reason in `meta["classification_error"]`.
        :raises GeminiNextGenAPIClientError:
            If a request fails and `raise_on_failure` is `True`.
        """
        self.warm_up()
        assert self._client is not None  # noqa: S101  # mypy: the client is created by warm_up above

        client = self._client
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = list(executor.map(lambda document: self._classify(client=client, document=document), documents))
        return {
            "documents": [document for document, succeeded in results if succeeded],
            "failed_documents": [document for document, succeeded in results if not succeeded],
        }

    @component.output_types(documents=list[Document], failed_documents=list[Document])
    async def run_async(self, documents: list[Document]) -> dict[str, list[Document]]:
        """
        Asynchronously answers the questions for each document and adds the answers to its metadata.

        This is the asynchronous version of the `run` method with the same parameters and return values. Up to
        `max_workers` requests run concurrently.

        :param documents:
            Documents to classify.
        :returns:
            A dictionary with the following keys:
            - `documents`: The classified documents. Each has a `metadata_field` entry mapping each question ID to its
              answer.
            - `failed_documents`: The documents that have no text to classify or whose request failed, with the
              reason in `meta["classification_error"]`.
        :raises GeminiNextGenAPIClientError:
            If a request fails and `raise_on_failure` is `True`.
        """
        await self.warm_up_async()
        assert self._async_client is not None  # noqa: S101  # mypy: the client is created by warm_up_async above

        # Bound concurrency to max_workers, mirroring the ThreadPoolExecutor in the sync `run`
        semaphore = asyncio.Semaphore(self.max_workers)
        tasks = [
            asyncio.create_task(self._classify_async(client=self._async_client, document=document, semaphore=semaphore))
            for document in documents
        ]
        try:
            results = await asyncio.gather(*tasks)
        except Exception:
            # We only expect to get here when `raise_on_failure` is `True`, since `_classify_async` otherwise records a
            # failed request in `failed_documents` instead of raising. Cancel the remaining requests before re-raising.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return {
            "documents": [document for document, succeeded in results if succeeded],
            "failed_documents": [document for document, succeeded in results if not succeeded],
        }
