# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from google.genai import Client
from google.genai.client import AsyncClient
from haystack import component, default_to_dict
from haystack.utils import Secret

from haystack_integrations.common.google_genai.utils import (
    _DECISIONS_API_VERSION,
    _decisions_model_name,
    _get_client,
)

_LOW_CONFIDENCE = "low_confidence"
_QUESTION_ID = "route"


@component
class GoogleGenAIDecisionsTextRouter:
    """
    Routes a text to the connection of the label a Gemini Decision model picks for it.

    The model answers a single `choice` question over `labels` with the Gemini Decisions API and returns calibrated
    probabilities. The component has one output per label. When `min_confidence` is set, it also has a
    `low_confidence` output that receives the text whenever the answer's `confidence` is below the threshold, so
    uncertain texts can go to a fallback such as an LLM or a human.

    ### Usage example

    ```python
    from haystack_integrations.components.routers.google_genai import GoogleGenAIDecisionsTextRouter

    # export the environment variable (GOOGLE_API_KEY or GEMINI_API_KEY)
    router = GoogleGenAIDecisionsTextRouter(
        labels={
            "billing": "Payments, invoices, refunds and charges",
            "technical": "Bugs, crashes and errors in the product",
        },
        instructions="Which team should handle this support request?",
        min_confidence=0.6,
    )

    print(router.run(text="I was charged twice for my subscription."))
    # {'billing': 'I was charged twice for my subscription.'}
    ```
    """

    def __init__(
        self,
        labels: list[str] | dict[str, str | None],
        *,
        instructions: str = "Which category does this text belong to?",
        model: str = "gemini-decision-1",
        api_key: Secret = Secret.from_env_var(["GOOGLE_API_KEY", "GEMINI_API_KEY"], strict=False),
        min_confidence: float | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        """
        Creates a GoogleGenAIDecisionsTextRouter.

        :param labels:
            The labels to route between, each becoming an output connection. Pass a dict of label to description to
            tell the model what each label means. Requires between 2 and 255 unique, non-empty string labels.
            `low_confidence` is reserved and can't be used as a label.
        :param instructions:
            The question the model answers by picking one of the labels.
        :param model:
            Name of the Gemini Decision model to use.
        :param api_key:
            Google API key. Defaults to the `GOOGLE_API_KEY` and `GEMINI_API_KEY` environment variables.
        :param min_confidence:
            Threshold between 0 and 1 for the answer's `confidence`. Texts below it are sent to the `low_confidence`
            output. If `None`, every text goes to a label output.
        :param timeout:
            Timeout in seconds for Google GenAI client calls. If `None`, the SDK default is used.
        :param max_retries:
            Maximum number of retries after a failed request. If `None`, the SDK default is used.
        :raises ValueError:
            If `labels` has fewer than two or more than 255 entries, has empty or duplicated labels, or contains
            `low_confidence`, or if `min_confidence` is outside
            0 to 1.
        """
        if not 2 <= len(labels) <= 255 or any(not isinstance(label, str) or not label for label in labels):  # noqa: PLR2004
            msg = "`labels` must contain between 2 and 255 non-empty string labels."
            raise ValueError(msg)
        if len(set(labels)) != len(labels):
            msg = "`labels` must be unique."
            raise ValueError(msg)
        if _LOW_CONFIDENCE in labels:
            msg = f"`{_LOW_CONFIDENCE}` is reserved for the low confidence output and can't be used as a label."
            raise ValueError(msg)
        if min_confidence is not None and not 0 <= min_confidence <= 1:
            msg = f"`min_confidence` must be between 0 and 1, got {min_confidence}."
            raise ValueError(msg)

        self.labels = labels
        self.instructions = instructions
        self.model = model
        self.api_key = api_key
        self.min_confidence = min_confidence
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: Client | None = None
        self._async_client: AsyncClient | None = None

        # The Decisions API takes choice criteria as a dict of label to description, an empty one if there is none
        criteria = labels if isinstance(labels, dict) else dict.fromkeys(labels)
        self._question: Any = {
            "type": "choice",
            "instructions": instructions,
            "criteria": {label: description or "" for label, description in criteria.items()},
        }

        outputs = list(labels)
        if min_confidence is not None:
            outputs.append(_LOW_CONFIDENCE)
        component.set_output_types(self, **dict.fromkeys(outputs, str))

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
            labels=self.labels,
            instructions=self.instructions,
            model=self.model,
            api_key=self.api_key,
            min_confidence=self.min_confidence,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    def _route(self, text: str, response: Any) -> dict[str, str]:
        """
        Picks the output for the text from the Decisions API response.

        :param text:
            The routed text.
        :param response:
            The Decisions API response for the text.
        :returns:
            A dictionary mapping `low_confidence` to the text if `min_confidence` is set and the answer's `confidence`
            is below it, otherwise mapping the picked label to the text.
        :raises ValueError:
            If the response has no answer for a configured label, for example because the prompt was blocked.
        """
        answer = (response.answers or {}).get(_QUESTION_ID)
        if answer is None or getattr(answer, "type", None) != "choice" or answer.choice not in self.labels:
            feedback = response.prompt_feedback
            reason = f" (block reason: {feedback.block_reason})" if feedback and feedback.block_reason else ""
            msg = f"The Decisions API returned no answer for one of the configured labels{reason}."
            raise ValueError(msg)
        if self.min_confidence is not None and answer.confidence < self.min_confidence:
            return {_LOW_CONFIDENCE: text}
        return {answer.choice: text}

    def run(self, text: str) -> dict[str, str]:
        """
        Routes the text to the output of the label the model picks.

        :param text:
            The text to route.
        :returns:
            A dictionary with a single key, the picked label or `low_confidence`, mapped to the input text.
        :raises TypeError:
            If `text` is not a string.
        :raises ValueError:
            If the Decisions API returns no answer for a configured label.
        """
        if not isinstance(text, str):
            msg = "GoogleGenAIDecisionsTextRouter expects a str as input."
            raise TypeError(msg)

        self.warm_up()
        assert self._client is not None  # noqa: S101  # mypy: the client is created by warm_up above

        response = self._client.decisions.create(
            model=_decisions_model_name(self.model),
            api_version=_DECISIONS_API_VERSION,
            input=text,
            questions={_QUESTION_ID: self._question},
        )
        return self._route(text=text, response=response)

    async def run_async(self, text: str) -> dict[str, str]:
        """
        Asynchronously routes the text to the output of the label the model picks.

        This is the asynchronous version of the `run` method with the same parameters and return values.

        :param text:
            The text to route.
        :returns:
            A dictionary with a single key, the picked label or `low_confidence`, mapped to the input text.
        :raises TypeError:
            If `text` is not a string.
        :raises ValueError:
            If the Decisions API returns no answer for a configured label.
        """
        if not isinstance(text, str):
            msg = "GoogleGenAIDecisionsTextRouter expects a str as input."
            raise TypeError(msg)

        await self.warm_up_async()
        assert self._async_client is not None  # noqa: S101  # mypy: the client is created by warm_up_async above

        response = await self._async_client.decisions.create(
            model=_decisions_model_name(self.model),
            api_version=_DECISIONS_API_VERSION,
            input=text,
            questions={_QUESTION_ID: self._question},
        )
        return self._route(text=text, response=response)
