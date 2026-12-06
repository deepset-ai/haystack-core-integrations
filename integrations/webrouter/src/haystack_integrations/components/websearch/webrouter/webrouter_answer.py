# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from haystack import Document, component, default_from_dict, default_to_dict, logging
from haystack.utils import Secret
from web_router import AnswerResponse, AsyncWebRouter, ConfigurationError, NoAnswerProviderError, WebRouter

logger = logging.getLogger(__name__)

_CONFIGURATION_ERROR = (
    "No WebRouter answer provider is configured. Answer providers need an API key: pass one through this "
    "component's provider_keys mapping, for example "
    "provider_keys={'perplexity': Secret.from_env_var('PERPLEXITY_API_KEY')}. "
    "Environment credentials are not discovered automatically."
)


@component
class WebRouterAnswer:
    """
    Answers a question from the web with WebRouter and returns the answer with the sources it cites.

    [WebRouter](https://github.com/Nimbleway/webrouter) is an open-source library that puts one interface in front
    of several web search, extraction and answer providers. The answer provider searches the web and writes the
    answer itself in one call; this component returns it unchanged, with each cited source as a Document.

    Answer providers need an API key. Credentials in the process environment are not discovered automatically:
    pass each key explicitly through `provider_keys`, for example
    `provider_keys={"perplexity": Secret.from_env_var("PERPLEXITY_API_KEY")}`. Only the named Secrets are
    resolved, and each entry is forwarded as `api_key`. With WebRouter 0.17 the answer providers are
    `perplexity`, `parallel`, `linkup`, `you`, `exa` and `brave`. If `provider` is not set, WebRouter tries the
    configured answer providers in its ranked order and falls back to the next one if a call fails; each
    provider that is called is billed by its vendor.

    See the [WebRouter documentation](https://docs.webrouter.net) for the providers.

    ### Usage example

    ```python
    from haystack.utils import Secret
    from haystack_integrations.components.websearch.webrouter import WebRouterAnswer

    answerer = WebRouterAnswer(
        provider="perplexity",
        provider_keys={"perplexity": Secret.from_env_var("PERPLEXITY_API_KEY")},
    )
    result = answerer.run(query="What is Haystack by deepset?")
    print(result["answer"])
    for document in result["documents"]:
        print(document.meta["url"])
    ```
    """

    def __init__(
        self,
        provider: str | None = None,
        answer_params: dict[str, Any] | None = None,
        *,
        provider_keys: dict[str, Secret] | None = None,
    ) -> None:
        """
        Initialize the WebRouterAnswer component.

        :param provider:
            Name of the answer provider to send every question to, for example `"perplexity"` or `"exa"`. If not
            set, WebRouter tries the answer providers configured in `provider_keys` in its ranked order.
        :param answer_params:
            Additional keyword arguments passed to `WebRouter.answer`, such as `include_domains`,
            `exclude_domains`, `recency`, `country`, `locale`, `provider_options` or `timeout`.
            See the [WebRouter documentation](https://docs.webrouter.net) for the full list.
        :param provider_keys:
            Explicit mapping of provider names to API key Secrets. Resolved during warm-up and passed as
            WebRouter's `provider_config`; omitted providers receive no credentials from the environment.
        """
        self.provider = provider
        self.answer_params = answer_params
        self.provider_keys = provider_keys.copy() if provider_keys is not None else None
        self._router: WebRouter | None = None
        self._async_router: AsyncWebRouter | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the component, retaining Secret references rather than resolved keys."""
        return default_to_dict(
            self,
            provider=self.provider,
            answer_params=self.answer_params,
            provider_keys=(
                {name: key.to_dict() for name, key in self.provider_keys.items()}
                if self.provider_keys is not None
                else None
            ),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WebRouterAnswer":
        """Deserialize the component and its nested provider key Secrets."""
        parameters = data.get("init_parameters", {}).copy()
        if parameters.get("provider_keys") is not None:
            parameters["provider_keys"] = {
                name: Secret.from_dict(key) for name, key in parameters["provider_keys"].items()
            }
        return default_from_dict(cls, {**data, "init_parameters": parameters})

    def warm_up(self) -> None:
        """
        Initialize the WebRouter sync client.

        Called automatically on first use. Can be called explicitly to avoid cold-start latency.
        """
        if self._router is None:
            self._router = WebRouter(
                self.provider or "auto", use_environment=False, provider_config=self._provider_config()
            )

    async def warm_up_async(self) -> None:
        """Initialize the WebRouter async client."""
        if self._async_router is None:
            self._async_router = AsyncWebRouter(
                self.provider or "auto", use_environment=False, provider_config=self._provider_config()
            )

    def close(self) -> None:
        """Close the WebRouter sync client."""
        if self._router is not None:
            self._router.close()
            self._router = None

    async def close_async(self) -> None:
        """Close the WebRouter async client."""
        if self._async_router is not None:
            await self._async_router.aclose()
            self._async_router = None

    @component.output_types(answer=str, documents=list[Document], meta=dict[str, Any])
    def run(self, query: str, answer_params: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Answer a question from the web with WebRouter.

        :param query:
            The question to answer.
        :param answer_params:
            Optional per-run override of the answer parameters.
            If provided, fully replaces the init-time `answer_params`.
        :returns: A dictionary with:
            - `answer`: The answer the provider wrote, or an empty string if it returned none.
            - `documents`: One Document per cited source. `content` holds the passage the provider quoted, when it
              quoted one, and `meta` holds `url`, `title` and `provider`.
            - `meta`: `provider`, `outcome` (`"complete"` or `"partial"`) and, when the provider returns one,
              `request_id`.
        :raises web_router.ConfigurationError:
            No answer provider is configured, or the selected one cannot be configured; API keys are supplied
            through `provider_keys`.
        :raises web_router.WebRouterError:
            No provider can answer or the backend request fails.
        """
        self.warm_up()
        assert self._router is not None  # noqa: S101

        try:
            response = self._router.answer(query, **self._params(answer_params))
        except (ConfigurationError, NoAnswerProviderError) as error:
            raise ConfigurationError(_CONFIGURATION_ERROR) from error
        return self._parse_response(response)

    @component.output_types(answer=str, documents=list[Document], meta=dict[str, Any])
    async def run_async(self, query: str, answer_params: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Asynchronously answer a question from the web with WebRouter.

        :param query:
            The question to answer.
        :param answer_params:
            Optional per-run override of the answer parameters.
            If provided, fully replaces the init-time `answer_params`.
        :returns: A dictionary with:
            - `answer`: The answer the provider wrote, or an empty string if it returned none.
            - `documents`: One Document per cited source. `content` holds the passage the provider quoted, when it
              quoted one, and `meta` holds `url`, `title` and `provider`.
            - `meta`: `provider`, `outcome` (`"complete"` or `"partial"`) and, when the provider returns one,
              `request_id`.
        :raises web_router.ConfigurationError:
            No answer provider is configured, or the selected one cannot be configured; API keys are supplied
            through `provider_keys`.
        :raises web_router.WebRouterError:
            No provider can answer or the backend request fails.
        """
        await self.warm_up_async()
        assert self._async_router is not None  # noqa: S101

        try:
            response = await self._async_router.answer(query, **self._params(answer_params))
        except (ConfigurationError, NoAnswerProviderError) as error:
            raise ConfigurationError(_CONFIGURATION_ERROR) from error
        return self._parse_response(response)

    def _provider_config(self) -> dict[str, dict[str, Any]]:
        return {name: {"api_key": key.resolve_value()} for name, key in (self.provider_keys or {}).items()}

    def _params(self, answer_params: dict[str, Any] | None) -> dict[str, Any]:
        return (answer_params if answer_params is not None else self.answer_params or {}).copy()

    @staticmethod
    def _parse_response(response: AnswerResponse) -> dict[str, Any]:
        documents = [
            Document(
                content=citation.snippet or None,
                meta={"url": citation.url, "title": citation.title, "provider": response.provider},
            )
            for citation in response.citations
        ]
        meta: dict[str, Any] = {"provider": response.provider, "outcome": response.outcome}
        if response.request_id:
            meta["request_id"] = response.request_id

        logger.debug(
            "WebRouter answer from {provider} cites {number_documents} sources for the query '{query}'",
            provider=response.provider,
            number_documents=len(documents),
            query=response.query,
        )
        return {"answer": response.answer or "", "documents": documents, "meta": meta}
