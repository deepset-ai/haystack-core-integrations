# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from haystack import Document, component, default_from_dict, default_to_dict, logging
from haystack.utils import Secret
from web_router import AsyncWebRouter, ConfigurationError, SearchResponse, WebRouter

logger = logging.getLogger(__name__)

_CONFIGURATION_ERROR = (
    "WebRouter provider configuration failed. Configure API keys through this component's provider_keys mapping, "
    "for example provider_keys={'tavily': Secret.from_env_var('TAVILY_API_KEY')}. "
    "Environment credentials are not discovered automatically. Only keyless and API-key-only providers "
    "can be configured here; providers needing other constructor credentials or settings are not supported."
)


@component
class WebRouterWebSearch:
    """
    Searches the web with WebRouter and returns the results as Haystack Documents.

    [WebRouter](https://github.com/Nimbleway/webrouter) is an open-source library that puts one interface in front
    of several web search providers. Each call goes to one provider and falls back to the next one if it fails.

    No API key is required. By default only keyless providers are used; credentials in the process environment
    are not discovered automatically. To use a keyed provider, pass its key explicitly through `provider_keys`,
    for example `provider_keys={"tavily": Secret.from_env_var("TAVILY_API_KEY")}`. Only the named Secrets are resolved.
    This component accepts only keyless or API-key-only provider configuration. Each `provider_keys` entry
    is forwarded as `api_key`; other constructor credentials and settings are not exposed.
    With WebRouter 0.17, API-key configuration is available for `nimble`, `tavily`, `you`, `brave`, `exa`,
    `parallel`, `perplexity`, `linkup`, `seltz`, `webiq`, `octen`, `keirolabs`, `keenable`, `deepseek`,
    `valyu`, `specstream`, `firecrawl` and `apify`; `you-mcp`, `exa-mcp` and `parallel-mcp` work keylessly.
    `agentcore` and the LiteLLM proxy providers need additional credentials or endpoint settings and cannot
    be configured through this component.

    See the [WebRouter documentation](https://docs.webrouter.net) for the providers.

    ### Usage example

    ```python
    from haystack_integrations.components.websearch.webrouter import WebRouterWebSearch

    websearch = WebRouterWebSearch(top_k=5)
    result = websearch.run(query="What is Haystack by deepset?")
    documents = result["documents"]
    links = result["links"]
    ```
    """

    def __init__(
        self,
        top_k: int | None = 10,
        provider: str | None = None,
        search_params: dict[str, Any] | None = None,
        *,
        provider_keys: dict[str, Secret] | None = None,
    ) -> None:
        """
        Initialize the WebRouterWebSearch component.

        :param top_k:
            Maximum number of results to return. `None` leaves the number to the provider.
        :param provider:
            Name of the provider to send every search to, for example `"tavily"` or `"exa"`. If not set, WebRouter
            picks one among the providers available and falls back to the next one if a call fails.
        :param search_params:
            Additional keyword arguments passed to `WebRouter.search`, such as `include_domains`,
            `exclude_domains`, `recency`, `country`, `search_depth` or `timeout`.
            A `max_results` key here takes precedence over `top_k`.
            See the [WebRouter search reference](https://docs.webrouter.net) for the full list.
        :param provider_keys:
            Explicit mapping of provider names to API key Secrets. Resolved during warm-up and passed as
            WebRouter's `provider_config`; omitted providers receive no credentials from the environment.
        """
        self.top_k = top_k
        self.provider_keys = provider_keys.copy() if provider_keys is not None else None
        self.provider = provider
        self.search_params = search_params
        self._router: WebRouter | None = None
        self._async_router: AsyncWebRouter | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the component, retaining Secret references rather than resolved keys."""
        return default_to_dict(
            self,
            top_k=self.top_k,
            provider=self.provider,
            search_params=self.search_params,
            provider_keys=(
                {name: key.to_dict() for name, key in self.provider_keys.items()}
                if self.provider_keys is not None
                else None
            ),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WebRouterWebSearch":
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
                self.provider or "auto",
                use_environment=False,
                provider_config={
                    name: {"api_key": key.resolve_value()} for name, key in (self.provider_keys or {}).items()
                },
            )

    async def warm_up_async(self) -> None:
        """Initialize the WebRouter async client."""
        if self._async_router is None:
            self._async_router = AsyncWebRouter(
                self.provider or "auto",
                use_environment=False,
                provider_config={
                    name: {"api_key": key.resolve_value()} for name, key in (self.provider_keys or {}).items()
                },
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

    @component.output_types(documents=list[Document], links=list[str])
    def run(self, query: str, search_params: dict[str, Any] | None = None) -> dict[str, list[Document] | list[str]]:
        """
        Search the web with WebRouter and return the results as Documents.

        :param query:
            Search query.
        :param search_params:
            Optional per-run override of the search parameters.
            If provided, fully replaces the init-time `search_params`.
        :returns: A dictionary with:
            - `documents`: One Document per result. `content` holds the fullest text the provider returned for
              the result, and `meta` holds `title`, `url`, `provider` and, when known, `published_date`.
            - `links`: The URLs of the results.
        :raises web_router.ConfigurationError:
            The selected provider cannot be configured; supported API keys are supplied through `provider_keys`.
        :raises web_router.WebRouterError:
            No provider can serve the search or the backend request fails.
        """
        self.warm_up()
        assert self._router is not None  # noqa: S101

        try:
            response = self._router.search(query, **self._params(search_params))
        except ConfigurationError as error:
            raise ConfigurationError(_CONFIGURATION_ERROR) from error
        return self._parse_response(response)

    @component.output_types(documents=list[Document], links=list[str])
    async def run_async(
        self, query: str, search_params: dict[str, Any] | None = None
    ) -> dict[str, list[Document] | list[str]]:
        """
        Asynchronously search the web with WebRouter and return the results as Documents.

        :param query:
            Search query.
        :param search_params:
            Optional per-run override of the search parameters.
            If provided, fully replaces the init-time `search_params`.
        :returns: A dictionary with:
            - `documents`: One Document per result. `content` holds the fullest text the provider returned for
              the result, and `meta` holds `title`, `url`, `provider` and, when known, `published_date`.
            - `links`: The URLs of the results.
        :raises web_router.ConfigurationError:
            The selected provider cannot be configured; supported API keys are supplied through `provider_keys`.
        :raises web_router.WebRouterError:
            No provider can serve the search or the backend request fails.
        """
        await self.warm_up_async()
        assert self._async_router is not None  # noqa: S101

        try:
            response = await self._async_router.search(query, **self._params(search_params))
        except ConfigurationError as error:
            raise ConfigurationError(_CONFIGURATION_ERROR) from error
        return self._parse_response(response)

    def _params(self, search_params: dict[str, Any] | None) -> dict[str, Any]:
        params = (search_params if search_params is not None else self.search_params or {}).copy()
        if "max_results" not in params and self.top_k is not None:
            params["max_results"] = self.top_k
        # WebRouter also lists matching data API endpoints by default; this component does not return them.
        params.setdefault("data_apis", False)
        return params

    @staticmethod
    def _parse_response(response: SearchResponse) -> dict[str, list[Document] | list[str]]:
        documents: list[Document] = []
        links: list[str] = []
        for result in response.results:
            meta: dict[str, Any] = {"title": result.title, "url": result.url, "provider": response.provider}
            if result.published_date:
                meta["published_date"] = result.published_date
            documents.append(Document(content=result.content, meta=meta, score=result.score))
            links.append(result.url)

        logger.debug(
            "WebRouter returned {number_documents} documents from {provider} for the query '{query}'",
            number_documents=len(documents),
            provider=response.provider,
            query=response.query,
        )
        return {"documents": documents, "links": links}
