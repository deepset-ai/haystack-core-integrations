# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Literal

from haystack import Document, component, default_from_dict, default_to_dict, logging
from haystack.utils import Secret
from web_router import AsyncWebRouter, ConfigurationError, ExtractResponse, WebRouter

logger = logging.getLogger(__name__)

_CONFIGURATION_ERROR = (
    "WebRouter provider configuration failed. Configure API keys through this component's provider_keys mapping, "
    "for example provider_keys={'tavily': Secret.from_env_var('TAVILY_API_KEY')}. "
    "Environment credentials are not discovered automatically. Only keyless and API-key-only providers "
    "can be configured here; providers needing other constructor credentials or settings are not supported."
)


@component
class WebRouterFetcher:
    """
    Fetches web pages with WebRouter and returns their main content as Haystack Documents.

    [WebRouter](https://github.com/Nimbleway/webrouter) is an open-source library that puts one interface in front
    of several page extraction providers. Each call goes to one provider and falls back to the next one if it fails.

    No API key is required. By default only keyless providers are used; credentials in the process environment
    are not discovered automatically. To use a keyed provider, pass its key explicitly through `provider_keys`,
    for example `provider_keys={"tavily": Secret.from_env_var("TAVILY_API_KEY")}`. Only the named Secrets are resolved.
    This component accepts only keyless or API-key-only provider configuration. Each `provider_keys` entry
    is forwarded as `api_key`; other constructor credentials and settings are not exposed.
    With WebRouter 0.17, API-key configuration is available for `nimble`, `tavily`, `exa`, `linkup`,
    `firecrawl`, `webiq`, `keenable`, `deepseek`, `specstream`, `apify` and `browserbase`; keyless routing
    and keyless providers such as `jina` are also available. `oxylabs` (username/password or `web_api_key`)
    and `brightdata` (token plus zone) cannot be configured through this component.

    See the [WebRouter documentation](https://docs.webrouter.net) for the providers.

    ### Usage example

    ```python
    from haystack_integrations.components.fetchers.webrouter import WebRouterFetcher

    fetcher = WebRouterFetcher()
    result = fetcher.run(urls=["https://haystack.deepset.ai"])
    documents = result["documents"]
    failures = result["meta"]["failures"]
    ```
    """

    def __init__(
        self,
        provider: str | None = None,
        *,
        content_format: Literal["markdown", "html", "text"] = "markdown",
        extract_params: dict[str, Any] | None = None,
        provider_keys: dict[str, Secret] | None = None,
    ) -> None:
        """
        Initialize the WebRouterFetcher component.

        :param provider:
            Name of the provider to send every fetch to, for example `"firecrawl"` or `"tavily"`. If not set,
            WebRouter picks one among the providers available and falls back to the next one if a call fails.
        :param content_format:
            Representation of each page in the Document content: `"markdown"`, `"html"` or `"text"`.
            A provider that cannot return the requested format is skipped, or raises an error when set as `provider`.
        :param extract_params:
            Additional keyword arguments passed to `WebRouter.extract`, such as `timeout` or `provider_options`.
            A `format` key here takes precedence over `content_format`.
            See the [WebRouter extract reference](https://docs.webrouter.net) for the full list.
        :param provider_keys:
            Explicit mapping of provider names to API key Secrets. Resolved during warm-up and passed as
            WebRouter's `provider_config`; omitted providers receive no credentials from the environment.
        """
        self.provider_keys = provider_keys.copy() if provider_keys is not None else None
        self.provider = provider
        self.content_format = content_format
        self.extract_params = extract_params
        self._router: WebRouter | None = None
        self._async_router: AsyncWebRouter | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the component, retaining Secret references rather than resolved keys."""
        return default_to_dict(
            self,
            provider=self.provider,
            content_format=self.content_format,
            extract_params=self.extract_params,
            provider_keys=(
                {name: key.to_dict() for name, key in self.provider_keys.items()}
                if self.provider_keys is not None
                else None
            ),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WebRouterFetcher":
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

    @component.output_types(documents=list[Document], meta=dict[str, Any])
    def run(self, urls: list[str], extract_params: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Fetch the given URLs with WebRouter and return their content as Documents.

        Fetching several URLs can partly succeed: the pages that could not be read are logged as warnings and listed
        in `meta["failures"]`.

        :param urls:
            URLs to fetch.
        :param extract_params:
            Optional per-run override of the extract parameters.
            If provided, fully replaces the init-time `extract_params`.
        :returns: A dictionary with:
            - `documents`: One Document per page that was read, with `url`, `title`, `provider` and, when known,
              `published_date` in `meta`.
            - `meta`: Request-level metadata: `provider`, the provider that served the call, and `failures`,
              a list of `{"url": ..., "error": ...}` for the URLs that could not be read.
        :raises web_router.ConfigurationError:
            The selected provider cannot be configured; supported API keys are supplied through `provider_keys`.
        :raises web_router.WebRouterError:
            If no URL could be read, or no provider could serve the call.
        """
        if not urls:
            return {"documents": [], "meta": {"provider": None, "failures": []}}
        self.warm_up()
        assert self._router is not None  # noqa: S101

        try:
            response = self._router.extract(urls, **self._params(extract_params))
        except ConfigurationError as error:
            raise ConfigurationError(_CONFIGURATION_ERROR) from error
        return self._parse_response(response)

    @component.output_types(documents=list[Document], meta=dict[str, Any])
    async def run_async(self, urls: list[str], extract_params: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Asynchronously fetch the given URLs with WebRouter and return their content as Documents.

        Fetching several URLs can partly succeed: the pages that could not be read are logged as warnings and listed
        in `meta["failures"]`.

        :param urls:
            URLs to fetch.
        :param extract_params:
            Optional per-run override of the extract parameters.
            If provided, fully replaces the init-time `extract_params`.
        :returns: A dictionary with:
            - `documents`: One Document per page that was read, with `url`, `title`, `provider` and, when known,
              `published_date` in `meta`.
            - `meta`: Request-level metadata: `provider`, the provider that served the call, and `failures`,
              a list of `{"url": ..., "error": ...}` for the URLs that could not be read.
        :raises web_router.ConfigurationError:
            The selected provider cannot be configured; supported API keys are supplied through `provider_keys`.
        :raises web_router.WebRouterError:
            If no URL could be read, or no provider could serve the call.
        """
        if not urls:
            return {"documents": [], "meta": {"provider": None, "failures": []}}
        await self.warm_up_async()
        assert self._async_router is not None  # noqa: S101

        try:
            response = await self._async_router.extract(urls, **self._params(extract_params))
        except ConfigurationError as error:
            raise ConfigurationError(_CONFIGURATION_ERROR) from error
        return self._parse_response(response)

    def _params(self, extract_params: dict[str, Any] | None) -> dict[str, Any]:
        params = (extract_params if extract_params is not None else self.extract_params or {}).copy()
        params.setdefault("format", self.content_format)
        # WebRouter also lists matching data API endpoints by default; this component does not return them.
        params.setdefault("data_apis", False)
        return params

    @staticmethod
    def _parse_response(response: ExtractResponse) -> dict[str, Any]:
        documents: list[Document] = []
        for page in response.documents:
            meta: dict[str, Any] = {"url": page.url, "title": page.title, "provider": response.provider}
            if page.published_date:
                meta["published_date"] = page.published_date
            documents.append(Document(content=page.content, meta=meta))

        failures = [{"url": failure.url, "error": failure.error} for failure in response.failures]
        for failure in failures:
            logger.warning("WebRouter could not fetch {url}: {error}", url=failure["url"], error=failure["error"])

        return {"documents": documents, "meta": {"provider": response.provider, "failures": failures}}
