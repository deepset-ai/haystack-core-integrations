# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import Any

import httpx
from haystack import Document, component, logging
from haystack.utils import Secret
from haystack.utils.requests_utils import async_request_with_retry, request_with_retry
from pydantic import BaseModel

from haystack_integrations.common.otari._web import _validate_web_options, _web_request_errors, _web_request_kwargs
from haystack_integrations.common.otari.utils import _resolve_api_base_url

logger = logging.getLogger(__name__)

_MAX_CHARS = 50_000


class _FetchResponse(BaseModel):
    title: str = ""
    final_url: str
    text: str
    truncated: bool


@component
class OtariFetcher:
    """
    Fetch public web pages via an Otari gateway and return their text as Documents.

    The gateway needs web fetch enabled, and the API key needs access to it.

    ### Usage example

    ```python
    from haystack_integrations.components.fetchers.otari import OtariFetcher

    result = OtariFetcher().run(urls=["https://example.com"])
    print(result["documents"][0].content)
    ```
    """

    def __init__(
        self,
        *,
        max_chars: int = 10_000,
        api_key: Secret = Secret.from_env_var("OTARI_API_KEY"),
        api_base_url: str | None = None,
        user: str | None = None,
        end_user_budget_id: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 0,
    ) -> None:
        """
        Creates an instance of OtariFetcher.

        :param max_chars: Maximum number of text characters to return per page, from 1 to 50,000.
        :param api_key: Gateway key, read from `OTARI_API_KEY` by default.
        :param api_base_url: Gateway API root, defaulting to `OTARI_BASE_URL` or the hosted gateway.
        :param user: Application-provided end-user identifier, 1 to 256 characters.
        :param end_user_budget_id: Budget identifier in visible ASCII, requiring `user`.
        :param timeout: Request timeout in seconds.
        :param max_retries: Maximum retries after a failed request.

        :raises TypeError: If `max_chars` is not an integer.
        :raises ValueError: If `max_chars`, `user` or `end_user_budget_id` is invalid.
        """
        _validate_web_options(
            limit_name="max_chars",
            limit=max_chars,
            max_limit=_MAX_CHARS,
            user=user,
            end_user_budget_id=end_user_budget_id,
        )
        self.max_chars = max_chars
        self.api_key = api_key
        self.api_base_url = _resolve_api_base_url(api_base_url)
        self.user = user
        self.end_user_budget_id = end_user_budget_id
        self.timeout = timeout
        self.max_retries = max_retries

    @component.output_types(documents=list[Document], meta=dict[str, Any])
    def run(self, urls: list[str]) -> dict[str, Any]:
        """
        Fetch web pages, one request per URL.

        :param urls: Public HTTP or HTTPS URLs to fetch.
        :returns: A dictionary with:
            - `documents`: One Document per fetched page, with the page's text as content. Its `meta` contains the
              `title`, the `url` after redirects, and whether the text is `truncated`.
            - `meta`: A dictionary with `failures`, a list of `{"url": ..., "error": ...}` for pages not fetched.

        :raises ValueError: If the API key is missing.
        :raises RuntimeError: If none of the pages could be fetched.
        """
        return self._collect(urls, [self._fetch(url) for url in urls])

    @component.output_types(documents=list[Document], meta=dict[str, Any])
    async def run_async(self, urls: list[str]) -> dict[str, Any]:
        """
        Asynchronously fetch web pages, with one concurrent request per URL.

        :param urls: Public HTTP or HTTPS URLs to fetch.
        :returns: A dictionary with:
            - `documents`: One Document per fetched page, with the page's text as content. Its `meta` contains the
              `title`, the `url` after redirects, and whether the text is `truncated`.
            - `meta`: A dictionary with `failures`, a list of `{"url": ..., "error": ...}` for pages not fetched.

        :raises ValueError: If the API key is missing.
        :raises RuntimeError: If none of the pages could be fetched.
        """
        return self._collect(urls, await asyncio.gather(*(self._fetch_async(url) for url in urls)))

    def _fetch(self, url: str) -> Document | RuntimeError:
        try:
            with _web_request_errors("fetch"):
                response = request_with_retry(**self._request(url))
            return self._parse_response(response)
        except RuntimeError as error:
            return error

    async def _fetch_async(self, url: str) -> Document | RuntimeError:
        try:
            with _web_request_errors("fetch"):
                response = await async_request_with_retry(**self._request(url))
            return self._parse_response(response)
        except RuntimeError as error:
            return error

    def _request(self, url: str) -> dict[str, Any]:
        return _web_request_kwargs(
            endpoint="fetch",
            body={"url": url, "max_chars": self.max_chars},
            api_key=self.api_key,
            api_base_url=self.api_base_url,
            user=self.user,
            end_user_budget_id=self.end_user_budget_id,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    def _parse_response(self, response: httpx.Response) -> Document:
        try:
            page = _FetchResponse.model_validate_json(response.content)
        except ValueError:
            msg = "Invalid Otari fetch response."
            raise RuntimeError(msg) from None
        return Document(
            content=page.text[: self.max_chars],
            meta={
                "title": page.title,
                "url": page.final_url,
                "truncated": page.truncated or len(page.text) > self.max_chars,
            },
        )

    @staticmethod
    def _collect(urls: list[str], results: list[Document | RuntimeError]) -> dict[str, Any]:
        documents = [result for result in results if isinstance(result, Document)]
        failures = []
        for url, result in zip(urls, results, strict=True):
            if isinstance(result, RuntimeError):
                if not documents:
                    raise result
                logger.warning("Could not fetch {url}: {error}", url=url, error=result)
                failures.append({"url": url, "error": str(result)})
        return {"documents": documents, "meta": {"failures": failures}}
