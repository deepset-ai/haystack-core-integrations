# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import httpx
from haystack import Document, component
from haystack.utils import Secret
from haystack.utils.requests_utils import async_request_with_retry, request_with_retry
from pydantic import BaseModel

from haystack_integrations.common.otari._web import _validate_web_options, _web_request_errors, _web_request_kwargs
from haystack_integrations.common.otari.utils import _resolve_api_base_url

_MAX_TOP_K = 20


class _Result(BaseModel):
    title: str
    url: str
    snippet: str


class _SearchResponse(BaseModel):
    results: list[_Result]


@component
class OtariWebSearch:
    """
    Search the web via an Otari gateway and return the results as Documents.

    The gateway needs a search tool, and the API key needs access to it.

    ### Usage example

    ```python
    from haystack_integrations.components.websearch.otari import OtariWebSearch

    result = OtariWebSearch(top_k=2).run(query="Haystack pipelines")
    print(result["documents"])
    print(result["links"])
    ```
    """

    def __init__(
        self,
        *,
        top_k: int = 5,
        api_key: Secret = Secret.from_env_var("OTARI_API_KEY"),
        api_base_url: str | None = None,
        user: str | None = None,
        end_user_budget_id: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 0,
    ) -> None:
        """
        Creates an instance of OtariWebSearch.

        :param top_k: Maximum number of results to return, from 1 to 20.
        :param api_key: Gateway key, read from `OTARI_API_KEY` by default.
        :param api_base_url: Gateway API root, defaulting to `OTARI_BASE_URL` or the hosted gateway.
        :param user: Application-provided end-user identifier, 1 to 256 characters.
        :param end_user_budget_id: Budget identifier in visible ASCII, requiring `user`.
        :param timeout: Request timeout in seconds.
        :param max_retries: Maximum retries after a failed request.

        :raises TypeError: If `top_k` is not an integer.
        :raises ValueError: If `top_k`, `user` or `end_user_budget_id` is invalid.
        """
        _validate_web_options(
            limit_name="top_k", limit=top_k, max_limit=_MAX_TOP_K, user=user, end_user_budget_id=end_user_budget_id
        )
        self.top_k = top_k
        self.api_key = api_key
        self.api_base_url = _resolve_api_base_url(api_base_url)
        self.user = user
        self.end_user_budget_id = end_user_budget_id
        self.timeout = timeout
        self.max_retries = max_retries

    @component.output_types(documents=list[Document], links=list[str])
    def run(self, query: str) -> dict[str, list[Document] | list[str]]:
        """
        Search the web.

        :param query: Search query.
        :returns: A dictionary with:
            - `documents`: Documents with the result's snippet as content, and its `title` and `url` in `meta`.
            - `links`: URLs of the results.

        :raises ValueError: If the API key is missing.
        :raises RuntimeError: If the request fails or the gateway returns an invalid response.
        """
        with _web_request_errors("search"):
            response = request_with_retry(**self._request(query))
        return self._parse_response(response)

    @component.output_types(documents=list[Document], links=list[str])
    async def run_async(self, query: str) -> dict[str, list[Document] | list[str]]:
        """
        Asynchronously search the web.

        :param query: Search query.
        :returns: A dictionary with:
            - `documents`: Documents with the result's snippet as content, and its `title` and `url` in `meta`.
            - `links`: URLs of the results.

        :raises ValueError: If the API key is missing.
        :raises RuntimeError: If the request fails or the gateway returns an invalid response.
        """
        with _web_request_errors("search"):
            response = await async_request_with_retry(**self._request(query))
        return self._parse_response(response)

    def _request(self, query: str) -> dict[str, Any]:
        return _web_request_kwargs(
            endpoint="search",
            body={"query": query, "max_results": self.top_k},
            api_key=self.api_key,
            api_base_url=self.api_base_url,
            user=self.user,
            end_user_budget_id=self.end_user_budget_id,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    def _parse_response(self, response: httpx.Response) -> dict[str, list[Document] | list[str]]:
        try:
            results = _SearchResponse.model_validate_json(response.content).results[: self.top_k]
        except ValueError:
            msg = "Invalid Otari search response."
            raise RuntimeError(msg) from None
        return {
            "documents": [Document(content=r.snippet, meta={"title": r.title, "url": r.url}) for r in results],
            "links": [r.url for r in results],
        }
