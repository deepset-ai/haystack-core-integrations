# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import httpx
from haystack import Document, component, logging
from haystack.utils import Secret

from haystack_integrations.components.websearch.parallel._utils import build_headers

logger = logging.getLogger(__name__)

PARALLEL_EXTRACT_URL = "https://api.parallel.ai/v1/extract"


@component
class ParallelWebFetch:
    """
    Extract web content from URLs with Parallel and return the results as Haystack Documents.

    Successful URLs are returned as documents while per-URL failures are returned separately,
    so a failed extraction does not discard successful results. Pass the returned `session_id`
    to related searches and fetches to reuse the same Parallel session.

    You need a Parallel API key from [parallel.ai](https://parallel.ai).

    ### Usage example

    ```python
    from haystack_integrations.components.websearch.parallel import ParallelWebFetch
    from haystack.utils import Secret

    webfetch = ParallelWebFetch(api_key=Secret.from_env_var("PARALLEL_API_KEY"))
    result = webfetch.run(
        urls=["https://example.com"],
        objective="Find details about the organization",
        session_id="research-session",
    )
    documents = result["documents"]
    errors = result["errors"]
    session_id = result["session_id"]
    ```
    """

    def __init__(
        self,
        *,
        api_key: Secret = Secret.from_env_var("PARALLEL_API_KEY"),
        timeout: float = 30.0,
    ) -> None:
        """
        Initialize the ParallelWebFetch component.

        :param api_key:
            API key for Parallel. Defaults to the `PARALLEL_API_KEY` environment variable.
        :param timeout: Request timeout in seconds.
        """
        self.api_key = api_key
        self.timeout = timeout
        self._client: httpx.Client | None = None
        self._async_client: httpx.AsyncClient | None = None

    def warm_up(self) -> None:
        """
        Initialize the sync HTTP client.

        Called automatically on first use. Can be called explicitly to avoid cold-start latency.
        """
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout)

    async def warm_up_async(self) -> None:
        """
        Initialize the async HTTP client on the serving event loop.

        Called automatically on first use. Can be called explicitly to avoid cold-start latency.
        """
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(timeout=self.timeout)

    def close(self) -> None:
        """
        Release the sync HTTP client.
        """
        if self._client is not None:
            self._client.close()
            self._client = None

    async def close_async(self) -> None:
        """
        Release the async HTTP client.
        """
        if self._async_client is not None:
            await self._async_client.aclose()
            self._async_client = None

    @staticmethod
    def _build_body(
        urls: list[str],
        objective: str | None,
        search_queries: list[str] | None,
        session_id: str | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"urls": urls}
        if objective is not None:
            body["objective"] = objective
        if search_queries is not None:
            body["search_queries"] = search_queries
        if session_id is not None:
            body["session_id"] = session_id
        return body

    @component.output_types(documents=list[Document], session_id=str, errors=list[dict[str, Any]])
    def run(
        self,
        urls: list[str],
        objective: str | None = None,
        search_queries: list[str] | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Extract content from URLs using Parallel.

        The API accepts up to 20 URLs per request.

        :param urls: URLs to extract content from.
        :param objective: Natural-language description of the information to find.
        :param search_queries: Keyword queries to focus the extraction.
        :param session_id: Identifier for a related search or extraction task.
        :returns:
            A dictionary with `documents` containing successful extractions as Haystack Documents,
            `session_id` containing the session identifier returned by Parallel, and `errors`
            containing per-URL extraction errors.
        :raises httpx.HTTPStatusError: If Parallel returns an unsuccessful HTTP status.
        """
        if self._client is None:
            self.warm_up()

        response = self._client.post(  # type: ignore[union-attr]
            PARALLEL_EXTRACT_URL,
            headers=build_headers(self.api_key),
            json=self._build_body(urls, objective, search_queries, session_id),
        )
        response.raise_for_status()
        parsed = self._parse_response(response.json())

        logger.debug(
            "Parallel extracted {number_documents} documents from {number_urls} URLs",
            number_documents=len(parsed["documents"]),
            number_urls=len(urls),
        )
        return parsed

    @component.output_types(documents=list[Document], session_id=str, errors=list[dict[str, Any]])
    async def run_async(
        self,
        urls: list[str],
        objective: str | None = None,
        search_queries: list[str] | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Asynchronously extract content from URLs using Parallel.

        The API accepts up to 20 URLs per request.

        :param urls: URLs to extract content from.
        :param objective: Natural-language description of the information to find.
        :param search_queries: Keyword queries to focus the extraction.
        :param session_id: Identifier for a related search or extraction task.
        :returns:
            A dictionary with `documents` containing successful extractions as Haystack Documents,
            `session_id` containing the session identifier returned by Parallel, and `errors`
            containing per-URL extraction errors.
        :raises httpx.HTTPStatusError: If Parallel returns an unsuccessful HTTP status.
        """
        if self._async_client is None:
            await self.warm_up_async()

        response = await self._async_client.post(  # type: ignore[union-attr]
            PARALLEL_EXTRACT_URL,
            headers=build_headers(self.api_key),
            json=self._build_body(urls, objective, search_queries, session_id),
        )
        response.raise_for_status()
        parsed = self._parse_response(response.json())

        logger.debug(
            "Parallel extracted {number_documents} documents from {number_urls} URLs",
            number_documents=len(parsed["documents"]),
            number_urls=len(urls),
        )
        return parsed

    @staticmethod
    def _parse_response(response: dict[str, Any]) -> dict[str, Any]:
        """
        Convert a Parallel Extract response to Haystack Documents and per-URL errors.

        :param response: Parallel Extract response dictionary.
        :returns: Dictionary with `documents`, `session_id` and `errors` keys.
        """
        documents: list[Document] = []
        for result in response.get("results", []):
            excerpts = result.get("excerpts") or []
            content = result.get("full_content") or " ... ".join(excerpts)
            url = result.get("url", "")
            meta: dict[str, Any] = {
                "url": url,
                "title": result.get("title") or "",
            }
            if excerpts:
                meta["excerpts"] = excerpts
            publish_date = result.get("publish_date")
            if publish_date is not None:
                meta["publish_date"] = publish_date
            final_url = result.get("final_url")
            if final_url is not None and final_url != url:
                meta["final_url"] = final_url
            documents.append(Document(content=content, meta=meta))

        return {
            "documents": documents,
            "session_id": response.get("session_id") or "",
            "errors": response.get("errors") or [],
        }
