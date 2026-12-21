# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from haystack import Document, component
from typing_extensions import TypedDict

from haystack_integrations.common.anysearch._client import AnySearchError, _AnySearchComponent

from .websearch import _MAX_RESULTS, AnySearchQuery, _search_body, _search_result

_MAX_BATCH_SIZE = 5


class AnySearchBatchResult(TypedDict):
    """One search outcome with its documents, links and optional error."""

    documents: list[Document]
    links: list[str]
    error: str | None


class _BatchOutput(TypedDict):
    results: list[AnySearchBatchResult]


def _validate_queries(queries: list[AnySearchQuery]) -> None:
    if not isinstance(queries, list):
        msg = "queries must be a list."
        raise TypeError(msg)
    if not 1 <= len(queries) <= _MAX_BATCH_SIZE:
        msg = "queries must contain between 1 and 5 items."
        raise ValueError(msg)


def _batch_body(query: AnySearchQuery) -> dict[str, Any]:
    if not isinstance(query, dict):
        msg = "Each search query must be a dictionary."
        raise TypeError(msg)
    return _search_body(
        query.get("query", ""),
        query.get("top_k", _MAX_RESULTS),
        query.get("tag"),
        query.get("params"),
        query.get("zone"),
        query.get("language"),
    )


@component
class AnySearchBatchSearch(_AnySearchComponent):
    """
    Run independent AnySearch queries concurrently and preserve input order.

    ### Usage example

    ```python
    from haystack_integrations.components.websearch.anysearch import AnySearchBatchSearch

    outcome = AnySearchBatchSearch().run(queries=[{"query": "Haystack pipelines"}, {"query": "Haystack agents"}])
    print(outcome["results"][0]["links"])
    ```
    """

    @component.output_types(results=list[AnySearchBatchResult])
    def run(self, queries: list[AnySearchQuery]) -> _BatchOutput:
        """
        Dispatch concurrent search requests.

        :param queries: One to five general or vertical search queries.
        :returns: A dictionary with `results` in input order. Each result has `documents`, `links`, and `error`.
        :raises ValueError: The batch size is outside the supported range.
        """
        _validate_queries(queries)
        self.warm_up()
        with ThreadPoolExecutor(max_workers=len(queries)) as executor:
            return {"results": list(executor.map(self._search, queries))}

    @component.output_types(results=list[AnySearchBatchResult])
    async def run_async(self, queries: list[AnySearchQuery]) -> _BatchOutput:
        """
        Dispatch concurrent search requests using native async HTTP.

        :param queries: One to five general or vertical search queries.
        :returns: A dictionary with `results` in input order. Each result has `documents`, `links`, and `error`.
        :raises ValueError: The batch size is outside the supported range.
        """
        _validate_queries(queries)
        self.warm_up()
        return {"results": await asyncio.gather(*(self._search_async(query) for query in queries))}

    def _search(self, query: AnySearchQuery) -> AnySearchBatchResult:
        try:
            payload = _batch_body(query)
            result = _search_result(self._request("POST", "search", json=payload), payload["max_results"])
        except (AnySearchError, TypeError, ValueError) as error:
            return {"documents": [], "links": [], "error": str(error)}
        return {**result, "error": None}

    async def _search_async(self, query: AnySearchQuery) -> AnySearchBatchResult:
        try:
            payload = _batch_body(query)
            result = _search_result(await self._request_async("POST", "search", json=payload), payload["max_results"])
        except (AnySearchError, TypeError, ValueError) as error:
            return {"documents": [], "links": [], "error": str(error)}
        return {**result, "error": None}
