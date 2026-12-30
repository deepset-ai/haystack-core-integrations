# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from itertools import repeat
from typing import Any

from haystack import Document, component
from typing_extensions import TypedDict

from haystack_integrations.common.anysearch._client import AnySearchError, _AnySearchComponent

from .discovery import _search_catalog_params
from .websearch import _MAX_RESULTS, AnySearchQuery, _apply_catalog, _search_body, _search_result

_MAX_BATCH_SIZE = 5
_BatchRequest = dict[str, Any] | TypeError | ValueError
_CatalogResult = dict[str, Any] | AnySearchError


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


def _batch_body(query: AnySearchQuery) -> _BatchRequest:
    try:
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
    except (TypeError, ValueError) as error:
        return error


def _batch_catalog_params(requests: list[_BatchRequest]) -> list[tuple[str, str]]:
    return _search_catalog_params(
        request["tag"] for request in requests if isinstance(request, dict) and "tag" in request
    )


def _needs_separate_catalogs(catalog: _CatalogResult, domains: list[str]) -> bool:
    # The API can reject the entire lookup if one domain in a batch is unknown.
    return len(domains) > 1 and isinstance(catalog, AnySearchError) and catalog.status_code == HTTPStatus.BAD_REQUEST


def _validate_payload(request: _BatchRequest, catalogs: dict[str, _CatalogResult]) -> dict[str, Any]:
    if isinstance(request, (TypeError, ValueError)):
        raise request
    if tag := request.get("tag"):
        _apply_catalog(request, catalogs[tag.partition(".")[0]])
    return request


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

        :param queries: One to five general or vertical search queries. Vertical queries share a live catalog lookup.
        :returns: A dictionary with `results` in input order. Each result has `documents`, `links`, and `error`.
        :raises ValueError: The batch size is outside the supported range.
        """
        _validate_queries(queries)
        self.warm_up()
        requests = [_batch_body(query) for query in queries]
        params = _batch_catalog_params(requests)
        domains = [domain for _, domain in params]
        with ThreadPoolExecutor(max_workers=len(requests)) as executor:
            catalog = self._load_catalog(params)
            catalogs = dict.fromkeys(domains, catalog)
            if _needs_separate_catalogs(catalog, domains):
                by_domain = executor.map(self._load_catalog, ([param] for param in params))
                catalogs = dict(zip(domains, by_domain, strict=True))
            return {"results": list(executor.map(self._search, requests, repeat(catalogs)))}

    @component.output_types(results=list[AnySearchBatchResult])
    async def run_async(self, queries: list[AnySearchQuery]) -> _BatchOutput:
        """
        Dispatch concurrent search requests using native async HTTP.

        :param queries: One to five general or vertical search queries. Vertical queries share a live catalog lookup.
        :returns: A dictionary with `results` in input order. Each result has `documents`, `links`, and `error`.
        :raises ValueError: The batch size is outside the supported range.
        """
        _validate_queries(queries)
        self.warm_up()
        requests = [_batch_body(query) for query in queries]
        params = _batch_catalog_params(requests)
        domains = [domain for _, domain in params]
        catalog = await self._load_catalog_async(params)
        catalogs = dict.fromkeys(domains, catalog)
        if _needs_separate_catalogs(catalog, domains):
            by_domain = await asyncio.gather(*(self._load_catalog_async([param]) for param in params))
            catalogs = dict(zip(domains, by_domain, strict=True))
        return {"results": await asyncio.gather(*(self._search_async(request, catalogs) for request in requests))}

    def _load_catalog(self, params: list[tuple[str, str]]) -> _CatalogResult:
        try:
            return self._request("GET", "sub-domains", params=params) if params else {}
        except AnySearchError as error:
            return error

    async def _load_catalog_async(self, params: list[tuple[str, str]]) -> _CatalogResult:
        try:
            return await self._request_async("GET", "sub-domains", params=params) if params else {}
        except AnySearchError as error:
            return error

    def _search(self, request: _BatchRequest, catalogs: dict[str, _CatalogResult]) -> AnySearchBatchResult:
        try:
            payload = _validate_payload(request, catalogs)
            result = _search_result(self._request("POST", "search", json=payload), payload["max_results"])
        except (AnySearchError, TypeError, ValueError) as error:
            return {"documents": [], "links": [], "error": str(error)}
        return {**result, "error": None}

    async def _search_async(self, request: _BatchRequest, catalogs: dict[str, _CatalogResult]) -> AnySearchBatchResult:
        try:
            payload = _validate_payload(request, catalogs)
            result = _search_result(await self._request_async("POST", "search", json=payload), payload["max_results"])
        except (AnySearchError, TypeError, ValueError) as error:
            return {"documents": [], "links": [], "error": str(error)}
        return {**result, "error": None}
