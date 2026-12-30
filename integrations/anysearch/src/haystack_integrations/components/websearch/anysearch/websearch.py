# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any, NotRequired

from haystack import Document, component
from haystack.utils import Secret
from typing_extensions import TypedDict

from haystack_integrations.common.anysearch._client import (
    _DEFAULT_API_KEY,
    AnySearchError,
    _AnySearchComponent,
    _is_http_url,
)

from .discovery import (
    _parameter_condition,
    _parameter_conditions,
    _parameter_is_inapplicable,
    _search_catalog_params,
    _vertical_parameters,
)

_MAX_RESULTS = 10


class AnySearchQuery(TypedDict):
    """A query and optional REST search fields for AnySearch batch search."""

    query: str
    top_k: NotRequired[int]
    tag: NotRequired[str]
    params: NotRequired[dict[str, Any]]
    zone: NotRequired[str]
    language: NotRequired[str]


class _SearchResult(TypedDict):
    documents: list[Document]
    links: list[str]


def _validate_top_k(top_k: int) -> None:
    if type(top_k) is not int:
        msg = "top_k must be an integer."
        raise TypeError(msg)
    if not 1 <= top_k <= _MAX_RESULTS:
        msg = "top_k must be between 1 and 10."
        raise ValueError(msg)


def _search_body(
    query: str,
    top_k: int,
    tag: str | None,
    params: dict[str, Any] | None,
    zone: str | None,
    language: str | None,
) -> dict[str, Any]:
    if not isinstance(query, str):
        msg = "query must be a string."
        raise TypeError(msg)
    if not query.strip():
        msg = "query must not be blank."
        raise ValueError(msg)
    _validate_top_k(top_k)
    if tag is not None:
        if not isinstance(tag, str):
            msg = "tag must be a string."
            raise TypeError(msg)
        domain, _, capability = tag.partition(".")
        if not domain.strip() or not capability.strip():
            msg = "tag must be a complete AnySearch vertical such as 'code.doc'."
            raise ValueError(msg)
    if params is not None:
        if not isinstance(params, dict):
            msg = "params must be a dictionary."
            raise TypeError(msg)
        if not tag:
            msg = "params require a vertical search tag."
            raise ValueError(msg)
        if any(not isinstance(name, str) for name in params):
            msg = "Vertical search parameter names must be strings."
            raise TypeError(msg)
        if any(value is None for value in params.values()):
            msg = "Vertical search parameters must not be null."
            raise ValueError(msg)

    body: dict[str, Any] = {"query": query, "max_results": top_k}
    body.update(
        {
            key: value
            for key, value in {"tag": tag, "params": params, "zone": zone, "language": language}.items()
            if value is not None
        }
    )
    return body


def _apply_catalog(payload: dict[str, Any], catalog: dict[str, Any] | AnySearchError) -> None:
    tag = payload.get("tag")
    if tag is None:
        return
    if isinstance(catalog, AnySearchError):
        raise catalog
    definitions = _vertical_parameters(catalog, tag)
    params = payload.get("params", {})
    unknown = params.keys() - definitions.keys()
    if unknown:
        msg = f"Unknown AnySearch parameters for {tag!r}: {', '.join(sorted(unknown))}."
        raise ValueError(msg)
    conditions, exclusions = _parameter_conditions(definitions)
    missing = []
    normalized = {}
    for name, definition in definitions.items():
        value = params.get(name)
        is_required = definition.get("required", False)
        assignments = conditions.get(name, ())
        if not is_required and any(_parameter_condition(exclusion, params) for exclusion in exclusions.get(name, [])):
            continue
        if value is not None and (not isinstance(value, str) or value.strip()):
            if is_required or not _parameter_is_inapplicable(definition.get("description"), assignments, params):
                normalized[name] = value
            continue

        condition = _parameter_condition(assignments, params)
        if is_required:
            if value == "" and condition is False:
                normalized[name] = value
            else:
                missing.append(name)
        elif condition is True:
            missing.append(name)
    if missing:
        msg = f"Missing required AnySearch parameters for {tag!r}: {', '.join(sorted(missing))}."
        raise ValueError(msg)

    if normalized:
        payload["params"] = normalized
    else:
        payload.pop("params", None)


def _search_result(data: dict[str, Any], top_k: int) -> _SearchResult:
    results = data.get("results")
    if not isinstance(results, list) or any(not isinstance(item, dict) for item in results):
        msg = "AnySearch search response must contain a results list."
        raise AnySearchError(msg)

    documents = []
    links = []
    for result in results[:top_k]:
        content = result.get("content") or result.get("snippet")
        title = result.get("title")
        url = result.get("url")
        if not _is_http_url(url):
            metadata = result.get("metadata")
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except (ValueError, RecursionError):
                    metadata = None
            if isinstance(metadata, dict):
                url = metadata.get("finalLink")
        meta: dict[str, Any] = {"title": title if isinstance(title, str) else ""}
        if _is_http_url(url):
            meta["url"] = url
            links.append(url)
        for key in ("published_at", "metadata"):
            if key in result:
                meta[key] = result[key]
        documents.append(Document(content=content if isinstance(content, str) else "", meta=meta))
    return {"documents": documents, "links": links}


@component
class AnySearchWebSearch(_AnySearchComponent):
    """
    Search the web or a discovered AnySearch vertical.

    ### Usage example

    ```python
    from haystack_integrations.components.websearch.anysearch import AnySearchWebSearch

    result = AnySearchWebSearch(top_k=3).run(query="Haystack pipeline documentation")
    print(result["links"])
    ```
    """

    def __init__(
        self,
        *,
        top_k: int = _MAX_RESULTS,
        api_key: Secret | None = _DEFAULT_API_KEY,
        timeout: float = 60.0,
        max_retries: int = 0,
    ) -> None:
        """
        Creates an AnySearch search component.

        :param top_k: Maximum results per query, between 1 and 10.
        :param api_key: Optional Bearer key read from `ANYSEARCH_API_KEY` by default.
        :param timeout: Positive HTTP timeout in seconds.
        :param max_retries: Extra attempts on retryable failures. Retries can repeat billable requests.
        """
        _AnySearchComponent.__init__(self, api_key=api_key, timeout=timeout, max_retries=max_retries)
        _validate_top_k(top_k)
        self.top_k = top_k

    @component.output_types(documents=list[Document], links=list[str])
    def run(
        self,
        query: str,
        top_k: int | None = None,
        *,
        tag: str | None = None,
        params: dict[str, Any] | None = None,
        zone: str | None = None,
        language: str | None = None,
    ) -> _SearchResult:
        """
        Run a general or vertical web search.

        :param query: Nonblank search text.
        :param top_k: Maximum results per query, between 1 and 10. Defaults to the instance setting.
        :param tag: Current vertical tag from `AnySearchDiscovery`. Omit for general search.
        :param params: Vertical parameters checked against required flags and supported applicability clauses
            from the live catalog. Use an empty string for a required field with a known unmet condition.
            Blank and explicitly inapplicable optional fields are omitted. Consult the catalog for other rules.
        :param zone: AnySearch search region, such as `intl`.
        :param language: Preferred result language, such as `en`.
        :returns: A dictionary containing `documents` and valid source URL `links`.
        :raises ValueError: A vertical tag or supplied parameters violate the current catalog.
        :raises AnySearchError: The HTTP request failed or AnySearch returned an invalid response.
        """
        limit = self.top_k if top_k is None else top_k
        payload = _search_body(query, limit, tag, params, zone, language)
        if tag is not None:
            catalog = self._request("GET", "sub-domains", params=_search_catalog_params([tag]))
            _apply_catalog(payload, catalog)
        return _search_result(self._request("POST", "search", json=payload), limit)

    @component.output_types(documents=list[Document], links=list[str])
    async def run_async(
        self,
        query: str,
        top_k: int | None = None,
        *,
        tag: str | None = None,
        params: dict[str, Any] | None = None,
        zone: str | None = None,
        language: str | None = None,
    ) -> _SearchResult:
        """
        Asynchronously run a general or vertical web search.

        :param query: Nonblank search text.
        :param top_k: Maximum results per query, between 1 and 10. Defaults to the instance setting.
        :param tag: Current vertical tag from `AnySearchDiscovery`. Omit for general search.
        :param params: Vertical parameters checked against required flags and supported applicability clauses
            from the live catalog. Use an empty string for a required field with a known unmet condition.
            Blank and explicitly inapplicable optional fields are omitted. Consult the catalog for other rules.
        :param zone: AnySearch search region, such as `intl`.
        :param language: Preferred result language, such as `en`.
        :returns: A dictionary containing `documents` and valid source URL `links`.
        :raises ValueError: A vertical tag or supplied parameters violate the current catalog.
        :raises AnySearchError: The HTTP request failed or AnySearch returned an invalid response.
        """
        limit = self.top_k if top_k is None else top_k
        payload = _search_body(query, limit, tag, params, zone, language)
        if tag is not None:
            catalog = await self._request_async("GET", "sub-domains", params=_search_catalog_params([tag]))
            _apply_catalog(payload, catalog)
        return _search_result(await self._request_async("POST", "search", json=payload), limit)
