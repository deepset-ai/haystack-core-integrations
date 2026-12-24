# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, TypedDict

from haystack import Document, component

from haystack_integrations.common.anysearch._client import AnySearchError, _AnySearchComponent, _is_http_url


class _FetchResult(TypedDict):
    documents: list[Document]
    meta: dict[str, list[dict[str, str]]]


def _extract_body(url: str) -> dict[str, str]:
    if not isinstance(url, str):
        msg = "Each URL must be a string."
        raise TypeError(msg)
    if not _is_http_url(url):
        msg = "Extraction requires a valid HTTP or HTTPS URL."
        raise AnySearchError(msg)
    return {"url": url}


def _extract_document(url: str, data: dict[str, Any]) -> Document:
    content = data.get("content")
    if not isinstance(content, str) or not content.strip():
        msg = "AnySearch extraction returned no usable content."
        raise AnySearchError(msg)
    title = data.get("title")
    return Document(content=content, meta={"url": url, "title": title if isinstance(title, str) else ""})


@component
class AnySearchFetcher(_AnySearchComponent):
    """
    Extract public web page text as Haystack Documents.

    Each Document keeps the returned text verbatim, including any truncation marker. AnySearch can truncate
    JSON and Markdown at 50,000 Unicode characters without adding a marker.

    ### Usage example

    ```python
    from haystack_integrations.components.fetchers.anysearch import AnySearchFetcher

    result = AnySearchFetcher().run(urls=["https://example.com"])
    print(result["documents"])
    ```
    """

    @component.output_types(documents=list[Document], meta=dict[str, list[dict[str, str]]])
    def run(self, urls: list[str]) -> _FetchResult:
        """
        Extract content with one request per URL.

        :param urls: Public HTTP or HTTPS page URLs.
        :returns: A dictionary with `documents` in input order and `meta.failures` recording each failed URL and error.
        """
        documents = []
        failures = []
        for url in urls:
            try:
                data = self._request("POST", "extract", json=_extract_body(url))
                documents.append(_extract_document(url, data))
            except AnySearchError as error:
                failures.append({"url": url, "error": str(error)})
        return {"documents": documents, "meta": {"failures": failures}}

    @component.output_types(documents=list[Document], meta=dict[str, list[dict[str, str]]])
    async def run_async(self, urls: list[str]) -> _FetchResult:
        """
        Asynchronously extract content with one request per URL.

        :param urls: Public HTTP or HTTPS page URLs.
        :returns: A dictionary with `documents` in input order and `meta.failures` recording each failed URL and error.
        """
        documents = []
        failures = []
        for url in urls:
            try:
                data = await self._request_async("POST", "extract", json=_extract_body(url))
                documents.append(_extract_document(url, data))
            except AnySearchError as error:
                failures.append({"url": url, "error": str(error)})
        return {"documents": documents, "meta": {"failures": failures}}
