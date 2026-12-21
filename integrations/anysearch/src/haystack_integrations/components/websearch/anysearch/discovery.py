# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, TypedDict

from haystack import component

from haystack_integrations.common.anysearch._client import AnySearchError, _AnySearchComponent


class _Catalog(TypedDict):
    domains: list[dict[str, Any]]
    topology_version: int | None


def _discovery_request(domains: list[str] | None) -> tuple[str, list[tuple[str, str]]]:
    if domains is None:
        return "domains", []
    if not isinstance(domains, list) or any(not isinstance(domain, str) for domain in domains):
        msg = "domains must be a list of strings."
        raise TypeError(msg)
    if not domains or any(not domain.strip() for domain in domains):
        msg = "Provide at least one nonblank domain, or omit domains to list the catalog."
        raise ValueError(msg)
    return "sub-domains", [("domain", domain) for domain in domains]


def _catalog(data: dict[str, Any]) -> _Catalog:
    domains = data.get("domains")
    if not isinstance(domains, list) or any(not isinstance(domain, dict) for domain in domains):
        msg = "AnySearch discovery response must contain a domains list."
        raise AnySearchError(msg)
    topology_version = data.get("topology_version")
    return {"domains": domains, "topology_version": topology_version if type(topology_version) is int else None}


@component
class AnySearchDiscovery(_AnySearchComponent):
    """
    Discover AnySearch domains, vertical tags and their parameter definitions.

    ### Usage example

    ```python
    from haystack_integrations.components.websearch.anysearch import AnySearchDiscovery

    catalog = AnySearchDiscovery().run(domains=["code"])
    print(catalog["domains"][0]["sub_domains"])
    ```
    """

    @component.output_types(domains=list[dict[str, Any]], topology_version=int | None)
    def run(self, domains: list[str] | None = None) -> _Catalog:
        """
        Request the current AnySearch catalog.

        :param domains: Nonempty list of domains to expand into verticals. Omit to get the top-level list.
        :returns: A dictionary with `domains` containing catalog records and `topology_version` when supplied.
        :raises AnySearchError: The HTTP request failed or AnySearch returned an invalid catalog.
        """
        endpoint, params = _discovery_request(domains)
        return _catalog(self._request("GET", endpoint, params=params))

    @component.output_types(domains=list[dict[str, Any]], topology_version=int | None)
    async def run_async(self, domains: list[str] | None = None) -> _Catalog:
        """
        Asynchronously request the current AnySearch catalog.

        :param domains: Nonempty list of domains to expand into verticals. Omit to get the top-level list.
        :returns: A dictionary with `domains` containing catalog records and `topology_version` when supplied.
        :raises AnySearchError: The HTTP request failed or AnySearch returned an invalid catalog.
        """
        endpoint, params = _discovery_request(domains)
        return _catalog(await self._request_async("GET", endpoint, params=params))
