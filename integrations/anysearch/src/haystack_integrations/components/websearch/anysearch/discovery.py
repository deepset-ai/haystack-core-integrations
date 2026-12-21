# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
from collections.abc import Iterable
from typing import Any, TypedDict

from haystack import component

from haystack_integrations.common.anysearch._client import AnySearchError, _AnySearchComponent

_REQUIRED_WHEN = re.compile(r"Required when ([\w-]+=[\w-]+(?:,\s*[\w-]+=[\w-]+)*)")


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


def _search_catalog_params(tags: Iterable[str]) -> list[tuple[str, str]]:
    domains = dict.fromkeys(tag.partition(".")[0] for tag in tags)
    return [("domain", domain) for domain in domains]


def _vertical_parameters(catalog: dict[str, Any], tag: str) -> dict[str, dict[str, Any]]:
    for domain in _catalog(catalog)["domains"]:
        if domain.get("domain") != tag.partition(".")[0]:
            continue
        entries = domain.get("sub_domains", [])
        if not isinstance(entries, list):
            msg = f"AnySearch catalog has an invalid sub_domains list for {tag!r}."
            raise AnySearchError(msg)
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("sub_domain") != tag:
                continue
            definitions = entry.get("params", {})
            if not isinstance(definitions, dict) or any(
                not isinstance(definition, dict) or type(definition.get("required", False)) is not bool
                for definition in definitions.values()
            ):
                msg = f"AnySearch catalog has invalid parameter definitions for {tag!r}."
                raise AnySearchError(msg)
            return definitions
    msg = f"AnySearch vertical {tag!r} was not found in the current catalog."
    raise ValueError(msg)


def _parameter_condition(description: Any, params: dict[str, Any]) -> bool | None:
    # The catalog has no structured conditions. Recognize its explicit "Required when key=value,...:" form.
    if not isinstance(description, str):
        return None
    clause, separator, _ = description.partition(":")
    match = _REQUIRED_WHEN.fullmatch(clause) if separator else None
    if match is None:
        return None

    unresolved = False
    for assignment in match[1].split(","):
        key, _, expected = assignment.strip().partition("=")
        actual = params.get(key)
        if not isinstance(actual, str) or not actual.strip():
            unresolved = True
        elif actual != expected:
            return False
    return None if unresolved else True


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
