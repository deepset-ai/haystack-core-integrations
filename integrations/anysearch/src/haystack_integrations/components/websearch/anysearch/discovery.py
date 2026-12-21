# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
from collections.abc import Iterable
from typing import Any, TypedDict

from haystack import component

from haystack_integrations.common.anysearch._client import AnySearchError, _AnySearchComponent

_REQUIRED_WHEN = re.compile(r"^Required when ([\w-]+=[\w-]+(?:,\s*[\w-]+=[\w-]+)*):")
_REQUIRED_ONLY_FOR = re.compile(
    r"(?:^|\. )Required only for ([\w-]+(?: [\w-]+)+) by [^.;]+(?:; omit ([\w-]+) there\.)?"
)
_OMIT_OTHER_VALUES = re.compile(r"\bOmit for every other ([\w-]+)\.")
_INVALID_OTHER_COMBINATIONS = re.compile(r"\bInvalid for [^.]*\ball other market/types\b")

_Assignments = tuple[tuple[str, str], ...]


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


def _parameter_conditions(
    definitions: dict[str, dict[str, Any]],
) -> tuple[dict[str, _Assignments], dict[str, list[_Assignments]]]:
    conditions = {}
    exclusions: dict[str, list[_Assignments]] = {}
    descriptions = {
        name: description
        for name, definition in definitions.items()
        if isinstance(description := definition.get("description"), str)
    }
    for name, description in descriptions.items():
        if match := _REQUIRED_WHEN.match(description):
            assignments = (assignment.strip().partition("=") for assignment in match[1].split(","))
            condition = tuple((key, value) for key, _, value in assignments)
            if all(key in definitions for key, _ in condition):
                conditions[name] = condition

    # Resolve a value-only clause only when the same live capability names one unique matching combination.
    explicit = set(conditions.values())
    for name, description in descriptions.items():
        if name in conditions or not (match := _REQUIRED_ONLY_FOR.search(description)):
            continue
        values = tuple(match[1].split())
        matching = {condition for condition in explicit if tuple(value for _, value in condition) == values}
        if len(matching) == 1:
            condition = matching.pop()
            conditions[name] = condition
            if match[2] in definitions:
                exclusions.setdefault(match[2], []).append(condition)
    return conditions, exclusions


def _parameter_condition(assignments: _Assignments, params: dict[str, Any]) -> bool | None:
    if not assignments:
        return None

    unresolved = False
    for key, expected in assignments:
        actual = params.get(key)
        if not isinstance(actual, str) or not actual.strip():
            unresolved = True
        elif actual != expected:
            return False
    return None if unresolved else True


def _parameter_is_inapplicable(description: Any, assignments: _Assignments, params: dict[str, Any]) -> bool:
    if not assignments or not isinstance(description, str):
        return False
    if match := _OMIT_OTHER_VALUES.search(description):
        relevant = tuple((key, value) for key, value in assignments if key == match[1])
        return _parameter_condition(relevant, params) is False
    return bool(_INVALID_OTHER_COMBINATIONS.search(description)) and _parameter_condition(assignments, params) is False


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
