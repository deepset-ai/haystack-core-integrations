# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""
Utilities for translating Haystack filters into Supermemory filter expressions.

Haystack comparisons become Supermemory `eq`, `neq`, `gt`, `gte`, `lt`, and `lte` predicates on metadata keys,
combined with `and` and `or` expressions. See [Filtering](https://supermemory.ai/docs/concepts/filtering).
"""

from typing import Any

from haystack.errors import FilterError

_EQUALITY_OPERATORS = {"==": "eq", "!=": "neq"}
_NUMERIC_OPERATORS = {">": "gt", ">=": "gte", "<": "lt", "<=": "lte"}


def normalize_filters(filters: dict[str, Any]) -> dict[str, Any]:
    """
    Convert Haystack-style filters to a Supermemory filter expression.

    Supported comparison operators are `==`, `!=`, `>`, `>=`, `<`, `<=`, `in`, and `not in`.
    Supported logical operators are `AND` and `OR`. A leading `meta.` in a field name is removed, so `meta.category`
    and `category` both filter on the `category` metadata key.

    :param filters: Haystack filter dictionary.
    :returns: Equivalent Supermemory filter expression.
    :raises FilterError: If the filter is malformed, uses the `NOT` operator, compares a non-number with `>`, `>=`,
        `<`, or `<=`, or compares a value that is not a string, number, or boolean.
    """
    if not isinstance(filters, dict):
        msg = "Filters must be a dictionary."
        raise FilterError(msg)
    if "field" in filters:
        return _parse_comparison_condition(filters)
    return _parse_logical_condition(filters)


def _parse_logical_condition(condition: dict[str, Any]) -> dict[str, Any]:
    if "operator" not in condition:
        msg = f"'operator' key missing in: {condition}"
        raise FilterError(msg)
    if "conditions" not in condition:
        msg = f"'conditions' key missing in: {condition}"
        raise FilterError(msg)

    operator = condition["operator"].upper()
    if operator not in ("AND", "OR"):
        msg = f"Unsupported logical operator '{condition['operator']}'. Supermemory supports 'AND' and 'OR'."
        raise FilterError(msg)
    conditions = condition["conditions"]
    if not isinstance(conditions, list) or not conditions:
        msg = f"'conditions' must be a non-empty list in: {condition}"
        raise FilterError(msg)
    return {"operator": operator.lower(), "operands": [normalize_filters(c) for c in conditions]}


def _parse_comparison_condition(condition: dict[str, Any]) -> dict[str, Any]:
    for key in ("operator", "value"):
        if key not in condition:
            msg = f"'{key}' key missing in: {condition}"
            raise FilterError(msg)

    field = condition["field"].removeprefix("meta.")
    operator = condition["operator"]
    value = condition["value"]

    if operator in _EQUALITY_OPERATORS:
        return _equality_predicate(field, _EQUALITY_OPERATORS[operator], value)

    if operator in _NUMERIC_OPERATORS:
        if isinstance(value, bool) or not isinstance(value, int | float):
            msg = f"Operator '{operator}' requires a number, got {value!r} for field '{field}'."
            raise FilterError(msg)
        return {"field": field, "operator": _NUMERIC_OPERATORS[operator], "value": value}

    if operator in ("in", "not in"):
        if not isinstance(value, list) or not value:
            msg = f"Operator '{operator}' requires a non-empty list, got {value!r} for field '{field}'."
            raise FilterError(msg)
        if operator == "in":
            return {"operator": "or", "operands": [_equality_predicate(field, "eq", v) for v in value]}
        return {"operator": "and", "operands": [_equality_predicate(field, "neq", v) for v in value]}

    msg = f"Unsupported comparison operator '{operator}' for field '{field}'."
    raise FilterError(msg)


def _equality_predicate(field: str, operator: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, str | int | float | bool):
        msg = f"Supermemory filters compare strings, numbers, or booleans, got {value!r} for field '{field}'."
        raise FilterError(msg)
    return {"field": field, "operator": operator, "value": value}
