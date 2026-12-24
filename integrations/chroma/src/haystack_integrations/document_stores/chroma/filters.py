# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, cast

from chromadb.api.types import WhereDocument, validate_where, validate_where_document

from .errors import ChromaDocumentStoreFilterError

OPERATORS = {
    "==": "$eq",
    "!=": "$ne",
    ">": "$gt",
    ">=": "$gte",
    "<": "$lt",
    "<=": "$lte",
    "in": "$in",
    "not in": "$nin",
    "AND": "$and",
    "OR": "$or",
    "contains": "$contains",
    "not contains": "$not_contains",
}

# Chroma has no NOT, so a negated clause is rewritten with these complements.
# Range operators are left out on purpose: Chroma's `$ne`, `$nin` and
# `$not_contains` match documents that lack the field, which is what Haystack's
# NOT expects, but `$lte`, `$gt` and the rest never match a missing field, so
# negating `>` into `<=` would silently drop those documents.
NEGATED_OPERATORS = {
    "$eq": "$ne",
    "$ne": "$eq",
    "$in": "$nin",
    "$nin": "$in",
    "$contains": "$not_contains",
    "$not_contains": "$contains",
}


@dataclass
class ChromaFilter:
    """
    Dataclass to store the converted filter structure used in Chroma queries.

    Following filter criteria are supported:
    - `ids`: A list of document IDs to filter by in Chroma collection.
    - `where`: A dictionary of metadata filters applied to the documents.
    - `where_document`: A dictionary of content-based filters applied to the documents' content.
    """

    ids: list[str]
    where: dict[str, Any] | None
    where_document: dict[str, Any] | None


def _convert_filters(filters: dict[str, Any]) -> ChromaFilter:
    """
    Converts Haystack filters into a format compatible with Chroma.

    Separates filters into ids, metadata filters, and content filters to be passed to chroma as ids, where,
    and where_document clauses respectively.
    """
    ids = []
    where: dict[str, Any] = defaultdict(list)
    where_document: dict[str, Any] = defaultdict(list)

    converted_filters = _convert_filter_clause(filters)
    for field, value in converted_filters.items():
        if value is None:
            continue

        # Chroma differentiates between metadata filters and content filters,
        # with each filter applying to only one type.
        # If 'where_document' is populated, it's a content filter.
        # In this case, we skip further processing of metadata filters for this field.
        where_document.update(_create_where_document_filter(field, value))
        if where_document:
            continue
        # Only the unprefixed id field targets Chroma document IDs.
        elif field == "id" and filters.get("field") == "id":
            if "$eq" not in value or not value["$eq"]:
                msg = f"id filter only supports '==' operator, got {value}"
                raise ChromaDocumentStoreFilterError(msg)
            ids.append(value["$eq"])
        else:
            where[field] = value

    try:
        if where_document:
            test_clause = "document content filter"
            validate_where_document(cast(WhereDocument, where_document))
        elif where:
            test_clause = "metadata filter"
            validate_where(where)
    except ValueError as e:
        msg = f"Invalid '{test_clause}' : {e}"
        raise ChromaDocumentStoreFilterError(msg) from e

    return ChromaFilter(ids=ids, where=where or None, where_document=where_document or None)


def _convert_filter_clause(filters: dict[str, Any]) -> dict[str, Any]:
    """
    Converts Haystack filters to Chroma compatible filters.
    """
    converted_clauses = {}

    if "field" in filters:
        converted_clauses.update(_parse_comparison_condition(filters))
    else:
        converted_clauses.update(_parse_logical_condition(filters))

    return converted_clauses


def _create_where_document_filter(field: str, value: dict[Any, Any]) -> dict[str, Any]:
    """
    Check if a given Haystack filter is a document filter and convert it to a Chroma-compatible where_document filter.
    """
    where_document: dict[str, list[Any]] = defaultdict(list)

    # Create a single document filter for the content field
    if field == "content":
        return value
    # In case of a logical operator, check if the given filters contain "content"
    # Then combine the filters into a single where_document filter to pass to Chroma
    if field in ["$and", "$or"] and value[0].get("content"):
        # Use list comprehension to populate the field without modifying the original structure
        document_filters = [
            _create_where_document_filter(k, v) for v in value if isinstance(v, dict) for k, v in v.items()
        ]
        where_document[field] = document_filters

    return where_document


def _parse_logical_condition(condition: dict[str, Any]) -> dict[str, Any]:
    if "operator" not in condition:
        msg = f"'operator' key missing in {condition}"
        raise ChromaDocumentStoreFilterError(msg)
    if "conditions" not in condition:
        msg = f"'conditions' key missing in {condition}"
        raise ChromaDocumentStoreFilterError(msg)

    operator = condition["operator"]
    conditions = [_convert_filter_clause(c) for c in condition["conditions"]]

    if operator == "NOT":
        # Chroma matches document IDs only through `ids`, which can include documents but not exclude them.
        if _targets_document_id(condition):
            msg = "The NOT operator can't be applied to the document 'id' field."
            raise ChromaDocumentStoreFilterError(msg)
        # NOT negates the conjunction of its conditions, so by De Morgan it becomes
        # an OR of the negated conditions.
        negated = [_negate_clause(c) for c in conditions]
        return negated[0] if len(negated) == 1 else {"$or": negated}
    if operator not in OPERATORS:
        msg = f"Unknown operator {operator}"
        raise ChromaDocumentStoreFilterError(msg)
    # Chroma requires at least two expressions in `$and`/`$or`; a single condition is the same filter on its own.
    if len(conditions) == 1:
        return conditions[0]
    return {OPERATORS[operator]: conditions}


def _targets_document_id(condition: dict[str, Any]) -> bool:
    if "field" in condition:
        return condition["field"] == "id"
    return any(_targets_document_id(c) for c in condition.get("conditions", []))


def _negate_clause(clause: dict[str, Any]) -> dict[str, Any]:
    """
    Rewrite a converted Chroma clause into its negation.
    """
    ((key, value),) = clause.items()
    if key == "$and":
        return {"$or": [_negate_clause(c) for c in value]}
    if key == "$or":
        return {"$and": [_negate_clause(c) for c in value]}

    ((operator, operand),) = value.items()
    if operator not in NEGATED_OPERATORS:
        msg = (
            f"The NOT operator can't be applied to '{operator}' on '{key}': Chroma can't match documents "
            "that don't have the field, so the result would be incomplete."
        )
        raise ChromaDocumentStoreFilterError(msg)
    return {key: {NEGATED_OPERATORS[operator]: operand}}


def _parse_comparison_condition(condition: dict[str, Any]) -> dict[str, Any]:
    if "field" not in condition:
        msg = f"'field' key missing in {condition}"
        raise ChromaDocumentStoreFilterError(msg)
    field: str = ""
    # remove the "meta." prefix from the field name
    if condition["field"].startswith("meta."):
        field = condition["field"].split(".")[-1]
    else:
        field = condition["field"]

    if "operator" not in condition:
        msg = f"'operator' key missing in {condition}"
        raise ChromaDocumentStoreFilterError(msg)
    if "value" not in condition:
        msg = f"'value' key missing in {condition}"
        raise ChromaDocumentStoreFilterError(msg)
    operator: str = condition["operator"]
    value: Any = condition["value"]

    if operator not in OPERATORS:
        msg = f"Unknown operator {operator}. Valid operators are: {list(OPERATORS.keys())}"
        raise ChromaDocumentStoreFilterError(msg)
    return {field: {OPERATORS[operator]: value}}
