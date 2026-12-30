# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from haystack_integrations.document_stores.chroma.errors import ChromaDocumentStoreFilterError
from haystack_integrations.document_stores.chroma.filters import (
    _convert_filters,
    _parse_comparison_condition,
    _parse_logical_condition,
)


def test_id_filter_with_empty_value_raises():
    with pytest.raises(ChromaDocumentStoreFilterError, match="id filter only supports"):
        _convert_filters({"field": "id", "operator": "==", "value": ""})


def test_id_filter_with_non_eq_operator_raises():
    # A non-'==' operator produces e.g. {"$in": [...]} (no "$eq" key), which must
    # surface the friendly ChromaDocumentStoreFilterError, not a raw KeyError('$eq').
    with pytest.raises(ChromaDocumentStoreFilterError, match="id filter only supports"):
        _convert_filters({"field": "id", "operator": "in", "value": ["1", "2"]})


@pytest.mark.parametrize(
    ("condition", "match"),
    [
        ({"conditions": []}, "'operator' key missing"),
        ({"operator": "AND"}, "'conditions' key missing"),
        ({"operator": "XOR", "conditions": []}, "Unknown operator"),
    ],
    ids=["missing_operator", "missing_conditions", "unknown_operator"],
)
def test_parse_logical_condition_errors(condition, match):
    with pytest.raises(ChromaDocumentStoreFilterError, match=match):
        _parse_logical_condition(condition)


@pytest.mark.parametrize("operator", ["AND", "OR"])
@pytest.mark.parametrize(
    ("condition", "where", "where_document"),
    [
        ({"field": "meta.number", "operator": "==", "value": 1}, {"number": {"$eq": 1}}, None),
        ({"field": "content", "operator": "contains", "value": "FOO"}, None, {"$contains": "FOO"}),
        (
            {
                "operator": "AND",
                "conditions": [
                    {"field": "meta.number", "operator": "==", "value": 1},
                    {"field": "meta.page", "operator": "==", "value": "123"},
                ],
            },
            {"$and": [{"number": {"$eq": 1}}, {"page": {"$eq": "123"}}]},
            None,
        ),
    ],
    ids=["metadata", "content", "nested_logical"],
)
def test_logical_operator_with_single_condition_is_unwrapped(operator, condition, where, where_document):
    result = _convert_filters({"operator": operator, "conditions": [condition]})

    assert result.where == where
    assert result.where_document == where_document


@pytest.mark.parametrize(
    ("condition", "match"),
    [
        ({"operator": "==", "value": "x"}, "'field' key missing"),
        ({"field": "meta.a", "value": "x"}, "'operator' key missing"),
        ({"field": "meta.a", "operator": "=="}, "'value' key missing"),
        ({"field": "meta.a", "operator": "~~", "value": "x"}, "Unknown operator"),
    ],
    ids=["missing_field", "missing_operator", "missing_value", "unknown_operator"],
)
def test_parse_comparison_condition_errors(condition, match):
    with pytest.raises(ChromaDocumentStoreFilterError, match=match):
        _parse_comparison_condition(condition)


@pytest.mark.parametrize(
    ("operator", "value", "chroma_operator"),
    [
        ("==", "target", "$eq"),
        ("!=", "target", "$ne"),
        ("in", ["target"], "$in"),
        ("not in", ["target"], "$nin"),
        ("==", "", "$eq"),
    ],
)
def test_metadata_id_filters_keep_metadata_comparisons(operator, value, chroma_operator):
    result = _convert_filters({"field": "meta.id", "operator": operator, "value": value})

    assert result.ids == []
    assert result.where == {"id": {chroma_operator: value}}
    assert result.where_document is None


def test_document_id_filter_uses_ids():
    result = _convert_filters({"field": "id", "operator": "==", "value": "target"})

    assert result.ids == ["target"]
    assert result.where is None
    assert result.where_document is None


@pytest.mark.parametrize(
    ("condition", "category"),
    [
        ({"field": "meta.id", "operator": "in", "value": "target"}, "metadata filter"),
        ({"field": "content", "operator": "contains", "value": 123}, "document content filter"),
    ],
    ids=["invalid_metadata_membership", "invalid_content_value"],
)
def test_invalid_filters_wrap_chroma_validation_errors(condition, category):
    with pytest.raises(ChromaDocumentStoreFilterError, match=f"Invalid '{category}'") as exception_info:
        _convert_filters(condition)

    assert isinstance(exception_info.value.__cause__, ValueError)


@pytest.mark.parametrize(
    ("operator", "value", "negated"),
    [
        ("==", "target", "$ne"),
        ("!=", "target", "$eq"),
        ("in", ["target"], "$nin"),
        ("not in", ["target"], "$in"),
    ],
)
def test_not_operator_negates_single_condition(operator, value, negated):
    result = _convert_filters(
        {"operator": "NOT", "conditions": [{"field": "meta.name", "operator": operator, "value": value}]}
    )

    assert result.where == {"name": {negated: value}}


def test_not_operator_with_several_conditions_negates_their_conjunction():
    result = _convert_filters(
        {
            "operator": "NOT",
            "conditions": [
                {"field": "meta.number", "operator": "==", "value": 100},
                {"field": "meta.name", "operator": "==", "value": "name_0"},
            ],
        }
    )

    assert result.where == {"$or": [{"number": {"$ne": 100}}, {"name": {"$ne": "name_0"}}]}


def test_not_operator_applies_de_morgan_to_nested_logical_conditions():
    result = _convert_filters(
        {
            "operator": "NOT",
            "conditions": [
                {
                    "operator": "OR",
                    "conditions": [
                        {"field": "meta.name", "operator": "==", "value": "a"},
                        {"field": "meta.name", "operator": "==", "value": "b"},
                    ],
                }
            ],
        }
    )

    assert result.where == {"$and": [{"name": {"$ne": "a"}}, {"name": {"$ne": "b"}}]}


def test_not_operator_on_content_uses_not_contains():
    result = _convert_filters(
        {"operator": "NOT", "conditions": [{"field": "content", "operator": "contains", "value": "foo"}]}
    )

    assert result.where is None
    assert result.where_document == {"$not_contains": "foo"}


@pytest.mark.parametrize("operator", [">", ">=", "<", "<="])
def test_not_operator_on_range_comparison_raises(operator):
    with pytest.raises(ChromaDocumentStoreFilterError, match="The NOT operator can't be applied"):
        _convert_filters(
            {"operator": "NOT", "conditions": [{"field": "meta.number", "operator": operator, "value": 1}]}
        )


@pytest.mark.parametrize(
    "condition",
    [
        {"field": "id", "operator": "==", "value": "a"},
        {
            "operator": "AND",
            "conditions": [
                {"field": "id", "operator": "==", "value": "a"},
                {"field": "meta.lang", "operator": "==", "value": "ja"},
            ],
        },
    ],
    ids=["direct", "nested"],
)
def test_not_operator_on_document_id_raises(condition):
    with pytest.raises(ChromaDocumentStoreFilterError, match="The NOT operator can't be applied to the document 'id'"):
        _convert_filters({"operator": "NOT", "conditions": [condition]})


def test_not_operator_on_metadata_id_negates_the_metadata_field():
    result = _convert_filters({"operator": "NOT", "conditions": [{"field": "meta.id", "operator": "==", "value": "a"}]})

    assert result.where == {"id": {"$ne": "a"}}
