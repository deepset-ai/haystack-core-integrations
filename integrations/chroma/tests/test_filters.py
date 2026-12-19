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


@pytest.mark.parametrize("content_first", [True, False])
def test_and_filter_mixing_content_and_metadata(content_first):
    content = {"field": "content", "operator": "contains", "value": "x"}
    meta = {"field": "meta.a", "operator": "==", "value": 1}
    conditions = [content, meta] if content_first else [meta, content]
    result = _convert_filters({"operator": "AND", "conditions": conditions})
    assert result.ids == []
    assert result.where == {"a": {"$eq": 1}}
    assert result.where_document == {"$contains": "x"}


def test_and_filter_mixing_content_and_several_metadata_conditions():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "meta.a", "operator": "==", "value": 1},
            {"field": "content", "operator": "contains", "value": "x"},
            {"field": "meta.b", "operator": ">", "value": 2},
        ],
    }
    result = _convert_filters(filters)
    assert result.where == {"$and": [{"a": {"$eq": 1}}, {"b": {"$gt": 2}}]}
    assert result.where_document == {"$contains": "x"}


def test_and_filter_with_content_nested_in_or_is_not_split():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "meta.a", "operator": "==", "value": 1},
            {
                "operator": "OR",
                "conditions": [
                    {"field": "content", "operator": "contains", "value": "x"},
                    {"field": "meta.b", "operator": "==", "value": 2},
                ],
            },
        ],
    }
    result = _convert_filters(filters)
    # No content condition at the top level, so the filter is converted as before the split was added
    assert result.where == {"$and": [{"a": {"$eq": 1}}, {"$or": [{"content": {"$contains": "x"}}, {"b": {"$eq": 2}}]}]}
    assert result.where_document is None


@pytest.mark.parametrize(
    "metadata_part",
    [
        [
            {
                "operator": "OR",
                "conditions": [
                    {"field": "content", "operator": "contains", "value": "x"},
                    {"field": "meta.b", "operator": "==", "value": 2},
                ],
            }
        ],
        [
            {
                "operator": "OR",
                "conditions": [
                    {"field": "meta.b", "operator": "==", "value": 2},
                    {"field": "content", "operator": "contains", "value": "x"},
                ],
            }
        ],
        [
            {"field": "meta.a", "operator": "==", "value": 1},
            {
                "operator": "OR",
                "conditions": [
                    {"field": "content", "operator": "contains", "value": "x"},
                    {"field": "meta.b", "operator": "==", "value": 2},
                ],
            },
        ],
    ],
    ids=["content_first_in_or", "content_last_in_or", "next_to_metadata_condition"],
)
def test_and_filter_is_not_split_when_metadata_part_has_content_condition(metadata_part):
    # Splitting would send the nested content condition to `where` as a metadata key. The filter goes through
    # the previous conversion instead, which rejects a content condition mixed with metadata conditions.
    filters = {
        "operator": "AND",
        "conditions": [{"field": "content", "operator": "contains", "value": "y"}, *metadata_part],
    }
    with pytest.raises(ChromaDocumentStoreFilterError):
        _convert_filters(filters)
