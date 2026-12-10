# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0


import pytest
from haystack.dataclasses import Document
from haystack.errors import FilterError
from haystack.testing.document_store import FilterDocumentsTest

from haystack_integrations.document_stores.opensearch.filters import (
    _get_logical_condition_nested_path,
    _get_nested_path,
    _normalize_ranges,
    normalize_filters,
)

filters_data = [
    (
        {
            "operator": "AND",
            "conditions": [
                {"field": "meta.type", "operator": "==", "value": "article"},
                {
                    "operator": "OR",
                    "conditions": [
                        {"field": "meta.genre", "operator": "in", "value": ["economy", "politics"]},
                        {"field": "meta.publisher", "operator": "==", "value": "nytimes"},
                    ],
                },
                {"field": "meta.date", "operator": ">=", "value": "2015-01-01"},
                {"field": "meta.date", "operator": "<", "value": "2021-01-01"},
                {"field": "meta.rating", "operator": ">=", "value": 3},
            ],
        },
        {
            "bool": {
                "must": [
                    {"term": {"type": "article"}},
                    {
                        "bool": {
                            "should": [
                                {"terms": {"genre": ["economy", "politics"]}},
                                {"term": {"publisher": "nytimes"}},
                            ]
                        }
                    },
                    {"range": {"date": {"gte": "2015-01-01", "lt": "2021-01-01"}}},
                    {"range": {"rating": {"gte": 3}}},
                ]
            }
        },
    ),
    (
        {
            "operator": "OR",
            "conditions": [
                {
                    "operator": "AND",
                    "conditions": [
                        {"field": "meta.Type", "operator": "==", "value": "News Paper"},
                        {"field": "meta.Date", "operator": "<", "value": "2020-01-01"},
                    ],
                },
                {
                    "operator": "AND",
                    "conditions": [
                        {"field": "meta.Type", "operator": "==", "value": "Blog Post"},
                        {"field": "meta.Date", "operator": ">=", "value": "2019-01-01"},
                    ],
                },
            ],
        },
        {
            "bool": {
                "should": [
                    {"bool": {"must": [{"term": {"Type": "News Paper"}}, {"range": {"Date": {"lt": "2020-01-01"}}}]}},
                    {"bool": {"must": [{"term": {"Type": "Blog Post"}}, {"range": {"Date": {"gte": "2019-01-01"}}}]}},
                ]
            }
        },
    ),
    (
        {
            "operator": "AND",
            "conditions": [
                {"field": "meta.type", "operator": "==", "value": "article"},
                {"field": "meta.date", "operator": ">=", "value": "2015-01-01"},
                {"field": "meta.date", "operator": "<", "value": "2021-01-01"},
                {"field": "meta.rating", "operator": ">=", "value": 3},
                {
                    "operator": "OR",
                    "conditions": [
                        {"field": "meta.genre", "operator": "in", "value": ["economy", "politics"]},
                        {"field": "meta.publisher", "operator": "==", "value": "nytimes"},
                    ],
                },
            ],
        },
        {
            "bool": {
                "must": [
                    {"term": {"type": "article"}},
                    {
                        "bool": {
                            "should": [
                                {"terms": {"genre": ["economy", "politics"]}},
                                {"term": {"publisher": "nytimes"}},
                            ]
                        }
                    },
                    {"range": {"date": {"gte": "2015-01-01", "lt": "2021-01-01"}}},
                    {"range": {"rating": {"gte": 3}}},
                ]
            }
        },
    ),
    (
        {"operator": "AND", "conditions": [{"field": "content", "operator": "==", "value": "A Foo Document 1"}]},
        {"bool": {"must": [{"match_phrase": {"content": "A Foo Document 1"}}]}},
    ),
    (
        {
            "operator": "OR",
            "conditions": [
                {
                    "operator": "OR",
                    "conditions": [
                        {"field": "meta.name", "operator": "==", "value": "name_0"},
                        {"field": "meta.name", "operator": "==", "value": "name_1"},
                    ],
                },
                {"field": "meta.number", "operator": "<", "value": 1.0},
            ],
        },
        {
            "bool": {
                "should": [
                    {"bool": {"should": [{"term": {"name": "name_0"}}, {"term": {"name": "name_1"}}]}},
                    {"range": {"number": {"lt": 1.0}}},
                ]
            }
        },
    ),
    (
        {
            "operator": "AND",
            "conditions": [
                {"field": "meta.number", "operator": "<=", "value": 2},
                {"field": "meta.number", "operator": ">=", "value": 0},
                {"field": "meta.name", "operator": "in", "value": ["name_0", "name_1"]},
            ],
        },
        {"bool": {"must": [{"terms": {"name": ["name_0", "name_1"]}}, {"range": {"number": {"lte": 2, "gte": 0}}}]}},
    ),
    (
        {
            "operator": "AND",
            "conditions": [
                {"field": "meta.number", "operator": "<=", "value": 2},
                {"field": "meta.number", "operator": ">=", "value": 0},
            ],
        },
        {"bool": {"must": [{"range": {"number": {"lte": 2, "gte": 0}}}]}},
    ),
    (
        {
            "operator": "OR",
            "conditions": [
                {"field": "meta.name", "operator": "==", "value": "name_0"},
                {"field": "meta.name", "operator": "==", "value": "name_1"},
            ],
        },
        {"bool": {"should": [{"term": {"name": "name_0"}}, {"term": {"name": "name_1"}}]}},
    ),
    (
        {
            "operator": "NOT",
            "conditions": [
                {"field": "meta.number", "operator": "==", "value": 100},
                {"field": "meta.name", "operator": "==", "value": "name_0"},
            ],
        },
        {"bool": {"must_not": [{"bool": {"must": [{"term": {"number": 100}}, {"term": {"name": "name_0"}}]}}]}},
    ),
]


# (Haystack filters, nested fields, OpenSearch filters)
nested_filters_data = [
    # Single condition on a nested sub-field (top-level comparison, no logical wrapper)
    (
        {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
        {"refs"},
        {"bool": {"must": {"nested": {"path": "refs", "query": {"term": {"refs.law": "bgb"}}}}}},
    ),
    # AND of conditions on the same nested path -> single nested query
    (
        {
            "operator": "AND",
            "conditions": [
                {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                {"field": "meta.refs.section", "operator": "==", "value": "1"},
            ],
        },
        {"refs"},
        {
            "bool": {
                "must": [
                    {
                        "nested": {
                            "path": "refs",
                            "query": {
                                "bool": {
                                    "must": [
                                        {"term": {"refs.law": "bgb"}},
                                        {"term": {"refs.section": "1"}},
                                    ]
                                }
                            },
                        }
                    }
                ]
            }
        },
    ),
    # OR of conditions on the same nested path
    (
        {
            "operator": "OR",
            "conditions": [
                {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                {"field": "meta.refs.law", "operator": "==", "value": "stgb"},
            ],
        },
        {"refs"},
        {
            "bool": {
                "should": [
                    {
                        "nested": {
                            "path": "refs",
                            "query": {
                                "bool": {
                                    "should": [
                                        {"term": {"refs.law": "bgb"}},
                                        {"term": {"refs.law": "stgb"}},
                                    ]
                                }
                            },
                        }
                    }
                ]
            }
        },
    ),
    # Mixed: some conditions nested, some flat
    (
        {
            "operator": "AND",
            "conditions": [
                {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                {"field": "meta.status", "operator": "==", "value": "active"},
            ],
        },
        {"refs"},
        {
            "bool": {
                "must": [
                    {"term": {"status": "active"}},
                    {"nested": {"path": "refs", "query": {"term": {"refs.law": "bgb"}}}},
                ]
            }
        },
    ),
    # Conditions on different nested paths
    (
        {
            "operator": "AND",
            "conditions": [
                {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                {"field": "meta.tags.name", "operator": "==", "value": "important"},
            ],
        },
        {"refs", "tags"},
        {
            "bool": {
                "must": [
                    {"nested": {"path": "refs", "query": {"term": {"refs.law": "bgb"}}}},
                    {"nested": {"path": "tags", "query": {"term": {"tags.name": "important"}}}},
                ]
            }
        },
    ),
    # Logical sub-group (OR) on the same nested path -> absorbed into single nested query
    (
        {
            "operator": "AND",
            "conditions": [
                {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                {"field": "meta.refs.section", "operator": "==", "value": "1"},
                {
                    "operator": "OR",
                    "conditions": [
                        {"field": "meta.refs.paragraph", "operator": "==", "value": "a"},
                        {"field": "meta.refs.paragraph", "operator": "==", "value": "b"},
                    ],
                },
            ],
        },
        {"refs"},
        {
            "bool": {
                "must": [
                    {
                        "nested": {
                            "path": "refs",
                            "query": {
                                "bool": {
                                    "must": [
                                        {"term": {"refs.law": "bgb"}},
                                        {"term": {"refs.section": "1"}},
                                        {
                                            "bool": {
                                                "should": [
                                                    {"term": {"refs.paragraph": "a"}},
                                                    {"term": {"refs.paragraph": "b"}},
                                                ]
                                            }
                                        },
                                    ]
                                }
                            },
                        }
                    }
                ]
            }
        },
    ),
    # Logical sub-group mixing nested paths -> NOT absorbed, each gets its own nested query
    (
        {
            "operator": "AND",
            "conditions": [
                {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                {
                    "operator": "OR",
                    "conditions": [
                        {"field": "meta.refs.section", "operator": "==", "value": "1"},
                        {"field": "meta.tags.name", "operator": "==", "value": "important"},
                    ],
                },
            ],
        },
        {"refs", "tags"},
        {
            "bool": {
                "must": [
                    {
                        "bool": {
                            "should": [
                                {"nested": {"path": "refs", "query": {"term": {"refs.section": "1"}}}},
                                {"nested": {"path": "tags", "query": {"term": {"tags.name": "important"}}}},
                            ]
                        }
                    },
                    {"nested": {"path": "refs", "query": {"term": {"refs.law": "bgb"}}}},
                ]
            }
        },
    ),
    # NOT of conditions on the same nested path
    (
        {
            "operator": "NOT",
            "conditions": [
                {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                {"field": "meta.refs.section", "operator": "==", "value": "1"},
            ],
        },
        {"refs"},
        {
            "bool": {
                "must_not": [
                    {
                        "bool": {
                            "must": [
                                {
                                    "nested": {
                                        "path": "refs",
                                        "query": {
                                            "bool": {
                                                "must": [
                                                    {"term": {"refs.law": "bgb"}},
                                                    {"term": {"refs.section": "1"}},
                                                ]
                                            }
                                        },
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
        },
    ),
    # NOT with mixed nested and flat fields
    (
        {
            "operator": "NOT",
            "conditions": [
                {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                {"field": "meta.status", "operator": "==", "value": "active"},
            ],
        },
        {"refs"},
        {
            "bool": {
                "must_not": [
                    {
                        "bool": {
                            "must": [
                                {"term": {"status": "active"}},
                                {"nested": {"path": "refs", "query": {"term": {"refs.law": "bgb"}}}},
                            ]
                        }
                    }
                ]
            }
        },
    ),
    # Range conditions on the same nested sub-field -> merged inside nested query
    (
        {
            "operator": "AND",
            "conditions": [
                {"field": "meta.refs.score", "operator": ">=", "value": 5},
                {"field": "meta.refs.score", "operator": "<", "value": 10},
            ],
        },
        {"refs"},
        {
            "bool": {
                "must": [
                    {
                        "nested": {
                            "path": "refs",
                            "query": {"range": {"refs.score": {"gte": 5, "lt": 10}}},
                        }
                    }
                ]
            }
        },
    ),
]


@pytest.mark.parametrize("filters, expected", filters_data)
def test_normalize_filters(filters, expected):
    result = normalize_filters(filters)
    assert result == expected


def test_not_equal_none_list_text_and_term():
    ne_none = normalize_filters({"field": "meta.k", "operator": "!=", "value": None})
    assert ne_none == {"bool": {"must": {"exists": {"field": "k"}}}}
    ne_list = normalize_filters({"field": "meta.k", "operator": "!=", "value": [1, 2]})
    assert ne_list == {"bool": {"must": {"bool": {"must_not": {"terms": {"k": [1, 2]}}}}}}

    ne_text = normalize_filters({"field": "content", "operator": "!=", "value": "hello"})
    assert ne_text == {"bool": {"must": {"bool": {"must_not": {"match_phrase": {"content": "hello"}}}}}}

    ne_term = normalize_filters({"field": "meta.k", "operator": "!=", "value": "v"})
    assert ne_term == {"bool": {"must": {"bool": {"must_not": {"term": {"k": "v"}}}}}}


@pytest.mark.parametrize(
    ("operator", "value", "expected"),
    [
        (
            "in",
            ["a b", "c"],
            {
                "bool": {
                    "should": [
                        {"match_phrase": {"content": "a b"}},
                        {"match_phrase": {"content": "c"}},
                    ]
                }
            },
        ),
        (
            "not in",
            ["a b"],
            {"bool": {"must_not": [{"match_phrase": {"content": "a b"}}]}},
        ),
        # An empty `should` would match every document, so an empty list falls back to `terms`
        ("in", [], {"terms": {"content": []}}),
        ("not in", [], {"bool": {"must_not": {"terms": {"content": []}}}}),
    ],
    ids=["in", "not_in", "in_empty", "not_in_empty"],
)
def test_in_and_not_in_on_content(operator, value, expected):
    result = normalize_filters({"field": "content", "operator": operator, "value": value})
    assert result == {"bool": {"must": expected}}


def test_equal_with_list_passes_field_as_script_param():
    # The field name must be bound as a script parameter, never interpolated into the Painless source,
    # otherwise a quote in the field name breaks out of the string literal and injects code.
    field = "x'].size()); return 1; //"
    result = normalize_filters({"field": f"meta.{field}", "operator": "==", "value": ["a", "b"]})

    script = result["bool"]["must"]["terms_set"][field]["minimum_should_match_script"]
    assert script == {
        "source": "Math.max(params.num_terms, doc[params.field].size())",
        "params": {"field": field},
    }


def test_normalize_filters_invalid_operator():
    with pytest.raises(FilterError):
        normalize_filters({"operator": "INVALID", "conditions": []})


def test_normalize_filters_unknown_comparison_operator():
    with pytest.raises(FilterError, match="Unknown comparison operator 'icontains'"):
        normalize_filters({"field": "meta.type", "operator": "icontains", "value": "article"})


def test_normalize_filters_malformed():
    # Missing operator
    with pytest.raises(FilterError):
        normalize_filters({"conditions": []})

    # Missing conditions
    with pytest.raises(FilterError):
        normalize_filters({"operator": "AND"})

    # Missing comparison field
    with pytest.raises(FilterError):
        normalize_filters({"operator": "AND", "conditions": [{"operator": "==", "value": "article"}]})

    # Missing comparison operator
    with pytest.raises(FilterError):
        normalize_filters({"operator": "AND", "conditions": [{"field": "meta.type", "operator": "=="}]})

    # Missing comparison value
    with pytest.raises(FilterError):
        normalize_filters({"operator": "AND", "conditions": [{"field": "meta.type", "value": "article"}]})


def test_normalize_ranges():
    conditions = [
        {"range": {"date": {"lt": "2021-01-01"}}},
        {"range": {"date": {"gte": "2015-01-01"}}},
    ]
    conditions = _normalize_ranges(conditions)
    assert conditions == [
        {"range": {"date": {"lt": "2021-01-01", "gte": "2015-01-01"}}},
    ]


def test_or_of_ranges_on_same_field_are_not_merged():
    # `price < 10 OR price > 100` must stay two separate range clauses under `should`.
    # Merging them into a single {"lt": 10, "gt": 100} range means price < 10 AND
    # price > 100, which matches no document.
    filters = {
        "operator": "OR",
        "conditions": [
            {"field": "meta.price", "operator": "<", "value": 10},
            {"field": "meta.price", "operator": ">", "value": 100},
        ],
    }
    assert normalize_filters(filters) == {
        "bool": {
            "should": [
                {"range": {"price": {"lt": 10}}},
                {"range": {"price": {"gt": 100}}},
            ]
        }
    }


def test_or_of_ranges_on_same_nested_field_are_not_merged():
    # Same range-merge bug inside a nested-field logical group: an OR of two ranges on
    # the same nested sub-field must stay two separate range clauses, not collapse into
    # a single impossible range.
    filters = {
        "operator": "OR",
        "conditions": [
            {"field": "meta.refs.score", "operator": "<", "value": 10},
            {"field": "meta.refs.score", "operator": ">", "value": 100},
        ],
    }
    assert normalize_filters(filters, nested_fields={"refs"}) == {
        "bool": {
            "should": [
                {
                    "nested": {
                        "path": "refs",
                        "query": {
                            "bool": {
                                "should": [
                                    {"range": {"refs.score": {"lt": 10}}},
                                    {"range": {"refs.score": {"gt": 100}}},
                                ]
                            }
                        },
                    }
                }
            ]
        }
    }


def test_and_of_same_operator_ranges_keeps_both_bounds():
    # `price > 5 AND price > 1` must stay two separate range clauses under `must`.
    # Merging them into a single range makes the second `gt` overwrite the first,
    # silently dropping a bound and matching documents the filter excludes.
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "meta.price", "operator": ">", "value": 5},
            {"field": "meta.price", "operator": ">", "value": 1},
        ],
    }
    assert normalize_filters(filters) == {
        "bool": {
            "must": [
                {"range": {"price": {"gt": 5}}},
                {"range": {"price": {"gt": 1}}},
            ]
        }
    }


def test_not_of_same_operator_ranges_keeps_both_bounds():
    filters = {
        "operator": "NOT",
        "conditions": [
            {"field": "meta.price", "operator": "<=", "value": 5},
            {"field": "meta.price", "operator": "<=", "value": 1},
        ],
    }
    assert normalize_filters(filters) == {
        "bool": {
            "must_not": [
                {
                    "bool": {
                        "must": [
                            {"range": {"price": {"lte": 5}}},
                            {"range": {"price": {"lte": 1}}},
                        ]
                    }
                }
            ]
        }
    }


def test_and_of_same_side_bounds_keeps_both_clauses():
    # `lt` and `lte` constrain the same side, and Elasticsearch keeps only one of them per
    # clause, so they must not be merged even though the keys differ.
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "meta.price", "operator": "<", "value": 3},
            {"field": "meta.price", "operator": "<=", "value": 5},
        ],
    }
    assert normalize_filters(filters) == {
        "bool": {
            "must": [
                {"range": {"price": {"lt": 3}}},
                {"range": {"price": {"lte": 5}}},
            ]
        }
    }


def test_and_of_same_operator_ranges_on_same_nested_field_keeps_both_bounds():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "meta.refs.score", "operator": ">", "value": 5},
            {"field": "meta.refs.score", "operator": ">", "value": 1},
        ],
    }
    assert normalize_filters(filters, nested_fields={"refs"}) == {
        "bool": {
            "must": [
                {
                    "nested": {
                        "path": "refs",
                        "query": {
                            "bool": {
                                "must": [
                                    {"range": {"refs.score": {"gt": 5}}},
                                    {"range": {"refs.score": {"gt": 1}}},
                                ]
                            }
                        },
                    }
                }
            ]
        }
    }


def test_normalize_ranges_starts_a_new_clause_on_a_repeated_bound():
    conditions = [
        {"range": {"price": {"gt": 1}}},
        {"range": {"price": {"gt": 5}}},
        {"range": {"price": {"lt": 10}}},
    ]
    # The `lt` still merges into the first clause; only the repeated `gt` splits.
    assert _normalize_ranges(conditions) == [
        {"range": {"price": {"gt": 1, "lt": 10}}},
        {"range": {"price": {"gt": 5}}},
    ]


@pytest.mark.parametrize("filters, nested_fields, expected", nested_filters_data)
def test_normalize_filters_with_nested_fields(filters, nested_fields, expected):
    result = normalize_filters(filters, nested_fields=nested_fields)
    assert result == expected


class TestGetConditionNestedPath:
    def test_with_meta_prefix(self):
        condition = {"field": "meta.refs.law", "operator": "==", "value": "bgb"}
        assert _get_nested_path(condition, {"refs"}) == "refs"

    def test_without_meta_prefix(self):
        condition = {"field": "refs.law", "operator": "==", "value": "bgb"}
        assert _get_nested_path(condition, {"refs"}) == "refs"

    def test_deeply_nested(self):
        condition = {"field": "meta.a.b.c", "operator": "==", "value": "x"}
        assert _get_nested_path(condition, {"a.b"}) == "a.b"

    def test_field_is_nested_path_itself(self):
        """The field itself is the nested path -- not a sub-field, so returns None."""
        condition = {"field": "meta.refs", "operator": "==", "value": "x"}
        assert _get_nested_path(condition, {"refs"}) is None

    def test_no_nested_match(self):
        condition = {"field": "meta.status", "operator": "==", "value": "active"}
        assert _get_nested_path(condition, {"refs"}) is None

    def test_empty_nested_fields(self):
        condition = {"field": "meta.refs.law", "operator": "==", "value": "bgb"}
        assert _get_nested_path(condition, set()) is None


class TestGetLogicalConditionNestedPath:
    def test_all_same_nested_path(self):
        condition = {
            "operator": "OR",
            "conditions": [
                {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                {"field": "meta.refs.section", "operator": "==", "value": "1"},
            ],
        }
        assert _get_logical_condition_nested_path(condition, {"refs"}) == "refs"

    def test_mixed_nested_paths(self):
        condition = {
            "operator": "OR",
            "conditions": [
                {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                {"field": "meta.tags.name", "operator": "==", "value": "important"},
            ],
        }
        assert _get_logical_condition_nested_path(condition, {"refs", "tags"}) is None

    def test_nested_logical_subgroup(self):
        """Deeply nested logical groups that all target the same path."""
        condition = {
            "operator": "AND",
            "conditions": [
                {
                    "operator": "OR",
                    "conditions": [
                        {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                        {"field": "meta.refs.law", "operator": "==", "value": "stgb"},
                    ],
                },
                {"field": "meta.refs.section", "operator": "==", "value": "1"},
            ],
        }
        assert _get_logical_condition_nested_path(condition, {"refs"}) == "refs"

    def test_some_non_nested(self):
        """If some leaves are not on a nested path, returns None."""
        condition = {
            "operator": "OR",
            "conditions": [
                {"field": "meta.refs.law", "operator": "==", "value": "bgb"},
                {"field": "meta.status", "operator": "==", "value": "active"},
            ],
        }
        assert _get_logical_condition_nested_path(condition, {"refs"}) is None


@pytest.mark.integration
class TestFilters(FilterDocumentsTest):
    def assert_documents_are_equal(self, received: list[Document], expected: list[Document]):
        """
        The OpenSearchDocumentStore.filter_documents() method returns documents with their score set.
        We don't want to compare the score, so we set it to None before comparing.
        Embeddings are not exactly the same when retrieved from OpenSearch (float round-trip),
        so we compare them approximately and then set both to None for the final equality check.
        """
        assert len(received) == len(expected)
        received = sorted(received, key=lambda x: x.id)
        expected = sorted(expected, key=lambda x: x.id)
        for received_doc, expected_doc in zip(received, expected, strict=True):
            received_doc.score = None
            if received_doc.embedding is None:
                assert expected_doc.embedding is None
            else:
                assert received_doc.embedding == pytest.approx(expected_doc.embedding)
            received_doc.embedding, expected_doc.embedding = None, None
            assert received_doc == expected_doc

    def test_comparison_equal_with_list_matches_exact_set(self, document_store):
        docs = [
            Document(id="1", content="exact", meta={"tags": ["a", "b"]}),
            Document(id="2", content="exact, other order", meta={"tags": ["b", "a"]}),
            Document(id="3", content="subset", meta={"tags": ["a"]}),
            Document(id="4", content="superset", meta={"tags": ["a", "b", "c"]}),
        ]
        document_store.write_documents(docs)

        result = document_store.filter_documents(filters={"field": "meta.tags", "operator": "==", "value": ["a", "b"]})

        self.assert_documents_are_equal(result, docs[:2])
