# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from haystack.errors import FilterError

from haystack_integrations.memory_stores.supermemory.filters import normalize_filters


class TestNormalizeFilters:
    @pytest.mark.parametrize(
        ("filters", "expected"),
        [
            (
                {"field": "category", "operator": "==", "value": "work"},
                {"field": "category", "operator": "eq", "value": "work"},
            ),
            (
                {"field": "meta.category", "operator": "!=", "value": "work"},
                {"field": "category", "operator": "neq", "value": "work"},
            ),
            (
                {"field": "pinned", "operator": "==", "value": True},
                {"field": "pinned", "operator": "eq", "value": True},
            ),
            (
                {"field": "priority", "operator": ">", "value": 1},
                {"field": "priority", "operator": "gt", "value": 1},
            ),
            (
                {"field": "priority", "operator": ">=", "value": 1.5},
                {"field": "priority", "operator": "gte", "value": 1.5},
            ),
            (
                {"field": "priority", "operator": "<", "value": 3},
                {"field": "priority", "operator": "lt", "value": 3},
            ),
            (
                {"field": "priority", "operator": "<=", "value": 3},
                {"field": "priority", "operator": "lte", "value": 3},
            ),
            (
                {"field": "category", "operator": "in", "value": ["work", "personal"]},
                {
                    "operator": "or",
                    "operands": [
                        {"field": "category", "operator": "eq", "value": "work"},
                        {"field": "category", "operator": "eq", "value": "personal"},
                    ],
                },
            ),
            (
                {"field": "category", "operator": "not in", "value": ["work", "personal"]},
                {
                    "operator": "and",
                    "operands": [
                        {"field": "category", "operator": "neq", "value": "work"},
                        {"field": "category", "operator": "neq", "value": "personal"},
                    ],
                },
            ),
            (
                {
                    "operator": "AND",
                    "conditions": [
                        {"field": "category", "operator": "==", "value": "work"},
                        {
                            "operator": "OR",
                            "conditions": [
                                {"field": "status", "operator": "==", "value": "active"},
                                {"field": "priority", "operator": ">=", "value": 2},
                            ],
                        },
                    ],
                },
                {
                    "operator": "and",
                    "operands": [
                        {"field": "category", "operator": "eq", "value": "work"},
                        {
                            "operator": "or",
                            "operands": [
                                {"field": "status", "operator": "eq", "value": "active"},
                                {"field": "priority", "operator": "gte", "value": 2},
                            ],
                        },
                    ],
                },
            ),
        ],
    )
    def test_normalize_filters(self, filters, expected):
        assert normalize_filters(filters) == expected

    @pytest.mark.parametrize(
        ("filters", "match"),
        [
            ("category == work", "Filters must be a dictionary"),
            ({"field": "category", "value": "work"}, "'operator' key missing"),
            ({"field": "category", "operator": "=="}, "'value' key missing"),
            ({"conditions": []}, "'operator' key missing"),
            ({"operator": "AND"}, "'conditions' key missing"),
            ({"operator": "AND", "conditions": []}, "non-empty list"),
            ({"operator": "NOT", "conditions": [{"field": "a", "operator": "==", "value": "b"}]}, "'NOT'"),
            ({"field": "created_at", "operator": ">", "value": "2026-01-01"}, "requires a number"),
            ({"field": "pinned", "operator": ">", "value": True}, "requires a number"),
            ({"field": "category", "operator": "in", "value": "work"}, "non-empty list"),
            ({"field": "category", "operator": "in", "value": []}, "non-empty list"),
            ({"field": "category", "operator": "==", "value": None}, "strings, numbers, or booleans"),
            ({"field": "tags", "operator": "==", "value": ["a"]}, "strings, numbers, or booleans"),
            ({"field": "category", "operator": "like", "value": "work%"}, "Unsupported comparison operator"),
        ],
    )
    def test_invalid_filters_raise_filter_error(self, filters, match):
        with pytest.raises(FilterError, match=match):
            normalize_filters(filters)
