# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from decimal import Decimal

import pytest
from haystack.dataclasses.document import Document
from haystack.testing.document_store import FilterDocumentsTest
from psycopg.adapt import PyFormat, Transformer
from psycopg.sql import SQL, Composed
from psycopg.sql import Literal as SQLLiteral
from psycopg.types.json import Jsonb

from haystack_integrations.document_stores.pgvector.filters import (
    FilterError,
    _convert_filters_to_where_clause_and_params,
    _parse_comparison_condition,
    _parse_logical_condition,
    _treat_meta_field,
    _treat_meta_field_as_jsonb,
    _validate_filters,
)


def _render(composed: Composed) -> str:
    """Render a psycopg Composed object to a plain SQL string for assertions."""
    return composed.as_string(Transformer())


@pytest.mark.integration
class TestFilters(FilterDocumentsTest):
    def assert_documents_are_equal(self, received: list[Document], expected: list[Document]):
        """
        This overrides the default assert_documents_are_equal from FilterDocumentsTest.
        It is needed because the embeddings are not exactly the same when they are retrieved from Postgres.
        """

        assert len(received) == len(expected)
        received.sort(key=lambda x: x.id)
        expected.sort(key=lambda x: x.id)
        for received_doc, expected_doc in zip(received, expected, strict=True):
            # we first compare the embeddings approximately
            if received_doc.embedding is None:
                assert expected_doc.embedding is None
            else:
                assert received_doc.embedding == pytest.approx(expected_doc.embedding)

            received_doc_no_embedding = replace(received_doc, embedding=None)
            expected_doc_no_embedding = replace(expected_doc, embedding=None)
            assert received_doc_no_embedding == expected_doc_no_embedding

    @pytest.mark.skip(reason="NOT operator is not supported in PgvectorDocumentStore")
    def test_not_operator(self, document_store, filterable_docs): ...

    def test_like_operator(self, document_store, filterable_docs):
        document_store.write_documents(filterable_docs)
        filters = {"field": "content", "operator": "like", "value": "%Foo%"}
        result = document_store.filter_documents(filters=filters)

        self.assert_documents_are_equal(result, [d for d in filterable_docs if "Foo" in d.content])

    def test_like_operator_startswith(self, document_store, filterable_docs):
        document_store.write_documents(filterable_docs)
        filters = {"field": "content", "operator": "like", "value": "Foo%"}
        result = document_store.filter_documents(filters=filters)

        self.assert_documents_are_equal(result, [d for d in filterable_docs if d.content.startswith("Foo")])

    def test_like_operator_nb_chars(self, document_store, filterable_docs):
        document_store.write_documents(filterable_docs)
        filters = {"field": "content", "operator": "like", "value": "A Foobar Document__"}
        result = document_store.filter_documents(filters=filters)

        self.assert_documents_are_equal(
            result,
            [
                d
                for d in filterable_docs
                if (d.content.startswith("A Foobar Document") and len(d.content) == (len("A Foobar Document") + 2))
            ],
        )

    def test_not_like_operator(self, document_store, filterable_docs):
        document_store.write_documents(filterable_docs)
        filters = {"field": "content", "operator": "not like", "value": "%Foo%"}
        result = document_store.filter_documents(filters=filters)

        self.assert_documents_are_equal(result, [d for d in filterable_docs if "Foo" not in d.content])

    def test_not_like_operator_startswith(self, document_store, filterable_docs):
        document_store.write_documents(filterable_docs)
        filters = {"field": "content", "operator": "not like", "value": "Foo%"}
        result = document_store.filter_documents(filters=filters)

        self.assert_documents_are_equal(result, [d for d in filterable_docs if not d.content.startswith("Foo")])

    def test_not_like_operator_nb_chars(self, document_store, filterable_docs):
        document_store.write_documents(filterable_docs)
        filters = {"field": "content", "operator": "not like", "value": "A Foobar Document__"}
        result = document_store.filter_documents(filters=filters)

        self.assert_documents_are_equal(
            result,
            [
                d
                for d in filterable_docs
                if not (d.content.startswith("A Foobar Document") and len(d.content) == (len("A Foobar Document") + 2))
            ],
        )

    def test_complex_filter(self, document_store, filterable_docs):
        document_store.write_documents(filterable_docs)
        filters = {
            "operator": "OR",
            "conditions": [
                {
                    "operator": "AND",
                    "conditions": [
                        {"field": "meta.number", "operator": "==", "value": 100},
                        {"field": "meta.chapter", "operator": "==", "value": "intro"},
                    ],
                },
                {
                    "operator": "AND",
                    "conditions": [
                        {"field": "meta.page", "operator": "==", "value": "90"},
                        {"field": "meta.chapter", "operator": "==", "value": "conclusion"},
                    ],
                },
            ],
        }

        result = document_store.filter_documents(filters=filters)

        self.assert_documents_are_equal(
            result,
            [
                d
                for d in filterable_docs
                if (d.meta.get("number") == 100 and d.meta.get("chapter") == "intro")
                or (d.meta.get("page") == "90" and d.meta.get("chapter") == "conclusion")
            ],
        )

    @staticmethod
    def _docs_with_array_meta():
        return [
            Document(content="doc with tag1 and tag2", meta={"tags": ["tag1", "tag2"]}),
            Document(content="doc with tag1 and tag3", meta={"tags": ["tag1", "tag3"]}),
            Document(content="doc with tag4", meta={"tags": ["tag4"]}),
        ]

    def test_comparison_with_int_value_on_float_meta(self, document_store):
        docs = [
            Document(content="float", meta={"number": 1.5}),
            Document(content="int", meta={"number": 3}),
        ]
        document_store.write_documents(docs)

        result = document_store.filter_documents(filters={"field": "meta.number", "operator": ">=", "value": 1})
        assert {doc.content for doc in result} == {"float", "int"}

    def test_comparison_with_float_value_keeps_double_precision(self, document_store):
        docs = [
            Document(content="tenth", meta={"number": 0.1}),
            Document(content="large", meta={"number": 16777217.0}),
        ]
        document_store.write_documents(docs)

        result = document_store.filter_documents(filters={"field": "meta.number", "operator": "==", "value": 0.1})
        assert {doc.content for doc in result} == {"tenth"}
        result = document_store.filter_documents(filters={"field": "meta.number", "operator": ">", "value": 16777216.0})
        assert {doc.content for doc in result} == {"large"}

    def test_comparison_with_int_value_beyond_32_bit(self, document_store):
        document_store.write_documents([Document(content="big", meta={"number": 2**31})])

        result = document_store.filter_documents(filters={"field": "meta.number", "operator": "==", "value": 2**31})
        assert {doc.content for doc in result} == {"big"}

    @pytest.mark.parametrize("field", ["meta.number", "meta.name", "content", "id"])
    @pytest.mark.parametrize("operator, expected", [("in", set()), ("not in", {"a", "b"})])
    def test_in_and_not_in_with_empty_list(self, document_store, field, operator, expected):
        document_store.write_documents([Document(content="a", meta={"number": 1}), Document(content="b")])

        result = document_store.filter_documents(filters={"field": field, "operator": operator, "value": []})
        assert {doc.content for doc in result} == expected

    @pytest.mark.parametrize(
        "operator, expected",
        [("in", {"float", "int"}), ("not in", {"other", "no number"})],
    )
    def test_in_and_not_in_with_mixed_int_float_list(self, document_store, operator, expected):
        docs = [
            Document(content="float", meta={"number": 1.5}),
            Document(content="int", meta={"number": 3}),
            Document(content="other", meta={"number": 2}),
            Document(content="no number", meta={"name": "x"}),
        ]
        document_store.write_documents(docs)

        result = document_store.filter_documents(
            filters={"field": "meta.number", "operator": operator, "value": [1.5, 3]}
        )
        assert {doc.content for doc in result} == expected

    def test_array_contains_operator(self, document_store):
        docs = self._docs_with_array_meta()
        document_store.write_documents(docs)

        # array_contains requires ALL listed values to be present in the meta array
        result = document_store.filter_documents(
            filters={"field": "meta.tags", "operator": "array_contains", "value": ["tag1", "tag2"]}
        )
        assert {doc.content for doc in result} == {"doc with tag1 and tag2"}

    def test_array_contains_operator_single_value(self, document_store):
        docs = self._docs_with_array_meta()
        document_store.write_documents(docs)

        result = document_store.filter_documents(
            filters={"field": "meta.tags", "operator": "array_contains", "value": ["tag1"]}
        )
        assert {doc.content for doc in result} == {"doc with tag1 and tag2", "doc with tag1 and tag3"}

    def test_array_overlaps_operator(self, document_store):
        docs = self._docs_with_array_meta()
        document_store.write_documents(docs)

        # array_overlaps requires AT LEAST ONE listed value to be present in the meta array
        result = document_store.filter_documents(
            filters={"field": "meta.tags", "operator": "array_overlaps", "value": ["tag1", "tag3"]}
        )
        assert {doc.content for doc in result} == {"doc with tag1 and tag2", "doc with tag1 and tag3"}

    def test_array_overlaps_operator_no_match(self, document_store):
        docs = self._docs_with_array_meta()
        document_store.write_documents(docs)

        result = document_store.filter_documents(
            filters={"field": "meta.tags", "operator": "array_overlaps", "value": ["nonexistent"]}
        )
        assert result == []

    def test_array_operators_combined(self, document_store):
        docs = self._docs_with_array_meta()
        document_store.write_documents(docs)

        result = document_store.filter_documents(
            filters={
                "operator": "AND",
                "conditions": [
                    {"field": "meta.tags", "operator": "array_contains", "value": ["tag1"]},
                    {"field": "meta.tags", "operator": "array_overlaps", "value": ["tag3"]},
                ],
            }
        )
        assert {doc.content for doc in result} == {"doc with tag1 and tag3"}

    @pytest.mark.parametrize("operator", ["array_contains", "array_overlaps"])
    def test_array_operators_ignore_non_array_meta(self, document_store, operator):
        # meta shapes vary across sources, so the same key can hold an array in one document and a
        # bare string or an object in another. `?|` matches a top-level key or array element, so
        # without the jsonb_typeof guard the object and the string below would both match.
        document_store.write_documents(
            [
                Document(content="array meta", meta={"tags": ["tag1", "tag2"]}),
                Document(content="string meta", meta={"tags": "tag1"}),
                Document(content="object meta", meta={"tags": {"tag1": "value"}}),
                Document(content="missing key", meta={"other": "tag1"}),
            ]
        )

        result = document_store.filter_documents(
            filters={"field": "meta.tags", "operator": operator, "value": ["tag1"]}
        )
        assert {doc.content for doc in result} == {"array meta"}

    @pytest.fixture
    def nested_meta_docs(self) -> list[Document]:
        return [
            Document(
                id="ana",
                content="ana",
                meta={"author": {"team": "search", "level": 3, "tags": ["lead"], "info": {"city": "Berlin"}}},
            ),
            Document(id="bo", content="bo", meta={"author": {"team": "infra", "level": 1}}),
            Document(id="empty", content="empty", meta={"author": {}}),
            Document(id="none", content="none", meta={"author": None}),
            Document(id="string", content="string", meta={"author": "carla"}),
            Document(id="list", content="list", meta={"author": [{"team": "search"}]}),
            Document(id="missing", content="missing", meta={"other": 1}),
        ]

    @pytest.mark.parametrize(
        ("filters", "expected_ids"),
        [
            ({"field": "meta.author.team", "operator": "==", "value": "search"}, {"ana"}),
            (
                {"field": "meta.author.team", "operator": "!=", "value": "search"},
                {"bo", "empty", "none", "string", "list", "missing"},
            ),
            ({"field": "meta.author.team", "operator": "in", "value": ["search", "infra"]}, {"ana", "bo"}),
            (
                {"field": "meta.author.team", "operator": "not in", "value": ["search", "infra"]},
                {"empty", "none", "string", "list", "missing"},
            ),
            ({"field": "meta.author.level", "operator": ">", "value": 2}, {"ana"}),
            ({"field": "meta.author.info.city", "operator": "==", "value": "Berlin"}, {"ana"}),
            (
                {"field": "meta.author.team", "operator": "==", "value": None},
                {"empty", "none", "string", "list", "missing"},
            ),
            ({"field": "meta.author.tags", "operator": "array_contains", "value": ["lead"]}, {"ana"}),
            (
                {
                    "operator": "AND",
                    "conditions": [
                        {"field": "meta.author.team", "operator": "==", "value": "infra"},
                        {"field": "meta.author.level", "operator": "<", "value": 2},
                    ],
                },
                {"bo"},
            ),
        ],
        ids=["eq", "ne", "in", "not_in", "gt", "three_levels", "eq_none", "array_contains", "and"],
    )
    def test_nested_meta_filters(self, document_store, nested_meta_docs, filters, expected_ids):
        document_store.write_documents(nested_meta_docs)

        result = document_store.filter_documents(filters=filters)

        assert {doc.id for doc in result} == expected_ids

    def test_nested_meta_delete_by_filter(self, document_store, nested_meta_docs):
        document_store.write_documents(nested_meta_docs)

        deleted = document_store.delete_by_filter(
            filters={"field": "meta.author.team", "operator": "!=", "value": "search"}
        )

        assert deleted == 6
        assert [doc.id for doc in document_store.filter_documents()] == ["ana"]


def test_treat_meta_field():
    cast_numeric = SQL("(") + SQL("meta->>") + SQLLiteral("number") + SQL(")::numeric")
    no_cast_name = SQL("meta->>") + SQLLiteral("name")
    cast_boolean = SQL("(") + SQL("meta->>") + SQLLiteral("bool") + SQL(")::boolean")

    assert _treat_meta_field(field="meta.number", value=9) == cast_numeric
    assert _treat_meta_field(field="meta.number", value=[1, 2, 3]) == cast_numeric
    assert _treat_meta_field(field="meta.name", value="my_name") == no_cast_name
    assert _treat_meta_field(field="meta.name", value=["my_name"]) == no_cast_name
    assert _treat_meta_field(field="meta.number", value=1.1) == cast_numeric
    assert _treat_meta_field(field="meta.number", value=[1.1, 2.2]) == cast_numeric
    assert _treat_meta_field(field="meta.bool", value=True) == cast_boolean
    assert _treat_meta_field(field="meta.bool", value=[True, False]) == cast_boolean


@pytest.mark.parametrize("operator", ["in", "not in"])
def test_in_mixed_int_float_list_is_sent_as_numeric(operator):
    # psycopg cannot dump a list that mixes int and float. Send all-numeric lists as
    # Decimal so they adapt as numeric[] and match the ::numeric meta cast.
    filters = {"field": "meta.score", "operator": operator, "value": [-2.5, -2]}
    _, params = _convert_filters_to_where_clause_and_params(filters)
    assert params == ([[Decimal("-2.5"), Decimal("-2")]],)
    Transformer().get_dumper(params[0], PyFormat.AUTO).dump(params[0])


def test_in_boolean_list_is_not_converted_to_numeric():
    # bool is a subclass of int, but bool lists must stay as boolean[]
    filters = {"field": "meta.flag", "operator": "in", "value": [True, False]}
    _, params = _convert_filters_to_where_clause_and_params(filters)
    assert params == ([[True, False]],)


def test_treat_meta_field_sql_injection_is_safely_escaped():
    # SQL injection attempts are safely escaped by SQLLiteral rather than rejected
    result = _treat_meta_field(field="meta.name' OR 1=1 --", value="x")
    assert isinstance(result, Composed)
    assert result == SQL("meta->>") + SQLLiteral("name' OR 1=1 --")


def test_treat_meta_field_resolves_nested_keys():
    assert _render(_treat_meta_field(field="meta.author.team", value="search")) == "meta->'author'->>'team'"
    assert (
        _render(_treat_meta_field(field="meta.author.info.level", value=3))
        == "(meta->'author'->'info'->>'level')::numeric"
    )
    assert _render(_treat_meta_field_as_jsonb(field="meta.author.tags")) == "meta->'author'->'tags'"


def test_treat_meta_field_nested_sql_injection_is_safely_escaped():
    assert _render(_treat_meta_field(field="meta.a' OR 1=1 --.b", value="x")) == "meta->'a'' OR 1=1 --'->>'b'"


def test_treat_meta_field_as_jsonb():
    # array operators access the meta value as JSONB (->) without a cast, unlike _treat_meta_field (->>)
    assert _treat_meta_field_as_jsonb(field="meta.tags") == SQL("meta->") + SQLLiteral("tags")


def test_treat_meta_field_as_jsonb_sql_injection_is_safely_escaped():
    result = _treat_meta_field_as_jsonb(field="meta.tags' OR 1=1 --")
    assert isinstance(result, Composed)
    assert result == SQL("meta->") + SQLLiteral("tags' OR 1=1 --")


def test_array_contains_condition():
    condition = {"field": "meta.tags", "operator": "array_contains", "value": ["tag1", "tag2"]}
    query, values = _parse_comparison_condition(condition)

    assert _render(query) == "meta->'tags' @> %s"
    # the value is wrapped as a single Jsonb param holding the original list
    assert len(values) == 1
    assert isinstance(values[0], Jsonb)
    assert values[0].obj == ["tag1", "tag2"]


def test_array_overlaps_condition():
    condition = {"field": "meta.tags", "operator": "array_overlaps", "value": ["tag1", "tag2"]}
    query, values = _parse_comparison_condition(condition)

    # the jsonb_typeof guard keeps `?|` from matching objects (by key) or bare strings
    assert _render(query) == "(jsonb_typeof(meta->'tags') = 'array' AND meta->'tags' ?| %s)"
    # the list is wrapped twice (once here, once by _parse_comparison_condition), exactly like 'in',
    # so psycopg adapts it to a nested Postgres text[]; `?|` deconstructs it to the same elements
    assert values == [[["tag1", "tag2"]]]


def test_array_contains_non_list_value_raises():
    condition = {"field": "meta.tags", "operator": "array_contains", "value": "tag1"}
    with pytest.raises(FilterError):
        _parse_comparison_condition(condition)


def test_array_overlaps_non_list_value_raises():
    condition = {"field": "meta.tags", "operator": "array_overlaps", "value": "tag1"}
    with pytest.raises(FilterError):
        _parse_comparison_condition(condition)


def test_array_overlaps_non_string_elements_raises():
    condition = {"field": "meta.tags", "operator": "array_overlaps", "value": [1, 2]}
    with pytest.raises(FilterError):
        _parse_comparison_condition(condition)


@pytest.mark.parametrize("operator", ["array_contains", "array_overlaps"])
def test_array_operators_empty_list_raises(operator):
    # `@> '[]'` matches every array and `?| '{}'` matches nothing, so an empty list would mean
    # "everything" for one operator and "nothing" for the other. Reject it instead.
    condition = {"field": "meta.tags", "operator": operator, "value": []}
    with pytest.raises(FilterError, match="non-empty list"):
        _parse_comparison_condition(condition)


@pytest.mark.parametrize("operator", ["array_contains", "array_overlaps"])
def test_array_operators_on_non_meta_field_raises(operator):
    # top-level columns are never JSONB arrays, so this must fail before reaching the database
    condition = {"field": "content", "operator": operator, "value": ["tag1"]}
    with pytest.raises(FilterError, match="only supported on meta fields"):
        _parse_comparison_condition(condition)


def test_convert_filters_array_contains():
    filters = {"field": "meta.tags", "operator": "array_contains", "value": ["tag1", "tag2"]}
    where_clause, params = _convert_filters_to_where_clause_and_params(filters)

    assert _render(where_clause) == " WHERE meta->'tags' @> %s"
    assert len(params) == 1
    assert isinstance(params[0], Jsonb)
    assert params[0].obj == ["tag1", "tag2"]


def test_convert_filters_array_overlaps():
    filters = {"field": "meta.tags", "operator": "array_overlaps", "value": ["tag1", "tag2"]}
    where_clause, params = _convert_filters_to_where_clause_and_params(filters)

    assert _render(where_clause) == " WHERE (jsonb_typeof(meta->'tags') = 'array' AND meta->'tags' ?| %s)"
    assert params == ([["tag1", "tag2"]],)


def test_comparison_condition_missing_operator():
    condition = {"field": "meta.type", "value": "article"}
    with pytest.raises(FilterError):
        _parse_comparison_condition(condition)


def test_comparison_condition_missing_value():
    condition = {"field": "meta.type", "operator": "=="}
    with pytest.raises(FilterError):
        _parse_comparison_condition(condition)


def test_comparison_condition_unknown_operator():
    condition = {"field": "meta.type", "operator": "unknown", "value": "article"}
    with pytest.raises(FilterError):
        _parse_comparison_condition(condition)


@pytest.mark.parametrize("operator", ["like", "not like"])
def test_comparison_condition_like_operator_requires_str_value(operator):
    # pgvector-specific: LIKE / NOT LIKE require a string operand.
    condition = {"field": "meta.name", "operator": operator, "value": 123}
    with pytest.raises(FilterError, match="must be a str when using 'LIKE'"):
        _parse_comparison_condition(condition)


def test_logical_condition_missing_operator():
    condition = {"conditions": []}
    with pytest.raises(FilterError):
        _parse_logical_condition(condition)


def test_logical_condition_missing_conditions():
    condition = {"operator": "AND"}
    with pytest.raises(FilterError):
        _parse_logical_condition(condition)


def test_logical_condition_unknown_operator():
    condition = {"operator": "unknown", "conditions": []}
    with pytest.raises(FilterError):
        _parse_logical_condition(condition)


def test_logical_condition_nested():
    condition = {
        "operator": "AND",
        "conditions": [
            {
                "operator": "OR",
                "conditions": [
                    {"field": "meta.domain", "operator": "!=", "value": "science"},
                    {"field": "meta.chapter", "operator": "in", "value": ["intro", "conclusion"]},
                ],
            },
            {
                "operator": "OR",
                "conditions": [
                    {"field": "meta.number", "operator": ">=", "value": 90},
                    {"field": "meta.author", "operator": "not in", "value": ["John", "Jane"]},
                ],
            },
        ],
    }
    query, values = _parse_logical_condition(condition)
    assert isinstance(query, Composed)

    expected_sql = (
        "("
        "(meta->>'domain' IS DISTINCT FROM %s OR meta->>'chapter' = ANY(%s))"
        " AND "
        "((meta->>'number')::numeric >= %s OR (meta->>'author' IS NULL OR meta->>'author' != ALL(%s)))"
        ")"
    )
    assert _render(query) == expected_sql
    assert values == ["science", [["intro", "conclusion"]], 90, [["John", "Jane"]]]


def test_logical_condition_not_in_is_parenthesized_when_and_combined():
    # `not in` renders an internal `OR` (`IS NULL OR != ALL`). Without surrounding
    # parentheses that `OR` escapes an enclosing `AND` (AND binds tighter than OR in
    # SQL), so an AND-combined `not in` would wrongly match documents.
    condition = {
        "operator": "AND",
        "conditions": [
            {"field": "meta.number", "operator": "==", "value": 5},
            {"field": "meta.author", "operator": "not in", "value": ["John", "Jane"]},
        ],
    }
    query, values = _parse_logical_condition(condition)
    assert isinstance(query, Composed)

    expected_sql = "((meta->>'number')::numeric = %s AND (meta->>'author' IS NULL OR meta->>'author' != ALL(%s)))"
    assert _render(query) == expected_sql
    assert values == [5, [["John", "Jane"]]]


def test_convert_filters_to_where_clause_and_params():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "meta.number", "operator": "==", "value": 100},
            {"field": "meta.chapter", "operator": "==", "value": "intro"},
        ],
    }
    where_clause, params = _convert_filters_to_where_clause_and_params(filters)

    expected_sql = " WHERE ((meta->>'number')::numeric = %s AND meta->>'chapter' = %s)"
    assert _render(where_clause) == expected_sql
    assert params == (100, "intro")


@pytest.mark.parametrize("operator, expected_sql", [("in", "FALSE"), ("not in", "TRUE")])
def test_convert_filters_to_where_clause_and_params_empty_list(operator, expected_sql):
    # psycopg can't adapt an empty list to a typed array parameter, so the condition is folded into a constant
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "meta.number", "operator": operator, "value": []},
            {"field": "meta.chapter", "operator": "==", "value": "intro"},
        ],
    }
    where_clause, params = _convert_filters_to_where_clause_and_params(filters)

    assert _render(where_clause) == f" WHERE ({expected_sql} AND meta->>'chapter' = %s)"
    assert params == ("intro",)


def test_convert_filters_to_where_clause_and_params_handle_null():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "meta.number", "operator": "==", "value": None},
            {"field": "meta.chapter", "operator": "==", "value": "intro"},
        ],
    }
    where_clause, params = _convert_filters_to_where_clause_and_params(filters)

    expected_sql = " WHERE (meta->>'number' IS NULL AND meta->>'chapter' = %s)"
    assert _render(where_clause) == expected_sql
    assert params == ("intro",)


def test_convert_filters_to_where_clause_and_params_value_equal_to_no_value_sentinel():
    """A legitimate equality filter whose value is the literal string the internal
    NO_VALUE sentinel used to be ("no_value") must not be dropped from params --
    the query still has a placeholder for it."""
    filters = {"field": "meta.tag", "operator": "==", "value": "no_value"}
    where_clause, params = _convert_filters_to_where_clause_and_params(filters)

    expected_sql = " WHERE meta->>'tag' = %s"
    assert _render(where_clause) == expected_sql
    assert params == ("no_value",)


def test_validate_filters():
    filters = {"field": "meta.number", "operator": "==", "value": 100}
    _validate_filters(filters)

    my_list = ["a", "nice", "list"]
    with pytest.raises(TypeError):
        _validate_filters(my_list)

    invalid_filters = {"field": "meta.number", "value": "100"}
    with pytest.raises(ValueError):
        _validate_filters(invalid_filters)


@pytest.mark.parametrize("operator", ["AND", "OR"])
def test_logical_condition_empty_conditions_raises(operator):
    with pytest.raises(FilterError):
        _parse_logical_condition({"operator": operator, "conditions": []})


def test_logical_condition_nested_empty_conditions_raises():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "meta.type", "operator": "==", "value": "article"},
            {"operator": "OR", "conditions": []},
        ],
    }
    with pytest.raises(FilterError):
        _convert_filters_to_where_clause_and_params(filters)
