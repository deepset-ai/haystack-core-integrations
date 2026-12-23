# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import operator
from base64 import b64decode
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from aerospike_sdk import Exp, ExpType, MapReturnType
from haystack import Document
from haystack.dataclasses import ByteStream, SparseEmbedding
from haystack.errors import FilterError
from haystack.utils.filters import document_matches_filter

from haystack_integrations.document_stores.aerospike import _filters
from haystack_integrations.document_stores.aerospike._converters import _encode


class _Node:
    def __init__(self, name, args, kwargs):
        self.name, self.args, self.kwargs = name, args, kwargs


class _Factories:
    def __getattr__(self, name):
        return lambda *args, **kwargs: _Node(name, args, kwargs)


def _cdt_equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_cdt_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_cdt_equal(value, right[key]) for key, value in left.items())
    return left == right


def _type_rank(value):
    return {type(None): 0, bool: 1, int: 2, str: 3, list: 4, dict: 5, bytes: 6, float: 7}[type(value)]


def _evaluate(node, bins, variables=None):
    # A unit-level expression interpreter, not a server emulator or integration
    # fixture. Typed reads deliberately fail if an expression guard is missing.
    if not isinstance(node, _Node):
        return node
    name, args = node.name, node.args
    variables = {} if variables is None else variables

    def evaluate(item):
        return _evaluate(item, bins, variables)

    if name == "exp_let":
        scope = variables.copy()
        for binding in args[0][:-1]:
            scope[binding.args[0]] = _evaluate(binding.args[1], bins, scope)
        return _evaluate(args[0][-1], bins, scope)
    if name == "var":
        return variables[args[0]]
    if name in ("val", "bool_val", "int_val", "float_val", "string_val", "list_val"):
        return args[0]
    if name == "nil":
        return None
    if name == "map_bin":
        return bins[args[0]]
    if name == "cond":
        return evaluate(args[0][1] if evaluate(args[0][0]) else args[0][2])
    if name == "and_":
        return all(evaluate(item) for item in args[0])
    if name == "or_":
        return any(evaluate(item) for item in args[0])
    if name == "not_":
        return not evaluate(args[0])
    if name in ("eq", "gt", "ge", "lt", "le"):
        return {"eq": _cdt_equal, "gt": operator.gt, "ge": operator.ge, "lt": operator.lt, "le": operator.le}[name](
            evaluate(args[0]), evaluate(args[1])
        )
    if name == "map_get_by_key":
        params = dict(zip(("return_type", "value_type", "key", "bin", "ctx"), args, strict=False)) | node.kwargs
        source = evaluate(params["bin"])
        for part in params["ctx"]:
            source = source[part]
        key = evaluate(params["key"])
        if params["return_type"] == MapReturnType.COUNT:
            return int(key in source)
        value = source[key]
        expected = {
            ExpType.STRING: str,
            ExpType.BOOL: bool,
            ExpType.INT: int,
            ExpType.FLOAT: float,
            ExpType.MAP: dict,
            ExpType.LIST: list,
        }[params["value_type"]]
        assert type(value) is expected, (value, expected)
        return value
    if name == "map_get_by_value":
        _, value, source, ctx = args
        source = evaluate(source)
        for part in ctx:
            source = source[part]
        return sum(_cdt_equal(item, evaluate(value)) for item in source.values())
    if name in ("map_size", "list_size"):
        return len(evaluate(args[0]))
    if name == "map_get_by_key_list":
        _, keys, source, _ = args
        source = evaluate(source)
        return [source[key] for key in evaluate(keys) if key in source]
    if name == "list_get_by_index_range_count":
        _, index, count, source, _ = args
        return evaluate(source)[evaluate(index) : evaluate(index) + evaluate(count)]
    if name == "list_get_by_index":
        _, value_type, index, source, _ = args
        value = evaluate(source)[evaluate(index)]
        assert isinstance(value, list if value_type == ExpType.LIST else dict)
        return value
    if name == "list_get_by_value":
        return sum(_cdt_equal(item, evaluate(args[1])) for item in evaluate(args[2]))
    if name == "list_get_by_value_range":
        _, lower, upper, source, _ = args
        lower, upper = evaluate(lower), evaluate(upper)
        assert _type_rank(lower) < _type_rank(upper)
        return sum(_type_rank(lower) <= _type_rank(item) < _type_rank(upper) for item in evaluate(source))
    raise AssertionError(name)


@pytest.fixture
def symbolic(monkeypatch):
    monkeypatch.setattr(_filters, "Exp", _Factories())
    monkeypatch.setattr(_filters, "CTX", SimpleNamespace(map_key=lambda key: key))


def _assert_oracle(filters, documents):
    compiled = _filters._compile_filters(filters)
    for doc in documents:
        bins = _encode(doc, 3)
        try:
            expected = document_matches_filter(filters, doc)
        except (FilterError, TypeError):
            assert _evaluate(compiled.error, bins) is True
        else:
            assert _evaluate(compiled.error, bins) is False, (filters, doc)
            assert _evaluate(compiled.match, bins) == expected, (filters, doc)


@pytest.mark.usefixtures("symbolic")
@pytest.mark.parametrize("comparison", ["==", "!=", ">", ">=", "<", "<=", "in", "not in"])
@pytest.mark.parametrize("value", [None, True, False, 0, 1, -2, 1.25, 2**53 + 1, float(2**63), "2024", "invalid"])
def test_scalar_lowering_matches_host_oracle(comparison, value):
    candidates = [None, False, True, 0, 1, -2, 1.25, 2**53, 2**53 + 1, 2**63 - 1, float(2**53), "2024", "invalid"]
    docs = [Document(id=str(index), meta={"value": item}) for index, item in enumerate(candidates)]
    docs.append(Document(id="missing"))
    _assert_oracle(
        {"field": "meta.value", "operator": comparison, "value": [value] if "in" in comparison else value},
        docs,
    )


@pytest.mark.usefixtures("symbolic")
@pytest.mark.parametrize("comparison", ["==", "!=", ">", ">=", "<", "<=", "in", "not in"])
@pytest.mark.parametrize(
    "value",
    [
        "2025-02-03",
        "2025-02-03T12:00:00Z",
        "2025-02-03T14:00:00+02:00",
        "1969-12-31T23:59:59.999999",
        "2024",
        "2025-02-03T24:00",
        datetime(2025, 2, 3, 14, tzinfo=timezone(timedelta(hours=2))),
    ],
)
def test_temporal_lowering_matches_host_oracle(comparison, value):
    candidates = [
        None,
        1,
        True,
        "not a date",
        "2025-02-03",
        "2025-02-03T12:00:00Z",
        "2025-02-03T14:00:00+02:00",
        "2025-02-03T12:00:00",
        "1969-12-31T23:59:59.999999",
        "2024-01-01",
        "2025-02-03T24:00",
    ]
    _assert_oracle(
        {"field": "meta.value", "operator": comparison, "value": [value] if "in" in comparison else value},
        [Document(id=str(i), meta={"value": item}) for i, item in enumerate(candidates)],
    )


@pytest.mark.usefixtures("symbolic")
@pytest.mark.parametrize(
    "field",
    [
        "meta.person.age",
        "meta.person.age.missing",
        "unknown.age",
        "age",
        "blob.data",
        "sparse_embedding.indices",
        "meta.a%_'\".literal",
        "embedding.0",
    ],
)
@pytest.mark.parametrize("value", [None, 2, {"x": [True, 2.0]}, [1.0, {"n": True}], ByteStream(data=b"x")])
def test_nested_paths_and_whole_collection_equality(field, value):
    docs = [
        Document(id="1", meta={"person": {"age": value}, "age": value}, blob=ByteStream(data=b"x")),
        Document(id="2", meta={"person": None}),
        Document(id="3", meta={"person": {"age": 2}, "a%_'\"": {"literal": value}}),
        Document(id="4", sparse_embedding=SparseEmbedding(indices=[1], values=[0.5]), embedding=[1.0, 0.0, 0.0]),
    ]
    # ByteStream is a valid root filter constant, not JSON metadata.
    if isinstance(value, ByteStream):
        docs = [Document(id="blob", blob=value), Document(id="none")]
    _assert_oracle({"field": field, "operator": "==", "value": value}, docs)


@pytest.mark.usefixtures("symbolic")
@pytest.mark.parametrize("value", [[1, {"a": [True, 2.5]}], {"a": [True, {"x": 1}]}, {}, []])
def test_collection_equality_handles_numeric_equivalence_without_coercing_payload(value):
    candidates = [value, [1.0, {"a": [1, 2.5]}], {"a": [1.0, {"x": True}]}, {}, [], {"b": None}, None]
    _assert_oracle(
        {"field": "meta.value", "operator": "==", "value": value},
        [Document(id=str(i), meta={"value": candidate}) for i, candidate in enumerate(candidates)],
    )


@pytest.mark.usefixtures("symbolic")
@pytest.mark.parametrize("logical", ["AND", "OR", "NOT"])
@pytest.mark.parametrize("first_value", [True, False])
def test_logical_errors_follow_short_circuit_and_not_means_nand(logical, first_value):
    first = {"field": "meta.first", "operator": "==", "value": True}
    invalid = {"field": "meta.x", "operator": ">", "value": "not a date"}
    _assert_oracle(
        {"operator": logical, "conditions": [first, {"operator": "NOT", "conditions": [invalid]}]},
        [Document(meta={"first": first_value, "x": 1})],
    )
    _assert_oracle({"operator": logical, "conditions": []}, [Document()])


@pytest.mark.parametrize(
    "filters",
    [
        [],
        {"operator": "UNKNOWN", "conditions": []},
        {"operator": "AND"},
        {"operator": "AND", "conditions": [None]},
        {"field": "meta.x", "value": 1},
        {"field": "meta.x", "operator": "=="},
        {"field": 1, "operator": "==", "value": 1},
        {"field": "meta.x", "operator": "contains", "value": 1},
        {"field": "meta.x", "operator": "in", "value": (1, 2)},
        {"field": "meta.x", "operator": ">", "value": [1]},
        {"field": "meta.x", "operator": "==", "value": float("nan")},
        {"field": "meta.x", "operator": "==", "value": datetime(2025, 1, 1, tzinfo=ZoneInfo("Europe/Berlin"))},
    ],
)
def test_malformed_filters_fail_without_a_corpus(filters):
    with pytest.raises(FilterError):
        _filters._compile_filters(filters)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        1,
        1.5,
        "literal' %_ text",
        "2025-01-01T12:00Z",
        [1, {"a": [True, 2.0]}],
        {"b": 1, "a": {"nested": True}},
        ByteStream(data=b"x"),
        SparseEmbedding(indices=[1], values=[0.5]),
    ],
)
def test_real_sdk_factories_accept_compiler_output_and_do_not_mutate_filters(value):
    filters = {"field": "meta.a'_%\".nested", "operator": "==", "value": value}
    original = deepcopy(filters)
    result = _filters._compile_filters(filters)
    assert isinstance(result.match, Exp)
    assert isinstance(result.error, Exp)
    assert filters == original


@pytest.mark.parametrize("logical", ["AND", "OR", "NOT"])
@pytest.mark.parametrize("nested", [False, True])
def test_logical_expression_size_grows_linearly(logical, nested):
    sizes = []
    for count in (50, 100, 200):
        children = [{"field": f"meta.n{i}", "operator": ">=", "value": i} for i in range(count)]
        if nested:
            tree = children[0]
            for child in children[1:]:
                tree = {"operator": logical, "conditions": [tree, child]}
        else:
            tree = {"operator": logical, "conditions": children}
        compiled = _filters._compile_filters(tree)
        sizes.append(sum(len(b64decode(exp.base64())) for exp in (compiled.match, compiled.error)))
    assert sizes[1] < sizes[0] * 2.2
    assert sizes[2] < sizes[1] * 2.2


@pytest.mark.integration
@pytest.mark.parametrize("logical", ["AND", "OR", "NOT"])
def test_live_large_logical_filters_and_late_errors(live_store, logical):
    doc = Document(id="numeric", meta={f"n{i}": i + 1 for i in range(200)}, embedding=[1.0, 0.0, 0.0])
    live_store.write_documents([doc])
    # OR visits every numeric condition; AND/NOT visit all successful ones.
    conditions = [{"field": f"n{i}", "operator": ">=" if logical != "OR" else "<", "value": i} for i in range(200)]
    filters = {"operator": logical, "conditions": conditions}
    _assert_live_oracle(live_store, [doc], filters)
    ranked = live_store._embedding_retrieval([1.0, 0.0, 0.0], filters=filters)
    assert [item.id for item in ranked] == (["numeric"] if logical == "AND" else [])
    conditions.append({"field": "n0", "operator": ">", "value": "invalid"})
    with pytest.raises(FilterError):
        live_store.filter_documents(filters)
    with pytest.raises(FilterError):
        live_store._embedding_retrieval([1.0, 0.0, 0.0], filters=filters)
    # A decisive first condition must suppress the late error, including NAND.
    conditions.insert(0, {"field": "n0", "operator": "==", "value": 1 if logical == "OR" else -1})
    _assert_live_oracle(live_store, [doc], filters)
    ranked = live_store._embedding_retrieval([1.0, 0.0, 0.0], filters=filters)
    assert [item.id for item in ranked] == ([] if logical == "AND" else ["numeric"])


@pytest.mark.usefixtures("symbolic")
@pytest.mark.parametrize("field", ["content", "meta.date"])
@pytest.mark.parametrize("offset", ["+24:00", "+25:00", "-24:00", "-25:00"])
def test_malformed_date_offsets_keep_literal_equality_and_ordering_errors(field, offset):
    value = f"2025-01-01T00:00:00{offset}"
    bins = _encode(Document(content=value, meta={"date": value}), 3)
    compiled = _filters._compile_filters({"field": field, "operator": "==", "value": value})
    assert _evaluate(compiled.match, bins)
    assert not _evaluate(compiled.error, bins)
    for query in (value, "2025-01-01"):
        compiled = _filters._compile_filters({"field": field, "operator": ">", "value": query})
        assert _evaluate(compiled.error, bins)


def _assert_live_oracle(store, documents, filters):
    try:
        expected = [doc for doc in documents if document_matches_filter(filters=filters, document=doc)]
    except FilterError:
        with pytest.raises(FilterError):
            store.filter_documents(filters=filters)
    else:
        assert sorted(store.filter_documents(filters=filters), key=lambda doc: doc.id) == sorted(
            expected, key=lambda doc: doc.id
        )


@pytest.mark.integration
@pytest.mark.parametrize("comparison", ["==", "!=", ">", ">=", "<", "<=", "in", "not in"])
def test_live_numeric_truth_tables(live_store, comparison):
    values = [None, False, True, -1, 0, 1, 1.0, 1.5, 2**53, 2**53 + 1, -(2**63), 2**63 - 1]
    docs = [Document(id=str(i), meta={"value": value}) for i, value in enumerate(values)] + [Document(id="missing")]
    live_store.write_documents(docs)
    for value in values:
        filters = {"field": "meta.value", "operator": comparison, "value": [value] if "in" in comparison else value}
        _assert_live_oracle(live_store, docs, filters)


@pytest.mark.integration
@pytest.mark.parametrize("comparison", ["==", "!=", ">", ">=", "<", "<=", "in", "not in"])
def test_live_date_truth_tables(live_store, comparison):
    values = [
        None,
        "2025-02-03",
        "2025-02-03T00:00:00Z",
        "2025-02-03T02:00:00+02:00",
        "2025-02-03T00:00:00",
        "1969-12-31T23:59:59.999999Z",
        "2025-02-03T00:00:00.000001-03:00",
        "2024",
        "2024-06",
        "2025-02-02T24:00",
        "not a date",
    ]
    docs = [Document(id=str(i), meta={"deep": {"value": value}}) for i, value in enumerate(values)]
    live_store.write_documents(docs)
    queries = [
        *values,
        datetime(2025, 2, 3, tzinfo=timezone(timedelta(hours=2))),
        datetime(2025, 2, 3),  # noqa: DTZ001
    ]
    for value in queries:
        filters = {
            "field": "meta.deep.value",
            "operator": comparison,
            "value": [value] if "in" in comparison else value,
        }
        _assert_live_oracle(live_store, docs, filters)
    assert sorted(live_store.filter_documents(), key=lambda doc: doc.id) == sorted(docs, key=lambda doc: doc.id)
    # A mixed corpus must raise for ordering, but must not hide incorrect
    # instant/awareness comparisons among the valid dates.
    live_store.delete_documents(["9", "10"])
    valid_docs = docs[:9]
    for value in queries[:9] + queries[-2:]:
        _assert_live_oracle(
            live_store,
            valid_docs,
            {"field": "meta.deep.value", "operator": comparison, "value": [value] if "in" in comparison else value},
        )


@pytest.mark.integration
@pytest.mark.parametrize(
    "value",
    [[1, {"a": [True, 2.5]}], {"a": [True, {"x": 1}]}, {}, [], None, "quote'\"\\雪_%", True, 1],
)
def test_live_nested_collections_paths_and_cdt_guards(live_store, value):
    candidates = [value, [1.0, {"a": [1, 2.5]}], {"a": [1.0, {"x": True}]}, {}, [], {"b": None}, None]
    docs = [
        Document(id=str(i), meta={"person": {"value": candidate}, "value": candidate, "literal.key": candidate})
        for i, candidate in enumerate(candidates)
    ] + [Document(id="scalar", meta={"person": 1}), Document(id="absent")]
    live_store.write_documents(docs)
    for field in ["meta.person.value", "value", "unknown.value", "meta.person.value.missing", "meta.literal.key"]:
        for comparison in ["==", "!=", "in", "not in"]:
            _assert_live_oracle(
                live_store,
                docs,
                {"field": field, "operator": comparison, "value": [value] if "in" in comparison else value},
            )


@pytest.mark.integration
@pytest.mark.parametrize("logical", ["AND", "OR", "NOT"])
@pytest.mark.parametrize("first_value", [True, False])
def test_live_short_circuit_error_projection(live_store, logical, first_value):
    docs = [Document(id="1", meta={"first": first_value, "x": 1}), Document(id="missing")]
    live_store.write_documents(docs)
    first = {"field": "meta.first", "operator": "==", "value": True}
    invalid = {"field": "meta.x", "operator": ">", "value": "not a date"}
    for conditions in [[], [first], [first, invalid], [first, {"operator": "NOT", "conditions": [invalid]}]]:
        _assert_live_oracle(live_store, docs, {"operator": logical, "conditions": conditions})


@pytest.mark.integration
def test_live_partial_ordering_and_midnight_validity(live_store):
    docs = [Document(id="partial", meta={"value": "2024-06"}), Document(id="full", meta={"value": "2024-06-01"})]
    live_store.write_documents(docs)
    for comparison in ["==", "!=", ">", ">=", "<", "<="]:
        _assert_live_oracle(live_store, docs, {"field": "value", "operator": comparison, "value": "2024"})
    midnight = Document(id="midnight", meta={"value": "2025-02-02T24:00"})
    live_store.write_documents([midnight])
    _assert_live_oracle(live_store, [*docs, midnight], {"field": "value", "operator": "==", "value": "2025-02-03"})
    _assert_live_oracle(live_store, [*docs, midnight], {"field": "value", "operator": ">", "value": "2025-02-03"})


@pytest.mark.integration
def test_live_collection_ordering_error_contract(live_store):
    doc = Document(meta={"value": [1]})
    live_store.write_documents([doc])
    filters = {"field": "value", "operator": ">", "value": 1}
    # Core leaks a Python TypeError for an unsupported comparison. The backend
    # reports its documented FilterError instead; neither returns silent matches.
    with pytest.raises(TypeError):
        document_matches_filter(filters=filters, document=doc)
    with pytest.raises(FilterError):
        live_store.filter_documents(filters=filters)


@pytest.mark.integration
def test_live_document_fields_literal_keys_and_membership(live_store):
    doc = Document(
        id="full",
        content="quote'\"\\雪_%",
        blob=ByteStream(data=b"\x00\xff", meta={"a": True}),
        score=0.7,
        embedding=[1.0, 0.0, 0.0],
        sparse_embedding=SparseEmbedding(indices=[1], values=[0.5]),
        multivector_embedding=[[1.0, 0.5]],
        meta={"a'\"\\雪_%": {"n": 1}, "literal.key": "value"},
    )
    docs = [doc, Document(id="empty")]
    live_store.write_documents(docs)
    for field, value in [
        ("content", doc.content),
        ("blob", doc.blob),
        ("score", doc.score),
        ("embedding", doc.embedding),
        ("sparse_embedding", doc.sparse_embedding),
        ("multivector_embedding", doc.multivector_embedding),
        ("meta.a'\"\\雪_%.n", 1),
        ("literal.key", None),
    ]:
        for comparison in ["==", "!=", "in", "not in"]:
            _assert_live_oracle(
                live_store,
                docs,
                {"field": field, "operator": comparison, "value": [value] if "in" in comparison else value},
            )
    for comparison in ["in", "not in"]:
        _assert_live_oracle(live_store, docs, {"field": "id", "operator": comparison, "value": []})
