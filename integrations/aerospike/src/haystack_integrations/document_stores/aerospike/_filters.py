# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import dataclass, fields
from datetime import datetime
from typing import Any

from aerospike_sdk import CTX, Exp, ExpType, ListReturnType, MapReturnType
from haystack import Document
from haystack.dataclasses import ByteStream, SparseEmbedding
from haystack.errors import FilterError

from ._converters import _date_descriptor, _path_key, _validate_json, _validate_query_datetime


def _all(expressions: list[Exp]) -> Exp:
    if not expressions:
        return Exp.bool_val(True)
    return expressions[0] if len(expressions) == 1 else Exp.and_(expressions)


def _any(expressions: list[Exp]) -> Exp:
    if not expressions:
        return Exp.bool_val(False)
    return expressions[0] if len(expressions) == 1 else Exp.or_(expressions)


def _if(condition: Exp, yes: Exp, no: Exp) -> Exp:
    return Exp.cond([condition, yes, no])


def _get(bin_name: str, path: tuple[str, ...], value_type: ExpType) -> Exp:
    return Exp.map_get_by_key(
        return_type=MapReturnType.VALUE,
        value_type=value_type,
        key=Exp.string_val(path[-1]),
        bin=Exp.map_bin(bin_name),
        ctx=[CTX.map_key(part) for part in path[:-1]],
    )


@dataclass
class _CompiledFilter:
    match: Exp
    error: Exp
    can_error: bool = False


class _Field:
    def __init__(self, field: str, bindings: list[Exp]) -> None:
        names = {field.name for field in fields(Document)}
        self.path = tuple(field.split(".")) if "." in field or field in names else ("meta", field)
        key = _path_key(self.path)
        present = Exp.gt(
            Exp.map_get_by_key(MapReturnType.COUNT, ExpType.INT, Exp.string_val(key), Exp.map_bin("field_types"), []),
            Exp.int_val(0),
        )
        name = f"t{len(bindings)}"
        bindings.append(
            Exp.def_(name, _if(present, _get("field_types", (key,), ExpType.STRING), Exp.string_val("null")))
        )
        self.tag = Exp.var(name)
        self.date_path = (key,)
        self.has_date = Exp.gt(
            Exp.map_get_by_key(MapReturnType.COUNT, ExpType.INT, Exp.string_val(key), Exp.map_bin("date_fields"), []),
            Exp.int_val(0),
        )

    def is_type(self, *tags: str) -> Exp:
        return _any([Exp.eq(self.tag, Exp.string_val(tag)) for tag in tags])

    def read(self, value_type: ExpType) -> Exp:
        return _get("document", self.path, value_type)

    def date(self, name: str, value_type: ExpType) -> Exp:
        return _get("date_fields", (*self.date_path, name), value_type)


def _compare(operator: str, left: Exp, right: Exp) -> Exp:
    return {"==": Exp.eq, ">": Exp.gt, ">=": Exp.ge, "<": Exp.lt, "<=": Exp.le}[operator](left, right)


def _integer_comparison(field: _Field, operator: str, value: int | float) -> Exp:
    # Integer-vs-double comparisons are lowered to integer boundaries, never by
    # rounding the stored integer to double (which loses equality above 2**53).
    minimum, maximum = -(2**63), 2**63 - 1
    if operator == "==":
        if not minimum <= value <= maximum or int(value) != value:
            return Exp.bool_val(False)
        return Exp.eq(field.read(ExpType.INT), Exp.int_val(int(value)))
    if operator in (">", ">="):
        boundary = math.floor(value) + 1 if operator == ">" else math.ceil(value)
        if boundary <= minimum:
            return Exp.bool_val(True)
        if boundary > maximum:
            return Exp.bool_val(False)
        return Exp.ge(field.read(ExpType.INT), Exp.int_val(boundary))
    boundary = math.ceil(value) - 1 if operator == "<" else math.floor(value)
    if boundary < minimum:
        return Exp.bool_val(False)
    if boundary >= maximum:
        return Exp.bool_val(True)
    return Exp.le(field.read(ExpType.INT), Exp.int_val(boundary))


def _numeric(field: _Field, operator: str, value: int | float) -> Exp:
    converted = float(value)
    float_operator = operator
    if isinstance(value, int) and converted != value:
        if operator == "==":
            floating = Exp.bool_val(False)
        else:
            # No double lies between an integer and its nearest double. Select
            # the strict/inclusive boundary according to the rounding direction.
            float_operator = (
                (">=" if converted > value else ">")
                if operator in (">", ">=")
                else ("<=" if converted < value else "<")
            )
            floating = _compare(float_operator, field.read(ExpType.FLOAT), Exp.float_val(converted))
    else:
        floating = _compare(float_operator, field.read(ExpType.FLOAT), Exp.float_val(converted))
    return _if(
        field.is_type("int"),
        _integer_comparison(field, operator, value),
        _if(field.is_type("float"), floating, Exp.bool_val(False)),
    )


def _date_comparison(field: _Field, operator: str, descriptor: dict[str, Any]) -> Exp:
    wall = field.date("wall_us", ExpType.INT)
    if descriptor["offset_us"] is None:
        return _compare(operator, wall, Exp.int_val(descriptor["wall_us"]))
    # An aware stored date and aware constant compare UTC instants; a naive
    # stored date acquires the constant's offset and therefore compares wall time.
    naive = Exp.gt(
        Exp.map_get_by_value(
            MapReturnType.COUNT,
            Exp.nil(),
            Exp.map_bin("date_fields"),
            [CTX.map_key(part) for part in field.date_path],
        ),
        Exp.int_val(0),
    )
    return _if(
        naive,
        _compare(operator, wall, Exp.int_val(descriptor["wall_us"])),
        _compare(operator, field.date("utc_us", ExpType.INT), Exp.int_val(descriptor["utc_us"])),
    )


def _collection_contents(container: Exp, value: list[Any] | dict[str, Any]) -> Exp:
    if isinstance(value, list):
        size = Exp.list_size(container, [])
        children = [
            _collection_item(
                Exp.list_get_by_index_range_count(
                    ListReturnType.VALUE,
                    Exp.int_val(index),
                    Exp.int_val(1),
                    container,
                    [],
                ),
                item,
            )
            for index, item in enumerate(value)
        ]
    else:
        size = Exp.map_size(container, [])
        children = [
            _collection_item(
                Exp.map_get_by_key_list(MapReturnType.VALUE, Exp.list_val([key]), container, []),
                item,
            )
            for key, item in value.items()
        ]
    return _if(Exp.eq(size, Exp.int_val(len(value))), _all(children), Exp.bool_val(False))


def _collection_item(singleton: Exp, value: Any) -> Exp:
    # Python collection equality equates nested 1/1.0/True, unlike scalar
    # Haystack bool comparisons or Aerospike's type-ordered CDT equality.
    # Work one member at a time, without exponential literal variants or
    # additional per-list-element shadows.
    if isinstance(value, (list, dict)):
        is_list = isinstance(value, list)
        # CDT type order is LIST < MAP < BYTES. These half-open intervals
        # guard typed reads even for heterogeneous nested collections.
        typed = Exp.eq(
            Exp.list_get_by_value_range(
                ListReturnType.COUNT,
                Exp.val([] if is_list else {}),
                Exp.val({} if is_list else b""),
                singleton,
                [],
            ),
            Exp.int_val(1),
        )
        container = Exp.list_get_by_index(
            ListReturnType.VALUE,
            ExpType.LIST if is_list else ExpType.MAP,
            Exp.int_val(0),
            singleton,
            [],
        )
        return _if(typed, _collection_contents(container, value), Exp.bool_val(False))
    variants = [value]
    if isinstance(value, (bool, int, float)):
        if -(2**63) <= value < 2**63 and int(value) == value:
            variants.append(int(value))
        if float(value) == value:
            variants.append(float(value))
        if value in (0, 1):
            variants.append(bool(value))
    return _any(
        [
            Exp.gt(Exp.list_get_by_value(ListReturnType.COUNT, Exp.val(variant), singleton, []), Exp.int_val(0))
            for variant in variants
        ]
    )


def _equal(field: _Field, value: Any) -> Exp:
    if value is None:
        return field.is_type("null")
    if isinstance(value, bool):
        return _if(field.is_type("bool"), Exp.eq(field.read(ExpType.BOOL), Exp.bool_val(value)), Exp.bool_val(False))
    if isinstance(value, (int, float)):
        return _numeric(field, "==", value)
    if isinstance(value, datetime):
        _validate_query_datetime(value)
        descriptor = _date_descriptor(value)
        raw = Exp.bool_val(False)
    elif isinstance(value, str):
        descriptor = _date_descriptor(value)
        raw = _if(field.is_type("str"), Exp.eq(field.read(ExpType.STRING), Exp.string_val(value)), Exp.bool_val(False))
    else:
        tag, value_type = (
            ("list", ExpType.LIST)
            if isinstance(value, list)
            else ("blob", ExpType.MAP)
            if isinstance(value, ByteStream)
            else ("sparse", ExpType.MAP)
            if isinstance(value, SparseEmbedding)
            else ("map", ExpType.MAP)
        )
        literal = value.to_dict() if isinstance(value, (ByteStream, SparseEmbedding)) else value
        return _if(field.is_type(tag), _collection_contents(field.read(value_type), literal), Exp.bool_val(False))
    if descriptor is None or not descriptor["strict_iso"]:
        return raw
    temporal = _if(
        field.has_date,
        _if(field.date("strict_iso", ExpType.BOOL), _date_comparison(field, "==", descriptor), Exp.bool_val(False)),
        Exp.bool_val(False),
    )
    return _any([raw, temporal])


def _ordering(field: _Field, operator: str, value: Any) -> _CompiledFilter:
    false = Exp.bool_val(False)
    nonnull = Exp.not_(field.is_type("null"))
    if value is None:
        return _CompiledFilter(false, false)
    if isinstance(value, list):
        msg = "Filter value can't be a list using operators '>', '>=', '<', '<='."
        raise FilterError(msg)
    if isinstance(value, (str, datetime)):
        if isinstance(value, datetime):
            _validate_query_datetime(value)
        descriptor = _date_descriptor(value)
        if descriptor is None or not descriptor["order_valid"]:
            return _CompiledFilter(false, nonnull, can_error=True)
        valid = _if(field.has_date, field.date("order_valid", ExpType.BOOL), false)
        return _CompiledFilter(
            _if(valid, _date_comparison(field, operator, descriptor), false),
            _all([nonnull, Exp.not_(valid)]),
            can_error=True,
        )
    if isinstance(value, bool):
        match = _if(
            field.is_type("bool"),
            _compare(operator, _if(field.read(ExpType.BOOL), Exp.int_val(1), Exp.int_val(0)), Exp.int_val(int(value))),
            false,
        )
        # Core attempts date parsing before bool separation when the stored value is a string.
        return _CompiledFilter(match, field.is_type("str"), can_error=True)
    if isinstance(value, (int, float)):
        return _CompiledFilter(
            _numeric(field, operator, value),
            Exp.not_(_any([field.is_type("null", "bool", "int", "float")])),
            can_error=True,
        )
    msg = "Ordering filters support numbers, booleans, dates, or None."
    raise FilterError(msg)


def _compile_node(node: dict[str, Any], bindings: list[Exp]) -> _CompiledFilter:
    if not isinstance(node, dict) or "operator" not in node:
        msg = "Each filter must be a dictionary with an 'operator'."
        raise FilterError(msg)
    operator = node["operator"]
    if "field" not in node:
        if operator not in ("AND", "OR", "NOT") or not isinstance(node.get("conditions"), list):
            msg = "Logical filters require AND, OR, or NOT and a list of conditions."
            raise FilterError(msg)
        children = [_compile_node(child, bindings) for child in node["conditions"]]
        can_error = any(child.can_error for child in children)
        if not can_error:
            match = (
                _any([child.match for child in children])
                if operator == "OR"
                else _all([child.match for child in children])
            )
            return _CompiledFilter(Exp.not_(match) if operator == "NOT" else match, Exp.bool_val(False))
        match = Exp.bool_val(operator != "OR")
        errors = []
        for child in children:
            visit = match if operator != "OR" else Exp.not_(match)
            if child.can_error:
                errors.append(_all([visit, child.error]))
            # Bind each prefix once, rather than embedding all earlier matches
            # in every error branch. One shared LET scope also keeps nested
            # logical nodes linear and preserves left-to-right error visibility.
            name = f"p{len(bindings)}"
            bindings.append(
                Exp.def_(name, _all([match, child.match]) if operator != "OR" else _any([match, child.match]))
            )
            match = Exp.var(name)
        return _CompiledFilter(
            Exp.not_(match) if operator == "NOT" else match,
            _any(errors),
            can_error=True,
        )
    if not isinstance(node["field"], str) or "value" not in node:
        msg = "Comparison filters require a string 'field' and a 'value'."
        raise FilterError(msg)
    if operator not in ("==", "!=", ">", ">=", "<", "<=", "in", "not in"):
        msg = f"Unknown comparison operator {operator!r}."
        raise FilterError(msg)
    value = node["value"]
    if operator in ("in", "not in") and not isinstance(value, list):
        msg = "Filter value must be a list when using 'in' or 'not in'."
        raise FilterError(msg)
    values = value if operator in ("in", "not in") else [value]
    for candidate in values:
        if not isinstance(candidate, (datetime, ByteStream, SparseEmbedding)):
            _validate_json(candidate)
    field = _Field(node["field"], bindings)
    if operator in (">", ">=", "<", "<="):
        return _ordering(field, operator, value)
    match = _any([_equal(field, candidate) for candidate in values])
    return _CompiledFilter(Exp.not_(match) if operator in ("!=", "not in") else match, Exp.bool_val(False))


def _compile_filters(filters: dict[str, Any] | None) -> _CompiledFilter:
    if filters is None or filters == {}:
        return _CompiledFilter(Exp.bool_val(True), Exp.bool_val(False))
    try:
        bindings: list[Exp] = []
        compiled = _compile_node(filters, bindings)
        if bindings:
            compiled.match = Exp.exp_let([*bindings, compiled.match])
            if compiled.can_error:
                compiled.error = Exp.exp_let([*bindings, compiled.error])
        return compiled
    except (TypeError, ValueError, OverflowError) as exc:
        msg = f"Invalid Haystack filter: {exc}"
        raise FilterError(msg) from exc
