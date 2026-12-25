# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
from datetime import datetime
from typing import Any, ClassVar

from haystack.errors import FilterError

_RANGE_OPS = {">", ">=", "<", "<="}

# A JSON number as text.
_NUMBER = r"^-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$"

# Preserve support for hyphenated metadata keys.
_SAFE_FIELD_PATH = re.compile(r"^[A-Za-z0-9_.\-]+$")


class FilterTranslator:
    """
    Translates Haystack 2.x filter dicts into IBM Db2 SQL WHERE fragments.

    Example input:
        {"operator": "AND", "conditions": [
            {"field": "meta.author", "operator": "==", "value": "Alice"},
            {"field": "meta.year",   "operator": ">",  "value": 2020},
        ]}

    Example output SQL fragment:
        (CAST(JSON_VALUE(SYSTOOLS.BSON2JSON(meta), '$.author') AS VARCHAR(1000)) = ?
         AND CAST(JSON_VALUE(SYSTOOLS.BSON2JSON(meta), '$.year') AS VARCHAR(1000)) > ?)

    Params list is built in-place; caller uses it for cursor.execute bindings.
    """

    _OP_MAP: ClassVar[dict[str, str]] = {
        "==": "=",
        "$eq": "=",
        "!=": "!=",
        "$ne": "!=",
        ">": ">",
        "$gt": ">",
        ">=": ">=",
        "$gte": ">=",
        "<": "<",
        "$lt": "<",
        "<=": "<=",
        "$lte": "<=",
    }

    def translate(self, filters: dict[str, Any], params: list[Any]) -> str:
        """
        Translate the given filter dict into an SQL fragment, adding parameters to the params list.

        :param filters: Filter dictionary
        :param params: List to append parameter values to
        :return: SQL WHERE clause fragment
        """
        op = filters.get("operator")

        if op in ("AND", "OR", "NOT", "$and", "$or", "$not"):
            conditions = filters.get("conditions", [])
            if not conditions:
                msg = f"Logical operator {op!r} requires a non-empty 'conditions' list."
                raise FilterError(msg)

            if op in ("NOT", "$not"):
                # Haystack semantics: NOT negates the AND of its conditions.
                translated = [self.translate(cond, params) for cond in conditions]
                return f"(NOT ({' AND '.join(translated)}))"

            logical_op = "AND" if op in ("AND", "$and") else "OR"
            translated = [self.translate(cond, params) for cond in conditions]
            return f"({f' {logical_op} '.join(translated)})"

        field = filters.get("field")
        if not field:
            msg = "Comparison filters must include a 'field' key."
            raise FilterError(msg)

        if not op:
            msg = "Each filter condition must include an 'operator' key."
            raise FilterError(msg)

        # Check if 'value' key exists (it's required for comparison operators)
        if "value" not in filters:
            msg = "Comparison filters must include a 'value' key."
            raise FilterError(msg)

        value = filters.get("value")

        # None comparisons map to SQL NULL predicates. JSON_VALUE returns NULL for both
        # missing keys and JSON null, so `== None` matches absent/null fields and
        # `!= None` matches present, non-null fields.
        if value is None and op in ("==", "$eq", "!=", "$ne"):
            field_expr = self._field_to_sql(field)
            null_op = "IS NOT NULL" if op in ("!=", "$ne") else "IS NULL"
            return f"{field_expr} {null_op}"

        if op in ("in", "not in", "$in", "$nin"):
            if not isinstance(value, list) or not value:
                msg = f"Operator {op!r} requires a non-empty list value."
                raise FilterError(msg)

            field_expr = self._field_to_sql(field)
            placeholders = ", ".join("?" for _ in value)
            params.extend(_normalize_value(v) for v in value)

            if op in ("in", "$in"):
                # NULL-safe, like equality below, so that NOT includes missing-field documents.
                return f"({field_expr} IS NOT NULL AND {field_expr} IN ({placeholders}))"
            else:
                return f"({field_expr} IS NULL OR {field_expr} NOT IN ({placeholders}))"

        sql_operator = self._OP_MAP.get(op)
        if sql_operator is None:
            msg = f"Unsupported filter operator: {op!r}"
            raise FilterError(msg)

        field_expr = self._field_to_sql(field)

        # Validate value types for comparison operators
        if op in _RANGE_OPS:
            # Range operators (>, >=, <, <=) work with numeric values and ISO date strings
            if value is None:
                # No document compares to None. Binding NULL would make the predicate UNKNOWN,
                # which NOT can't turn into a match.
                return "1 = 0"
            if not isinstance(value, (int, float)) and not _is_iso_date(value):
                msg = f"Operator {op!r} requires a numeric value or ISO date string, got {type(value).__name__}"
                raise FilterError(msg)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                # As text, '10' sorts before '9'. Db2 fails the whole query if it casts a
                # non-numeric value, so those become NULL.
                field_expr = f"CASE WHEN REGEXP_LIKE({field_expr}, '{_NUMBER}') THEN CAST({field_expr} AS DOUBLE) END"

        # Handle != operator to include NULL values (documents without the field)
        if sql_operator == "!=":
            params.append(_normalize_value(value))
            return f"({field_expr} IS NULL OR {field_expr} != ?)"

        # For all other operators, use parameterized queries
        params.append(_normalize_value(value))

        # NULL-safe comparison: a missing/null field is a definite non-match (not SQL
        # UNKNOWN), so negations (NOT) include missing-field documents, matching
        # Haystack's Python semantics where comparing `None` to a value is `False`.
        return f"({field_expr} IS NOT NULL AND {field_expr} {sql_operator} ?)"

    @staticmethod
    def _field_to_sql(field: str) -> str:
        """
        Convert a field name to its SQL expression.

        :param field: Field name (e.g., "id", "content", "meta.author")
        :return: SQL expression for the field
        """
        if field in ("id", "content", "embedding"):
            return field

        if field.startswith("meta."):
            field_path = field[5:]
        else:
            field_path = field

        if not _SAFE_FIELD_PATH.fullmatch(field_path):
            msg = f"Invalid metadata field name: {field_path!r}"
            raise FilterError(msg)

        # Use the `RETURNING VARCHAR(1000)` clause *inside* JSON_VALUE (as the rest of the
        # document store does) rather than CAST(JSON_VALUE(...) AS VARCHAR). With the CAST form,
        # JSON_VALUE uses its default return type, which errors on a JSON boolean and yields NULL,
        # so boolean equality filters never match. RETURNING VARCHAR converts booleans to the
        # text 'true'/'false', matching the values normalized in `_normalize_value`.
        return f"JSON_VALUE(SYSTOOLS.BSON2JSON(meta), '$.{field_path}' RETURNING VARCHAR(1000))"


def _normalize_value(value: Any) -> Any:
    """
    Normalize a Python value for binding against a JSON_VALUE comparison.

    Booleans are stored in JSON as `true`/`false` and read back by `JSON_VALUE` as the
    lowercase strings `'true'`/`'false'`. ibm_db would otherwise bind a Python bool as the
    integer `1`/`0`, so the comparison would never match. Convert it explicitly.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _is_iso_date(value: Any) -> bool:
    """Return True if *value* is a string that Python recognises as a valid ISO-8601 datetime."""
    if not isinstance(value, str):
        return False
    try:
        # Replace 'Z' suffix with '+00:00' since fromisoformat doesn't support 'Z'
        normalized_value = value.replace("Z", "+00:00") if value.endswith("Z") else value
        datetime.fromisoformat(normalized_value)
        return True
    except ValueError:
        return False


__all__ = ["FilterTranslator"]

# Made with Bob
