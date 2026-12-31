# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
import math
import re
from datetime import datetime
from typing import Any

import dateutil.parser
from aerospike_sdk import Vector, VectorElementType
from haystack import Document
from haystack.dataclasses import ByteStream, SparseEmbedding
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy


def _path_key(path: tuple[str, ...]) -> str:
    return json.dumps(path, ensure_ascii=False, separators=(",", ":"))


def _date_descriptor(value: str | datetime) -> dict[str, Any] | None:
    strict = isinstance(value, datetime)
    parsed: datetime | None = value if isinstance(value, datetime) else None
    if isinstance(value, str) and re.match(r"^\d{4}-\d{2}-\d{2}($|[Tt ])", value):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            try:
                parsed = dateutil.parser.isoparse(value)
            except (ValueError, OverflowError):
                pass
        strict = parsed is not None
    order_valid = True
    if isinstance(value, datetime):
        ordered = value
    else:
        try:
            ordered = datetime.fromisoformat(value)
        except ValueError:
            try:
                ordered = dateutil.parser.parse(value, default=datetime(1, 1, 1))  # noqa: DTZ001
            except (ValueError, TypeError, OverflowError):
                order_valid = False
                if parsed is None:
                    return None
                ordered = parsed
    delta = ordered.replace(tzinfo=None) - datetime(1970, 1, 1)  # noqa: DTZ001
    wall_us = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
    try:
        offset = ordered.utcoffset()
    except (ValueError, OverflowError):
        # Permissive parsers can construct invalid offsets (e.g. +24:00).
        # Date shadows are optional; the original JSON string remains valid.
        return None
    offset_us = (offset.days * 86400 + offset.seconds) * 1_000_000 + offset.microseconds if offset else 0
    return {
        "strict_iso": strict,
        "order_valid": order_valid,
        "wall_us": wall_us,
        "utc_us": wall_us - offset_us if offset is not None else None,
        "offset_us": offset_us if offset is not None else None,
    }


def _validate_json(value: Any) -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        if not -(2**63) <= value < 2**63:
            msg = "Aerospike integers must fit in signed 64 bits."
            raise ValueError(msg)
        return
    if isinstance(value, float) and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            _validate_json(item)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _validate_json(item)
        return
    msg = "Document payloads must contain JSON values with string map keys and finite numbers."
    raise ValueError(msg)


def _vector(values: list[float], dimension: int) -> Vector | None:
    try:
        valid = (
            isinstance(values, list)
            and len(values) == dimension
            and all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) for v in values)
        )
    except OverflowError:
        valid = False
    if not valid:
        msg = f"Embedding must contain {dimension} finite numeric values."
        raise ValueError(msg)
    if not any(values):
        return None
    # Scale before taking the norm to avoid overflow/underflow, including when
    # the true norm exceeds FLOAT64. Only this search copy is normalized.
    scale = max(abs(value) for value in values)
    scaled = [value / scale for value in values]
    norm = math.hypot(*scaled)
    return Vector([value / norm for value in scaled], element_type=VectorElementType.FLOAT64)


def _query_vector(values: list[float], dimension: int) -> Vector:
    vector = _vector(values, dimension)
    if vector is None:
        msg = "Query embedding must not be a zero vector."
        raise ValueError(msg)
    return vector


def _encode(document: Document, dimension: int) -> dict[str, Any]:
    payload = document.to_dict(flatten=False)
    _validate_json(payload)
    field_types: dict[str, str] = {}
    dates: dict[str, dict[str, Any]] = {}

    def visit(value: Any, path: tuple[str, ...]) -> None:
        tag = next(
            tag
            for kind, tag in (
                (type(None), "null"),
                (bool, "bool"),
                (int, "int"),
                (float, "float"),
                (str, "str"),
                (list, "list"),
                (dict, "map"),
                (ByteStream, "blob"),
                (SparseEmbedding, "sparse"),
            )
            if isinstance(value, kind)
        )
        field_types[_path_key(path)] = tag
        if isinstance(value, str) and (descriptor := _date_descriptor(value)) is not None:
            dates[_path_key(path)] = descriptor
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, (*path, key))

    for name in payload:
        visit(getattr(document, name), (name,))
    bins: dict[str, Any] = {
        "schema_version": 1,
        "document": payload,
        "field_types": field_types,
        "date_fields": dates,
    }
    if document.embedding is not None and (vector := _vector(document.embedding, dimension)) is not None:
        bins["embedding"] = vector
    return bins


def _decode(bins: dict[str, Any]) -> Document:
    if bins.get("schema_version") != 1 or not isinstance(bins.get("document"), dict):
        msg = "Invalid Aerospike Document record or unsupported schema_version."
        raise DocumentStoreError(msg)
    return Document.from_dict(bins["document"])


def _prepare_documents(
    documents: list[Document], policy: DuplicatePolicy, dimension: int
) -> tuple[list[tuple[str, dict[str, Any]]], DuplicatePolicy]:
    if not isinstance(documents, list) or any(not isinstance(doc, Document) for doc in documents):
        msg = "documents must be a list of Document objects."
        raise ValueError(msg)
    if not isinstance(policy, DuplicatePolicy):
        msg = "policy must be a DuplicatePolicy."
        raise ValueError(msg)
    policy = DuplicatePolicy.FAIL if policy is DuplicatePolicy.NONE else policy
    selected: dict[str, Document] = {}
    for document in documents:
        if not isinstance(document.id, str):
            msg = "Document IDs must be strings."
            raise ValueError(msg)
        if document.id in selected:
            if policy is DuplicatePolicy.FAIL:
                msg = f"Repeated Document ID {document.id!r} in input; no writes were attempted."
                raise DuplicateDocumentError(msg)
            if policy is DuplicatePolicy.SKIP:
                continue
        selected[document.id] = document
    return [(key, _encode(document, dimension)) for key, document in selected.items()], policy


def _chunks(entries: list[tuple[str, dict[str, Any]]]) -> list[list[tuple[str, dict[str, Any]]]]:
    # This is a request-sizing heuristic, never a record acceptance limit. The server
    # enforces the actual namespace max-record-size, including all native overhead.
    max_keys, target_bytes = 100, 4 * 1024 * 1024
    chunks: list[list[tuple[str, dict[str, Any]]]] = []
    current: list[tuple[str, dict[str, Any]]] = []
    size = 0
    for entry in entries:
        bins = entry[1]
        estimate = len(json.dumps({k: v for k, v in bins.items() if k != "embedding"}, ensure_ascii=False).encode())
        vector = bins.get("embedding")
        estimate += len(entry[0].encode()) + (8 * vector.dimensions if vector is not None else 0)
        if current and (len(current) >= max_keys or size + estimate > target_bytes):
            chunks.append(current)
            current, size = [], 0
        current.append(entry)
        size += estimate
    if current:
        chunks.append(current)
    return chunks


def _validate_query_datetime(value: datetime) -> None:
    # A named zone's offset at a stored naive date need not equal its query-date
    # offset. A single numeric constant cannot implement that host behavior.
    if value.tzinfo is not None and value.tzinfo.utcoffset(None) is None:
        msg = "Datetime filter objects require a fixed-offset tzinfo; use an ISO string otherwise."
        raise ValueError(msg)
