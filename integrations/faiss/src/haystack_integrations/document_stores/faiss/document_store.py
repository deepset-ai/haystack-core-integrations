# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from haystack import default_from_dict, default_to_dict, logging
from haystack.dataclasses import Document
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.errors import FilterError

import faiss

logger = logging.getLogger(__name__)


def _dedup_key(value: Any) -> Any:
    """
    Return a hashable key for comparing metadata values by type and value.

    Nested values such as `[1]` and `[True]` remain distinct. Sequence order matters,
    and dictionaries with the same entries compare equal regardless of insertion order.
    """
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_dedup_key(item) for item in value))
    if isinstance(value, dict):
        return (dict, frozenset((key, _dedup_key(item)) for key, item in value.items()))
    return (type(value), value)


def _get_file_paths(index_path: str | Path) -> tuple[Path, Path]:
    """
    Return the paths of the `.faiss` and `.json` files that belong to `index_path`.

    Only a `.faiss` or `.json` ending is replaced. Any other text after a dot is part of the name, so that
    `docs-v1.5` and `docs-v1.6` do not share the same files.
    """
    path = Path(index_path)
    if path.suffix.lower() in (".faiss", ".json"):
        path = path.with_suffix("")
    return path.with_name(f"{path.name}.faiss"), path.with_name(f"{path.name}.json")


class FAISSDocumentStore:
    """
    A Document Store using FAISS for vector search and a simple JSON file for metadata storage.

    This Document Store is suitable for small to medium-sized datasets where simplicity is preferred over scalability.
    It supports basic persistence by saving the FAISS index to a `.faiss` file and documents to a `.json` file.
    """

    def __init__(
        self,
        index_path: str | None = None,
        index_string: str = "Flat",
        embedding_dim: int = 768,
    ) -> None:
        """
        Initializes the FAISSDocumentStore.

        :param index_path: Path to save/load the index and documents. If None, the store is in-memory only.
            The `.faiss` and `.json` extensions are added to this path, e.g. `docs-v1.5` is stored in
            `docs-v1.5.faiss` and `docs-v1.5.json`.
        :param index_string: The FAISS index factory string. Default is "Flat".
        :param embedding_dim: The dimension of the embeddings. Default is 768.
        :raises DocumentStoreError: If the FAISS index cannot be initialized.
        :raises ValueError: If `index_path` points to a missing `.faiss` file when loading persisted data.
        """
        self.index_path = index_path
        self.embedding_dim = embedding_dim
        self.index_string = index_string

        # Initialize in-memory storage
        self.documents: dict[str, Document] = {}
        self.id_map: dict[int, str] = {}  # Map integer IDs (FAISS) to string IDs (Documents)
        self.inverse_id_map: dict[str, int] = {}  # Map string IDs to integer IDs
        self._next_id = 0

        # Initialize FAISS index
        self.index: faiss.Index | None = None
        if self.index_path and _get_file_paths(self.index_path)[0].exists():
            self.load(self.index_path)
        else:
            if self.index_path:
                self._warn_if_shortened_name_exists(self.index_path)
            self._create_new_index()

    @staticmethod
    def _warn_if_shortened_name_exists(index_path: str) -> None:
        """Warn if there is no index at `index_path`, but one with the name that earlier versions gave it."""
        faiss_path, _ = _get_file_paths(index_path)
        old_faiss_path = Path(index_path).with_suffix(".faiss")
        if old_faiss_path != faiss_path and old_faiss_path.exists():
            logger.warning(
                "No index found at '{faiss_path}', so the store starts empty. Earlier versions dropped the text after "
                "the last dot of `index_path` and used '{old_faiss_path}', which exists. If it belongs to this store, "
                "rename it and its `.json` file to the new name.",
                faiss_path=faiss_path,
                old_faiss_path=old_faiss_path,
            )

    def _create_new_index(self) -> None:
        """Creates a new FAISS index."""
        try:
            # We use IndexIDMap to support add_with_ids
            base_index = faiss.index_factory(self.embedding_dim, self.index_string)
            self.index = faiss.IndexIDMap(base_index)
        except RuntimeError as e:
            msg = f"Could not create FAISS index with factory string '{self.index_string}': {e}"
            raise DocumentStoreError(msg) from e

    def _get_index_or_raise(self) -> Any:
        """Return the FAISS index or raise if it is unexpectedly missing."""
        if self.index is None:
            msg = "FAISS index has not been initialized."
            raise DocumentStoreError(msg)
        return self.index

    def count_documents(self) -> int:
        """
        Returns the number of documents in the store.
        """
        return len(self.documents)

    def filter_documents(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """
        Returns documents that match the provided filters.

        :param filters: A dictionary of filters to apply.
        :return: A list of matching Documents.
        :raises FilterError: If the filter structure is invalid.
        """
        if not filters:
            return list(self.documents.values())

        filtered_docs = []
        for doc in self.documents.values():
            if self._matches_filters(doc, filters):
                filtered_docs.append(doc)
        return filtered_docs

    def _matches_filters(self, doc: Document, filters: dict[str, Any]) -> bool:
        """
        Checks if a document matches the given filters.

        Currently, supports simple equality and comparison checks.
        """
        return self._check_condition(doc, filters)

    @staticmethod
    def _get_doc_value(doc: Document, field: str) -> Any:
        """Helper to get value from doc, handling 'meta.' prefix."""
        if field == "content":
            return doc.content
        if field == "id":
            return doc.id
        if field.startswith("meta."):
            key = field[5:]
            return doc.meta.get(key)
        # Fallback: check top level attributes then meta
        if hasattr(doc, field):
            return getattr(doc, field)
        return doc.meta.get(field)

    @staticmethod
    def _get_filter_value(doc: Document, field: str) -> Any:
        """
        Helper to get the value a filter condition compares against.

        Fields starting with 'meta.' are resolved as nested paths, e.g. 'meta.author.team' reads
        `doc.meta["author"]["team"]`. If a level is missing or is not a dictionary, the value is `None`.
        """
        if not field.startswith("meta."):
            return FAISSDocumentStore._get_doc_value(doc, field)
        value: Any = doc.meta
        for key in field[5:].split("."):
            if not isinstance(value, dict):
                return None
            value = value.get(key)
        return value

    def write_documents(self, documents: list[Document], policy: DuplicatePolicy = DuplicatePolicy.NONE) -> int:
        """
        Writes documents to the store.

        :param documents: The list of documents to write.
        :param policy: The policy to handle duplicate documents. The default `NONE` behaves like `FAIL`.
        :return: The number of documents written.
        :raises ValueError: If `documents` is not an iterable of `Document` objects.
        :raises DuplicateDocumentError: If a duplicate document is found and `policy` is `FAIL` or `NONE`.
        :raises DocumentStoreError: If the FAISS index is unexpectedly unavailable when adding embeddings.
        """
        if not isinstance(documents, Iterable) or isinstance(documents, (str, bytes)):
            msg = "param 'documents' must contain an iterable of objects of type Document."
            raise ValueError(msg)

        if any(not isinstance(doc, Document) for doc in documents):
            msg = "param 'documents' must contain an iterable of objects of type Document."
            raise ValueError(msg)

        if not documents:
            return 0

        if policy == DuplicatePolicy.NONE:
            policy = DuplicatePolicy.FAIL

        # Check for duplicates first if policy is FAIL, including IDs repeated within this batch,
        # so that a failing batch is rejected before anything is written
        if policy == DuplicatePolicy.FAIL:
            batch_ids: set[str] = set()
            for doc in documents:
                if doc.id in self.documents or doc.id in batch_ids:
                    msg = f"Document with id '{doc.id}' already exists."
                    raise DuplicateDocumentError(msg)
                batch_ids.add(doc.id)

        # Process documents. Pending vectors are keyed by document ID so that a later duplicate in the same
        # batch replaces the earlier one instead of leaving an orphaned vector in the FAISS index.
        pending_vectors: dict[str, tuple[int, list[float]]] = {}

        docs_written = 0

        for doc in documents:
            if policy == DuplicatePolicy.SKIP and doc.id in self.documents:
                continue

            # Handle overwrite or new
            if doc.id in self.documents:
                # If overwriting, we need to remove the old vector from index first?
                # FAISS doesn't support easy update. We'd have to remove and add.
                # For MVP, let's implement remove then add for overwrite.
                self.delete_documents([doc.id])
                pending_vectors.pop(doc.id, None)

            self.documents[doc.id] = doc

            if doc.embedding is not None:
                # Assign a new integer ID
                int_id = self._next_id
                self._next_id += 1

                self.id_map[int_id] = doc.id
                self.inverse_id_map[doc.id] = int_id

                pending_vectors[doc.id] = (int_id, doc.embedding)

            docs_written += 1

        # Add to FAISS
        if pending_vectors:
            vectors = np.array([vector for _, vector in pending_vectors.values()], dtype="float32")
            ids = np.array([int_id for int_id, _ in pending_vectors.values()], dtype="int64")
            index = self._get_index_or_raise()
            index.add_with_ids(vectors, ids)

        return docs_written

    def delete_documents(self, document_ids: list[str]) -> None:
        """
        Deletes documents from the store.

        :raises DocumentStoreError: If the FAISS index is unexpectedly unavailable when removing embeddings.
        """
        if not document_ids:
            return

        ids_to_remove_from_index = []

        for doc_id in document_ids:
            if doc_id in self.documents:
                del self.documents[doc_id]

                if doc_id in self.inverse_id_map:
                    int_id = self.inverse_id_map.pop(doc_id)
                    del self.id_map[int_id]
                    ids_to_remove_from_index.append(int_id)

        index = self._get_index_or_raise()
        if ids_to_remove_from_index and index.ntotal > 0:
            ids_array = np.array(ids_to_remove_from_index, dtype="int64")
            index.remove_ids(ids_array)

    def delete_all_documents(self) -> None:
        """
        Deletes all documents from the store.
        """
        self.documents = {}
        self.id_map = {}
        self.inverse_id_map = {}
        self._next_id = 0
        self._create_new_index()

    def search(
        self, query_embedding: list[float], top_k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[Document]:
        """
        Performs a vector search.

        :param query_embedding: The query embedding.
        :param top_k: The number of results to return.
        :param filters: Filters to apply.
        :return: A list of matching Documents.
        :raises FilterError: If the filter structure is invalid.
        """
        if not self.index or self.index.ntotal == 0:
            return []

        # Ensure embedding format
        query_vec = np.array([query_embedding], dtype="float32")

        # Filters are checked in Python on the documents, so they are applied to the FAISS hits (post-filtering).
        # If too few of the fetched neighbours match the filters, search once more over the whole index, so matching
        # documents further away are not missed. One full search is cheaper than growing k step by step: exhaustive
        # indexes like "Flat" compare against every vector whatever k is, and each retry re-filters the same hits.
        fetch_k = top_k
        if filters:
            fetch_k = min(self.index.ntotal, top_k * 10)

        while True:
            distances, indices = self.index.search(query_vec, fetch_k)

            results = []
            for dist, int_id in zip(distances[0], indices[0], strict=False):
                if int_id == -1:
                    continue

                doc_id = self.id_map.get(int_id)
                if not doc_id or doc_id not in self.documents:
                    continue

                doc = self.documents[doc_id]

                if filters and not self._matches_filters(doc, filters):
                    continue

                # Build a new instance instead of mutating score in place.
                # Every index built here uses the L2 metric, so a smaller distance means a closer match whatever the
                # index type. Map it to a score where higher is better, as the other document stores do.
                score = float(1 / (1 + dist))
                result_doc = replace(doc, score=score)

                results.append(result_doc)

                if len(results) >= top_k:
                    break

            if not filters or len(results) >= top_k or fetch_k >= self.index.ntotal:
                return results
            fetch_k = self.index.ntotal

    def _check_condition(self, doc: Document, condition: dict[str, Any]) -> bool:
        if "operator" not in condition and "conditions" not in condition:
            # This might be a legacy or malformed filter from tests like test_missing_top_level_operator_key
            # The standard Haystack filter structure enforces keys.
            # On failure to parse standard structure, we should raise FilterError as per tests?
            # Actually, looking at the tests (e.g. TestFAISSDocumentStore.test_missing_top_level_operator_key),
            # they expect FilterError if "operator" is missing from a condition block.
            msg = "Filter condition missing 'operator'"
            raise FilterError(msg)

        operator = condition.get("operator", "==")

        if operator == "AND":
            if "conditions" not in condition:
                msg = "Missing 'conditions' for AND operator"
                raise FilterError(msg)
            return all(self._check_condition(doc, cond) for cond in condition.get("conditions", []))
        elif operator == "OR":
            if "conditions" not in condition:
                msg = "Missing 'conditions' for OR operator"
                raise FilterError(msg)
            return any(self._check_condition(doc, cond) for cond in condition.get("conditions", []))
        elif operator == "NOT":
            if "conditions" not in condition:
                msg = "Missing 'conditions' for NOT operator"
                raise FilterError(msg)
            conditions = condition.get("conditions")
            if not isinstance(conditions, list) or not conditions:
                msg = "NOT operator expects at least one condition"
                raise FilterError(msg)
            return not all(self._check_condition(doc, cond) for cond in conditions)

        # Leaf condition
        if "field" not in condition:
            msg = "Missing 'field' in filter condition"
            raise FilterError(msg)
        field = condition.get("field")
        if not isinstance(field, str):
            msg = "'field' in filter condition must be a string"
            raise FilterError(msg)
        if "value" not in condition:
            msg = "Missing 'value' in filter condition"
            raise FilterError(msg)
        value = condition.get("value")

        doc_val = FAISSDocumentStore._get_filter_value(doc, field)

        # Type check for comparison operators
        if operator in [">", ">=", "<", "<="]:
            if doc_val is None:
                # Haystack specific: if field is missing/None, and we compare, it generally shouldn't match.
                return False

            if value is None:
                # Comparing anything with None using inequalities is invalid,
                # but tests expect efficient handling (no match)
                return False

            # Check for compatibility
            # We allow int/float comparison
            is_number_doc = isinstance(doc_val, (int, float))
            is_number_val = isinstance(value, (int, float))

            if is_number_doc and is_number_val:
                # Compatible
                pass
            elif type(doc_val) is not type(value):
                # Incompatible types for inequality implementation (like str vs int, or list vs int)
                msg = f"Type mismatch: cannot compare {type(doc_val)} with {type(value)}"
                raise FilterError(msg)

            try:
                if operator == ">":
                    return doc_val > value
                if operator == ">=":
                    return doc_val >= value
                if operator == "<":
                    return doc_val < value
                if operator == "<=":
                    return doc_val <= value
            except TypeError as e:
                msg = f"Type mismatch in filter: {e}"
                raise FilterError(msg) from e

        if operator == "==":
            return doc_val == value
        elif operator == "!=":
            return doc_val != value
        elif operator == "in":
            if not isinstance(value, list):
                msg = "Value for 'in' must be a list"
                raise FilterError(msg)
            return doc_val in value
        elif operator == "not in":
            if not isinstance(value, list):
                msg = "Value for 'not in' must be a list"
                raise FilterError(msg)
            return doc_val not in value

        return False

    # Mixin implementations

    def delete_by_filter(self, filters: dict[str, Any]) -> int:
        """
        Deletes documents that match the provided filters from the store.

        :param filters: A dictionary of filters to apply to find documents to delete.
        :returns: The number of documents deleted.
        :raises FilterError: If the filter structure is invalid.
        :raises DocumentStoreError: If the FAISS index is unexpectedly unavailable when removing embeddings.
        """
        docs_to_delete = self.filter_documents(filters)
        ids = [doc.id for doc in docs_to_delete]
        self.delete_documents(ids)
        return len(ids)

    def count_documents_by_filter(self, filters: dict[str, Any]) -> int:
        """
        Returns the number of documents that match the provided filters.

        :param filters: A dictionary of filters to apply.
        :returns: The number of matching documents.
        :raises FilterError: If the filter structure is invalid.
        """
        return len(self.filter_documents(filters))

    def update_by_filter(self, filters: dict[str, Any], meta: dict[str, Any]) -> int:
        """
        Updates documents that match the provided filters with the new metadata.

        Note: Updates are performed in-memory only. To persist these changes,
        you must explicitly call `save()` after updating.

        :param filters: A dictionary of filters to apply to find documents to update.
        :param meta: A dictionary of metadata key-value pairs to update in the matching documents.
        :returns: The number of documents updated.
        :raises FilterError: If the filter structure is invalid.
        """
        docs_to_update = self.filter_documents(filters)
        for doc in docs_to_update:
            doc.meta.update(meta)
            # In this dict implementation, it's updated in place in memory.
        return len(docs_to_update)

    def get_metadata_fields_info(self) -> dict[str, dict[str, Any]]:
        """
        Infers and returns the types of all metadata fields from the stored documents.

        :returns: A dictionary mapping field names to dictionaries with a "type" key
            (e.g. `{"field": {"type": "long"}}`).
        """
        fields_idx = {}
        for doc in self.documents.values():
            for key, value in doc.meta.items():
                if key not in fields_idx:
                    type_name = type(value).__name__
                    if type_name == "str":
                        type_name = "keyword"
                    elif type_name == "int":
                        type_name = "long"
                    elif type_name == "bool":
                        type_name = "boolean"
                    fields_idx[key] = {"type": type_name}
        return fields_idx

    def get_metadata_field_min_max(self, field_name: str) -> dict[str, Any]:
        """
        Returns the minimum and maximum values for a specific metadata field.

        :param field_name: The name of the metadata field.
        :returns: A dictionary with keys "min" and "max" containing the respective min and max values.
        """
        values = []
        for doc in self.documents.values():
            val = FAISSDocumentStore._get_doc_value(doc, field_name)
            if val is not None:
                values.append(val)

        if not values:
            return {"min": None, "max": None}

        return {"min": min(values), "max": max(values)}

    def get_metadata_field_unique_values(
        self,
        metadata_field: str,
        search_term: str | None = None,
        from_: int = 0,
        size: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[Any], int]:
        """
        Returns unique values for a metadata field, optionally filtered by a search term, with pagination.

        :param metadata_field: The metadata field to get unique values for. Can include or omit the "meta." prefix.
        :param search_term: Optional search term to filter values, matched as a case-insensitive substring
            against the metadata field's value.
        :param from_: The offset to start returning values from (for pagination).
        :param size: The maximum number of unique values to return.
        :param filters: Optional filters to restrict the documents considered.
        :returns: A tuple containing list of unique values (in their original type) and total count of
            unique values.
        """
        values = []
        for doc in self.filter_documents(filters=filters):
            val = FAISSDocumentStore._get_doc_value(doc, metadata_field)
            if val is not None:
                values.append(val)

        if search_term:
            search_term_lower = search_term.lower()
            values = [val for val in values if search_term_lower in str(val).lower()]

        seen: set[Any] = set()
        unique_values = []
        for val in values:
            dedup_key = _dedup_key(val)
            if dedup_key not in seen:
                seen.add(dedup_key)
                unique_values.append(val)
        sorted_values = sorted(unique_values, key=str)
        total_count = len(sorted_values)
        end = from_ + size
        paginated_values = sorted_values[from_:end]

        return paginated_values, total_count

    def count_unique_metadata_by_filter(self, filters: dict[str, Any], metadata_fields: list[str]) -> dict[str, int]:
        """
        Returns a count of unique values for multiple metadata fields, optionally scoped by a filter.

        :param filters: A dictionary of filters to apply.
        :param metadata_fields: A list of metadata field names to count unique values for.
        :returns: A dictionary mapping each field name to the count of its unique values.
        """
        filtered_docs = self.filter_documents(filters)
        counts = {}

        for field in metadata_fields:
            unique_vals: set[Any] = set()
            for doc in filtered_docs:
                val = FAISSDocumentStore._get_doc_value(doc, field)
                if val is not None:
                    unique_vals.add(_dedup_key(val))
            counts[field] = len(unique_vals)

        return counts

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the store to a dictionary.
        """
        return default_to_dict(
            self,
            index_path=self.index_path,
            index_string=self.index_string,
            embedding_dim=self.embedding_dim,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FAISSDocumentStore":
        """
        Deserializes the store from a dictionary.
        """
        return default_from_dict(cls, data)

    def save(self, index_path: str | Path) -> None:
        """
        Saves the index and documents to disk.

        :raises DocumentStoreError: If the FAISS index is unexpectedly unavailable.
        """
        faiss_path, json_path = _get_file_paths(index_path)
        faiss.write_index(self._get_index_or_raise(), str(faiss_path))

        # Save documents and ID mapping
        data = {
            "documents": [doc.to_dict() for doc in self.documents.values()],
            "id_map": self.id_map,
            "inverse_id_map": self.inverse_id_map,
            "next_id": self._next_id,
        }

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, index_path: str | Path) -> None:
        """
        Loads the index and documents from disk.

        :raises ValueError: If the `.faiss` file does not exist.
        """
        faiss_path, json_path = _get_file_paths(index_path)
        if not faiss_path.exists():
            msg = f"File not found: {faiss_path}"
            raise ValueError(msg)

        self.index = faiss.read_index(str(faiss_path))

        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)

        self.documents = {doc_dict["id"]: Document.from_dict(doc_dict) for doc_dict in data["documents"]}
        self.id_map = {int(k): v for k, v in data["id_map"].items()}
        # inverse_id_map keys are strings, values are ints. JSON keys are strings.
        self.inverse_id_map = data["inverse_id_map"]
        self._next_id = data["next_id"]

        # Verify sync
        if len(self.documents) != len(self.id_map):
            logger.warning(
                "Loaded {documents_count} documents but {mappings_count} ID mappings. Index might be out of sync.",
                documents_count=len(self.documents),
                mappings_count=len(self.id_map),
            )
