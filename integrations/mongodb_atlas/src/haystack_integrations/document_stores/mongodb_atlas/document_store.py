# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
from collections.abc import Iterable, Mapping
from contextlib import suppress
from typing import Any, Literal, overload

from haystack import default_from_dict, default_to_dict, logging
from haystack.dataclasses.document import Document
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils import Secret
from pymongo import AsyncMongoClient, InsertOne, MongoClient, ReplaceOne, UpdateOne
from pymongo.asynchronous.collection import AsyncCollection
from pymongo.collection import Collection
from pymongo.driver_info import DriverInfo
from pymongo.errors import BulkWriteError, PyMongoError

from haystack_integrations.document_stores.mongodb_atlas.filters import _normalize_filters

logger = logging.getLogger(__name__)

# Sentinel object used by _pop_nested_value to distinguish "path not found"
# from "path exists and its value is None".
_MISSING: object = object()


class MongoDBAtlasDocumentStore:
    """
    A MongoDBAtlasDocumentStore backed by [MongoDB Atlas](https://www.mongodb.com/atlas/database).

    To connect to MongoDB Atlas, you need to provide a connection string in the format:
    `"mongodb+srv://{mongo_atlas_username}:{mongo_atlas_password}@{mongo_atlas_host}/?{mongo_atlas_params_string}"`.

    This connection string can be obtained on the MongoDB Atlas Dashboard by clicking on the `CONNECT` button, selecting
    Python as the driver, and copying the connection string. The connection string can be provided as an environment
    variable `MONGO_CONNECTION_STRING` or directly as a parameter to the `MongoDBAtlasDocumentStore` constructor.

    After providing the connection string, you'll need to specify the `database_name` and `collection_name` to use.
    Most likely that you'll create these via the MongoDB Atlas web UI but one can also create them via the MongoDB
    Python driver. Creating databases and collections is beyond the scope of MongoDBAtlasDocumentStore. The primary
    purpose of this document store is to read and write documents to an existing collection.

    Users must provide both a `vector_search_index` for vector search operations and a `full_text_search_index`
    for full-text search operations. The `vector_search_index` supports a chosen metric
    (e.g., cosine, dot product, or Euclidean), while the `full_text_search_index` enables efficient text-based searches.
    Both indexes can be created through the Atlas web UI.

    Writing documents with `DuplicatePolicy.FAIL` (the default) relies on a unique index on the `id` field. If the
    collection doesn't have one, the document store creates it on the first such write.

    For more details on MongoDB Atlas, see the official
    MongoDB Atlas [documentation](https://www.mongodb.com/docs/atlas/getting-started/).

    Usage example:
    ```python
    from haystack_integrations.document_stores.mongodb_atlas import MongoDBAtlasDocumentStore

    store = MongoDBAtlasDocumentStore(database_name="your_existing_db",
                                      collection_name="your_existing_collection",
                                      vector_search_index="your_existing_index",
                                      full_text_search_index="your_existing_index")
    print(store.count_documents())
    ```
    """

    def __init__(
        self,
        *,
        mongo_connection_string: Secret = Secret.from_env_var("MONGO_CONNECTION_STRING"),  # noqa: B008
        database_name: str,
        collection_name: str,
        vector_search_index: str,
        full_text_search_index: str,
        embedding_field: str = "embedding",
        content_field: str = "content",
        meta_project_mapping: dict[str, str] | None = None,
    ) -> None:
        """
        Creates a new MongoDBAtlasDocumentStore instance.

        :param mongo_connection_string: MongoDB Atlas connection string in the format:
            `"mongodb+srv://{mongo_atlas_username}:{mongo_atlas_password}@{mongo_atlas_host}/?{mongo_atlas_params_string}"`.
            This can be obtained on the MongoDB Atlas Dashboard by clicking on the `CONNECT` button.
            This value will be read automatically from the env var "MONGO_CONNECTION_STRING".
        :param database_name: Name of the database to use.
        :param collection_name: Name of the collection to use. To use this document store for embedding retrieval,
            this collection needs to have a vector search index set up on the `embedding` field.
        :param vector_search_index: The name of the vector search index to use for vector search operations.
            Create a vector_search_index in the Atlas web UI and specify the init params of MongoDBAtlasDocumentStore. \
            For more details refer to MongoDB
            Atlas [documentation](https://www.mongodb.com/docs/atlas/atlas-vector-search/create-index/#std-label-avs-create-index).
        :param full_text_search_index: The name of the search index to use for full-text search operations.
            Create a full_text_search_index in the Atlas web UI and specify the init params of
            MongoDBAtlasDocumentStore. For more details refer to MongoDB Atlas
            [documentation](https://www.mongodb.com/docs/atlas/atlas-search/create-index/).
        :param embedding_field: The name of the field containing document embeddings. Default is "embedding".
        :param content_field: The name of the field containing the document content. Default is "content".
            This field allows defining which field to load into the Haystack Document object as content.
            It can be particularly useful when integrating with an existing collection for retrieval. We discourage
            using this parameter when working with collections created by Haystack.
        :param meta_project_mapping: A dictionary mapping metadata fields in the Haystack Document (keys)
            to custom fields in the MongoDB document (values). Values must be bare field paths, e.g.
            ``"source"`` or ``"metadata.author"``. A leading ``"$"`` is accepted for backward compatibility
            and is stripped once during initialization. Default is None.
        :raises ValueError: If the collection name contains invalid characters.
        """
        if collection_name and not bool(re.match(r"^[a-zA-Z0-9\-_]+$", collection_name)):
            msg = f'Invalid collection name: "{collection_name}". It can only contain letters, numbers, -, or _.'
            raise ValueError(msg)

        self.mongo_connection_string = mongo_connection_string

        self.database_name = database_name
        self.collection_name = collection_name
        self.vector_search_index = vector_search_index
        self.full_text_search_index = full_text_search_index
        self.embedding_field = embedding_field
        self.content_field = content_field
        # Normalize meta_project_mapping values once: strip a leading "$" if present so that all
        # downstream code can assume clean bare field paths.
        if meta_project_mapping is not None:
            self.meta_project_mapping: dict[str, str] | None = {
                k: (v[1:] if v.startswith("$") else v) for k, v in meta_project_mapping.items()
            }
        else:
            self.meta_project_mapping = None
        self._connection: MongoClient | None = None
        self._connection_async: AsyncMongoClient | None = None
        self._collection: Collection | None = None
        self._collection_async: AsyncCollection | None = None

    def close(self) -> None:
        """
        Release the associated synchronous resources.
        """
        if self._connection is not None:
            with suppress(Exception):
                self._connection.close()
            self._connection = None
            self._collection = None

    async def close_async(self) -> None:
        """
        Release the associated asynchronous resources.
        """
        if self._connection_async is not None:
            with suppress(Exception):
                await self._connection_async.close()
            self._connection_async = None
            self._collection_async = None

    @property
    def connection(self) -> AsyncMongoClient | MongoClient:
        """Return the active MongoDB client connection."""
        if self._connection:
            return self._connection
        if self._connection_async:
            return self._connection_async
        msg = "The connection is not established yet."
        raise DocumentStoreError(msg)

    @property
    def collection(self) -> AsyncCollection | Collection:
        """Return the active MongoDB collection."""
        if self._collection:
            return self._collection
        if self._collection_async:
            return self._collection_async
        msg = "The collection is not established yet."
        raise DocumentStoreError(msg)

    def _connection_is_valid(self, connection: MongoClient) -> bool:
        """
        Checks if the connection to MongoDB Atlas is valid.

        :returns: True if the connection is valid, False otherwise.
        """
        try:
            connection.admin.command("ping")
            return True
        except Exception as e:
            logger.error(f"Connection to MongoDB Atlas failed: {e}")
            return False

    async def _connection_is_valid_async(self, connection: AsyncMongoClient) -> bool:
        """
        Asynchronously checks if the connection to MongoDB Atlas is valid.

        :returns: True if the connection is valid, False otherwise.
        """
        try:
            await connection.admin.command("ping")
            return True
        except Exception as e:
            logger.error(f"Connection to MongoDB Atlas failed: {e}")
            return False

    def _collection_exists(self, connection: MongoClient, database_name: str, collection_name: str) -> bool:
        """
        Checks if the collection exists in the MongoDB Atlas database.

        :returns: True if the collection exists, False otherwise.
        """
        database = connection[database_name]
        return collection_name in database.list_collection_names()

    async def _collection_exists_async(
        self, connection: AsyncMongoClient, database_name: str, collection_name: str
    ) -> bool:
        """
        Asynchronously checks if the collection exists in the MongoDB Atlas database.

        :returns: True if the collection exists, False otherwise.
        """
        database = connection[database_name]
        return collection_name in await database.list_collection_names()

    def _ensure_connection_setup(self) -> None:
        """
        Ensures that the connection to MongoDB Atlas is set up and the collection exists.

        :raises DocumentStoreError: If the connection to MongoDB Atlas fails.
        :raises DocumentStoreError: If the collection does not exist.
        """
        if not self._connection:
            self._connection = MongoClient(
                self.mongo_connection_string.resolve_value(), driver=DriverInfo(name="MongoDBAtlasHaystackIntegration")
            )

        if not self._connection_is_valid(self._connection):
            msg = "Connection to MongoDB Atlas failed."
            raise DocumentStoreError(msg)

        if not self._collection_exists(self._connection, self.database_name, self.collection_name):
            msg = f"Collection '{self.collection_name}' does not exist in database '{self.database_name}'."
            raise DocumentStoreError(msg)

        if self._collection is None:
            database = self._connection[self.database_name]
            self._collection = database[self.collection_name]

    async def _ensure_connection_setup_async(self) -> None:
        """
        Asynchronously ensures that the connection to MongoDB Atlas is set up and the collection exists.

        :raises DocumentStoreError: If the connection to MongoDB Atlas fails.
        :raises DocumentStoreError: If the collection does not exist.
        """
        if not self._connection_async:
            self._connection_async = AsyncMongoClient(
                self.mongo_connection_string.resolve_value(), driver=DriverInfo(name="MongoDBAtlasHaystackIntegration")
            )

        if not await self._connection_is_valid_async(self._connection_async):
            msg = "Connection to MongoDB Atlas failed."
            raise DocumentStoreError(msg)

        if not await self._collection_exists_async(self._connection_async, self.database_name, self.collection_name):
            msg = f"Collection '{self.collection_name}' does not exist in database '{self.database_name}'."
            raise DocumentStoreError(msg)

        if self._collection_async is None:
            database = self._connection_async[self.database_name]
            self._collection_async = database[self.collection_name]

    @staticmethod
    def _has_unique_id_index(indexes: Iterable[Mapping[str, Any]]) -> bool:
        """
        Checks if one of the indexes enforces unique values of the `id` field.
        """
        return any(list(index["key"]) == ["id"] and index.get("unique", False) for index in indexes)

    def _unique_id_index_error_message(self, error: PyMongoError) -> str:
        return (
            f"Could not create a unique index on the 'id' field of collection '{self.collection_name}', which "
            "DuplicatePolicy.FAIL needs to detect duplicates. Remove documents with a duplicate or missing 'id' from "
            "the collection, drop any non-unique index on 'id', and check that the user is allowed to create indexes. "
            f"Alternatively, use DuplicatePolicy.OVERWRITE or DuplicatePolicy.SKIP. Error: {error}"
        )

    def _ensure_unique_id_index(self) -> None:
        """
        Creates a unique index on the `id` field if the collection doesn't have one.

        :raises DocumentStoreError: If the index can't be created.
        """
        assert self._collection is not None
        try:
            # Look for an existing index first: creating one that exists under a different name is an error in MongoDB
            if not self._has_unique_id_index(self._collection.list_indexes()):
                self._collection.create_index("id", unique=True)
        except PyMongoError as e:
            raise DocumentStoreError(self._unique_id_index_error_message(e)) from e

    async def _ensure_unique_id_index_async(self) -> None:
        """
        Asynchronously creates a unique index on the `id` field if the collection doesn't have one.

        :raises DocumentStoreError: If the index can't be created.
        """
        assert self._collection_async is not None
        try:
            indexes = await self._collection_async.list_indexes()
            if not self._has_unique_id_index(await indexes.to_list(length=None)):
                await self._collection_async.create_index("id", unique=True)
        except PyMongoError as e:
            raise DocumentStoreError(self._unique_id_index_error_message(e)) from e

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            mongo_connection_string=self.mongo_connection_string.to_dict(),
            database_name=self.database_name,
            collection_name=self.collection_name,
            vector_search_index=self.vector_search_index,
            full_text_search_index=self.full_text_search_index,
            embedding_field=self.embedding_field,
            content_field=self.content_field,
            meta_project_mapping=self.meta_project_mapping,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MongoDBAtlasDocumentStore":
        """
        Deserializes the component from a dictionary.

        :param data:
            Dictionary to deserialize from.
        :returns:
              Deserialized component.
        """
        return default_from_dict(cls, data)

    def count_documents(self) -> int:
        """
        Returns how many documents are present in the document store.

        :returns: The number of documents in the document store.
        """
        self._ensure_connection_setup()
        assert self._collection is not None
        return self._collection.count_documents({})

    async def count_documents_async(self) -> int:
        """
        Asynchronously returns how many documents are present in the document store.

        :returns: The number of documents in the document store.
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None
        return await self._collection_async.count_documents({})

    def count_documents_by_filter(self, filters: dict[str, Any]) -> int:
        """
        Applies a filter and counts the documents that matched it.

        :param filters: The filters to apply to the document list.
        :returns: The number of documents that match the filter.
        """
        self._ensure_connection_setup()
        assert self._collection is not None
        translated_filters = self._translate_filters(filters)
        normalized_filters = _normalize_filters(translated_filters)
        return self._collection.count_documents(normalized_filters)

    async def count_documents_by_filter_async(self, filters: dict[str, Any]) -> int:
        """
        Asynchronously applies a filter and counts the documents that matched it.

        :param filters: The filters to apply to the document list.
        :returns: The number of documents that match the filter.
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None
        translated_filters = self._translate_filters(filters)
        normalized_filters = _normalize_filters(translated_filters)
        return await self._collection_async.count_documents(normalized_filters)

    def _create_count_unique_metadata_pipeline(
        self, filters: dict[str, Any], metadata_fields: list[str]
    ) -> list[dict[str, Any]]:
        translated_filters = self._translate_filters(filters) if filters else {}
        normalized_filters = _normalize_filters(translated_filters) if translated_filters else {}
        pipeline = [{"$match": normalized_filters}]
        facet_stages = {}
        for field in metadata_fields:
            if self.meta_project_mapping and field in self.meta_project_mapping:
                mongo_field = self.meta_project_mapping[field]
            else:
                mongo_field = f"meta.{field}"
            facet_stages[field] = [{"$group": {"_id": f"${mongo_field}"}}, {"$count": "count"}]

        pipeline.append({"$facet": facet_stages})
        return pipeline

    def _process_count_unique_metadata_result(self, result: list[Any], metadata_fields: list[str]) -> dict[str, int]:
        if not result:
            return dict.fromkeys(metadata_fields, 0)

        counts = {}
        for field in metadata_fields:
            field_result = result[0].get(field, [])
            counts[field] = field_result[0]["count"] if field_result else 0
        return counts

    def count_unique_metadata_by_filter(self, filters: dict[str, Any], metadata_fields: list[str]) -> dict[str, int]:
        """
        Applies a filter selecting documents and counts the unique values for each meta field of the matched documents.

        :param filters: The filters to apply to the document list.
        :param metadata_fields: The metadata fields to count unique values for.
        :returns: A dictionary where the keys are the metadata field names and the values are the count of unique
        values.
        """
        self._ensure_connection_setup()
        assert self._collection is not None

        pipeline = self._create_count_unique_metadata_pipeline(filters, metadata_fields)

        try:
            result = list(self._collection.aggregate(pipeline))
            return self._process_count_unique_metadata_result(result, metadata_fields)
        except Exception as e:
            msg = f"Failed to count unique metadata values in MongoDB Atlas: {e}"
            raise DocumentStoreError(msg) from e

    async def count_unique_metadata_by_filter_async(
        self, filters: dict[str, Any], metadata_fields: list[str]
    ) -> dict[str, int]:
        """
        Asynchronously applies a filter selecting documents and counts unique metadata values for each meta field.

        :param filters: The filters to apply to the document list.
        :param metadata_fields: The metadata fields to count unique values for.
        :returns: A dictionary where the keys are the metadata field names and the values are the count of unique
        values.
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None

        pipeline = self._create_count_unique_metadata_pipeline(filters, metadata_fields)

        try:
            cursor = await self._collection_async.aggregate(pipeline)
            result = await cursor.to_list(length=1)
            return self._process_count_unique_metadata_result(result, metadata_fields)
        except Exception as e:
            msg = f"Failed to count unique metadata values in MongoDB Atlas: {e}"
            raise DocumentStoreError(msg) from e

    def _compute_metadata_fields_info(self, docs: list[Any]) -> dict[str, dict]:
        if not docs:
            return {}
        # We start with the content field
        fields_info = {self.content_field: {"type": "text"}}
        type_mapping = {str: "keyword", int: "long", float: "float", bool: "boolean", list: "list", dict: "object"}

        for doc in docs:
            meta = doc.get("meta", {})
            if self.meta_project_mapping:
                meta = dict(meta)
                for meta_key, mongo_field in self.meta_project_mapping.items():
                    val = self._get_nested_value(doc, mongo_field)
                    if val is not None:
                        meta[meta_key] = val
            for key, value in meta.items():
                if key not in fields_info:
                    fields_info[key] = {"type": type_mapping.get(type(value), "string")}
        return fields_info

    def get_metadata_fields_info(self) -> dict[str, dict]:
        """
        Returns the metadata fields and their corresponding types.

        Since MongoDB is schemaless, this method samples the latest 50 documents to infer the fields and their types.

        :returns: A dictionary where the keys are the metadata field names and the values are dictionary with 'type'.
        """
        self._ensure_connection_setup()
        assert self._collection is not None

        try:
            # Sample latest 50 documents
            projection = {"meta": 1}
            if self.meta_project_mapping:
                for mongo_field in self.meta_project_mapping.values():
                    projection[mongo_field] = 1
            cursor = self._collection.find({}, projection).sort("_id", -1).limit(50)
            return self._compute_metadata_fields_info(list(cursor))
        except Exception as e:
            msg = f"Failed to get metadata fields info from MongoDB Atlas: {e}"
            raise DocumentStoreError(msg) from e

    async def get_metadata_fields_info_async(self) -> dict[str, dict]:
        """
        Asynchronously returns the metadata fields and their corresponding types.

        Since MongoDB is schemaless, this method samples the latest 50 documents to infer the fields and their types.

        :returns: A dictionary where the keys are the metadata field names and the values are dictionary with 'type'.
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None

        try:
            # Sample latest 50 documents
            projection = {"meta": 1}
            if self.meta_project_mapping:
                for mongo_field in self.meta_project_mapping.values():
                    projection[mongo_field] = 1
            cursor = self._collection_async.find({}, projection).sort("_id", -1).limit(50)
            docs = await cursor.to_list(length=50)
            return self._compute_metadata_fields_info(docs)
        except Exception as e:
            msg = f"Failed to get metadata fields info from MongoDB Atlas: {e}"
            raise DocumentStoreError(msg) from e

    def _create_min_max_pipeline(self, metadata_field: str) -> list[dict[str, Any]]:
        clean_key = metadata_field[5:] if metadata_field.startswith("meta.") else metadata_field
        if self.meta_project_mapping and clean_key in self.meta_project_mapping:
            mongo_field = f"${self.meta_project_mapping[clean_key]}"
        elif metadata_field.startswith("meta."):
            mongo_field = f"${metadata_field}"
        else:
            mongo_field = f"$meta.{metadata_field}"
        return [
            {
                "$group": {
                    "_id": None,
                    "min": {"$min": mongo_field},
                    "max": {"$max": mongo_field},
                }
            }
        ]

    def _process_min_max_result(self, result: list[Any]) -> dict[str, Any]:
        if not result:
            return {"min": None, "max": None}
        return {"min": result[0]["min"], "max": result[0]["max"]}

    def get_metadata_field_min_max(self, metadata_field: str) -> dict[str, Any]:
        """
        For a given metadata field, find its max and min value.

        :param metadata_field: The metadata field to get the min and max values for.
        :returns: A dictionary with 'min' and 'max' keys.
        """
        self._ensure_connection_setup()
        assert self._collection is not None

        pipeline = self._create_min_max_pipeline(metadata_field)

        try:
            result = list(self._collection.aggregate(pipeline))
            return self._process_min_max_result(result)
        except Exception as e:
            msg = f"Failed to get min/max for field '{metadata_field}' in MongoDB Atlas: {e}"
            raise DocumentStoreError(msg) from e

    async def get_metadata_field_min_max_async(self, metadata_field: str) -> dict[str, Any]:
        """
        Asynchronously for a given metadata field, find its max and min value.

        :param metadata_field: The metadata field to get the min and max values for.
        :returns: A dictionary with 'min' and 'max' keys.
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None

        pipeline = self._create_min_max_pipeline(metadata_field)

        try:
            cursor = await self._collection_async.aggregate(pipeline)
            result = await cursor.to_list(length=1)
            return self._process_min_max_result(result)
        except Exception as e:
            msg = f"Failed to get min/max for field '{metadata_field}' in MongoDB Atlas: {e}"
            raise DocumentStoreError(msg) from e

    def _create_unique_values_pipeline(
        self,
        metadata_field: str,
        search_term: str | None,
        from_: int,
        size: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        clean_key = metadata_field[5:] if metadata_field.startswith("meta.") else metadata_field
        if self.meta_project_mapping and clean_key in self.meta_project_mapping:
            mongo_field = f"${self.meta_project_mapping[clean_key]}"
        elif metadata_field.startswith("meta."):
            mongo_field = f"${metadata_field}"
        else:
            mongo_field = f"$meta.{metadata_field}"
        pipeline: list[dict[str, Any]] = []

        if filters:
            translated_filters = self._translate_filters(filters)
            pipeline.append({"$match": _normalize_filters(translated_filters)})

        pipeline.append({"$group": {"_id": mongo_field}})
        # MongoDB evaluates a missing field as null, so documents that don't have `metadata_field` at all
        # still produce a `_id: null` group here. Drop it so an absent field yields no unique values,
        # consistent with the other document stores.
        #
        # Separately (nothing to fix here): `$group` compares numeric values across BSON subtypes, so a
        # whole-number float (1.0) and a numerically equal int (1) collapse into the same group even when
        # nothing else shares this field - see get_metadata_field_unique_values()'s docstring.
        pipeline.append({"$match": {"_id": {"$ne": None}}})

        if search_term:
            pipeline.append({"$match": {"_id": {"$regex": re.escape(search_term), "$options": "i"}}})

        pipeline.append(
            {
                "$facet": {
                    "count": [{"$count": "count"}],
                    "values": [{"$sort": {"_id": 1}}, {"$skip": from_}, {"$limit": size}],
                }
            }
        )
        return pipeline

    def _process_unique_values_result(self, result: list[Any]) -> tuple[list[Any], int]:
        if not result or not result[0]["values"]:
            return [], 0

        values = [doc["_id"] for doc in result[0]["values"]]
        total_count = result[0]["count"][0]["count"] if result[0]["count"] else 0

        return values, total_count

    def get_metadata_field_unique_values(
        self,
        metadata_field: str,
        search_term: str | None = None,
        from_: int = 0,
        size: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[Any], int]:
        """
        Retrieves unique values for a field matching a search_term or all possible values if no search term is given.

        **Note**: values of different types are kept distinct even when they compare equal in Python
        (e.g. the int `1`, the bool `True` and the str `"1"` are returned as three separate values), with
        one exception: MongoDB's aggregation `$group` compares numeric values across BSON subtypes, so a
        whole-number float (e.g. `1.0`) is grouped together with a numerically equal int (`1`) and only
        one of the two survives - regardless of whether they were written to the same metadata field.
        Floats with a fractional part (e.g. `1.5`) are unaffected and stay distinct from ints.

        :param metadata_field: The metadata field to retrieve unique values for.
        :param search_term: The search term to filter values. Matches as a case-insensitive substring.
        :param from_: The starting index for pagination.
        :param size: The number of values to return.
        :param filters: Optional filters to restrict the documents considered.
        :returns: A tuple containing a list of unique values (in their original type) and the total count
            of unique values matching the search term.
        """
        self._ensure_connection_setup()
        assert self._collection is not None

        pipeline = self._create_unique_values_pipeline(metadata_field, search_term, from_, size, filters)

        try:
            result = list(self._collection.aggregate(pipeline))
            return self._process_unique_values_result(result)
        except Exception as e:
            msg = f"Failed to get unique values for field '{metadata_field}' in MongoDB Atlas: {e}"
            raise DocumentStoreError(msg) from e

    async def get_metadata_field_unique_values_async(
        self,
        metadata_field: str,
        search_term: str | None = None,
        from_: int = 0,
        size: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[Any], int]:
        """
         Asynchronously retrieves unique values for a metadata field, optionally filtered by a search term.

        Asynchronously retrieves unique values for a metadata field, optionally filtered by a search term.
        **Note**: values of different types are kept distinct even when they compare equal in Python
        (e.g. the int `1`, the bool `True` and the str `"1"` are returned as three separate values), with
        one exception: MongoDB's aggregation `$group` compares numeric values across BSON subtypes, so a
        whole-number float (e.g. `1.0`) is grouped together with a numerically equal int (`1`) and only
        one of the two survives - regardless of whether they were written to the same metadata field.
        Floats with a fractional part (e.g. `1.5`) are unaffected and stay distinct from ints.

        :param metadata_field: The metadata field to retrieve unique values for.
         :param search_term: The search term to filter values. Matches as a case-insensitive substring.
         :param from_: The starting index for pagination.
         :param size: The number of values to return.
         :param filters: Optional filters to restrict the documents considered.
         :returns: A tuple containing a list of unique values (in their original type) and the total count
             of unique values matching the search term.
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None

        pipeline = self._create_unique_values_pipeline(metadata_field, search_term, from_, size, filters)

        try:
            cursor = await self._collection_async.aggregate(pipeline)
            result = await cursor.to_list(length=1)
            return self._process_unique_values_result(result)
        except Exception as e:
            msg = f"Failed to get unique values for field '{metadata_field}' in MongoDB Atlas: {e}"
            raise DocumentStoreError(msg) from e

    def filter_documents(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """
        Returns the documents that match the filters provided.

        For a detailed specification of the filters,
        refer to the Haystack [documentation](https://docs.haystack.deepset.ai/docs/metadata-filtering).

        :param filters: The filters to apply. It returns only the documents that match the filters.
        :returns: A list of Documents that match the given filters.
        """
        self._ensure_connection_setup()
        assert self._collection is not None
        translated_filters = self._translate_filters(filters) if filters else None
        filters = _normalize_filters(translated_filters) if translated_filters else None
        documents = list(self._collection.find(filters))
        return [self._mongo_doc_to_haystack_doc(doc) for doc in documents]

    async def filter_documents_async(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """
        Asynchronously returns the documents that match the filters provided.

        For a detailed specification of the filters,
        refer to the Haystack [documentation](https://docs.haystack.deepset.ai/docs/metadata-filtering).

        :param filters: The filters to apply. It returns only the documents that match the filters.
        :returns: A list of Documents that match the given filters.
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None
        translated_filters = self._translate_filters(filters) if filters else None
        filters = _normalize_filters(translated_filters) if translated_filters else None
        documents = await self._collection_async.find(filters).to_list()
        return [self._mongo_doc_to_haystack_doc(doc) for doc in documents]

    def write_documents(self, documents: list[Document], policy: DuplicatePolicy = DuplicatePolicy.NONE) -> int:
        """
        Writes documents into the MongoDB Atlas collection.

        :param documents: A list of Documents to write to the document store.
        :param policy: The duplicate policy to use when writing documents.
        :raises DuplicateDocumentError: If a document with the same ID already exists in the document store
             and the policy is set to DuplicatePolicy.FAIL (or not specified).
        :raises DocumentStoreError: If the policy is DuplicatePolicy.FAIL (or not specified) and the unique index on
             the `id` field can't be created, for example because the collection already contains duplicate IDs.
        :raises ValueError: If the documents are not of type Document.
        :returns: The number of documents written to the document store.
        """
        self._ensure_connection_setup()
        assert self._collection is not None
        if len(documents) > 0:
            if not isinstance(documents[0], Document):
                msg = "param 'documents' must contain a list of objects of type Document"
                raise ValueError(msg)

        if policy == DuplicatePolicy.NONE:
            policy = DuplicatePolicy.FAIL

        mongo_documents = [self._haystack_doc_to_mongo_doc(doc) for doc in documents]
        operations: list[UpdateOne | InsertOne | ReplaceOne]
        written_docs = len(documents)

        if policy == DuplicatePolicy.SKIP:
            operations = [UpdateOne({"id": doc["id"]}, {"$setOnInsert": doc}, upsert=True) for doc in mongo_documents]
            existing_documents = self._collection.count_documents({"id": {"$in": [doc.id for doc in documents]}})
            written_docs -= existing_documents
        elif policy == DuplicatePolicy.FAIL:
            self._ensure_unique_id_index()
            operations = [InsertOne(doc) for doc in mongo_documents]
        else:
            operations = [ReplaceOne({"id": doc["id"]}, upsert=True, replacement=doc) for doc in mongo_documents]

        try:
            self._collection.bulk_write(operations)
        except BulkWriteError as e:
            msg = f"Duplicate documents found: {e.details['writeErrors']}"
            raise DuplicateDocumentError(msg) from e

        return written_docs

    async def write_documents_async(
        self, documents: list[Document], policy: DuplicatePolicy = DuplicatePolicy.NONE
    ) -> int:
        """
        Writes documents into the MongoDB Atlas collection.

        :param documents: A list of Documents to write to the document store.
        :param policy: The duplicate policy to use when writing documents.
        :raises DuplicateDocumentError: If a document with the same ID already exists in the document store
             and the policy is set to DuplicatePolicy.FAIL (or not specified).
        :raises DocumentStoreError: If the policy is DuplicatePolicy.FAIL (or not specified) and the unique index on
             the `id` field can't be created, for example because the collection already contains duplicate IDs.
        :raises ValueError: If the documents are not of type Document.
        :returns: The number of documents written to the document store.
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None
        if len(documents) > 0:
            if not isinstance(documents[0], Document):
                msg = "param 'documents' must contain a list of objects of type Document"
                raise ValueError(msg)

        if policy == DuplicatePolicy.NONE:
            policy = DuplicatePolicy.FAIL

        mongo_documents = [self._haystack_doc_to_mongo_doc(doc) for doc in documents]

        operations: list[UpdateOne | InsertOne | ReplaceOne]
        written_docs = len(documents)

        if policy == DuplicatePolicy.SKIP:
            operations = [UpdateOne({"id": doc["id"]}, {"$setOnInsert": doc}, upsert=True) for doc in mongo_documents]
            existing_documents = await self._collection_async.count_documents(
                {"id": {"$in": [doc.id for doc in documents]}}
            )
            written_docs -= existing_documents
        elif policy == DuplicatePolicy.FAIL:
            await self._ensure_unique_id_index_async()
            operations = [InsertOne(doc) for doc in mongo_documents]
        else:
            operations = [ReplaceOne({"id": doc["id"]}, upsert=True, replacement=doc) for doc in mongo_documents]

        try:
            await self._collection_async.bulk_write(operations)
        except BulkWriteError as e:
            msg = f"Duplicate documents found: {e.details['writeErrors']}"
            raise DuplicateDocumentError(msg) from e

        return written_docs

    def delete_documents(self, document_ids: list[str]) -> None:
        """
        Deletes all documents with a matching document_ids from the document store.

        :param document_ids: the document ids to delete
        """
        self._ensure_connection_setup()
        assert self._collection is not None
        if not document_ids:
            return
        self._collection.delete_many(filter={"id": {"$in": document_ids}})

    async def delete_documents_async(self, document_ids: list[str]) -> None:
        """
        Asynchronously deletes all documents with a matching document_ids from the document store.

        :param document_ids: the document ids to delete
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None
        if not document_ids:
            return
        await self._collection_async.delete_many(filter={"id": {"$in": document_ids}})

    def delete_by_filter(self, filters: dict[str, Any]) -> int:
        """
        Deletes all documents that match the provided filters.

        :param filters: The filters to apply to select documents for deletion.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :returns: The number of documents deleted.
        """
        self._ensure_connection_setup()
        assert self._collection is not None

        try:
            translated_filters = self._translate_filters(filters)
            normalized_filters = _normalize_filters(translated_filters)
            result = self._collection.delete_many(filter=normalized_filters)
            deleted_count = result.deleted_count
            logger.info(
                "Deleted {n_docs} documents from collection '{collection}' using filters.",
                n_docs=deleted_count,
                collection=self.collection_name,
            )
            return deleted_count
        except Exception as e:
            msg = f"Failed to delete documents by filter from MongoDB Atlas: {e!s}"
            raise DocumentStoreError(msg) from e

    async def delete_by_filter_async(self, filters: dict[str, Any]) -> int:
        """
        Asynchronously deletes all documents that match the provided filters.

        :param filters: The filters to apply to select documents for deletion.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :returns: The number of documents deleted.
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None

        try:
            translated_filters = self._translate_filters(filters)
            normalized_filters = _normalize_filters(translated_filters)
            result = await self._collection_async.delete_many(filter=normalized_filters)
            deleted_count = result.deleted_count
            logger.info(
                "Deleted {n_docs} documents from collection '{collection}' using filters.",
                n_docs=deleted_count,
                collection=self.collection_name,
            )
            return deleted_count
        except Exception as e:
            msg = f"Failed to delete documents by filter from MongoDB Atlas: {e!s}"
            raise DocumentStoreError(msg) from e

    def update_by_filter(self, filters: dict[str, Any], meta: dict[str, Any]) -> int:
        """
        Updates the metadata of all documents that match the provided filters.

        :param filters: The filters to apply to select documents for updating.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :param meta: The metadata fields to update.
        :returns: The number of documents updated.
        """
        self._ensure_connection_setup()
        assert self._collection is not None

        try:
            translated_filters = self._translate_filters(filters)
            normalized_filters = _normalize_filters(translated_filters)
            # Build update operation to set metadata fields
            update_fields = {}
            for key, value in meta.items():
                if self.meta_project_mapping and key in self.meta_project_mapping:
                    update_fields[self.meta_project_mapping[key]] = value
                else:
                    update_fields[f"meta.{key}"] = value
            result = self._collection.update_many(filter=normalized_filters, update={"$set": update_fields})
            updated_count = result.modified_count
            logger.info(
                "Updated {n_docs} documents in collection '{collection}' using filters.",
                n_docs=updated_count,
                collection=self.collection_name,
            )
            return updated_count
        except Exception as e:
            msg = f"Failed to update documents by filter in MongoDB Atlas: {e!s}"
            raise DocumentStoreError(msg) from e

    async def update_by_filter_async(self, filters: dict[str, Any], meta: dict[str, Any]) -> int:
        """
        Asynchronously updates the metadata of all documents that match the provided filters.

        :param filters: The filters to apply to select documents for updating.
            For filter syntax, see [Haystack metadata filtering](https://docs.haystack.deepset.ai/docs/metadata-filtering)
        :param meta: The metadata fields to update.
        :returns: The number of documents updated.
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None

        try:
            translated_filters = self._translate_filters(filters)
            normalized_filters = _normalize_filters(translated_filters)
            # Build update operation to set metadata fields
            update_fields = {}
            for key, value in meta.items():
                if self.meta_project_mapping and key in self.meta_project_mapping:
                    update_fields[self.meta_project_mapping[key]] = value
                else:
                    update_fields[f"meta.{key}"] = value
            result = await self._collection_async.update_many(filter=normalized_filters, update={"$set": update_fields})
            updated_count = result.modified_count
            logger.info(
                "Updated {n_docs} documents in collection '{collection}' using filters.",
                n_docs=updated_count,
                collection=self.collection_name,
            )
            return updated_count
        except Exception as e:
            msg = f"Failed to update documents by filter in MongoDB Atlas: {e!s}"
            raise DocumentStoreError(msg) from e

    def delete_all_documents(self, *, recreate_collection: bool = False) -> None:
        """
        Deletes all documents in the document store.

        :param recreate_collection: If True, the collection will be dropped and recreated with the original
            configuration and indexes. If False, all documents will be deleted while preserving the collection.
            Recreating the collection is faster for very large collections.
        """
        self._ensure_connection_setup()
        assert self._collection is not None
        assert self._connection is not None

        try:
            if recreate_collection:
                database = self._connection[self.database_name]

                # Save collection configuration
                collection_info = database.list_collections(filter={"name": self.collection_name})
                config = next(collection_info, {}).get("options", {})

                # Save index definitions (excluding default _id index)
                indexes = list(self._collection.list_indexes())
                custom_indexes = [idx for idx in indexes if idx["name"] != "_id_"]

                # Drop and recreate collection
                self._collection.drop()
                database.create_collection(self.collection_name, **config)

                # Recreate indexes
                for idx in custom_indexes:
                    keys = list(idx["key"].items())
                    index_options = {k: v for k, v in idx.items() if k not in ["key", "v", "ns"]}
                    self._collection.create_index(keys, **index_options)

                logger.info(
                    "Collection '{collection}' recreated with original configuration.",
                    collection=self.collection_name,
                )
            else:
                # Delete all documents without recreating collection
                result = self._collection.delete_many({})
                logger.info(
                    "Deleted {n_docs} documents from collection '{collection}'.",
                    n_docs=result.deleted_count,
                    collection=self.collection_name,
                )
        except Exception as e:
            msg = f"Failed to delete all documents from MongoDB Atlas: {e!s}"
            raise DocumentStoreError(msg) from e

    async def delete_all_documents_async(self, *, recreate_collection: bool = False) -> None:
        """
        Asynchronously deletes all documents in the document store.

        :param recreate_collection: If True, the collection will be dropped and recreated with the original
            configuration and indexes. If False, all documents will be deleted while preserving the collection.
            Recreating the collection is faster for very large collections.
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None
        assert self._connection_async is not None

        try:
            if recreate_collection:
                database = self._connection_async[self.database_name]

                # Save collection configuration
                collection_info_cursor = await database.list_collections(filter={"name": self.collection_name})
                config_list = await collection_info_cursor.to_list(length=1)
                config = config_list[0].get("options", {}) if config_list else {}

                # Save index definitions (excluding default _id index)
                indexes_cursor = await self._collection_async.list_indexes()
                indexes = await indexes_cursor.to_list(length=None)
                custom_indexes = [idx for idx in indexes if idx["name"] != "_id_"]

                # Drop and recreate collection
                await self._collection_async.drop()
                await database.create_collection(self.collection_name, **config)

                # Recreate indexes
                for idx in custom_indexes:
                    keys = list(idx["key"].items())
                    index_options = {k: v for k, v in idx.items() if k not in ["key", "v", "ns"]}
                    await self._collection_async.create_index(keys, **index_options)

                logger.info(
                    "Collection '{collection}' recreated with original configuration.",
                    collection=self.collection_name,
                )
            else:
                # Delete all documents without recreating collection
                result = await self._collection_async.delete_many({})
                logger.info(
                    "Deleted {n_docs} documents from collection '{collection}'.",
                    n_docs=result.deleted_count,
                    collection=self.collection_name,
                )
        except Exception as e:
            msg = f"Failed to delete all documents from MongoDB Atlas: {e!s}"
            raise DocumentStoreError(msg) from e

    def _embedding_retrieval(
        self,
        query_embedding: list[float],
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
    ) -> list[Document]:
        """
        Find the documents that are most similar to the provided `query_embedding` by using a vector similarity metric.

        :param query_embedding: Embedding of the query
        :param filters: Optional filters.
        :param top_k: How many documents to return.
        :returns: A list of Documents that are most similar to the given `query_embedding`
        :raises ValueError: If `query_embedding` is empty.
        :raises DocumentStoreError: If the retrieval of documents from MongoDB Atlas fails.
        """
        self._ensure_connection_setup()
        assert self._collection is not None
        if not query_embedding:
            msg = "Query embedding must not be empty"
            raise ValueError(msg)

        translated_filters = self._translate_filters(filters) if filters else {}
        filters = _normalize_filters(translated_filters) if translated_filters else {}

        pipeline: list[dict[str, Any]] = [
            {
                "$vectorSearch": {
                    "index": self.vector_search_index,
                    "path": self.embedding_field,
                    "queryVector": query_embedding,
                    "numCandidates": 100,
                    "limit": top_k,
                    "filter": filters,
                }
            },
            {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
            {"$project": {"_id": 0}},
        ]
        try:
            documents = list(self._collection.aggregate(pipeline))
        except Exception as e:
            msg = f"Retrieval of documents from MongoDB Atlas failed: {e}"
            if filters:
                msg += (
                    "\nMake sure that the fields used in the filters are included "
                    "in the `vector_search_index` configuration"
                )
            raise DocumentStoreError(msg) from e

        documents = [self._mongo_doc_to_haystack_doc(doc) for doc in documents]
        return documents

    async def _embedding_retrieval_async(
        self, query_embedding: list[float], filters: dict[str, Any] | None = None, top_k: int = 10
    ) -> list[Document]:
        """
        Asynchronously find the documents most similar to the provided `query_embedding` using vector similarity.

        :param query_embedding: Embedding of the query
        :param filters: Optional filters.
        :param top_k: How many documents to return.
        :returns: A list of Documents that are most similar to the given `query_embedding`
        :raises ValueError: If `query_embedding` is empty.
        :raises DocumentStoreError: If the retrieval of documents from MongoDB Atlas fails.
        """
        await self._ensure_connection_setup_async()
        assert self._collection_async is not None
        if not query_embedding:
            msg = "Query embedding must not be empty"
            raise ValueError(msg)

        translated_filters = self._translate_filters(filters) if filters else {}
        filters = _normalize_filters(translated_filters) if translated_filters else {}

        pipeline: list[dict[str, Any]] = [
            {
                "$vectorSearch": {
                    "index": self.vector_search_index,
                    "path": self.embedding_field,
                    "queryVector": query_embedding,
                    "numCandidates": 100,
                    "limit": top_k,
                    "filter": filters,
                }
            },
            {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
            {"$project": {"_id": 0}},
        ]
        try:
            cursor = await self._collection_async.aggregate(pipeline)
            documents = await cursor.to_list(length=None)
        except Exception as e:
            msg = f"Retrieval of documents from MongoDB Atlas failed: {e}"
            if filters:
                msg += (
                    "\nMake sure that the fields used in the filters are included "
                    "in the `vector_search_index` configuration"
                )
            raise DocumentStoreError(msg) from e

        documents = [self._mongo_doc_to_haystack_doc(doc) for doc in documents]
        return documents

    def _fulltext_retrieval(
        self,
        query: str | list[str],
        fuzzy: dict[str, int] | None = None,
        match_criteria: Literal["any", "all"] | None = None,
        score: dict[str, dict] | None = None,
        synonyms: str | None = None,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
    ) -> list[Document]:
        """
        Retrieve documents similar to the provided `query` using a full-text search.

        :param query: The query string or a list of query strings to search for.
            If the query contains multiple terms, Atlas Search evaluates each term separately for matches.
        :param fuzzy: Enables finding strings similar to the search term(s).
            Note, `fuzzy` cannot be used with `synonyms`. Configurable options include `maxEdits`, `prefixLength`,
            and `maxExpansions`. For more details refer to MongoDB Atlas
            [documentation](https://www.mongodb.com/docs/atlas/atlas-search/text/#fields).
        :param match_criteria: Defines how terms in the query are matched. Supported options are `"any"` and `"all"`.
            For more details refer to MongoDB Atlas
            [documentation](https://www.mongodb.com/docs/atlas/atlas-search/text/#fields).
        :param score: Specifies the scoring method for matching results. Supported options include `boost`, `constant`,
            and `function`. For more details refer to MongoDB Atlas
            [documentation](https://www.mongodb.com/docs/atlas/atlas-search/text/#fields).
        :param synonyms: The name of the synonym mapping definition in the index. This value cannot be an empty string.
            Note, `synonyms` can not be used with `fuzzy`.
        :param filters: Optional filters.
        :param top_k: How many documents to return.
        :returns: A list of Documents that are most similar to the given `query`
        :raises ValueError: If `query` or `synonyms` is empty.
        :raises ValueError: If `synonyms` and `fuzzy` are used together.
        :raises DocumentStoreError: If the retrieval of documents from MongoDB Atlas fails.
        """
        # Validate user input according to MongoDB Atlas Search requirements
        if not query:
            msg = "Argument query must not be empty."
            raise ValueError(msg)

        if isinstance(synonyms, str) and not synonyms:
            msg = "Argument synonyms cannot be an empty string."
            raise ValueError(msg)

        if synonyms and fuzzy:
            msg = "Cannot use both synonyms and fuzzy search together."
            raise ValueError(msg)

        if synonyms and not match_criteria:
            logger.warning(
                "Specify matchCriteria when using synonyms. "
                "Atlas Search matches terms in exact order by default, which may change in future versions."
            )

        translated_filters = self._translate_filters(filters) if filters else {}
        filters = _normalize_filters(translated_filters) if translated_filters else {}

        # Build the text search options
        text_search: dict[str, Any] = {"path": self.content_field or "content", "query": query}
        if match_criteria:
            text_search["matchCriteria"] = match_criteria
        if synonyms:
            text_search["synonyms"] = synonyms
        if fuzzy:
            text_search["fuzzy"] = fuzzy
        if score:
            text_search["score"] = score

        # Define the pipeline for MongoDB aggregation
        pipeline: list[dict[str, Any]] = [
            {
                "$search": {
                    "index": self.full_text_search_index,
                    "compound": {"must": [{"text": text_search}]},
                }
            },
            # TODO: Use compound filter. See: (https://www.mongodb.com/docs/atlas/atlas-search/performance/query-performance/#avoid--match-after--search)
            {"$match": filters},
            {"$limit": top_k},
            {"$addFields": {"score": {"$meta": "searchScore"}}},
            {"$project": {"_id": 0}},
        ]

        self._ensure_connection_setup()
        assert self._collection is not None
        try:
            documents = list(self._collection.aggregate(pipeline))
        except Exception as e:
            error_msg = f"Failed to retrieve documents from MongoDB Atlas: {e}"
            if filters:
                error_msg += "\nEnsure fields in filters are included in the `full_text_search_index` configuration."
            raise DocumentStoreError(error_msg) from e

        return [self._mongo_doc_to_haystack_doc(doc) for doc in documents]

    async def _fulltext_retrieval_async(
        self,
        query: str | list[str],
        fuzzy: dict[str, int] | None = None,
        match_criteria: Literal["any", "all"] | None = None,
        score: dict[str, dict] | None = None,
        synonyms: str | None = None,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
    ) -> list[Document]:
        """
        Asynchronously retrieve documents similar to the provided `query` using a full-text search asynchronously.

        :param query: The query string or a list of query strings to search for.
            If the query contains multiple terms, Atlas Search evaluates each term separately for matches.
        :param fuzzy: Enables finding strings similar to the search term(s).
            Note, `fuzzy` cannot be used with `synonyms`. Configurable options include `maxEdits`, `prefixLength`,
            and `maxExpansions`. For more details refer to MongoDB Atlas
            [documentation](https://www.mongodb.com/docs/atlas/atlas-search/text/#fields).
        :param match_criteria: Defines how terms in the query are matched. Supported options are `"any"` and `"all"`.
            For more details refer to MongoDB Atlas
            [documentation](https://www.mongodb.com/docs/atlas/atlas-search/text/#fields).
        :param score: Specifies the scoring method for matching results. Supported options include `boost`, `constant`,
            and `function`. For more details refer to MongoDB Atlas
            [documentation](https://www.mongodb.com/docs/atlas/atlas-search/text/#fields).
        :param synonyms: The name of the synonym mapping definition in the index. This value cannot be an empty string.
            Note, `synonyms` can not be used with `fuzzy`.
        :param filters: Optional filters.
        :param top_k: How many documents to return.
        :returns: A list of Documents that are most similar to the given `query`
        :raises ValueError: If `query` or `synonyms` is empty.
        :raises ValueError: If `synonyms` and `fuzzy` are used together.
        :raises DocumentStoreError: If the retrieval of documents from MongoDB Atlas fails.
        """
        # Validate user input according to MongoDB Atlas Search requirements
        if not query:
            msg = "Argument query must not be empty."
            raise ValueError(msg)

        if isinstance(synonyms, str) and not synonyms:
            msg = "Argument synonyms cannot be an empty string."
            raise ValueError(msg)

        if synonyms and fuzzy:
            msg = "Cannot use both synonyms and fuzzy search together."
            raise ValueError(msg)

        if synonyms and not match_criteria:
            logger.warning(
                "Specify matchCriteria when using synonyms. "
                "Atlas Search matches terms in exact order by default, which may change in future versions."
            )

        translated_filters = self._translate_filters(filters) if filters else {}
        filters = _normalize_filters(translated_filters) if translated_filters else {}

        # Build the text search options
        text_search: dict[str, Any] = {"path": self.content_field or "content", "query": query}
        if match_criteria:
            text_search["matchCriteria"] = match_criteria
        if synonyms:
            text_search["synonyms"] = synonyms
        if fuzzy:
            text_search["fuzzy"] = fuzzy
        if score:
            text_search["score"] = score

        # Define the pipeline for MongoDB aggregation
        pipeline: list[dict[str, Any]] = [
            {
                "$search": {
                    "index": self.full_text_search_index,
                    "compound": {"must": [{"text": text_search}]},
                }
            },
            # TODO: Use compound filter. See: (https://www.mongodb.com/docs/atlas/atlas-search/performance/query-performance/#avoid--match-after--search)
            {"$match": filters},
            {"$limit": top_k},
            {"$addFields": {"score": {"$meta": "searchScore"}}},
            {"$project": {"_id": 0}},
        ]

        await self._ensure_connection_setup_async()
        assert self._collection_async is not None
        try:
            cursor = await self._collection_async.aggregate(pipeline)
            documents = await cursor.to_list(length=None)
        except Exception as e:
            error_msg = f"Failed to retrieve documents from MongoDB Atlas: {e}"
            if filters:
                error_msg += "\nEnsure fields in filters are included in the `full_text_search_index` configuration."
            raise DocumentStoreError(error_msg) from e

        return [self._mongo_doc_to_haystack_doc(doc) for doc in documents]

    @staticmethod
    def _get_nested_value(doc: dict[str, Any], path: str) -> Any:
        """Return the value at *path* (dot-separated) in *doc*, or ``None`` if absent."""
        parts = path.split(".")
        val: Any = doc
        for part in parts:
            if isinstance(val, dict) and part in val:
                val = val[part]
            else:
                return None
        return val

    @staticmethod
    def _set_nested_value(doc: dict[str, Any], path: str, value: Any) -> None:
        """Set *value* at *path* (dot-separated) in *doc*, creating intermediate dicts as needed."""
        parts = path.split(".")
        val = doc
        for part in parts[:-1]:
            if part not in val or not isinstance(val[part], dict):
                val[part] = {}
            val = val[part]
        val[parts[-1]] = value

    @staticmethod
    def _pop_nested_value(doc: dict[str, Any], path: str, *, default: Any = _MISSING) -> Any:
        """
        Remove and return the value at *path* (dot-separated) in *doc*.

        Empty intermediate dicts are pruned after removal.

        :param doc: The document dictionary to pop from.
        :param path: Dot-separated key path, e.g. ``"meta.author"``.
        :param default: Value to return when the path does not exist.  Defaults
            to the module-level ``_MISSING`` sentinel so callers can distinguish
            between "path not found" and "path exists with value ``None``".
        :returns: The value at *path*, or *default* if the path does not exist.
        """
        parts = path.split(".")

        def rec_pop(d: dict[str, Any], path_parts: list[str]) -> tuple[Any, bool]:
            if not path_parts:
                return default, False
            key = path_parts[0]
            if len(path_parts) == 1:
                if key in d:
                    val = d.pop(key)
                    return val, len(d) == 0
                return default, False

            if key in d and isinstance(d[key], dict):
                val, should_delete_parent = rec_pop(d[key], path_parts[1:])
                if should_delete_parent:
                    d.pop(key)
                return val, len(d) == 0
            return default, False

        val, _ = rec_pop(doc, parts)
        return val

    @overload
    def _translate_filters(self, filters: None) -> None: ...

    @overload
    def _translate_filters(self, filters: dict[str, Any]) -> dict[str, Any]: ...

    def _translate_filters(self, filters: dict[str, Any] | None) -> dict[str, Any] | None:
        if not filters:
            return filters
        if not self.meta_project_mapping:
            return filters

        translated = dict(filters)
        if "field" in translated:
            field = translated["field"]
            if field.startswith("meta."):
                meta_key = field[5:]
                if meta_key in self.meta_project_mapping:
                    translated["field"] = self.meta_project_mapping[meta_key]
        elif "conditions" in translated:
            translated["conditions"] = [self._translate_filters(c) for c in translated["conditions"]]
        return translated

    # Fields that Document.from_dict() recognises as named parameters (not flattened metadata).
    _DOCUMENT_FIELDS: frozenset[str] = frozenset(
        {"id", "content", "blob", "meta", "score", "embedding", "sparse_embedding"}
    )

    def _mongo_doc_to_haystack_doc(self, mongo_doc: dict[str, Any]) -> Document:
        """
        Converts the dictionary coming out of MongoDB into a Haystack document

        :param mongo_doc: A dictionary representing a document as stored in MongoDB
        :returns: A Haystack Document object
        """
        mongo_doc.pop("_id", None)  # MongoDB's internal id doesn't belong into a Haystack document, so we remove it.
        if self.content_field != "content":
            mongo_doc["content"] = mongo_doc.pop(self.content_field, None)
        if self.embedding_field != "embedding":
            mongo_doc["embedding"] = mongo_doc.pop(self.embedding_field, None)

        if self.meta_project_mapping:
            # Phase 1: collect mapped values before touching mongo_doc["meta"].
            # Using _MISSING as sentinel so that an explicit None value in the source
            # is preserved and not confused with "field absent".
            mapped_meta: dict[str, Any] = {}
            for meta_key, mongo_field in self.meta_project_mapping.items():
                val = self._pop_nested_value(mongo_doc, mongo_field, default=_MISSING)
                if val is not _MISSING:
                    mapped_meta[meta_key] = val

            # Phase 2: With an explicit mapping, unmapped root-level MongoDB fields
            # must not become Haystack metadata - discard them unconditionally so
            # that behavior is consistent regardless of which mapped fields were
            # present in any given document.
            for key in list(mongo_doc):
                if key not in self._DOCUMENT_FIELDS:
                    mongo_doc.pop(key)

            # Phase 3: Re-read meta fresh (Phase 1's _pop_nested_value may have
            # pruned or detached the original "meta" dict when the mapped path was
            # inside meta, e.g. "meta.author").  Only then merge mapped values in.
            meta = mongo_doc.get("meta")
            if not isinstance(meta, dict):
                meta = {}
            meta.update(mapped_meta)
            mongo_doc["meta"] = meta

        return Document.from_dict(mongo_doc)

    def _haystack_doc_to_mongo_doc(self, haystack_doc: Document) -> dict[str, Any]:
        """
        Parses a Haystack Document to a MongoDB document.

        :param haystack_doc: the Haystack Document to convert
        :returns: the MongoDB document in a dictionary representation
        """
        mongo_doc = haystack_doc.to_dict(flatten=False)
        if self.content_field != "content":
            mongo_doc[self.content_field] = mongo_doc.pop("content", None)
        if self.embedding_field != "embedding":
            mongo_doc[self.embedding_field] = mongo_doc.pop("embedding", None)
        if "sparse_embedding" in mongo_doc:
            sparse_embedding = mongo_doc.pop("sparse_embedding", None)
            if sparse_embedding:
                logger.warning(
                    "Document {id} has the `sparse_embedding` field set,"
                    "but storing sparse embeddings in MongoDB Atlas is not currently supported."
                    "The `sparse_embedding` field will be ignored.",
                    id=haystack_doc.id,
                )

        if self.meta_project_mapping and "meta" in mongo_doc and isinstance(mongo_doc["meta"], dict):
            meta = mongo_doc["meta"]
            for meta_key, mongo_field in self.meta_project_mapping.items():
                if meta_key in meta:
                    val = meta.pop(meta_key)
                    self._set_nested_value(mongo_doc, mongo_field, val)
            if not meta:
                mongo_doc.pop("meta", None)

        mongo_doc.pop("_id", None)
        return mongo_doc
