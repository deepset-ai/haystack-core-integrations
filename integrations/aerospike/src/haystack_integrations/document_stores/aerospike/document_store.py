# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import math
from contextlib import suppress
from dataclasses import replace
from threading import Lock
from typing import Any, TypeVar

from aerospike_sdk import (
    Behavior,
    BinDataType,
    DataSet,
    ErrorStrategy,
    Exp,
    Order,
    RecordExistsError,
    RecordNotFoundError,
    RecordResult,
    Vector,
    VectorDistanceMetric,
)
from aerospike_sdk.aio import Cluster, ClusterDefinition, Session
from aerospike_sdk.aio.operations.query import QueryBuilder, WriteSegmentBuilder
from aerospike_sdk.policy import Settings, SystemSettings, TransactionSettings
from aerospike_sdk.sync import Cluster as SyncCluster
from aerospike_sdk.sync import ClusterDefinition as SyncClusterDefinition
from aerospike_sdk.sync import Session as SyncSession
from aerospike_sdk.sync.operations.query import QueryBuilder as SyncQueryBuilder
from aerospike_sdk.sync.operations.query import WriteSegmentBuilder as SyncWriteSegmentBuilder
from haystack import Document, default_from_dict, default_to_dict
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.errors import FilterError
from haystack.utils import Secret

from haystack_integrations.common.aerospike._validation import _validate_top_k

from ._converters import _chunks, _decode, _prepare_documents, _query_vector
from ._filters import _compile_filters, _CompiledFilter

_ClusterDefinitionT = TypeVar("_ClusterDefinitionT", ClusterDefinition, SyncClusterDefinition)
_QueryT = TypeVar("_QueryT", QueryBuilder, SyncQueryBuilder)
_WriteT = TypeVar("_WriteT", WriteSegmentBuilder, SyncWriteSegmentBuilder)

# Do not replay even idempotent mutations after an uncertain outcome.
_STORE_BEHAVIOR = Behavior.DEFAULT.derive_with_changes("haystack-document-store", writes=Settings(max_retries=0))


def _write_chain(
    builder: _WriteT, entries: list[tuple[str, dict[str, Any]]], dataset: DataSet, policy: DuplicatePolicy
) -> _WriteT:
    builder.put(entries[0][1]).never_expire()
    for document_id, bins in entries[1:]:
        if policy is DuplicatePolicy.OVERWRITE:
            builder = builder.replace(dataset.id(document_id))
        else:
            builder = builder.insert(dataset.id(document_id))
        builder.put(bins).never_expire()
    return builder


def _check_batch(rows: list[RecordResult], expected: int, *, policy: DuplicatePolicy | None = None) -> int:
    successes = 0
    duplicates: list[tuple[RecordResult, Exception]] = []
    failures: list[tuple[RecordResult, Exception]] = []
    for row in rows:
        if row.is_ok:
            successes += 1
            continue
        try:
            row.or_raise()
        except RecordExistsError as exc:
            if policy is not DuplicatePolicy.SKIP:
                duplicates.append((row, exc))
        except RecordNotFoundError as exc:
            if policy is not None:
                failures.append((row, exc))
        except Exception as exc:
            failures.append((row, exc))
    if len(rows) != expected:
        msg = f"Aerospike batch returned {len(rows)} outcomes for {expected} keys; completion may be partial."
        raise DocumentStoreError(msg)
    errors = failures + duplicates
    if errors:
        details = "; ".join(f"{row.key!r}: {exc} (in_doubt={row.in_doubt})" for row, exc in errors)
        msg = f"Aerospike batch partially completed ({successes}/{expected} succeeded): {details}"
        error_type = DocumentStoreError if failures else DuplicateDocumentError
        raise error_type(msg) from errors[0][1]
    return successes


def _check_capabilities(cluster: SyncCluster | Cluster | None) -> None:
    if cluster is None:
        msg = "Aerospike cluster is unavailable."
        raise DocumentStoreError(msg)
    if not cluster.supports_vector():
        msg = "Aerospike cluster does not report native VECTOR support on every connected node."
        raise DocumentStoreError(msg)
    if not cluster.supports_query_operations():
        msg = "Aerospike cluster does not report query operation projection support on every connected node."
        raise DocumentStoreError(msg)
    if not cluster.supports_query_top_k():
        msg = "Aerospike cluster does not report native Top-K support on every connected node."
        raise DocumentStoreError(msg)


def _filter_query(builder: _QueryT, compiled: _CompiledFilter) -> _QueryT:
    if not compiled.can_error:
        builder.where(compiled.match)
        builder.bins(["schema_version", "document"])
        return builder
    # Error-only rows carry a flag, not the full Document. No matching decision
    # is made from downloaded data, and no extra scan is needed without LIMIT.
    # UNKNOWN omits the payload when evaluation failures are ignored; NIL conflicts with the MAP branch type.
    builder.where(Exp.or_([compiled.match, compiled.error]))
    builder.bin("schema_version").get()
    builder.bin("document").select_from(
        Exp.cond([Exp.not_(compiled.error), Exp.map_bin("document"), Exp.unknown()]), ignore_eval_failure=True
    )
    builder.bin("filter_error").select_from(compiled.error)
    return builder


def _rank_query(builder: _QueryT, compiled: _CompiledFilter, vector: Vector, top_k: int) -> _QueryT:
    builder.where(Exp.and_([compiled.match, Exp.bin_exists("embedding")]))
    builder.bin("schema_version").get()
    builder.bin("document").get()
    builder.bin("similarity").select_from(
        Exp.vector_distance(VectorDistanceMetric.COSINE_SIMILARITY, vector, Exp.vector_bin("embedding"))
    )
    builder.order_by("similarity", BinDataType.DOUBLE, Order.DESC)
    builder.top_k(top_k)
    return builder


def _read_document(row: RecordResult, *, ranked: bool = False) -> Document:
    bins = row.record_or_raise().bins
    if bins.get("filter_error"):
        msg = "A stored value cannot be compared using this Haystack ordering filter."
        raise FilterError(msg)
    document = _decode(bins)
    if ranked:
        score = bins.get("similarity")
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            msg = "Aerospike did not project a finite cosine similarity."
            raise DocumentStoreError(msg)
        document = replace(document, score=score)
    return document


class AerospikeDocumentStore:
    """
    Store independent Documents and retrieve them using server-side filters and cosine Top-K.

    Requires a server with native VECTOR, distance expressions, query operation
    projection, native Top-K, and durable deletion. Tested with Aerospike Server
    Enterprise 8.2.1.0 and `aerospike-sdk` 1.1.0. Community Edition is not
    supported. Missing capabilities raise errors rather than selecting a fallback.

    Writes atomically replace or create individual records and explicitly never
    expire. Batches are bounded, nontransactional, and may partially complete.
    Deletes require durable-delete support to prevent cold-start resurrection.
    The namespace's actual record-size/depth limits are enforced by the backend;
    an oversized record raises DocumentStoreError, never truncates or splits.

    Filtering/counting scan the exclusive set; vector retrieval is exhaustive
    O(ND) server-side cosine ranking, not ANN. The SDK checks the connected nodes'
    vector, query projection and Top-K capabilities at warm-up and before ranking.
    No indexes or automatic schema migrations are created. Enumeration has no ordering
    guarantee; Top-K ties follow server digest ordering. Queries do not promise
    a multi-query snapshot.

    Payloads preserve every Document field, with JSON metadata, finite numbers,
    and signed 64-bit integers. Date filter objects support fixed-offset
    tzinfo; named/DST-sensitive tzinfo objects are rejected.
    Each store owns separate lazy sync/async connections. An asynchronous
    connection must only be used and closed on its owning event loop. Do not
    invoke the synchronous SDK path on a running event-loop thread. Retrievers
    share the store's lifetime; close sync and async resources separately.
    This per-record contract does not require SC/MRT or promise batch atomicity.
    """

    def __init__(
        self,
        *,
        namespace: str,
        set_name: str,
        embedding_dimension: int,
        host: str = "localhost",
        port: int = 3000,
        username: Secret | None = Secret.from_env_var("AEROSPIKE_AUTH_USER", strict=False),
        password: Secret | None = Secret.from_env_var("AEROSPIKE_AUTH_PASSWORD", strict=False),
        use_services_alternate: bool = False,
        tls_name: str | None = None,
        tls_ca_file: str | None = None,
        tls_client_cert_file: str | None = None,
        tls_client_key_file: str | None = None,
    ) -> None:
        """
        Configure a store without connecting or resolving credentials.

        :param namespace: Existing Aerospike namespace containing this store.
        :param set_name: Nonempty set reserved exclusively for this logical store.
        :param embedding_dimension: Positive number of dimensions in searchable dense embeddings.
            Use the same dimension for every writer/retriever sharing the exclusive set.
        :param host: Nonempty seed hostname or IP address; defaults to `localhost`.
        :param port: Seed service port in the range 1 through 65535; defaults to 3000.
        :param username: Native authentication username. By default, resolves from
            `AEROSPIKE_AUTH_USER` at warm-up. Both credentials absent disables authentication.
        :param password: Native authentication password. By default, resolves from
            `AEROSPIKE_AUTH_PASSWORD` at warm-up. Both credentials must be present and nonempty
            when authentication is enabled. Use environment-backed Secrets for serialization.
        :param use_services_alternate: Discover nodes through alternate service addresses.
            Overrides the SDK's `AEROSPIKE_USE_SERVICES_ALTERNATE` environment default.
        :param tls_name: Server certificate identity/SNI name. Enables verified TLS for all connections;
            `None` disables TLS. Must match the server certificate and configured TLS name.
        :param tls_ca_file: PEM CA file for server verification. Requires `tls_name`; `None` uses the
            native client's bundled public roots, not the OS trust store.
            Files are loaded by the SDK at warm-up, not during construction.
        :param tls_client_cert_file: PEM client certificate for mutual TLS. Requires `tls_name` and
            `tls_client_key_file`. This configures transport authentication, not native/PKI database authorization.
        :param tls_client_key_file: Unencrypted PKCS#8 PEM client key file; requires `tls_client_cert_file`.
            This integration does not expose key passwords. Only paths, never key contents, are serialized.
        :raises TypeError: Configuration values have incorrect types, including plaintext credentials.
        :raises ValueError: A name/path is empty, the port/dimension is invalid, or TLS options are incomplete.
        """
        for name, value in (("namespace", namespace), ("set_name", set_name), ("host", host)):
            if not isinstance(value, str):
                msg = f"{name} must be a string."
                raise TypeError(msg)
            if not value.strip():
                msg = f"{name} must not be empty."
                raise ValueError(msg)
        for name, number in (("embedding_dimension", embedding_dimension), ("port", port)):
            if isinstance(number, bool) or not isinstance(number, int):
                msg = f"{name} must be an integer."
                raise TypeError(msg)
        if embedding_dimension < 1:
            msg = "embedding_dimension must be positive."
            raise ValueError(msg)
        max_port = 65535
        if not 1 <= port <= max_port:
            msg = "port must be between 1 and 65535."
            raise ValueError(msg)
        for credential in (username, password):
            if credential is not None and not isinstance(credential, Secret):
                msg = "Credentials must be Secret instances or None."
                raise TypeError(msg)
        if not isinstance(use_services_alternate, bool):
            msg = "use_services_alternate must be a boolean."
            raise TypeError(msg)
        for name, tls_value in (
            ("tls_name", tls_name),
            ("tls_ca_file", tls_ca_file),
            ("tls_client_cert_file", tls_client_cert_file),
            ("tls_client_key_file", tls_client_key_file),
        ):
            if tls_value is not None:
                if not isinstance(tls_value, str):
                    msg = f"{name} must be a string or None."
                    raise TypeError(msg)
                if not tls_value.strip():
                    msg = f"{name} must not be empty."
                    raise ValueError(msg)
        if tls_name is None and any(
            value is not None for value in (tls_ca_file, tls_client_cert_file, tls_client_key_file)
        ):
            msg = "TLS file options require tls_name."
            raise ValueError(msg)
        if (tls_client_cert_file is None) != (tls_client_key_file is None):
            msg = "Mutual TLS requires both tls_client_cert_file and tls_client_key_file."
            raise ValueError(msg)

        self.namespace = namespace
        self.set_name = set_name
        self.embedding_dimension = embedding_dimension
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.use_services_alternate = use_services_alternate
        self.tls_name = tls_name
        self.tls_ca_file = tls_ca_file
        self.tls_client_cert_file = tls_client_cert_file
        self.tls_client_key_file = tls_client_key_file
        self._cluster: SyncCluster | None = None
        self._session: SyncSession | None = None
        self._cluster_async: Cluster | None = None
        self._session_async: Session | None = None
        self._lock = Lock()
        self._lock_async: asyncio.Lock | None = None
        self._async_loop: asyncio.AbstractEventLoop | None = None

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize configuration without connection state or resolved credentials.

        :returns: Store type and constructor parameters.
        """
        return default_to_dict(
            self,
            namespace=self.namespace,
            set_name=self.set_name,
            embedding_dimension=self.embedding_dimension,
            host=self.host,
            port=self.port,
            username=self.username,
            password=self.password,
            use_services_alternate=self.use_services_alternate,
            tls_name=self.tls_name,
            tls_ca_file=self.tls_ca_file,
            tls_client_cert_file=self.tls_client_cert_file,
            tls_client_key_file=self.tls_client_key_file,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AerospikeDocumentStore":
        """
        Deserialize configuration without opening connections.

        :param data: Serialized store type and constructor parameters.
        :returns: An unconnected store.
        """
        return default_from_dict(cls, data)

    def _configure_connection(self, definition: _ClusterDefinitionT) -> _ClusterDefinitionT:
        username = self.username.resolve_value() if self.username is not None else None
        password = self.password.resolve_value() if self.password is not None else None
        if username is not None or password is not None:
            if not username or not password:
                msg = "Native authentication requires both a nonempty username and password."
                raise ValueError(msg)
            definition.with_native_credentials(user_name=username, password=password)
        definition.using_services_alternate(enabled=self.use_services_alternate)
        if self.tls_name is not None:
            definition.with_tls_config(
                tls_name=self.tls_name,
                ca_file=self.tls_ca_file,
                client_cert_file=self.tls_client_cert_file,
                client_key_file=self.tls_client_key_file,
            )
        # SDK defaults otherwise enable implicit multi-record transactions on SC namespaces.
        definition.with_system_settings(
            settings=SystemSettings(transactions=TransactionSettings(implicit_batch_write_transactions=False))
        )
        return definition

    def warm_up(self) -> None:
        """
        Idempotently connect the native synchronous client and create its session.

        Must not be called on a running event-loop thread; use `warm_up_async` there.

        :raises ValueError: Only one credential is present or either credential is empty.
        :raises DocumentStoreError: Connection or session creation fails or the cluster lacks required capabilities.
        """
        with self._lock:
            if self._cluster is not None:
                return
            definition = self._configure_connection(SyncClusterDefinition(hostname=self.host, port=self.port))
            try:
                cluster = definition.connect()
                try:
                    _check_capabilities(cluster)
                    session = cluster.create_session(_STORE_BEHAVIOR)
                except BaseException:
                    with suppress(Exception):
                        cluster.close()
                    raise
            except DocumentStoreError:
                raise
            except Exception as exc:
                msg = "Failed to initialize the synchronous Aerospike connection."
                raise DocumentStoreError(msg) from exc
            self._cluster, self._session = cluster, session

    def _get_async_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._async_loop is not None and self._async_loop is not loop:
            if self._cluster_async is not None or self._async_loop.is_running():
                msg = "Use and close the asynchronous Aerospike connection on its owning event loop."
                raise DocumentStoreError(msg)
            self._lock_async = None
        if self._lock_async is None:
            self._async_loop = loop
            self._lock_async = asyncio.Lock()
        return self._lock_async

    async def warm_up_async(self) -> None:
        """
        Idempotently connect the native asynchronous client on the current event loop.

        :raises ValueError: Only one credential is present or either credential is empty.
        :raises DocumentStoreError: Connection or session creation fails, the cluster lacks required capabilities,
            or an open client belongs to another loop.
        """
        async with self._get_async_lock():
            if self._cluster_async is not None:
                return
            definition = self._configure_connection(ClusterDefinition(hostname=self.host, port=self.port))
            try:
                cluster = await definition.connect()
                try:
                    _check_capabilities(cluster)
                    session = cluster.create_session(_STORE_BEHAVIOR)
                except BaseException:
                    with suppress(Exception):
                        await cluster.close()
                    raise
            except DocumentStoreError:
                raise
            except Exception as exc:
                msg = "Failed to initialize the asynchronous Aerospike connection."
                raise DocumentStoreError(msg) from exc
            self._cluster_async, self._session_async = cluster, session

    def close(self) -> None:
        """
        Idempotently close only synchronous resources, allowing later warm-up.

        :raises DocumentStoreError: Closing fails; resources are retained for a retry.
        """
        with self._lock:
            if self._cluster is not None:
                try:
                    self._cluster.close()
                except Exception as exc:
                    msg = "Failed to close the synchronous Aerospike connection."
                    raise DocumentStoreError(msg) from exc
                self._cluster, self._session = None, None

    async def close_async(self) -> None:
        """
        Idempotently close only asynchronous resources, allowing later warm-up.

        :raises DocumentStoreError: The connection belongs to another loop or closing fails.
            Resources are retained after a close failure for a retry on the owning loop.
        """
        async with self._get_async_lock():
            if self._cluster_async is not None:
                try:
                    await self._cluster_async.close()
                except Exception as exc:
                    msg = "Failed to close the asynchronous Aerospike connection."
                    raise DocumentStoreError(msg) from exc
                self._cluster_async, self._session_async = None, None

    def count_documents(self) -> int:
        """
        Count observed records with a header-only set scan, not approximate statistics.

        :returns: Number of live records observed in the exclusive set, without a snapshot guarantee.
        :raises DocumentStoreError: The backend query fails.
        """
        session = self._sync_session()
        try:
            with (
                session.query(DataSet.of(self.namespace, self.set_name))
                .with_no_bins()
                .execute(on_error=ErrorStrategy.IN_STREAM) as stream
            ):
                count = 0
                for row in stream:
                    row.or_raise()
                    count += 1
                return count
        except Exception as exc:
            msg = "Aerospike header-only count failed."
            raise DocumentStoreError(msg) from exc

    async def count_documents_async(self) -> int:
        """
        Count observed records with a native async header-only set scan.

        :returns: Number of live records observed in the exclusive set, without a snapshot guarantee.
        :raises DocumentStoreError: The backend query fails.
        """
        session = await self._async_session()
        try:
            async with (
                await session.query(DataSet.of(self.namespace, self.set_name))
                .with_no_bins()
                .execute(on_error=ErrorStrategy.IN_STREAM) as stream
            ):
                count = 0
                async for row in stream:
                    row.or_raise()
                    count += 1
                return count
        except Exception as exc:
            msg = "Aerospike header-only count failed."
            raise DocumentStoreError(msg) from exc

    def filter_documents(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """
        Return full Documents selected by a compiled server-side predicate.

        :param filters: Haystack filter dictionary, or None/empty dictionary for all Documents.
            Predicates run on the server. Date constants can be ISO strings or datetimes
            with fixed-offset/UTC tzinfo; named/DST-sensitive tzinfo objects are rejected.
        :returns: Matching Documents, without an enumeration ordering guarantee.
        :raises FilterError: Filters are malformed or a visited ordering comparison is invalid.
        :raises DocumentStoreError: A query or record decoding fails.
        """
        compiled = _compile_filters(filters)
        session = self._sync_session()
        try:
            query = _filter_query(session.query(DataSet.of(self.namespace, self.set_name)), compiled)
            with query.execute(on_error=ErrorStrategy.IN_STREAM) as stream:
                return [_read_document(row) for row in stream]
        except (FilterError, DocumentStoreError):
            raise
        except Exception as exc:
            msg = "Aerospike filter query failed."
            raise DocumentStoreError(msg) from exc

    async def filter_documents_async(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """
        Return full Documents using a native async server-side predicate query.

        :param filters: Haystack filter dictionary, or None/empty dictionary for all Documents.
            Predicates run on the server. Date constants can be ISO strings or datetimes
            with fixed-offset/UTC tzinfo; named/DST-sensitive tzinfo objects are rejected.
        :returns: Matching Documents, without an enumeration ordering guarantee.
        :raises FilterError: Filters are malformed or a visited ordering comparison is invalid.
        :raises DocumentStoreError: A query or record decoding fails.
        """
        compiled = _compile_filters(filters)
        session = await self._async_session()
        try:
            query = _filter_query(session.query(DataSet.of(self.namespace, self.set_name)), compiled)
            async with await query.execute(on_error=ErrorStrategy.IN_STREAM) as stream:
                return [_read_document(row) async for row in stream]
        except (FilterError, DocumentStoreError):
            raise
        except Exception as exc:
            msg = "Aerospike filter query failed."
            raise DocumentStoreError(msg) from exc

    def write_documents(self, documents: list[Document], policy: DuplicatePolicy = DuplicatePolicy.NONE) -> int:
        """
        Write independent records in native heterogeneous batches of at most 100 distinct IDs.

        Requests also target approximately 4 MiB; a larger single record is sent
        alone, with the server's namespace limit authoritative. All outcomes in
        each submitted batch are inspected. Failures may leave earlier batches
        and successful records in the failing batch committed, including when
        other IDs are duplicates. No whole-call rollback or automatic retry.

        :param documents: Documents with JSON-compatible payloads and finite embeddings of the configured dimension.
        :param policy: NONE maps to FAIL. FAIL/SKIP use atomic create-only operations;
            OVERWRITE replaces the entire record, removing obsolete bins. Repeated input IDs:
            FAIL rejects before I/O, SKIP uses the first candidate, OVERWRITE uses the last.
        :returns: Successfully inserted count for FAIL/SKIP; original input count for OVERWRITE.
        :raises ValueError: Input Documents, policy, payload values, or embeddings are invalid.
        :raises DuplicateDocumentError: FAIL encounters an existing or repeated input ID.
        :raises DocumentStoreError: Backend failures, including oversize records; completion may be partial/in doubt.
        """
        entries, policy = _prepare_documents(documents, policy, self.embedding_dimension)
        if not entries:
            return 0
        session = self._sync_session()
        dataset = DataSet.of(self.namespace, self.set_name)
        count = 0
        for chunk in _chunks(entries):
            try:
                first_key = dataset.id(chunk[0][0])
                builder = (
                    session.replace(first_key) if policy is DuplicatePolicy.OVERWRITE else session.insert(first_key)
                )
                builder = _write_chain(builder, chunk, dataset, policy)
                with builder.execute(on_error=ErrorStrategy.IN_STREAM) as stream:
                    rows = list(stream)
                count += _check_batch(rows, len(chunk), policy=policy)
            except DocumentStoreError:
                raise
            except Exception as exc:
                msg = (
                    f"Aerospike write failed for IDs {[key for key, _ in chunk]!r}; completion may be partial/in doubt."
                )
                raise DocumentStoreError(msg) from exc
        return len(documents) if policy is DuplicatePolicy.OVERWRITE else count

    async def write_documents_async(
        self, documents: list[Document], policy: DuplicatePolicy = DuplicatePolicy.NONE
    ) -> int:
        """
        Write independent records through native async heterogeneous batches.

        Uses the same bounds and nontransactional partial-completion contract as
        `write_documents`; never retries an entire partially completed batch.

        :param documents: Documents with JSON-compatible payloads and finite embeddings of the configured dimension.
        :param policy: NONE maps to FAIL; FAIL/SKIP atomically create only, OVERWRITE fully replaces.
            Repeated IDs reject before I/O for FAIL, use first candidate for SKIP, and last for OVERWRITE.
        :returns: Successfully inserted count for FAIL/SKIP; original input count for OVERWRITE.
        :raises ValueError: Input Documents, policy, payload values, or embeddings are invalid.
        :raises DuplicateDocumentError: FAIL encounters an existing or repeated input ID.
        :raises DocumentStoreError: Backend failures, including oversize records; completion may be partial/in doubt.
        """
        entries, policy = _prepare_documents(documents, policy, self.embedding_dimension)
        if not entries:
            return 0
        session = await self._async_session()
        dataset = DataSet.of(self.namespace, self.set_name)
        count = 0
        for chunk in _chunks(entries):
            try:
                first_key = dataset.id(chunk[0][0])
                builder = (
                    session.replace(first_key) if policy is DuplicatePolicy.OVERWRITE else session.insert(first_key)
                )
                builder = _write_chain(builder, chunk, dataset, policy)
                async with await builder.execute(on_error=ErrorStrategy.IN_STREAM) as stream:
                    rows = [row async for row in stream]
                count += _check_batch(rows, len(chunk), policy=policy)
            except DocumentStoreError:
                raise
            except Exception as exc:
                msg = (
                    f"Aerospike write failed for IDs {[key for key, _ in chunk]!r}; completion may be partial/in doubt."
                )
                raise DocumentStoreError(msg) from exc
        return len(documents) if policy is DuplicatePolicy.OVERWRITE else count

    def delete_documents(self, document_ids: list[str]) -> None:
        """
        Durably delete explicit IDs in bounded native batches; missing IDs are harmless.

        :param document_ids: String IDs to delete. Repeated IDs are coalesced before batching.
        :returns: None. Successful deletions are not rolled back if another record fails.
        :raises ValueError: IDs are not a list of strings.
        :raises DocumentStoreError: Backend failures, including unavailable durable-delete support;
            deletion may partially complete or be in doubt.
        """
        entries = self._delete_entries(document_ids)
        if not entries:
            return
        session = self._sync_session()
        dataset = DataSet.of(self.namespace, self.set_name)
        for chunk in _chunks(entries):
            try:
                with (
                    session.delete([dataset.id(key) for key, _ in chunk])
                    .with_durable_delete()
                    .execute(on_error=ErrorStrategy.IN_STREAM) as stream
                ):
                    rows = list(stream)
                _check_batch(rows, len(chunk))
            except DocumentStoreError:
                raise
            except Exception as exc:
                msg = (
                    f"Aerospike delete failed (IDs {[key for key, _ in chunk]!r}); completion may be partial/in doubt."
                )
                raise DocumentStoreError(msg) from exc

    async def delete_documents_async(self, document_ids: list[str]) -> None:
        """
        Durably delete explicit IDs in bounded native async batches; missing IDs are harmless.

        :param document_ids: String IDs to delete. Repeated IDs are coalesced before batching.
        :returns: None. Successful deletions are not rolled back if another record fails.
        :raises ValueError: IDs are not a list of strings.
        :raises DocumentStoreError: Backend failures, including unavailable durable-delete support;
            deletion may partially complete or be in doubt.
        """
        entries = self._delete_entries(document_ids)
        if not entries:
            return
        session = await self._async_session()
        dataset = DataSet.of(self.namespace, self.set_name)
        for chunk in _chunks(entries):
            try:
                async with (
                    await session.delete([dataset.id(key) for key, _ in chunk])
                    .with_durable_delete()
                    .execute(on_error=ErrorStrategy.IN_STREAM) as stream
                ):
                    rows = [row async for row in stream]
                _check_batch(rows, len(chunk))
            except DocumentStoreError:
                raise
            except Exception as exc:
                msg = (
                    f"Aerospike delete failed (IDs {[key for key, _ in chunk]!r}); completion may be partial/in doubt."
                )
                raise DocumentStoreError(msg) from exc

    def _embedding_retrieval(
        self, query_embedding: list[float], *, filters: dict[str, Any] | None = None, top_k: int = 10
    ) -> list[Document]:
        _validate_top_k(top_k)
        vector = _query_vector(query_embedding, self.embedding_dimension)
        compiled = _compile_filters(filters)
        session = self._sync_session()
        dataset = DataSet.of(self.namespace, self.set_name)
        try:
            _check_capabilities(self._cluster)
            if compiled.can_error:
                # An error flag in the Top-K projection cannot see errors on
                # records excluded by LIMIT (or without embeddings).
                probe = session.query(dataset)
                probe.where(compiled.error)
                probe.with_no_bins().limit(1)
                with probe.execute(on_error=ErrorStrategy.IN_STREAM) as stream:
                    for row in stream:
                        row.or_raise()
                        msg = "A stored value cannot be compared using this Haystack ordering filter."
                        raise FilterError(msg)
            with _rank_query(session.query(dataset), compiled, vector, top_k).execute(
                on_error=ErrorStrategy.IN_STREAM
            ) as stream:
                return [_read_document(row, ranked=True) for row in stream]
        except (FilterError, DocumentStoreError):
            raise
        except Exception as exc:
            msg = "Aerospike cosine Top-K query failed."
            raise DocumentStoreError(msg) from exc

    async def _embedding_retrieval_async(
        self, query_embedding: list[float], *, filters: dict[str, Any] | None = None, top_k: int = 10
    ) -> list[Document]:
        _validate_top_k(top_k)
        vector = _query_vector(query_embedding, self.embedding_dimension)
        compiled = _compile_filters(filters)
        session = await self._async_session()
        dataset = DataSet.of(self.namespace, self.set_name)
        try:
            _check_capabilities(self._cluster_async)
            if compiled.can_error:
                probe = session.query(dataset)
                probe.where(compiled.error)
                probe.with_no_bins().limit(1)
                async with await probe.execute(on_error=ErrorStrategy.IN_STREAM) as stream:
                    async for row in stream:
                        row.or_raise()
                        msg = "A stored value cannot be compared using this Haystack ordering filter."
                        raise FilterError(msg)
            async with await _rank_query(session.query(dataset), compiled, vector, top_k).execute(
                on_error=ErrorStrategy.IN_STREAM
            ) as stream:
                return [_read_document(row, ranked=True) async for row in stream]
        except (FilterError, DocumentStoreError):
            raise
        except Exception as exc:
            msg = "Aerospike cosine Top-K query failed."
            raise DocumentStoreError(msg) from exc

    def _sync_session(self) -> SyncSession:
        self.warm_up()
        if self._session is None:
            msg = "Aerospike synchronous session is unavailable."
            raise DocumentStoreError(msg)
        return self._session

    async def _async_session(self) -> Session:
        await self.warm_up_async()
        if self._session_async is None:
            msg = "Aerospike asynchronous session is unavailable."
            raise DocumentStoreError(msg)
        return self._session_async

    @staticmethod
    def _delete_entries(document_ids: list[str]) -> list[tuple[str, dict[str, Any]]]:
        if not isinstance(document_ids, list) or any(not isinstance(key, str) for key in document_ids):
            msg = "document_ids must be a list of strings."
            raise ValueError(msg)
        return [(key, {}) for key in dict.fromkeys(document_ids)]
