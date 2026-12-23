# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import math
import random
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime
from inspect import iscoroutinefunction
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from aerospike_sdk import (
    AerospikeError,
    BinDataType,
    DataSet,
    ErrorStrategy,
    Exp,
    Order,
    RecordResult,
    RecordTooBigError,
    ResultCode,
    VectorElementType,
)
from aerospike_sdk import TimeoutError as AerospikeTimeoutError
from aerospike_sdk import query_shared as sdk_query
from aerospike_sdk.aio.operations.query import QueryBuilder
from aerospike_sdk.sync.operations.query import QueryBuilder as SyncQueryBuilder
from haystack import Document
from haystack.dataclasses import ByteStream, SparseEmbedding
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy
from haystack.errors import FilterError
from haystack.testing.document_store import DocumentStoreBaseTests
from haystack.utils import Secret

from haystack_integrations.document_stores.aerospike import AerospikeDocumentStore
from haystack_integrations.document_stores.aerospike import document_store as store_module
from haystack_integrations.document_stores.aerospike._converters import (
    _chunks,
    _date_descriptor,
    _decode,
    _encode,
    _query_vector,
)
from haystack_integrations.document_stores.aerospike.document_store import _check_batch, _write_chain

from . import conftest as fixtures


@pytest.mark.integration
class TestLiveDocumentStore(DocumentStoreBaseTests):
    @pytest.fixture
    def document_store(self, live_store_factory):
        return live_store_factory(dimension=768)

    @staticmethod
    def assert_documents_are_equal(received, expected):
        # Enumeration order is unspecified, as in pgvector; retain every field.
        assert sorted(received, key=lambda doc: doc.id) == sorted(expected, key=lambda doc: doc.id)

    def test_write_documents(self, document_store):
        doc = Document(content="default policy")
        assert document_store.write_documents([doc]) == 1
        with pytest.raises(DuplicateDocumentError):
            document_store.write_documents([doc])
        self.assert_documents_are_equal(document_store.filter_documents(), [doc])


@pytest.mark.integration
def test_live_lossless_payload_overwrite_and_reopen(live_store_factory):
    store = live_store_factory(dimension=768)
    rng = random.Random(42)  # noqa: S311 - deterministic, non-security test data
    doc = Document(
        id="full",
        content="Unicode 雪 " * 100,
        blob=ByteStream(data=b"\x00\xff", meta={"origin": "local"}, mime_type="application/octet-stream"),
        meta={"date": "2025-02-03T02:00:00+02:00", "nested": {"items": [None, True, 2**53 + 1, 1.25]}},
        score=0.123,
        embedding=[rng.random() for _ in range(768)],
        sparse_embedding=SparseEmbedding(indices=[1, 7], values=[0.1, 0.7]),
        multivector_embedding=[[0.1, 0.2], [0.3, 0.4]],
    )
    assert store.write_documents([doc]) == 1
    raw = store._sync_session().get(DataSet.of(store.namespace, store.set_name).id(doc.id))
    assert raw.bins["embedding"].element_type == VectorElementType.FLOAT64
    assert raw.bins["embedding"].value == pytest.approx([value / math.hypot(*doc.embedding) for value in doc.embedding])
    assert raw.bins["document"]["embedding"] == doc.embedding
    assert raw.ttl is None
    assert store.filter_documents() == [doc]
    store.close()
    assert store.filter_documents() == [doc]
    sparse = Document(id=doc.id, content="replacement")
    assert store.write_documents([sparse], policy=DuplicatePolicy.OVERWRITE) == 1
    raw = store._sync_session().get(DataSet.of(store.namespace, store.set_name).id(doc.id))
    assert "embedding" not in raw.bins
    assert raw.bins["date_fields"] == {}
    assert not any("nested" in key for key in raw.bins["field_types"])
    assert raw.ttl is None
    assert store.filter_documents() == [sparse]
    store.delete_documents([sparse.id])
    assert store.filter_documents() == []
    stats = store._sync_session().info().info_on_all_nodes(f"sets/{store.namespace}/{store.set_name}")
    assert all("tombstones=1:" in result for node in stats.values() for result in node.values())


@pytest.mark.integration
@pytest.mark.parametrize("policy", [DuplicatePolicy.FAIL, DuplicatePolicy.SKIP, DuplicatePolicy.OVERWRITE])
def test_live_concurrent_atomic_duplicate_writes(live_store, policy):
    live_store.warm_up()

    def write(index):
        try:
            return live_store.write_documents([Document(id="same", content=str(index))], policy=policy)
        except DuplicateDocumentError:
            return "duplicate"

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(write, range(24)))
    assert live_store.count_documents() == 1
    stored = live_store.filter_documents()
    assert stored[0].content in [str(i) for i in range(24)]
    if policy is DuplicatePolicy.FAIL:
        assert results.count(1) == 1
        assert results.count("duplicate") == 23
    elif policy is DuplicatePolicy.SKIP:
        assert sum(results) == 1
    else:
        assert results == [1] * 24


@pytest.mark.integration
@pytest.mark.parametrize("policy", [DuplicatePolicy.FAIL, DuplicatePolicy.SKIP, DuplicatePolicy.OVERWRITE])
def test_live_chunking_repeated_ids_and_partial_completion(live_store, policy):
    docs = [Document(id=str(i), content=f"original {i}") for i in range(205)]
    repeated = [*docs, Document(id="0", content="last")]
    if policy is DuplicatePolicy.FAIL:
        with pytest.raises(DuplicateDocumentError, match="Repeated"):
            live_store.write_documents(repeated, policy=policy)
        assert live_store.count_documents() == 0
    else:
        assert live_store.write_documents(repeated, policy=policy) == (
            206 if policy is DuplicatePolicy.OVERWRITE else 205
        )
        stored = {doc.id: doc for doc in live_store.filter_documents()}
        assert len(stored) == 205
        assert stored["0"].content == ("last" if policy is DuplicatePolicy.OVERWRITE else "original 0")
        live_store.delete_documents([doc.id for doc in docs] + ["missing", "0"])
        assert live_store.count_documents() == 0
    assert live_store.write_documents([docs[0]]) == 1
    if policy is DuplicatePolicy.FAIL:
        with pytest.raises(DuplicateDocumentError, match="partially completed"):
            live_store.write_documents(docs, policy=policy)
        # No rollback promise: the first native batch committed the other 99.
        assert {doc.id for doc in live_store.filter_documents()} == {str(i) for i in range(100)}
    else:
        assert live_store.write_documents(docs, policy=policy) == (205 if policy is DuplicatePolicy.OVERWRITE else 204)
        assert live_store.count_documents() == 205


@pytest.mark.integration
def test_live_record_size_limit_and_partial_failure_preserves_previous(live_store):
    info = (
        live_store._sync_session().info().info_on_all_nodes(f"get-config:context=namespace;id={live_store.namespace}")
    )
    config = next(iter(next(iter(info.values())).values()))
    limit = int(dict(part.split("=", 1) for part in config.split(";") if "=" in part)["max-record-size"])
    original = Document(id="size", content="original", meta={"preserve": True}, embedding=[0.123456789012345, 1.0, 0.0])
    live_store.write_documents([original])
    # Binary-search the actual encoded boundary; shadows/native overhead count.
    low, high = 0, limit
    while low + 1 < high:
        middle = (low + high) // 2
        candidate = Document(id="boundary", content="x" * middle)
        try:
            live_store.write_documents([candidate], policy=DuplicatePolicy.OVERWRITE)
        except DocumentStoreError as exc:
            assert isinstance(exc.__cause__, RecordTooBigError)
            high = middle
        else:
            low = middle
    assert low > limit - 4096
    assert next(doc for doc in live_store.filter_documents() if doc.id == "boundary").content == "x" * low
    oversized = Document(id="size", content="x" * limit)
    with pytest.raises(DocumentStoreError) as error:
        live_store.write_documents(
            [Document(id="partial", content="committed"), oversized], policy=DuplicatePolicy.OVERWRITE
        )
    assert isinstance(error.value.__cause__, RecordTooBigError)
    state = {doc.id: doc for doc in live_store.filter_documents()}
    assert state["size"] == original
    assert state["partial"].content == "committed"
    assert state["boundary"].content == "x" * low


@pytest.mark.integration
def test_live_invalid_mixed_input_is_validated_before_io(live_store):
    for docs in [[Document(id="valid"), "invalid"], [Document(id="valid"), Document(embedding=[1.0])]]:
        with pytest.raises(ValueError):
            live_store.write_documents(docs)
        assert live_store.count_documents() == 0
    assert live_store.write_documents([]) == 0


@pytest.mark.integration
@pytest.mark.parametrize("policy", [DuplicatePolicy.FAIL, DuplicatePolicy.OVERWRITE])
def test_live_lost_write_acknowledgement_reports_partial_in_doubt(live_wire, policy):
    store, proxy = live_wire
    store.warm_up()
    proxy.drop_writes = True
    try:
        with pytest.raises(DocumentStoreError) as error:
            store.write_documents([Document(id="ack-lost", content="server committed")], policy=policy)
        assert error.value.__cause__ is not None
        assert "in_doubt=True" in str(error.value)
        assert proxy.write_requests == 1
    finally:
        proxy.drop_writes = False
    # A lost response must never be interpreted as rollback or safe replay.
    assert store.filter_documents() == [Document(id="ack-lost", content="server committed")]


@pytest.mark.integration
def test_live_nested_depth_roundtrip_or_server_rejection(live_store):
    previous = Document(id="depth", content="original")
    live_store.write_documents([previous])
    for depth in [16, 64, 128, 256]:
        nested = 1
        for _ in range(depth):
            nested = {"a": nested}
        candidate = Document(id="depth", meta={"nested": nested})
        try:
            live_store.write_documents([candidate], policy=DuplicatePolicy.OVERWRITE)
        except DocumentStoreError as error:
            # Enterprise 8.2.1.0 reports an over-depth CDT as SERVER_ERROR, not RECORD_TOO_BIG.
            assert isinstance(error.__cause__, AerospikeError)
            assert error.__cause__.result_code in (ResultCode.SERVER_ERROR, ResultCode.RECORD_TOO_BIG)
            assert "depth" in str(error) and "in_doubt=False" in str(error)
            assert live_store.filter_documents() == [previous]
            break
        else:
            assert live_store.filter_documents() == [candidate]
            previous = candidate


def test_constructor_and_serialization_are_lazy(document_store, connections):
    sync_definition, async_definition = connections
    with patch.object(Secret, "resolve_value", side_effect=RuntimeError("must stay lazy")):
        data = document_store.to_dict()
        restored = AerospikeDocumentStore.from_dict(data)
        assert restored.to_dict() == data
    sync_definition.assert_not_called()
    async_definition.assert_not_called()
    assert restored._cluster is restored._cluster_async is None
    assert restored._session is restored._session_async is None


def test_round_trip_all_configuration(monkeypatch, connections):
    monkeypatch.setenv("STORE_USER", "test-user")
    monkeypatch.setenv("STORE_PASSWORD", "test-password")
    store = AerospikeDocumentStore(
        namespace="custom",
        set_name="custom_set",
        embedding_dimension=512,
        host="seed.example",
        port=3010,
        username=Secret.from_env_var("STORE_USER"),
        password=Secret.from_env_var("STORE_PASSWORD"),
        use_services_alternate=True,
        tls_name="cluster.example",
        tls_ca_file="/certs/ca.pem",
        tls_client_cert_file="/certs/client.pem",
        tls_client_key_file="/certs/client-key.pem",
    )
    data = store.to_dict()
    original = deepcopy(data)
    restored = AerospikeDocumentStore.from_dict(data)
    assert data == original
    assert restored.to_dict() == original
    assert "test-password" not in repr(data)
    assert restored.username.resolve_value() == "test-user"
    assert restored.password.resolve_value() == "test-password"
    restored.warm_up()
    definition = connections[0].return_value
    connections[0].assert_called_once_with(hostname="seed.example", port=3010)
    definition.with_native_credentials.assert_called_once_with(user_name="test-user", password="test-password")
    definition.using_services_alternate.assert_called_once_with(enabled=True)


def test_credentials_can_be_explicitly_disabled(document_store, monkeypatch, connections):
    monkeypatch.setenv("AEROSPIKE_AUTH_USER", "ignored")
    monkeypatch.setenv("AEROSPIKE_AUTH_PASSWORD", "ignored")
    data = document_store.to_dict()
    data["init_parameters"].update(username=None, password=None)
    restored = AerospikeDocumentStore.from_dict(data)
    assert restored.username is restored.password is None
    restored.warm_up()
    connections[0].return_value.with_native_credentials.assert_not_called()


@pytest.mark.parametrize("integration", [True, False])
@pytest.mark.parametrize("credentials", [("ci-user", "ci-password"), ("", ""), (None, None)])
def test_credentials_fixture_preserves_only_live_credentials(monkeypatch, integration, credentials):
    for variable, value in zip(("AEROSPIKE_AUTH_USER", "AEROSPIKE_AUTH_PASSWORD"), credentials, strict=True):
        if value is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, value)
    request = SimpleNamespace(node=SimpleNamespace(get_closest_marker=lambda _name: integration or None))
    fixtures.clean_credentials.__wrapped__(monkeypatch, request)
    live_credentials = fixtures._live_credentials()
    assert [secret.resolve_value() if secret is not None else None for secret in live_credentials.values()] == (
        [value or None for value in credentials] if integration else [None, None]
    )


@pytest.mark.parametrize("credentials", [("ci-user", "ci-password"), ("", ""), (None, None)])
def test_live_connection_captures_credentials_before_function_fixtures(monkeypatch, credentials):
    for variable, value in zip(("AEROSPIKE_AUTH_USER", "AEROSPIKE_AUTH_PASSWORD"), credentials, strict=True):
        if value is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, value)
    with patch.object(fixtures.socket, "create_connection"), patch.object(fixtures, "AerospikeDocumentStore") as store:
        config = fixtures.live_connection.__wrapped__()
        assert config["username"] == store.call_args.kwargs["username"]
        assert config["password"] == store.call_args.kwargs["password"]
        assert [config[name].resolve_value() if config[name] else None for name in ("username", "password")] == [
            value or None for value in credentials
        ]
        store.return_value.warm_up.assert_called_once()
        store.return_value.close.assert_called_once()
        factory = fixtures.live_store_factory.__wrapped__(config)
        make = next(factory)
        make()
        assert store.call_args.kwargs["username"] == config["username"]
        assert store.call_args.kwargs["password"] == config["password"]
        with pytest.raises(StopIteration):
            next(factory)


@pytest.mark.parametrize(
    "failing_operations", [("filter_documents",), ("delete_documents",), ("close",), ("filter_documents", "close")]
)
def test_live_store_factory_completes_teardown_after_failure(failing_operations):
    first = Mock(spec=AerospikeDocumentStore)
    second = Mock(spec=AerospikeDocumentStore)
    first.filter_documents.return_value = [Document(id="first")]
    second.filter_documents.return_value = [Document(id="second")]
    failures = tuple(RuntimeError(operation) for operation in failing_operations)
    for operation, failure in zip(failing_operations, failures, strict=True):
        getattr(first, operation).side_effect = failure

    with patch.object(fixtures, "AerospikeDocumentStore", side_effect=[first, second]):
        factory = fixtures.live_store_factory.__wrapped__({})
        make = next(factory)
        make()
        make()
    with pytest.raises(ExceptionGroup, match="Failed to clean up Aerospike test stores") as error:
        next(factory)

    assert error.value.exceptions == failures
    first.close.assert_called_once_with()
    second.delete_documents.assert_called_once_with(["second"])
    second.close.assert_called_once_with()


@pytest.mark.parametrize("mutual", [True, False])
@pytest.mark.parametrize("definition_type", [store_module.SyncClusterDefinition, store_module.ClusterDefinition])
def test_real_sdk_tls_policy_and_seed_identity(definition_type, tls_files, mutual):
    cert, key = tls_files
    store = AerospikeDocumentStore(
        namespace="test",
        set_name="tls",
        embedding_dimension=3,
        host="127.0.0.1",
        port=4333,
        username=None,
        password=None,
        tls_name="cluster.example",
        tls_ca_file=str(cert),
        tls_client_cert_file=str(cert) if mutual else None,
        tls_client_key_file=str(key) if mutual else None,
    )
    definition = store._configure_connection(definition_type(hostname=store.host, port=store.port))
    assert definition._get_policy().tls_config is not None
    hosts = definition._get_effective_hosts()
    assert [(host.name, host.port, host.tls_name) for host in hosts] == [("127.0.0.1", 4333, "cluster.example")]


@pytest.mark.parametrize("definition_type", [store_module.SyncClusterDefinition, store_module.ClusterDefinition])
def test_tls_can_use_bundled_public_roots_without_a_ca_file(definition_type):
    store = AerospikeDocumentStore(
        namespace="test",
        set_name="tls",
        embedding_dimension=3,
        tls_name="cluster.example",
        username=None,
        password=None,
    )
    definition = store._configure_connection(definition_type(hostname=store.host, port=store.port))
    assert definition._get_policy().tls_config is not None


async def test_tls_warm_up_is_lazy_idempotent_and_symmetric(connections, tls_files):
    cert, key = tls_files
    store = AerospikeDocumentStore(
        namespace="test",
        set_name="tls",
        embedding_dimension=3,
        tls_name="cluster.example",
        tls_ca_file=str(cert),
        tls_client_cert_file=str(cert),
        tls_client_key_file=str(key),
    )
    restored = AerospikeDocumentStore.from_dict(store.to_dict())
    for definition in connections:
        definition.assert_not_called()
    for _ in range(2):
        restored.warm_up()
        await restored.warm_up_async()
    for definition in connections:
        definition.return_value.connect.assert_called_once()
        definition.return_value.with_tls_config.assert_called_once_with(
            tls_name="cluster.example", ca_file=str(cert), client_cert_file=str(cert), client_key_file=str(key)
        )


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"namespace": ""}, ValueError),
        ({"set_name": " "}, ValueError),
        ({"host": ""}, ValueError),
        ({"namespace": 1}, TypeError),
        ({"port": True}, TypeError),
        ({"port": 0}, ValueError),
        ({"port": 65536}, ValueError),
        ({"embedding_dimension": False}, TypeError),
        ({"embedding_dimension": 1.5}, TypeError),
        ({"embedding_dimension": 0}, ValueError),
        ({"username": "plaintext"}, TypeError),
        ({"password": "plaintext"}, TypeError),
        ({"use_services_alternate": 1}, TypeError),
        ({"tls_name": True}, TypeError),
        ({"tls_name": ""}, ValueError),
        ({"tls_ca_file": "ca.pem"}, ValueError),
        ({"tls_name": "cluster", "tls_ca_file": ""}, ValueError),
        ({"tls_name": "cluster", "tls_client_cert_file": "cert.pem"}, ValueError),
        ({"tls_name": "cluster", "tls_client_key_file": "key.pem"}, ValueError),
        ({"tls_name": "cluster", "tls_client_key_file": 1}, TypeError),
    ],
)
def test_invalid_configuration(kwargs, error):
    params = {"namespace": "test", "set_name": "documents", "embedding_dimension": 3}
    params.update(kwargs)
    with pytest.raises(error):
        AerospikeDocumentStore(**params)


@pytest.mark.parametrize("credential", ["AEROSPIKE_AUTH_USER", "AEROSPIKE_AUTH_PASSWORD"])
@pytest.mark.parametrize("value", ["only-one", ""])
async def test_invalid_credentials_fail_at_warm_up(document_store, connections, monkeypatch, credential, value):
    monkeypatch.setenv(credential, value)
    for warm_up in (document_store.warm_up, document_store.warm_up_async):
        with pytest.raises(ValueError, match="both a nonempty"):
            if iscoroutinefunction(warm_up):
                await warm_up()
            else:
                warm_up()
    connections[0].return_value.connect.assert_not_called()
    connections[1].return_value.connect.assert_not_called()


async def test_native_lifecycles_are_independent_and_reopen(document_store, connections):
    sync_definition, async_definition = connections
    sync_cluster = sync_definition.return_value.connect.return_value
    async_cluster = async_definition.return_value.connect.return_value
    started, release = Event(), Event()

    def connect_sync():
        started.set()
        assert release.wait(timeout=5)
        return sync_cluster

    async def connect_async():
        await asyncio.sleep(0)
        return async_cluster

    sync_definition.return_value.connect.side_effect = connect_sync
    async_definition.return_value.connect.side_effect = connect_async
    document_store.close()
    await document_store.close_async()
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(document_store.warm_up) for _ in range(8)]
        assert started.wait(timeout=5)
        release.set()
        for future in futures:
            future.result()
    await asyncio.gather(*(document_store.warm_up_async() for _ in range(8)))
    sync_definition.return_value.connect.assert_called_once()
    async_definition.return_value.connect.assert_awaited_once()
    for definition in (sync_definition, async_definition):
        settings = definition.return_value.with_system_settings.call_args.kwargs["settings"]
        assert settings.transactions.implicit_batch_write_transactions is False
        definition.return_value.with_native_credentials.assert_not_called()
        definition.return_value.using_services_alternate.assert_called_once_with(enabled=False)
        definition.return_value.with_tls_config.assert_not_called()
    for cluster in (sync_cluster, async_cluster):
        cluster.create_session.assert_called_once_with(store_module._STORE_BEHAVIOR)
    assert document_store._session is sync_cluster.create_session.return_value
    assert document_store._session_async is async_cluster.create_session.return_value
    document_store.close()
    document_store.close()
    assert document_store._cluster is document_store._session is None
    assert document_store._cluster_async is async_cluster
    async_cluster.close.assert_not_called()
    await document_store.close_async()
    await document_store.close_async()
    assert document_store._cluster_async is document_store._session_async is None
    sync_cluster.close.assert_called_once()
    async_cluster.close.assert_awaited_once()
    document_store.warm_up()
    await document_store.warm_up_async()
    assert sync_definition.return_value.connect.call_count == 2
    assert async_definition.return_value.connect.await_count == 2
    document_store.close()
    await document_store.close_async()


@pytest.mark.parametrize("stage", ["connect", "create_session"])
async def test_failed_warm_up_cleans_up_and_can_retry(document_store, connections, stage):
    failure = RuntimeError("backend failure")
    for definition in connections:
        cluster = definition.return_value.connect.return_value
        target = definition.return_value.connect if stage == "connect" else cluster.create_session
        target.side_effect = failure
        with pytest.raises(DocumentStoreError) as exc:
            if definition is connections[0]:
                document_store.warm_up()
            else:
                await document_store.warm_up_async()
        assert exc.value.__cause__ is failure
        assert document_store._cluster is document_store._cluster_async is None
        assert document_store._session is document_store._session_async is None
        assert cluster.close.call_count == (stage == "create_session")
        target.side_effect = None
    document_store.warm_up()
    await document_store.warm_up_async()
    document_store.close()
    await document_store.close_async()


async def test_incapable_cluster_is_closed_before_creating_a_session(document_store, connections):
    sync_cluster, async_cluster = [definition.return_value.connect.return_value for definition in connections]
    sync_cluster.supports_vector.return_value = False
    async_cluster.supports_query_top_k.return_value = False
    with pytest.raises(DocumentStoreError, match="native VECTOR"):
        document_store.warm_up()
    with pytest.raises(DocumentStoreError, match="native Top-K"):
        await document_store.warm_up_async()
    sync_cluster.close.assert_called_once()
    async_cluster.close.assert_awaited_once()
    for cluster in (sync_cluster, async_cluster):
        cluster.create_session.assert_not_called()
    assert document_store._cluster is document_store._cluster_async is None
    assert document_store._session is document_store._session_async is None


async def test_close_failure_keeps_resources_for_retry(document_store, connections):
    document_store.warm_up()
    await document_store.warm_up_async()
    failure = RuntimeError("close failed")
    for definition in connections:
        definition.return_value.connect.return_value.close.side_effect = failure
    with pytest.raises(DocumentStoreError) as exc:
        document_store.close()
    assert exc.value.__cause__ is failure
    with pytest.raises(DocumentStoreError) as exc:
        await document_store.close_async()
    assert exc.value.__cause__ is failure
    assert document_store._cluster is not None
    assert document_store._cluster_async is not None
    for definition in connections:
        definition.return_value.connect.return_value.close.side_effect = None
    document_store.close()
    await document_store.close_async()


@pytest.mark.parametrize("stage", ["connect", "create_session"])
async def test_async_cancellation_does_not_publish_partial_state(document_store, connections, stage):
    cluster = connections[1].return_value.connect.return_value
    target = connections[1].return_value.connect if stage == "connect" else cluster.create_session
    target.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await document_store.warm_up_async()
    assert cluster.close.await_count == (stage == "create_session")
    assert document_store._cluster_async is document_store._session_async is None
    target.side_effect = None
    await document_store.warm_up_async()
    await document_store.close_async()


@pytest.mark.usefixtures("connections")
def test_async_connection_is_loop_bound_and_can_move_only_after_close(document_store):
    with asyncio.Runner() as owner, asyncio.Runner() as other:
        owner.run(document_store.warm_up_async())
        with pytest.raises(DocumentStoreError, match="owning event loop"):
            other.run(document_store.warm_up_async())
        with pytest.raises(DocumentStoreError, match="owning event loop"):
            other.run(document_store.close_async())
        owner.run(document_store.close_async())
        other.run(document_store.warm_up_async())
        other.run(document_store.close_async())


def _row(document=None, *, code=ResultCode.OK, exception=None, in_doubt=False):
    return RecordResult(
        key=DataSet.of("test", "documents").id(document.id if document else "key"),
        record=SimpleNamespace(bins=_encode(document, 3)) if document else None,
        result_code=code,
        exception=exception,
        in_doubt=in_doubt,
    )


@pytest.fixture(params=[False, True], ids=["sync", "async"])
async def operations(request, document_store, connections):
    native_async = request.param
    if native_async:
        await document_store.warm_up_async()
    else:
        document_store.warm_up()
    session = document_store._session_async if native_async else document_store._session
    cluster = document_store._cluster_async if native_async else document_store._cluster
    builder = MagicMock()
    for method in (
        "put",
        "never_expire",
        "insert",
        "replace",
        "with_durable_delete",
        "with_no_bins",
        "where",
        "bins",
        "order_by",
        "top_k",
        "limit",
    ):
        getattr(builder, method).return_value = builder
    projections = {name: Mock() for name in ("schema_version", "document", "similarity", "filter_error")}
    builder.bin.side_effect = projections.__getitem__
    for method in ("insert", "replace", "delete", "query"):
        getattr(session, method).return_value = builder
    rows = []
    stream = MagicMock()
    stream.__enter__.return_value = stream
    stream.__aenter__.return_value = stream
    stream.__iter__.side_effect = lambda: iter(rows)
    stream.__aiter__.return_value = rows
    builder.execute = AsyncMock(return_value=stream) if native_async else Mock(return_value=stream)

    async def call(name, **kwargs):
        if native_async:
            return await getattr(document_store, f"{name}_async")(**kwargs)
        return getattr(document_store, name)(**kwargs)

    yield SimpleNamespace(
        call=call,
        cluster=cluster,
        session=session,
        builder=builder,
        projections=projections,
        rows=rows,
        stream=stream,
        native_async=native_async,
    )
    connections[0 if native_async else 1].assert_not_called()


async def test_count_is_header_only_and_checks_rows(operations):
    operations.rows.extend([_row(), _row()])
    assert await operations.call("count_documents") == 2
    operations.builder.with_no_bins.assert_called_once_with()
    operations.session.info.assert_not_called()
    operations.builder.bins.assert_not_called()
    operations.rows.append(_row(exception=AerospikeTimeoutError("client failure")))
    with pytest.raises(DocumentStoreError) as exc:
        await operations.call("count_documents")
    assert isinstance(exc.value.__cause__, AerospikeTimeoutError)
    operations.builder.execute.assert_called_with(on_error=ErrorStrategy.IN_STREAM)


@pytest.mark.parametrize("policy", list(DuplicatePolicy))
async def test_write_policy_and_counts(operations, policy):
    docs = [Document(id="a", content="first"), Document(id="b", content="second")]
    operations.rows.extend([_row(doc) for doc in docs])
    assert await operations.call("write_documents", documents=docs, policy=policy) == 2
    expected = "replace" if policy is DuplicatePolicy.OVERWRITE else "insert"
    getattr(operations.session, expected).assert_called_once()
    getattr(operations.builder, expected).assert_called_once()
    assert operations.builder.never_expire.call_count == 2
    assert [call.args[0]["document"]["content"] for call in operations.builder.put.call_args_list] == [
        "first",
        "second",
    ]
    operations.session.query.assert_not_called()
    operations.builder.execute.assert_called_once_with(on_error=ErrorStrategy.IN_STREAM)


@pytest.mark.parametrize("policy", [DuplicatePolicy.SKIP, DuplicatePolicy.OVERWRITE])
async def test_repeated_ids_coalesce_deterministically(operations, policy):
    first, last = Document(id="a", content="first"), Document(id="a", content="last")
    operations.rows.append(_row(first))
    count = await operations.call("write_documents", documents=[first, last], policy=policy)
    assert count == (2 if policy is DuplicatePolicy.OVERWRITE else 1)
    assert operations.builder.put.call_args.args[0]["document"]["content"] == (
        "last" if policy is DuplicatePolicy.OVERWRITE else "first"
    )
    operations.builder.insert.assert_not_called()
    operations.builder.replace.assert_not_called()


async def test_skip_only_suppresses_duplicate_and_delete_only_missing(operations):
    operations.rows.append(_row(code=ResultCode.KEY_EXISTS_ERROR))
    assert await operations.call("write_documents", documents=[Document(id="a")], policy=DuplicatePolicy.SKIP) == 0
    with pytest.raises(DuplicateDocumentError, match="partially completed"):
        await operations.call("write_documents", documents=[Document(id="a")])
    operations.rows[:] = [_row(code=ResultCode.KEY_NOT_FOUND_ERROR)]
    assert await operations.call("delete_documents", document_ids=["a", "a"]) is None
    assert len(operations.session.delete.call_args.args[0]) == 1
    with pytest.raises(DocumentStoreError):
        await operations.call("write_documents", documents=[Document(id="a")], policy=DuplicatePolicy.SKIP)
    operations.rows[:] = [_row(code=ResultCode.KEY_EXISTS_ERROR)]
    with pytest.raises(DocumentStoreError):
        await operations.call("delete_documents", document_ids=["a"])


async def test_deletes_explicitly_require_durable_tombstones(operations):
    operations.rows.append(_row(code=ResultCode.OK))
    await operations.call("delete_documents", document_ids=["a"])
    operations.builder.with_durable_delete.assert_called_once_with()


@pytest.mark.parametrize("policy", [DuplicatePolicy.NONE, DuplicatePolicy.FAIL])
async def test_repeated_fail_ids_rejected_before_io(document_store, connections, policy):
    documents = [Document(id="a"), Document(id="a")]
    with pytest.raises(DuplicateDocumentError, match="no writes"):
        document_store.write_documents(documents, policy)
    with pytest.raises(DuplicateDocumentError, match="no writes"):
        await document_store.write_documents_async(documents, policy)
    for definition in connections:
        definition.assert_not_called()


@pytest.mark.parametrize("documents", [None, [1], "not documents"])
async def test_invalid_documents_before_io(document_store, connections, documents):
    with pytest.raises(ValueError):
        document_store.write_documents(documents)
    with pytest.raises(ValueError):
        await document_store.write_documents_async(documents)
    for definition in connections:
        definition.assert_not_called()


async def test_empty_mutations_do_not_connect(document_store, connections):
    assert document_store.write_documents([]) == await document_store.write_documents_async([]) == 0
    document_store.delete_documents([])
    await document_store.delete_documents_async([])
    for definition in connections:
        definition.assert_not_called()


def test_all_batch_outcomes_checked_and_nonduplicate_errors_take_precedence():
    duplicate = _row(code=ResultCode.KEY_EXISTS_ERROR)
    client = _row(exception=AerospikeTimeoutError("unanswered", in_doubt=True), in_doubt=True)
    oversized = _row(code=ResultCode.RECORD_TOO_BIG)
    with pytest.raises(DocumentStoreError, match="in_doubt=True") as exc:
        _check_batch([duplicate, client, oversized], 3, policy=DuplicatePolicy.FAIL)
    assert type(exc.value) is DocumentStoreError
    assert exc.value.__cause__ is client.exception
    assert "record too big" in str(exc.value).lower()
    with pytest.raises(DocumentStoreError, match="outcomes"):
        _check_batch([], 1, policy=DuplicatePolicy.SKIP)


async def test_write_and_delete_chunk_bounds(operations):
    documents = [Document(id=str(i)) for i in range(201)]
    batches = iter([documents[:100], documents[100:200], documents[200:]])

    def next_stream(**_kwargs):
        operations.rows[:] = [_row(doc) for doc in next(batches)]
        return operations.stream

    operations.builder.execute.side_effect = next_stream
    assert await operations.call("write_documents", documents=documents) == 201
    assert operations.builder.execute.call_count == 3
    batches = iter([documents[:100], documents[100:200], documents[200:]])
    operations.builder.execute.reset_mock(side_effect=False)
    await operations.call("delete_documents", document_ids=[doc.id for doc in documents])
    assert [len(call.args[0]) for call in operations.session.delete.call_args_list] == [100, 100, 1]


async def test_filter_projects_full_document_and_replaces_only_retrieved_score(operations):
    document = Document(id="a", embedding=[1.0, 0.0, 0.0], score=0.123)
    row = _row(document)
    operations.rows[:] = [row]
    assert await operations.call("filter_documents", filters={"field": "meta.x", "operator": "==", "value": 1}) == [
        document
    ]
    assert isinstance(operations.builder.where.call_args.args[0], Exp)
    operations.builder.bins.assert_called_with(["schema_version", "document"])
    row.record.bins["similarity"] = 0.987
    result = await operations.call("_embedding_retrieval", query_embedding=[1.0, 0.0, 0.0], top_k=1)
    assert result[0].score == 0.987
    assert result[0].embedding == document.embedding
    assert document.score == row.record.bins["document"]["score"] == 0.123
    operations.builder.bins.assert_called_once()  # Only the unranked query uses simple bin selection.
    operations.projections["schema_version"].get.assert_called_once_with()
    operations.projections["document"].get.assert_called_once_with()
    assert isinstance(operations.projections["similarity"].select_from.call_args.args[0], Exp)
    operations.builder.order_by.assert_called_once_with("similarity", BinDataType.DOUBLE, Order.DESC)
    operations.builder.top_k.assert_called_once_with(1)
    assert operations.cluster.supports_query_top_k.call_count == 2  # Warm-up and current topology.
    operations.session.info.assert_not_called()
    operations.builder.limit.assert_not_called()


@pytest.mark.parametrize(
    ("capability", "message"),
    [
        ("supports_vector", "native VECTOR"),
        ("supports_query_operations", "query operation projection"),
        ("supports_query_top_k", "native Top-K"),
    ],
)
async def test_retrieval_rejects_incapable_cluster_before_ordering_error_probe(operations, capability, message):
    getattr(operations.cluster, capability).return_value = False
    with pytest.raises(DocumentStoreError, match=message):
        await operations.call(
            "_embedding_retrieval",
            query_embedding=[1.0, 0.0, 0.0],
            filters={"field": "meta.number", "operator": ">", "value": 1},
        )
    operations.session.query.assert_not_called()


async def test_top_k_error_probe_is_header_only_and_precedes_ranking(operations):
    operations.rows[:] = [_row()]
    with pytest.raises(FilterError):
        await operations.call(
            "_embedding_retrieval",
            query_embedding=[1.0, 0.0, 0.0],
            filters={"field": "meta.number", "operator": ">", "value": "1"},
        )
    operations.builder.with_no_bins.assert_called_once_with()
    operations.builder.limit.assert_called_once_with(1)
    operations.builder.top_k.assert_not_called()
    operations.builder.bin.assert_not_called()


async def test_filter_errors_use_one_query_and_a_projected_error_flag(operations):
    operations.rows[:] = [_row(Document(id="a"))]
    operations.rows[0].record.bins = {"filter_error": True}
    with pytest.raises(FilterError):
        await operations.call("filter_documents", filters={"field": "meta.number", "operator": ">", "value": "1"})
    operations.session.query.assert_called_once()
    operations.builder.with_no_bins.assert_not_called()
    operations.builder.bins.assert_not_called()
    operations.projections["schema_version"].get.assert_called_once_with()
    payload = operations.projections["document"].select_from
    payload.assert_called_once()
    assert isinstance(payload.call_args.args[0], Exp)
    assert payload.call_args.kwargs == {"ignore_eval_failure": True}
    error = operations.projections["filter_error"].select_from
    error.assert_called_once()
    assert isinstance(error.call_args.args[0], Exp)
    assert not error.call_args.kwargs


@pytest.mark.parametrize("values", [[], [0.0, 0.0, 0.0], [True, 0.0, 0.0], [float("inf"), 0.0, 0.0]])
async def test_invalid_queries_fail_before_connect(document_store, connections, values):
    with pytest.raises(ValueError):
        document_store._embedding_retrieval(values)
    with pytest.raises(ValueError):
        await document_store._embedding_retrieval_async(values)
    for definition in connections:
        definition.assert_not_called()


@pytest.mark.parametrize("builder_type", [SyncQueryBuilder, QueryBuilder])
@pytest.mark.parametrize("policy", [DuplicatePolicy.FAIL, DuplicatePolicy.OVERWRITE])
async def test_real_sdk_heterogeneous_chain_uses_single_native_batch(builder_type, policy):
    transport = MagicMock()
    replies = [SimpleNamespace(record=None, result_code=ResultCode.OK, in_doubt=False, sub_code=None) for _ in range(3)]
    transport.batch_blocking.return_value = replies
    transport.batch = AsyncMock(return_value=replies)
    query = builder_type(
        client=transport, namespace="test", set_name="documents", behavior=store_module._STORE_BEHAVIOR
    )
    dataset = DataSet.of("test", "documents")
    entries = [(str(i), _encode(Document(id=str(i), content=str(i)), 3)) for i in range(3)]
    verb = "replace" if policy is DuplicatePolicy.OVERWRITE else "insert"
    first = query._start_write_segment(verb, dataset.id("0"))
    chain = _write_chain(first, entries, dataset, policy)
    factory_path = "aerospike_sdk.query_shared.BatchWriteOp"
    with patch(factory_path, wraps=sdk_query.BatchWriteOp) as factory:
        if builder_type is SyncQueryBuilder:
            with chain.execute(on_error=ErrorStrategy.IN_STREAM) as stream:
                rows = list(stream)
            transport.batch_blocking.assert_called_once()
            assert len(transport.batch_blocking.call_args.args[0]) == 3
            assert transport.batch_blocking.call_args.kwargs["batch_policy"].max_retries == 0
            transport.batch.assert_not_called()
        else:
            async with await chain.execute(on_error=ErrorStrategy.IN_STREAM) as stream:
                rows = [row async for row in stream]
            transport.batch.assert_awaited_once()
            assert len(transport.batch.call_args.args[0]) == 3
            assert transport.batch.call_args.kwargs["batch_policy"].max_retries == 0
            transport.batch_blocking.assert_not_called()
        assert _check_batch(rows, 3, policy=policy) == 3
        assert factory.call_count == 3
        for call in factory.call_args_list:
            native_policy = call.kwargs["policy"]
            action = native_policy.record_exists_action
            assert action == getattr(type(action), "REPLACE" if policy is DuplicatePolicy.OVERWRITE else "CREATE_ONLY")
            expiry = native_policy.expiration
            assert expiry == type(expiry).NEVER_EXPIRE


def test_full_document_cdt_round_trip_is_lossless_and_does_not_touch_input():
    document = Document(
        id="identity",
        content="literal %_ content",
        meta={"nested": {"a.b": [True, None, 2**53 + 1, 0.12345678912345678]}, "a": {"b": 1}},
        embedding=[0.12345678912345678, -0.9876543219876543, 1.0],
        sparse_embedding=SparseEmbedding(indices=[1, 3], values=[0.1, 0.12345678912345678]),
        multivector_embedding=[[0.1111111111111111], [0.2222222222222222]],
        blob=ByteStream(data=b"\x00\x01\xff", mime_type="application/octet-stream", meta={"source": "original"}),
        score=0.12345678912345678,
    )
    original = deepcopy(document.to_dict(flatten=False))
    bins = _encode(document, 3)
    assert _decode(bins) == document
    assert bins["document"] == document.to_dict(flatten=False) == original
    assert bins["embedding"].element_type == VectorElementType.FLOAT64
    assert bins["embedding"].value == pytest.approx(
        [value / math.hypot(*document.embedding) for value in document.embedding]
    )
    assert bins["field_types"]['["blob"]'] == "blob"
    assert bins["field_types"]['["sparse_embedding"]'] == "sparse"
    assert '["blob","data"]' not in bins["field_types"]
    assert '["embedding","0"]' not in bins["field_types"]
    assert bins["field_types"]['["meta","nested","a.b"]'] == "list"
    assert bins["field_types"]['["meta","a","b"]'] == "int"
    assert "write_order" not in bins


@pytest.mark.parametrize("embedding", [None, [0.0, 0.0, 0.0]])
def test_missing_and_zero_embeddings_round_trip_without_a_search_operand(embedding):
    document = Document(id="a", embedding=embedding)
    bins = _encode(document, 3)
    assert "embedding" not in bins
    assert _decode(bins) == document


@pytest.mark.parametrize("scale", [1e-300, 1e300, 1.7e308, 5e-324])
def test_extreme_vectors_normalize_only_search_copies(scale):
    embedding = [scale, -scale, scale]
    document = Document(id="extreme", embedding=embedding)
    original = deepcopy(document.to_dict(flatten=False))
    bins = _encode(document, 3)
    expected = [1 / math.sqrt(3), -1 / math.sqrt(3), 1 / math.sqrt(3)]
    assert bins["embedding"].value == pytest.approx(expected)
    assert _query_vector(embedding, 3).value == pytest.approx(expected)
    assert document.to_dict(flatten=False) == original == bins["document"]
    assert _decode(bins) == document


@pytest.mark.integration
@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_live_extreme_cosine_vectors(live_store, scale):
    docs = [
        Document(id="same", embedding=[scale, scale, scale]),
        Document(id="axis", embedding=[scale, 0.0, 0.0]),
        Document(id="opposite", embedding=[-scale, -scale, -scale]),
        Document(id="zero", embedding=[0.0, 0.0, 0.0]),
    ]
    original = deepcopy(docs)
    live_store.write_documents(docs)
    result = live_store._embedding_retrieval([scale, scale, scale])
    assert [doc.id for doc in result] == ["same", "axis", "opposite"]
    assert [doc.score for doc in result] == pytest.approx([1.0, 1 / math.sqrt(3), -1.0])
    assert [doc.embedding for doc in result] == [doc.embedding for doc in docs[:3]]
    assert sorted(live_store.filter_documents(), key=lambda doc: doc.id) == sorted(original, key=lambda doc: doc.id)
    assert docs == original


@pytest.mark.parametrize("offset", ["+24:00", "+25:00", "-24:00", "-25:00"])
def test_malformed_date_offsets_are_lossless_plain_strings(offset):
    value = f"2025-01-01T00:00:00{offset}"
    document = Document(content=value, meta={"date": value, "nested": {"date": value}})
    bins = _encode(document, 3)
    assert bins["date_fields"] == {}
    assert _date_descriptor(value) is None
    assert _decode(bins) == document


@pytest.mark.parametrize(
    "payload",
    [
        {"value": 2**63},
        {"value": float("nan")},
        {"value": datetime(2025, 1, 1, tzinfo=UTC)},
        {"value": (1, 2)},
        {1: "not a string key"},
    ],
)
def test_non_json_or_unrepresentable_payload_is_not_stringified(payload):
    with pytest.raises(ValueError):
        _encode(Document(meta=payload), 3)


@pytest.mark.parametrize("embedding", [[1.0], [True, 0, 0], [float("nan"), 0, 0]])
def test_invalid_stored_embedding_is_not_silently_dropped(embedding):
    with pytest.raises(ValueError):
        _encode(Document(embedding=embedding), 3)


def test_temporal_shadows_preserve_original_and_distinguish_equality_from_ordering():
    document = Document(meta={"date": "1969-12-31T23:59:59.999999Z", "end": "2025-02-03T24:00", "partial": "2024"})
    bins = _encode(document, 3)
    date = bins["date_fields"]['["meta","date"]']
    assert date["wall_us"] == date["utc_us"] == -1
    assert date["offset_us"] == 0 and date["strict_iso"] and date["order_valid"]
    end = bins["date_fields"]['["meta","end"]']
    assert end["strict_iso"]
    # Haystack ordering tries fromisoformat first; older runtimes reject 24:00.
    try:
        parsed_end = datetime.fromisoformat(document.meta["end"])
    except ValueError:
        assert not end["order_valid"]
    else:
        assert end["order_valid"]
        assert end["wall_us"] == _date_descriptor(parsed_end)["wall_us"]
    assert bins["date_fields"]['["meta","partial"]']["strict_iso"] is False
    assert _date_descriptor("not a date") is None
    assert _decode(bins) == document


def test_chunk_byte_target_is_not_an_acceptance_limit():
    large = ("large", {"document": {"content": "x" * (4 * 1024 * 1024 + 1)}})
    small = ("small", {"document": {"content": "small"}})
    assert _chunks([small, large, small]) == [[small], [large], [small]]


@pytest.mark.parametrize("bins", [{}, {"schema_version": 2, "document": {}}, {"schema_version": 1, "document": []}])
def test_decode_rejects_corrupt_records(bins):
    with pytest.raises(DocumentStoreError):
        _decode(bins)


async def test_backend_transport_failures_preserve_cause_and_partial_completion(operations):
    failure = RuntimeError("backend disconnected")
    operations.builder.execute.side_effect = failure
    for method, args in (
        ("write_documents", {"documents": [Document(id="failed-id")]}),
        ("delete_documents", {"document_ids": ["failed-id"]}),
        ("filter_documents", {}),
        ("_embedding_retrieval", {"query_embedding": [1.0, 0.0, 0.0]}),
    ):
        with pytest.raises(DocumentStoreError) as exc:
            await operations.call(method, **args)
        assert exc.value.__cause__ is failure
        if method in ("write_documents", "delete_documents"):
            assert "failed-id" in str(exc.value) and "partial/in doubt" in str(exc.value)


async def test_oversize_row_is_reported_with_id_and_no_success_return(operations):
    operations.rows[:] = [_row(Document(id="oversize-id"), code=ResultCode.RECORD_TOO_BIG)]
    with pytest.raises(DocumentStoreError, match="oversize-id") as exc:
        await operations.call("write_documents", documents=[Document(id="oversize-id")])
    assert exc.value.__cause__ is not None
