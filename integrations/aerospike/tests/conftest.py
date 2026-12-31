# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import socket
import subprocess
from threading import Thread
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from aerospike_sdk import PortMapAddressTranslator
from aerospike_sdk.aio import Cluster
from aerospike_sdk.sync import Cluster as SyncCluster
from haystack.utils import Secret

from haystack_integrations.document_stores.aerospike import AerospikeDocumentStore
from haystack_integrations.document_stores.aerospike import document_store as store_module

from ._wire import _WireProxy


def _live_credentials():
    # CI exports absent optional secrets as empty strings. Treat those as
    # absent only in test setup; the public store still rejects explicit empties.
    return {
        name: Secret.from_env_var(variable) if os.environ.get(variable) else None
        for name, variable in (("username", "AEROSPIKE_AUTH_USER"), ("password", "AEROSPIKE_AUTH_PASSWORD"))
    }


def _live_config():
    return {
        "host": os.environ.get("AEROSPIKE_HOST", "127.0.0.1"),
        "port": int(os.environ.get("AEROSPIKE_PORT", "3300")),
        "namespace": os.environ.get("AEROSPIKE_NAMESPACE", "test"),
        **_live_credentials(),
    }


@pytest.fixture(scope="session")
def live_connection():
    config = _live_config()
    try:
        with socket.create_connection((config["host"], config["port"]), timeout=2):
            pass
    except OSError as exc:
        if os.environ.get("AEROSPIKE_REQUIRE_SERVER") == "1":
            pytest.fail(f"Required Aerospike server unavailable: {exc}")
        pytest.skip(f"Aerospike server unavailable: {exc}")
    store = AerospikeDocumentStore(**config, set_name="hc_probe", embedding_dimension=3)
    try:
        store.warm_up()
    finally:
        store.close()
    return config


@pytest.fixture
def live_store_factory(live_connection):
    stores = []

    def make(dimension=3):
        store = AerospikeDocumentStore(
            **live_connection, set_name=f"hc_{uuid4().hex[:20]}", embedding_dimension=dimension
        )
        stores.append(store)
        return store

    yield make
    failures = []
    for store in stores:
        try:
            store.delete_documents([doc.id for doc in store.filter_documents()])
        except BaseException as exc:
            failures.append(exc)
        try:
            store.close()
        except BaseException as exc:
            failures.append(exc)
    if failures:
        msg = "Failed to clean up Aerospike test stores"
        raise BaseExceptionGroup(msg, failures)


@pytest.fixture
def live_store(live_store_factory):
    return live_store_factory()


@pytest.fixture
def live_cluster_stores():
    peer_host = os.environ.get("AEROSPIKE_PEER_HOST")
    peer_port = os.environ.get("AEROSPIKE_PEER_PORT")
    if not peer_host:
        if peer_port:
            pytest.fail("AEROSPIKE_PEER_PORT requires AEROSPIKE_PEER_HOST.")
        pytest.skip("Set AEROSPIKE_PEER_HOST to enable the multi-node Aerospike test.")

    config = _live_config()
    peer = peer_host, int(peer_port or config["port"])
    if peer == (config["host"], config["port"]):
        pytest.fail("Use different Aerospike nodes as bootstrap seeds.")
    config.update(
        set_name=f"hc_{uuid4().hex[:20]}",
        embedding_dimension=3,
        use_services_alternate=os.environ.get("AEROSPIKE_USE_SERVICES_ALTERNATE") == "1",
    )
    sync_store = AerospikeDocumentStore(**config)
    async_store = AerospikeDocumentStore(**(config | {"host": peer[0], "port": peer[1]}))
    try:
        yield sync_store, async_store
    finally:
        sync_store.close()


@pytest.fixture
def live_wire(live_store, monkeypatch):
    original_host, original_port = live_store.host, live_store.port
    with _WireProxy((original_host, original_port)) as proxy, monkeypatch.context() as patch_definition:
        thread = Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        sync_definition = store_module.SyncClusterDefinition
        async_definition = store_module.ClusterDefinition
        # Route the advertised address of the single test node through the capture endpoint.
        advertised_host = f"[{original_host}]" if ":" in original_host else original_host
        proxy_host, proxy_port = proxy.server_address
        translator = PortMapAddressTranslator({f"{advertised_host}:{original_port}": f"{proxy_host}:{proxy_port}"})
        patch_definition.setattr(
            store_module,
            "SyncClusterDefinition",
            lambda **kwargs: sync_definition(**kwargs).with_address_translation(translator),
        )
        patch_definition.setattr(
            store_module,
            "ClusterDefinition",
            lambda **kwargs: async_definition(**kwargs).with_address_translation(translator),
        )
        live_store.host, live_store.port = proxy_host, proxy_port
        try:
            yield live_store, proxy
        finally:
            try:
                live_store.close()
            finally:
                live_store.host, live_store.port = original_host, original_port
                proxy.shutdown()
                thread.join(timeout=5)


@pytest.fixture(autouse=True)
def clean_credentials(monkeypatch, request):
    if request.node.get_closest_marker("integration") is None:
        monkeypatch.delenv("AEROSPIKE_AUTH_USER", raising=False)
        monkeypatch.delenv("AEROSPIKE_AUTH_PASSWORD", raising=False)


@pytest.fixture
def tls_files(tmp_path):
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.fail("OpenSSL CLI is required for local TLS configuration tests.")
    # LibreSSL supports config-file extensions but does not provide req -addext.
    config = tmp_path / "openssl.cnf"
    config.write_text(
        "[req]\n"
        "distinguished_name = dn\n"
        "x509_extensions = extensions\n"
        "prompt = no\n"
        "\n[dn]\n"
        "CN = cluster.example\n"
        "\n[extensions]\n"
        "subjectAltName = DNS:cluster.example\n",
        encoding="utf-8",
    )
    subprocess.run(  # noqa: S603 - fixed local certificate-generation command
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-config",
            str(config),
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ],
        check=True,
        capture_output=True,
    )
    return cert, key


@pytest.fixture
def document_store():
    return AerospikeDocumentStore(namespace="test", set_name="documents", embedding_dimension=3)


@pytest.fixture
def connections():
    module = "haystack_integrations.document_stores.aerospike.document_store"
    with (
        patch(f"{module}.SyncClusterDefinition", autospec=True) as sync_definition,
        patch(f"{module}.ClusterDefinition", autospec=True) as async_definition,
    ):
        sync_definition.return_value.connect.return_value = MagicMock(spec=SyncCluster)
        # SDK connect() is an awaitable factory rather than an async def.
        async_definition.return_value.connect = AsyncMock(return_value=MagicMock(spec=Cluster))
        for definition in (sync_definition, async_definition):
            cluster = definition.return_value.connect.return_value
            cluster.supports_vector.return_value = True
            cluster.supports_query_operations.return_value = True
            cluster.supports_query_top_k.return_value = True
        yield sync_definition, async_definition
