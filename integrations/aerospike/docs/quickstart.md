# Local quickstart

This quickstart uses Aerospike Server Enterprise 8.2.1.0. The integration
requires `haystack-ai>=3.6.0` and `aerospike-sdk>=1.1.0`, and a server with
native VECTOR, distance expressions, query operation projection, native Top-K,
and durable deletion. Community Edition is not supported.

## Local test server

From `integrations/aerospike/`, start the validated Enterprise image:

```sh
docker run -d --name haystack-aerospike-quickstart \
  --ulimit nofile=65536:65536 -p 127.0.0.1:3300:3000 \
  -v "$PWD/tests/test_files/aerospike.conf:/etc/aerospike/haystack-test.conf:ro" \
  aerospike/aerospike-server-enterprise:8.2.1.0 \
  asd --config-file /etc/aerospike/haystack-test.conf
```

The supplied [test config](../tests/test_files/aerospike.conf) creates namespace
`test`: file-backed AP, replication factor 1, a 1 GiB file inside the container,
128 KiB max record size, namespace default TTL 60 seconds, and `nsup-period=1`.
Store writes nevertheless explicitly never expire. It advertises
`127.0.0.1:3300`; the command maps that endpoint and leaves file descriptors
available for server overhead beyond the 4096 protocol connections. This
isolated one-node setup is not a production
deployment and does not validate multi-node connectivity or power-loss
durability. Removing the container removes its data file.

Use a successful SDK operation to establish readiness, not just a startup sleep.
If you want `aql`/`asadm` inspection, install compatible Aerospike tools separately;
they were **not bundled in the tested server image**.

## Minimal usage

Use Python 3.11+ and a Hatch-managed environment with this integration and the
released client installed. Run all following commands from this integration
directory.

The complete snippet below uses no embedder, model downloads, or provider keys.
It creates an exclusive random set, writes two Documents, retrieves only the
filtered match through the same Pipeline synchronously and natively
asynchronously, and durably deletes only its own IDs. The higher-scoring
unfiltered record demonstrates that filtering occurs before Top-K.

```python
import asyncio
from uuid import uuid4

from haystack import Document, Pipeline
from haystack_integrations.components.retrievers.aerospike import AerospikeEmbeddingRetriever
from haystack_integrations.document_stores.aerospike import AerospikeDocumentStore

store = AerospikeDocumentStore(
    namespace="test",
    set_name=f"hc_quick_{uuid4().hex[:20]}",
    embedding_dimension=3,
    host="127.0.0.1",
    port=3300,
)
documents = [
    Document(id="match", content="Local example", embedding=[0.6, 0.8, 0.0], meta={"kind": "local"}),
    Document(id="excluded", embedding=[1.0, 0.0, 0.0], meta={"kind": "other"}),
]
pipeline = Pipeline()
pipeline.add_component("retriever", AerospikeEmbeddingRetriever(document_store=store))
inputs = {
    "retriever": {
        "query_embedding": [1.0, 0.0, 0.0],
        "filters": {"field": "meta.kind", "operator": "==", "value": "local"},
        "top_k": 1,
    }
}


async def retrieve_async():
    try:
        result = await pipeline.run_async(data=inputs)
        print([(doc.id, round(doc.score, 2)) for doc in result["retriever"]["documents"]])
    finally:
        await store.close_async()


try:
    store.write_documents(documents=documents)
    result = pipeline.run(data=inputs)
    print([(doc.id, round(doc.score, 2)) for doc in result["retriever"]["documents"]])
    asyncio.run(retrieve_async())  # No sync SDK calls on the event-loop thread.
finally:
    try:
        store.delete_documents(document_ids=[doc.id for doc in documents])
    finally:
        store.close()
# >> [('match', 0.6)]
# >> [('match', 0.6)]
```

For authenticated servers set both `AEROSPIKE_AUTH_USER` and
`AEROSPIKE_AUTH_PASSWORD`. Environment-backed Secrets resolve at warm-up;
construction does not authenticate. The store normally defaults to
`localhost:3000`, not this test endpoint; namespace, set, and dimension are
always required.

For an existing cluster, set `host` and `port` to a reachable bootstrap seed.
From where Haystack runs, verify that you can reach every discovered node at its
advertised service address and port, not just the seed. If the cluster
advertises reachable alternate service endpoints for that network, set
`use_services_alternate=True`. See [connection configuration](design.md#configuration-and-ownership).

For a TLS-enabled service, use its TLS port and supply a verified server name:

```python
store = AerospikeDocumentStore(
    namespace="test",
    set_name="documents",
    embedding_dimension=3,
    host="db.example.com",
    port=4333,
    tls_name="db.example.com",
    tls_ca_file="/certs/ca.pem",  # Omit to use the native client's bundled public roots.
)
# Connections and certificate loading remain lazy.
```

Mutual TLS additionally requires both `tls_client_cert_file` and
`tls_client_key_file`. See the [TLS contract](design.md#configuration-and-ownership)
for key formats and authentication modes; no verification bypass is exposed.

The [runnable example](../examples/embedding_retrieval.py) additionally checks
the full payload/stored-score round-trip, native async count, and cleanup:

```sh
AEROSPIKE_HOST=127.0.0.1 AEROSPIKE_PORT=3300 AEROSPIKE_NAMESPACE=test hatch run python examples/embedding_retrieval.py
```

Expected output is `sync: [('match', 0.6)]` followed by
`async: [('match', 0.6)]`. Both clients belong to the store and must be closed
separately, on the appropriate thread/event loop.

## Checks and API reference

Unit tests are server-independent; live tests create exclusive `hc_*` sets and
delete their own records. Require the live server explicitly rather than treating
an unavailable-server skip as validation:

```sh
hatch run test:unit
AEROSPIKE_PORT=3300 AEROSPIKE_REQUIRE_SERVER=1 hatch run test:integration
hatch run test:types
hatch run fmt-check
hatch run docs:build
```

The documentation command generates the API reference from current public
docstrings. See [design and operational contract](design.md) before using
duplicates, filters, or retries: mutations can partially complete or be
`in_doubt`, scans are not snapshots, and vector queries are exhaustive O(ND),
not ANN.
