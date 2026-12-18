# Design and operational contract

## Compatibility and scope

The integration requires `haystack-ai>=3.6.0` and `aerospike-sdk>=1.1.0`; the SDK
installs its matching native binding. Every node must run Aerospike Server 8.2.1
or later for vector distance and native Top-K, as documented in the
[SDK 1.1.0 Vectors and Top-K guide](https://github.com/aerospike/aerospike-client-python-sdk/blob/v1.1.0/docs/guide/vectors.md).
The server must also support query operation projection and **durable deletion**.
Community Edition is not supported.

The published Python packages were validated with the Aerospike Server
Enterprise 8.2.1.0 image in a single-node AP setup. See the
[local test server setup](quickstart.md#local-test-server) to reproduce it.

At warm-up and before each vector retrieval, the store uses the SDK's cluster
capability checks for VECTOR, query operation projection, and Top-K. These
checks use the topology known to the SDK and do not verify durable deletion;
an unsupported durable delete raises a backend error. The integration does
not emulate missing features, and the SDK has no client-side Top-K fallback.

The independent `aerospike-haystack` package plugs into the existing Haystack 3.x
Document Store protocol and `Pipeline`, without core changes. Documents are
independent records, not a multi-record invariant. SC namespaces, MRT, and
transactional batches are neither required nor used by this contract; implicit
SDK batch-write transactions are disabled. No ANN/HNSW, Graph, full-text/BM25,
sparse/multivector search, index management, or extended-store analytics is offered.

## Configuration and ownership

`AerospikeDocumentStore` requires keyword arguments `namespace`, `set_name`, and
`embedding_dimension`; it has no default namespace, set, or dimension.
`host` and `port` (defaulting to `localhost` and `3000`) provide a single
bootstrap seed to the SDK; they do not restrict discovery to that node. The seed
must be reachable at startup because the store does not provide multi-seed
startup failover.

The application must also be able to reach every discovered node at its
advertised standard service address and port. If the cluster advertises
alternate service endpoints for the application's network, set
`use_services_alternate=True` to use those advertised addresses and ports instead.
This setting applies to both sync and async clients and defaults to `False`,
overriding the SDK's `AEROSPIKE_USE_SERVICES_ALTERNATE` environment default.
Connectivity failures can surface as `DocumentStoreError` during warm-up or
later operations.

The namespace must already exist. Reserve the set **exclusively** for one logical
store with one embedding dimension/schema; independent retrievers can share that
store. Do not mix foreign records or differently configured stores in the set.
Counts scan record headers and cannot validate their payloads. No secondary
indexes are created or needed: enumeration, filters, and vector queries scan the
set. There is no schema migration or dimension-change API.

`username` and `password` are `Secret | None`, defaulting to optional
`AEROSPIKE_AUTH_USER` and `AEROSPIKE_AUTH_PASSWORD` environment-backed Secrets.
They resolve only during warm-up, not construction/deserialization. Both absent
disables authentication; otherwise both must be nonempty. Plaintext constructor
credentials are rejected. Use environment-backed Secrets for serialization.

Set `tls_name` to the certificate identity/SNI name configured on the server to
enable verified TLS for the entire connection, in both sync and async clients.
The service `port` must then be the server's TLS port. `tls_ca_file` supplies a
PEM CA file; omitting it uses the native client's bundled public roots, not the
operating system's trust store. The SDK applies the
TLS name to the seed Host and verifies the server identity; verification cannot
be disabled through this integration. File options require `tls_name`.
`tls_name=None` (the default) leaves TLS disabled.

For mutual TLS, supply **both** `tls_client_cert_file` (PEM certificate) and
`tls_client_key_file` (unencrypted PKCS#8 PEM key). This configures the transport,
not database PKI authorization; native database credentials remain separate
Secrets. The integration does not expose encrypted keys/key passwords or
login-only TLS. Protect key files using filesystem
permissions. Paths, not certificate/key contents, round-trip in serialization;
the SDK reads the files only when connecting. The same files must be available
on the machine restoring a serialized store.

## One record per Document

The native key is the exact `Document.id` string in the configured namespace/set.
Full replacement writes all these bins together:

| Bin | Native type | Contents |
| --- | --- | --- |
| `schema_version` | INT | Private schema version, currently `1`; unsupported versions fail decoding. |
| `document` | MAP | Complete `Document.to_dict(flatten=False)` payload, restored through `Document.from_dict()`. |
| `field_types` | MAP | Dictionary-path type/presence tags for safe heterogeneous expression reads. |
| `date_fields` | MAP | Date-comparison shadows, without modifying the original strings. |
| `embedding` | VECTOR / FLOAT64, optional | Unit-normalized search copy of a nonzero embedding of the configured dimension. |

The payload retains content, ID, metadata, blob bytes/MIME/metadata, dense,
sparse and multivector embeddings, and stored score. The dense vector also lives
in the canonical payload to preserve exact round-trips; sparse and multivector
embeddings are stored but not searched. Missing or all-zero dense embeddings
round-trip but have no search operand. Supplied dense embeddings must be lists
of exactly the configured dimension with finite numeric, non-boolean entries.
Only the search copy and query operand are normalized, using scale-first
normalization to avoid underflow/overflow for tiny/huge finite values. The
canonical payload and caller's Document retain their exact authored embeddings.
Records written before this normalization change are still readable, but their
old raw search operands are **not** automatically repaired. Rewrite existing
Documents with `DuplicatePolicy.OVERWRITE` before relying on extreme-vector
retrieval, and upgrade every writer sharing the set.

Metadata must be JSON values: string-keyed dictionaries, lists, strings, booleans,
nulls, signed 64-bit integers, and finite floats. Arbitrary non-JSON Python objects,
datetime metadata objects, tuples, sets, NaN, and infinity are rejected, not
silently stringified. Use plain JSON types and ISO strings for stored dates.

Path-shadow keys encode dictionary segments as compact JSON arrays, such as
`["meta","person","age"]`; there are no per-list-element shadows. Date descriptors
contain `strict_iso`, `order_valid`, `wall_us`, `utc_us`, and `offset_us`.
They distinguish equality parsing from ordering validity and preserve integer
microsecond precision and the original payload. Serialized blob/sparse maps
are not exposed as traversable metadata dictionaries.
Unparseable date-like strings, including invalid timezone offsets such as
`+24:00`, remain valid plain content/metadata without a date shadow; visited
ordering comparisons on them still raise `FilterError`.

Every write explicitly **never expires**, even if the namespace default TTL is
nonzero. There is no TTL parameter. Full replacement removes obsolete vector and
shadow bins. Deletion requests durable tombstones in both sync and async paths:
ordinary AP expunge deletes can resurrect old device records on a cold start.
Durable-delete capability is required, not an optional optimization. Unsupported
editions fail with `DocumentStoreError`; there is no silent expunge fallback.

The complete record, including payload, duplicate dense vector, shadows and
native overhead, must fit the actual namespace record-size and backend nesting
limits. An oversized record produces a chained `DocumentStoreError`, not
truncation, chunk records, or a silent limit increase. The test namespace uses
`max-record-size=131072` bytes; that is **test configuration**, not a universal
server default or maximum Document content size. Large records cost full-record
I/O on replacement and device reads; selecting fewer bins reduces network data,
not device read size.

## Native operations, counts, and failure semantics

| Operation | Behavior |
| --- | --- |
| `count_documents()` | Header-only set scan; returns the observed live-record count, not approximate set statistics. |
| `filter_documents(filters=None)` | Server expression query returning complete matching Documents; `None`/`{}` enumerates the set. No enumeration order guarantee. |
| `write_documents(documents, policy=DuplicatePolicy.NONE)` | Native atomic create/replace per distinct ID; policies below. |
| `delete_documents(document_ids)` | Native durable batch deletion; repeats coalesce, missing IDs are harmless, returns `None`. |

The corresponding native async methods are `count_documents_async`,
`filter_documents_async`, `write_documents_async`, and `delete_documents_async`.
Empty mutations are no-ops without connecting.

| Duplicate policy | Existing ID | Repeated ID within the input | Return value on complete success |
| --- | --- | --- | --- |
| `NONE` / `FAIL` | Atomic create-only rejects with `DuplicateDocumentError`. | Rejects before I/O. | Number inserted. |
| `SKIP` | Atomic create-only duplicate is ignored; other errors are not. | First candidate wins. | Number actually inserted, not input length. |
| `OVERWRITE` | Atomic create-or-full-replace. | Last candidate wins. | Original input length, including repetitions. |

Selected candidate payloads are validated/encoded before I/O. Invalid document
lists, policies, IDs, or unrepresentable values raise `ValueError`; repeated
FAIL IDs raise `DuplicateDocumentError`. Create-only avoids pre-count races.
Concurrent overwrites are last-successful-replacement wins, not compare-and-swap.

Native requests contain at most 100 distinct IDs and target approximately 4 MiB;
that byte target is a batching heuristic, not an acceptance limit. A larger
single record is submitted alone for authoritative server validation.
**Calls are not batch-atomic.** Earlier chunks and successful siblings in a
failing chunk may already be committed, even when another row is a duplicate or
oversized. An oversized replacement leaves that record's previous value intact.
Every returned row is checked. Duplicate-only FAIL errors raise
`DuplicateDocumentError`; nonduplicate failures take precedence as
`DocumentStoreError`. Errors retain the native cause and available IDs/outcomes,
including `in_doubt`; transport failures can leave completion unknown.

There is no rollback or automatic mutation retry, even for idempotent writes
and deletes. A timeout/lost write
acknowledgement does **not** prove failure to commit. Inspect/reconcile state
before retrying according to your duplicate policy.

## Server-side filters and dates

Filters compile to SDK `Exp` objects with typed CDT reads, not interpolated AEL
strings or client-side filtering. Supported comparisons are `==`, `!=`, `>`,
`>=`, `<`, `<=`, `in`, and `not in`; logical nodes support `AND`, `OR`, and
`NOT` (the negation of the AND of its conditions), with short-circuit error
semantics. Membership requires a list on the right and compares whole field
values, not containment in a stored list.
Native expression variables bind field type tags and logical prefixes once,
so filter size grows linearly rather than duplicating every earlier condition
in each error branch. Non-error branches do not contribute error predicates.
Native expression-size/record-depth limits still apply; this is not an
unbounded filter language.

Document field names address Document fields. A bare non-Document field is a
legacy metadata name; use explicit `meta.person.age` for nested dictionary paths.
Dots delimit dictionary segments, not literal dots in keys; lists are not
traversed. Unknown paths/non-map intermediates are missing, and missing and
explicit null compare as `None`. Scalar booleans are distinct from numbers;
integer comparisons preserve precision above `2**53`. Whole-list/map equality
retains Python's nested numeric/bool equivalence.

Strict ISO date strings can compare equal as instants despite different offsets;
raw strings remain unchanged on return. Ordering uses date parsing, not a
lexicographic string fallback; partial dates can participate in ordering without
becoming strict-ISO equals. ISO end-of-day `24:00` can be equal to the next
midnight; it participates in ordering only on runtimes whose `datetime.fromisoformat`
accepts it. Use the next day's `00:00` for portable ordering. Fixed-offset/UTC
datetime **filter objects** and ISO strings are supported. Named/DST-sensitive
`tzinfo` objects are explicitly rejected with `FilterError`; convert to an ISO
string or fixed offset first.

Malformed filters and visited invalid ordering comparisons raise `FilterError`,
including collection-vs-number ordering (where the core utility can leak an
undocumented `TypeError`). Unvisited short-circuit branches do not raise.
Enumeration projects an error flag alongside matches. For vector retrieval
with potentially invalid ordering, a separate header-only error-predicate scan,
limited to one match, runs before Top-K so errors on unranked/vectorless records
are not hidden. That extra scan has a cost. Neither separate queries nor a scan
promise a multi-query snapshot under concurrent writes.

## Cosine retrieval and lifetime

`AerospikeEmbeddingRetriever(document_store=store)` defaults to `top_k=10`,
`filters=None`, and `filter_policy=FilterPolicy.REPLACE`. Runtime `None` keeps
the default predicate; supplied filters replace it, or are AND-combined under
`FilterPolicy.MERGE`. Runtime `top_k=None` uses the constructor limit.

The query must be a finite, nonzero dense list of the configured dimension.
`top_k` must be an integer from 1 through 1000 (not a boolean). Server predicates
execute **before** distance evaluation/ranking/limiting. Results are sorted by
raw cosine similarity descending, normally in `[-1, 1]`, with ascending native
digest order for ties, not ID/insertion order. Scores retain native floating-point
precision; they are not rounded to the authored vector's decimal notation.
At most K results are returned, possibly fewer or none. Missing/zero embeddings
are excluded. A foreign record with a malformed or incompatible search operand
(for example, a non-VECTOR bin or a vector with a different element type or
dimension) yields an unknown distance. The store requires a valid projected
distance, so those records are skipped, not coerced or reranked. See
[vector distance in the SDK 1.1.0 guide](https://github.com/aerospike/aerospike-client-python-sdk/blob/v1.1.0/docs/guide/vectors.md#vector-distance).
This does not relax the exclusive-set requirement. Each returned Document has
its score replaced by the query similarity; stored score and all other fields
remain unchanged.

This is **exhaustive scan-and-rank**, roughly O(ND) for N records and D dimensions,
not an ANN index or sublinear search. Native Top-K bounds returned candidates,
not scanned work. Count/enumeration/filter operations are also scans; evaluate
capacity and latency against your actual corpus rather than inferring scale
from the small examples.

Construction/deserialization is offline. Operations lazily warm up the needed
client, or you can call `warm_up()` / `await warm_up_async()` explicitly.
A store owns independent sync and native async clients; retrievers share their
store's lifetime. `close()` closes only sync resources, `await close_async()`
only async resources; both are idempotent and allow reopening. Async connections
must be used and closed on their owning event loop. Do not call the synchronous
SDK path on a running event-loop thread; use the async API / `Pipeline.run_async()`.

Serialization includes configuration and environment-backed Secrets, never open
clients, document data, or resolved credentials. For trusted Pipeline YAML, pass
an explicit `allowed_modules` list covering
`haystack_integrations.components.retrievers.aerospike.*` and
`haystack_integrations.document_stores.aerospike.*`; do not disable the
deserialization allowlist.

For example, this configuration-only round-trip opens no connections:

```python
from haystack import Pipeline
from haystack_integrations.components.retrievers.aerospike import AerospikeEmbeddingRetriever
from haystack_integrations.document_stores.aerospike import AerospikeDocumentStore

pipeline = Pipeline()
pipeline.add_component(
    "retriever",
    AerospikeEmbeddingRetriever(
        document_store=AerospikeDocumentStore(namespace="test", set_name="documents", embedding_dimension=3)
    ),
)
restored = Pipeline.loads(
    pipeline.dumps(),
    allowed_modules=[
        "haystack_integrations.components.retrievers.aerospike.*",
        "haystack_integrations.document_stores.aerospike.*",
    ],
)
assert restored.to_dict() == pipeline.to_dict()
```

Local tests cover payload/TTL behavior, per-ID races, partial/in-doubt writes,
filter-before-Top-K wire fields, native async event-loop progress, durable-delete
tombstones, and client close/reopen. See the actual suites:
[store](../tests/test_document_store.py),
[async/Pipeline](../tests/test_document_store_async.py),
[filters](../tests/test_filters.py), and [retriever](../tests/test_retrievers.py).
The file-backed single-node AP/RF1 test environment does not validate multi-node
connectivity, failover, or power-loss durability.

### Multi-node connectivity check

Use a healthy test cluster with at least two nodes, an AP namespace with
replication factor 1, and all [required server capabilities](#compatibility-and-scope).
Supply two different nodes accessible directly from the test runner:

```sh
AEROSPIKE_HOST=node1.example.com AEROSPIKE_PORT=3000 \
  AEROSPIKE_PEER_HOST=node2.example.com AEROSPIKE_NAMESPACE=test \
  hatch run test:integration tests/test_document_store_async.py::test_live_multinode_discovery_and_top_k
```

`AEROSPIKE_PEER_PORT` defaults to `AEROSPIKE_PORT`; set it when the ports differ.
Set `AEROSPIKE_USE_SERVICES_ALTERNATE=1` to test advertised alternate endpoints,
and supply the same authentication environment variables as for the live suite
if required. The test skips when no peer is configured and fails if either
client cannot reach the same set of at least two nodes. It uses an isolated set
and verifies writes, reads, global Top-K, and deletes across different seeds,
as well as record placement on more than one node. It does not test failover.

## CI

GitHub-hosted runners install the published dependencies and run lint, type
checks and server-independent unit tests on Linux, macOS and Windows with
Python 3.11 and 3.14. Pull-request code does not run on self-hosted runners
or receive Aerospike credentials.

For optional live tests on main pushes and scheduled runs, provide `pipx` on the
runner, set both `AEROSPIKE_CI_ENABLED` and
`AEROSPIKE_SERVER_TESTS_ENABLED` to `true` and set `AEROSPIKE_CI_RUNNER_LABELS`
to a JSON array including `self-hosted`. Supply a single-node server configured
as in the [quickstart](quickstart.md#local-test-server). The wire tests require
the node to advertise the same endpoint that the test runner uses. Override the
local test defaults with `AEROSPIKE_HOST`, `AEROSPIKE_PORT` and
`AEROSPIKE_NAMESPACE` repository variables, and use secrets
`AEROSPIKE_AUTH_USER` and `AEROSPIKE_AUTH_PASSWORD` when authentication is enabled.
