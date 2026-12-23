# aerospike-haystack

[Aerospike](https://aerospike.com/) Document Store and embedding retriever for
[Haystack](https://haystack.deepset.ai/) 3.6.0 or later, using `aerospike-sdk` 1.1.0 or later.
The integration was validated with Aerospike Server Enterprise 8.2.1.0.
It requires native VECTOR, distance expressions, query operation projection,
native Top-K, and durable deletion. Community Edition is not supported.

## Usage

- [Quickstart](docs/quickstart.md): local prerequisites, a Docker command,
  and a complete example without model downloads or provider API keys.
- [Design and operational contract](docs/design.md): storage, filters, exhaustive
  cosine search, duplicate policies, partial failures, and connection lifetime.
- [Runnable example](examples/embedding_retrieval.py): `Pipeline.run()` and native
  `Pipeline.run_async()` with hand-authored vectors and owned-record cleanup.

The public APIs are `haystack_integrations.document_stores.aerospike.AerospikeDocumentStore`
and `haystack_integrations.components.retrievers.aerospike.AerospikeEmbeddingRetriever`.
They implement native sync/async CRUD, server-side metadata filters, and cosine
Top-K. Retrieval is exhaustive scan-and-rank, **not ANN**.

## Development

Run from `integrations/aerospike/` with [Hatch](https://hatch.pypa.io/).
If you used the earlier private SDK bootstrap, move aside its local `hatch.toml`
and `.local-constraints.txt` overrides and recreate the Hatch environment to
test with the published dependencies.

Unit tests need no server; the TLS configuration tests require the OpenSSL CLI.
For live tests, provision a compatible server with
namespace `test`; the [quickstart](docs/quickstart.md#local-test-server) explains
the test configuration. Require connectivity so unavailable infrastructure fails
rather than being reported as skipped:

```sh
hatch run test:unit
AEROSPIKE_PORT=3300 AEROSPIKE_REQUIRE_SERVER=1 hatch run test:integration
hatch run test:types
hatch run fmt-check
hatch run docs:build
```

`AEROSPIKE_HOST` and `AEROSPIKE_NAMESPACE` override the live-test defaults
`127.0.0.1` and `test`. The package does not provision a namespace or download a
server image.
Live tests preserve supplied authentication credentials; unset or empty
`AEROSPIKE_AUTH_USER`/`AEROSPIKE_AUTH_PASSWORD` pairs select unauthenticated local
tests, while a partially supplied pair fails. See the
[CI setup](docs/design.md#ci) for hosted validation and optional live testing.

## License

`aerospike-haystack` is distributed under the terms of the
[Apache-2.0](LICENSE.txt) license.
