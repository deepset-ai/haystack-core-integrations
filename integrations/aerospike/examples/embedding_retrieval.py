# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""
Run local sync/native async Pipelines with hand-authored vectors.

Requires aerospike-sdk 1.1.0 or later and a compatible server. Validated with
Aerospike Server Enterprise 8.2.1.0; see docs/quickstart.md for setup. Only
records in a newly generated example set are deleted.
"""

import asyncio
import math
import os
from dataclasses import replace
from typing import Any
from uuid import uuid4

from haystack import Document, Pipeline

from haystack_integrations.components.retrievers.aerospike import AerospikeEmbeddingRetriever
from haystack_integrations.document_stores.aerospike import AerospikeDocumentStore


def _show_result(*, mode: str, result: dict[str, Any], expected: Document) -> None:
    documents = result["retriever"]["documents"]
    if (
        len(documents) != 1
        or not math.isclose(documents[0].score, 0.6, rel_tol=1e-6)
        or documents[0] != replace(expected, score=documents[0].score)
    ):
        msg = f"Unexpected {mode} retrieval result: {documents!r}"
        raise RuntimeError(msg)
    print(f"{mode}: {[(doc.id, round(doc.score, 2)) for doc in documents]}")  # noqa: T201


async def _retrieve_async(
    *,
    pipeline: Pipeline,
    store: AerospikeDocumentStore,
    inputs: dict[str, Any],
    documents: list[Document],
) -> None:
    try:
        _show_result(mode="async", result=await pipeline.run_async(data=inputs), expected=documents[0])
        if await store.count_documents_async() != len(documents):
            msg = "Native async count did not observe both example records."
            raise RuntimeError(msg)
    finally:
        await store.close_async()


def main() -> None:
    """
    Create an exclusive set, verify retrieval and stored payloads, then clean up its IDs.
    """
    store = AerospikeDocumentStore(
        namespace=os.environ.get("AEROSPIKE_NAMESPACE", "test"),
        set_name=f"hc_example_{uuid4().hex[:20]}",
        embedding_dimension=3,
        host=os.environ.get("AEROSPIKE_HOST", "127.0.0.1"),
        port=int(os.environ.get("AEROSPIKE_PORT", "3300")),
    )
    documents = [
        Document(
            id="match",
            content="Local example",
            embedding=[0.6, 0.8, 0.0],
            meta={"kind": "local"},
            score=42.0,
        ),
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
    try:
        store.write_documents(documents=documents)
        _show_result(mode="sync", result=pipeline.run(data=inputs), expected=documents[0])
        asyncio.run(_retrieve_async(pipeline=pipeline, store=store, inputs=inputs, documents=documents))
        stored = store.filter_documents(filters={"field": "id", "operator": "==", "value": "match"})
        if stored != documents[:1]:
            msg = "Retrieval changed the stored payload/score."
            raise RuntimeError(msg)
    finally:
        try:
            store.delete_documents(document_ids=[doc.id for doc in documents])
            if store.count_documents() != 0:
                msg = "Example cleanup left live records in its exclusive set."
                raise RuntimeError(msg)
        finally:
            store.close()


if __name__ == "__main__":
    main()
