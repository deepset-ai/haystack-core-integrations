# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from haystack import Pipeline

from haystack_integrations.common.anysearch import _client
from haystack_integrations.components.fetchers.anysearch import AnySearchFetcher
from haystack_integrations.components.websearch.anysearch import (
    AnySearchBatchSearch,
    AnySearchDiscovery,
    AnySearchWebSearch,
)

_SOURCE_URL = "https://example.com/pipelines"


@pytest.fixture
def provider(monkeypatch) -> Iterator[list[tuple[str, str, dict]]]:
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(("GET", self.path, {}))
            self._reply(
                {
                    "topology_version": 25,
                    "domains": [
                        {
                            "domain": "code",
                            "sub_domains": [
                                {
                                    "sub_domain": "code.doc",
                                    "params": {
                                        "library": {"required": False},
                                        "unused_filter": {"required": False},
                                        "required_when_applicable": {"required": True},
                                    },
                                }
                            ],
                        }
                    ],
                }
            )

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(("POST", self.path, body))
            if self.path == "/v1/search":
                self._reply({"results": [{"title": "Pipeline", "url": _SOURCE_URL, "snippet": "Pipeline docs"}]})
            else:
                self._reply({"title": "Pipeline", "url": _SOURCE_URL, "content": "Extracted pipeline docs"})

        def _reply(self, data):
            payload = json.dumps({"code": 0, "data": data}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setattr(_client, "_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield requests
        finally:
            server.shutdown()
            thread.join()


def _pipeline():
    pipeline = Pipeline()
    pipeline.add_component("search", AnySearchWebSearch(api_key=None, top_k=1))
    pipeline.add_component("fetch", AnySearchFetcher(api_key=None))
    pipeline.connect("search.links", "fetch.urls")
    return Pipeline.loads(pipeline.dumps())


@pytest.mark.asyncio
@pytest.mark.parametrize("async_pipeline", [False, True])
async def test_catalog_parameters_reach_serialized_pipeline(provider, async_pipeline):
    pipeline = _pipeline()
    if async_pipeline:
        catalog = await AnySearchDiscovery(api_key=None).run_async(["code", "academic"])
    else:
        catalog = AnySearchDiscovery(api_key=None).run(["code", "academic"])
    assert catalog["topology_version"] == 25
    vertical = catalog["domains"][0]["sub_domains"][0]
    assert not vertical["params"]["library"]["required"]
    search = {
        "query": "Haystack pipelines",
        "tag": vertical["sub_domain"],
        "params": {"library": "deepset-ai/haystack", "required_when_applicable": "", "unused_filter": " "},
    }
    data = {"search": search}
    if async_pipeline:
        result = await pipeline.run_async(data)
    else:
        result = pipeline.run(data)
    assert provider.count(("GET", "/v1/sub-domains?domain=code&domain=academic", {})) == 1
    payload = next(body for method, path, body in provider if method == "POST" and path == "/v1/search")
    assert payload == {
        **search,
        "max_results": 1,
        "params": {"library": "deepset-ai/haystack", "required_when_applicable": ""},
    }
    assert ("GET", "/v1/sub-domains?domain=code", {}) in provider
    assert ("POST", "/v1/extract", {"url": _SOURCE_URL}) in provider
    document = result["fetch"]["documents"][0]
    assert document.content == "Extracted pipeline docs"
    assert document.meta["url"] == _SOURCE_URL


def test_fetch_keeps_valid_siblings_and_reports_invalid_url(provider):
    result = AnySearchFetcher().run(["https://[bad", _SOURCE_URL])
    assert result["documents"][0].meta["url"] == _SOURCE_URL
    assert result["meta"]["failures"] == [
        {"url": "https://[bad", "error": "Extraction requires a valid HTTP or HTTPS URL."}
    ]
    assert provider == [("POST", "/v1/extract", {"url": _SOURCE_URL})]


def test_explicit_null_parameter_fails_before_dispatch(provider):
    with pytest.raises(ValueError, match="must not be null"):
        AnySearchWebSearch().run("test", tag="code.doc", params={"library": None})
    assert provider == []


def test_rejects_missing_required_field_before_search(provider):
    with pytest.raises(ValueError, match="required_when_applicable"):
        AnySearchWebSearch().run("test", tag="code.doc", params={"library": "haystack"})
    assert provider == [("GET", "/v1/sub-domains?domain=code", {})]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_batch", [False, True])
async def test_batch_reuses_catalog_and_skips_invalid_search(provider, async_batch):
    batch = AnySearchBatchSearch(api_key=None)
    queries = [
        {"query": "first", "tag": "code.doc", "params": {"required_when_applicable": ""}},
        {"query": "missing", "tag": "code.doc"},
        {"query": "general"},
    ]
    result = await batch.run_async(queries) if async_batch else batch.run(queries)
    ok, missing, general = result["results"]
    assert ok["links"] == general["links"] == [_SOURCE_URL]
    assert "required_when_applicable" in missing["error"]
    assert provider.count(("GET", "/v1/sub-domains?domain=code", {})) == 1
    assert {body["query"] for method, _, body in provider if method == "POST"} == {"first", "general"}
