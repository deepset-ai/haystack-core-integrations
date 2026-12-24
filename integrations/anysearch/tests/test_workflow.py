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
_FILING_URL = "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm"
_FILING_METADATA = json.dumps({"finalLink": _FILING_URL, "formType": "10-K"})
_FILING_SEARCH = {
    "query": "Apple 10-K filed November 1, 2024",
    "tag": "finance.fundamental",
    "params": {
        "market": "US",
        "type": "regulatory_filing",
        "symbol": "AAPL",
        "document_type": "10-K",
        "date_range": "2024-11-01..2024-11-01",
    },
}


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
                                        "required_when_applicable": {
                                            "required": True,
                                            "description": "Required when library=haystack: a documented filter.",
                                        },
                                    },
                                }
                            ],
                        },
                        {
                            "domain": "finance",
                            "sub_domains": [
                                {
                                    "sub_domain": "finance.fundamental",
                                    "params": {
                                        "market": {"required": True},
                                        "type": {"required": True},
                                        "symbol": {"required": True},
                                        "report_period": {"required": False},
                                        "date_range": {
                                            "required": False,
                                            "description": "Two inclusive dates YYYY-MM-DD..YYYY-MM-DD, no open ends. "
                                            "Required only for US regulatory_filing by filing date; omit report_period "
                                            "there. Invalid for CN holder, all other market/types, fiscal "
                                            "report-period selection and current fund_holding snapshots.",
                                        },
                                        "document_type": {
                                            "required": False,
                                            "description": "Required when market=US,type=regulatory_filing: "
                                            "annual or 10-K selects exact 10-K. Omit for every other type.",
                                        },
                                    },
                                }
                            ],
                        },
                    ],
                }
            )

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(("POST", self.path, body))
            if self.path == "/v1/search" and body.get("tag") == "finance.fundamental":
                self._reply({"results": [{"title": "Apple 10-K", "url": "", "metadata": _FILING_METADATA}]})
            elif self.path == "/v1/search":
                self._reply({"results": [{"title": "Pipeline", "url": _SOURCE_URL, "snippet": "Pipeline docs"}]})
            else:
                self._reply({"title": "Pipeline", "url": body["url"], "content": "Extracted pipeline docs"})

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


@pytest.mark.parametrize("field", ["document_type", "date_range", "symbol"])
def test_filing_search_rejects_missing_applicable_filter(provider, field):
    params = _FILING_SEARCH["params"].copy()
    if field != "symbol":
        del params[field]
    else:
        params[field] = ""
    with pytest.raises(ValueError, match=rf"Missing required AnySearch parameters.*{field}"):
        AnySearchWebSearch(api_key=None).run(**{**_FILING_SEARCH, "params": params})
    assert provider == [("GET", "/v1/sub-domains?domain=finance", {})]


def test_search_omits_inapplicable_filing_filters_for_overview(provider):
    params = {**_FILING_SEARCH["params"], "type": "overview"}
    AnySearchWebSearch(api_key=None).run(**{**_FILING_SEARCH, "params": params})
    _, _, payload = provider[-1]
    assert payload["params"] == {"market": "US", "type": "overview", "symbol": "AAPL"}


def test_serialized_pipeline_extracts_filing_url_from_metadata(provider):
    search = {**_FILING_SEARCH, "params": {**_FILING_SEARCH["params"], "report_period": "2024"}}
    result = _pipeline().run({"search": search}, include_outputs_from={"search"})
    (request,) = [body for method, path, body in provider if method == "POST" and path == "/v1/search"]
    assert request["params"] == _FILING_SEARCH["params"]
    assert result["search"]["links"] == [_FILING_URL]
    assert result["search"]["documents"][0].meta == {
        "title": "Apple 10-K",
        "url": _FILING_URL,
        "metadata": _FILING_METADATA,
    }
    assert [(path, body) for method, path, body in provider if method == "POST" and path == "/v1/extract"] == [
        ("/v1/extract", {"url": _FILING_URL})
    ]
    assert result["fetch"]["documents"][0].meta["url"] == _FILING_URL


@pytest.mark.asyncio
@pytest.mark.parametrize("async_batch", [False, True])
async def test_batch_reuses_catalog_and_skips_invalid_search(provider, async_batch):
    batch = AnySearchBatchSearch(api_key=None)
    queries = [
        {"query": "first", "tag": "code.doc", "params": {"library": "other", "required_when_applicable": ""}},
        {"query": "missing", "tag": "code.doc"},
        {"query": "general"},
    ]
    result = await batch.run_async(queries) if async_batch else batch.run(queries)
    ok, missing, general = result["results"]
    assert ok["links"] == general["links"] == [_SOURCE_URL]
    assert "required_when_applicable" in missing["error"]
    assert provider.count(("GET", "/v1/sub-domains?domain=code", {})) == 1
    assert {body["query"] for method, _, body in provider if method == "POST"} == {"first", "general"}


@pytest.mark.asyncio
@pytest.mark.parametrize("async_batch", [False, True])
async def test_batch_uses_filing_url_and_rejects_blank_required_filter(provider, async_batch):
    batch = AnySearchBatchSearch(api_key=None)
    blank_form = {**_FILING_SEARCH, "params": {**_FILING_SEARCH["params"], "document_type": ""}}
    missing_date = {
        **_FILING_SEARCH,
        "params": {k: v for k, v in _FILING_SEARCH["params"].items() if k != "date_range"},
    }
    queries = [blank_form, _FILING_SEARCH, missing_date]
    result = await batch.run_async(queries) if async_batch else batch.run(queries)

    rejected_form, accepted, rejected_date = result["results"]
    assert "document_type" in rejected_form["error"]
    assert "date_range" in rejected_date["error"]
    assert accepted["links"] == [_FILING_URL]
    assert accepted["documents"][0].meta["url"] == _FILING_URL
    assert [body["params"] for method, _, body in provider if method == "POST"] == [_FILING_SEARCH["params"]]
