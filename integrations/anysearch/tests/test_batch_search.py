# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from threading import Event

import httpx
import pytest
from haystack.tools import ComponentTool
from haystack.utils import Secret

from haystack_integrations.common.anysearch import _client
from haystack_integrations.components.websearch.anysearch import AnySearchBatchSearch

_QUERIES = [{"query": "first"}, {"query": "second", "top_k": 2}]


def _reply(query):
    if query == "first":
        return httpx.Response(
            200, json={"code": 0, "data": {"results": [{"url": "https://example.com/first", "snippet": "first"}]}}
        )
    return httpx.Response(400, json={"code": -1, "error_code": "BAD_QUERY", "request_id": "second-id"})


def _assert_results(output):
    first, second = output["results"]
    assert first["links"] == ["https://example.com/first"]
    assert first["error"] is None
    assert second["documents"] == second["links"] == []
    assert "BAD_QUERY" in second["error"]
    assert "second-id" in second["error"]


def test_sync_batch_overlaps_and_keeps_order(monkeypatch):
    second_done = Event()

    def request(**kwargs):
        payload = kwargs["json"]
        if payload["query"] == "first":
            assert second_done.wait(timeout=5)
        else:
            assert payload["max_results"] == 2
            second_done.set()
        return _reply(payload["query"])

    monkeypatch.setattr(_client, "request_with_retry", request)
    _assert_results(AnySearchBatchSearch().run(_QUERIES))


@pytest.mark.asyncio
async def test_async_batch_overlaps_and_keeps_order(monkeypatch):
    second_done = asyncio.Event()

    async def request(**kwargs):
        query = kwargs["json"]["query"]
        if query == "first":
            await asyncio.wait_for(second_done.wait(), timeout=5)
        else:
            second_done.set()
        return _reply(query)

    monkeypatch.setattr(_client, "async_request_with_retry", request)
    _assert_results(await AnySearchBatchSearch().run_async(_QUERIES))


@pytest.mark.parametrize("count", [0, 6])
def test_invalid_batch_size_fails_before_dispatch(count):
    with pytest.raises(ValueError, match="between 1 and 5"):
        AnySearchBatchSearch().run([{"query": "test"}] * count)


def test_batch_tool_accepts_typed_queries_and_reports_all_failures(monkeypatch):
    def request(**kwargs):
        return _reply(kwargs["json"]["query"])

    monkeypatch.setattr(_client, "request_with_retry", request)
    tool = ComponentTool(component=AnySearchBatchSearch())
    result = tool.invoke(queries=[{"query": "second"}, {"query": ""}])
    assert len(result["results"]) == 2
    assert "BAD_QUERY" in result["results"][0]["error"]
    assert "blank" in result["results"][1]["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_batch", [False, True])
async def test_batch_failed_warm_up_is_a_configuration_error(monkeypatch, async_batch):
    monkeypatch.delenv("ANYSEARCH_STRICT_TEST_KEY", raising=False)
    batch = AnySearchBatchSearch(api_key=Secret.from_env_var("ANYSEARCH_STRICT_TEST_KEY"))
    with pytest.raises(ValueError, match="ANYSEARCH_STRICT_TEST_KEY"):
        if async_batch:
            await batch.run_async(_QUERIES)
        else:
            batch.run(_QUERIES)


def test_catalog_failure_affects_only_vertical_queries(monkeypatch):
    def request(**kwargs):
        if kwargs["method"] == "GET":
            return httpx.Response(502, json={"code": -1, "request_id": "catalog-id"})
        return _reply(kwargs["json"]["query"])

    monkeypatch.setattr(_client, "request_with_retry", request)
    result = AnySearchBatchSearch().run([{"query": "vertical", "tag": "code.doc"}, {"query": "first"}])
    vertical, general = result["results"]
    assert "catalog-id" in vertical["error"]
    assert general["links"] == ["https://example.com/first"]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_batch", [False, True])
async def test_unknown_domain_does_not_block_other_verticals(monkeypatch, async_batch):
    catalog_calls = []

    def request(**kwargs):
        if kwargs["method"] == "GET":
            domains = tuple(value for _, value in kwargs["params"])
            catalog_calls.append(domains)
            if "unknown" in domains:
                return httpx.Response(400, json={"code": -1, "request_id": "bad-domain"})
            data = {"domains": [{"domain": "code", "sub_domains": [{"sub_domain": "code.doc"}]}]}
            return httpx.Response(200, json={"code": 0, "data": data})
        return _reply(kwargs["json"]["query"])

    async def request_async(**kwargs):
        return request(**kwargs)

    monkeypatch.setattr(_client, "request_with_retry", request)
    monkeypatch.setattr(_client, "async_request_with_retry", request_async)
    batch = AnySearchBatchSearch()
    queries = [
        {"query": "first", "tag": "code.doc"},
        {"query": "failed", "tag": "unknown.domain"},
        {"query": "first"},
    ]
    outcome = await batch.run_async(queries) if async_batch else batch.run(queries)
    vertical, unknown, general = outcome["results"]

    assert vertical["links"] == general["links"] == ["https://example.com/first"]
    assert "bad-domain" in unknown["error"]
    assert catalog_calls[0] == ("code", "unknown")
    assert set(catalog_calls[1:]) == {("code",), ("unknown",)}
