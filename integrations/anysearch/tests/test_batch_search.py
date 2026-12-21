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
