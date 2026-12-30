# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import httpx
import pytest

from haystack_integrations.common.anysearch import _client
from haystack_integrations.components.fetchers.anysearch import AnySearchFetcher

_SOURCE_URL = "https://example.com/pipelines"


@pytest.mark.asyncio
@pytest.mark.parametrize("async_fetch", [False, True])
@pytest.mark.parametrize("marker", ["", "...(content truncated)"], ids=["unmarked", "marked"])
async def test_fetch_preserves_extraction_length_boundary(monkeypatch, marker, async_fetch):
    original = "界" * (50_000 - len(marker)) + marker

    def request(**kwargs):
        assert kwargs["json"] == {"url": _SOURCE_URL}
        return httpx.Response(200, json={"code": 0, "data": {"url": _SOURCE_URL, "content": original}})

    async def request_async(**kwargs):
        return request(**kwargs)

    monkeypatch.setattr(_client, "request_with_retry", request)
    monkeypatch.setattr(_client, "async_request_with_retry", request_async)
    fetcher = AnySearchFetcher()
    result = await fetcher.run_async([_SOURCE_URL]) if async_fetch else fetcher.run([_SOURCE_URL])
    (document,) = result["documents"]
    assert len(document.content) == 50_000
    assert document.content == original
    assert document.meta["url"] == _SOURCE_URL
