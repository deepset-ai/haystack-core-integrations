# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import httpx
import pytest

from haystack_integrations.common.anysearch import _client
from haystack_integrations.components.websearch.anysearch import AnySearchWebSearch


@pytest.mark.parametrize("unusable", [{"finalLink": "file:///tmp/other"}, "{broken", "[]"])
def test_general_search_maps_request_and_results(monkeypatch, unusable):
    monkeypatch.delenv("ANYSEARCH_API_KEY", raising=False)
    alternate = {"finalLink": "https://example.com/alternate"}
    filing = {"finalLink": "https://example.com/filing"}

    def request(**kwargs):
        assert kwargs["url"] == "https://api.anysearch.com/v1/search"
        assert kwargs["method"] == "POST"
        assert kwargs["attempts"] == 1
        assert kwargs["json"] == {"query": "Haystack pipelines", "max_results": 3}
        assert "Authorization" not in kwargs["headers"]
        assert kwargs["headers"]["X-Anysearch-Client"].startswith("haystack/")
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": {
                    "results": [
                        {
                            "title": "Pipelines",
                            "url": "https://example.com/docs",
                            "content": "Full text",
                            "metadata": alternate,
                        },
                        {"title": "Other", "url": "https://[bad", "snippet": "A snippet", "metadata": unusable},
                        {"title": "Filing", "url": "", "metadata": filing},
                    ]
                },
            },
        )

    monkeypatch.setattr(_client, "request_with_retry", request)
    result = AnySearchWebSearch().run(query="Haystack pipelines", top_k=3)

    assert result["links"] == ["https://example.com/docs", filing["finalLink"]]
    assert [doc.content for doc in result["documents"]] == ["Full text", "A snippet", ""]
    assert result["documents"][0].meta == {
        "title": "Pipelines",
        "url": "https://example.com/docs",
        "metadata": alternate,
    }
    assert result["documents"][1].meta == {"title": "Other", "metadata": unusable}
    assert result["documents"][2].meta == {"title": "Filing", "url": filing["finalLink"], "metadata": filing}


def test_vertical_search_uses_changed_requirements(monkeypatch):
    schema = iter([False, True])
    calls = []

    def request(**kwargs):
        calls.append(kwargs["method"])
        if kwargs["method"] == "GET":
            params = {"library": {"required": next(schema)}}
            data = {"domains": [{"domain": "code", "sub_domains": [{"sub_domain": "code.doc", "params": params}]}]}
        else:
            assert "params" not in kwargs["json"]
            data = {"results": []}
        return httpx.Response(200, json={"code": 0, "data": data})

    monkeypatch.setattr(_client, "request_with_retry", request)
    search = AnySearchWebSearch()
    assert search.run("test", tag="code.doc", params={"library": ""}) == {"documents": [], "links": []}
    with pytest.raises(ValueError, match=r"Missing required AnySearch parameters.*library"):
        search.run("test", tag="code.doc")
    assert calls == ["GET", "POST", "GET"]
