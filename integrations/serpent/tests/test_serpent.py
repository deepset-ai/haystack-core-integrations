from unittest.mock import patch

import pytest

from haystack_integrations.components.websearch.serpent import SerpentWebSearch


def test_documents(monkeypatch):
    monkeypatch.setenv("SERPENT_API_KEY", "test-only-key")
    search = SerpentWebSearch(country="de", limit=1)
    assert "test-only-key" not in str(search.to_dict())
    restored = SerpentWebSearch.from_dict(search.to_dict())
    with patch("requests.get") as get:
        get.return_value.status_code = 200
        get.return_value.json.return_value = {
            "results": {"organic": [None, {"title": "Guide", "snippet": "Details", "position": 2}, {"title": "More"}]}
        }
        docs = restored.run(query="passes")["documents"]
        assert len(docs) == 1
        assert docs[0].content == "Details"
        assert docs[0].meta == {"title": "Guide", "position": 2, "country": "de"}
        assert get.call_args.kwargs["headers"]["X-API-Key"] == "test-only-key"
        get.return_value.status_code = 200
        get.return_value.json.return_value = {"results": {"organic": []}}
        assert restored.run(query="empty") == {"documents": []}
        get.return_value.json.return_value = {"success": False}
        with pytest.raises(ValueError):
            restored.run(query="error")


def test_invalid_limit():
    with pytest.raises(ValueError):
        SerpentWebSearch(limit=0)


def test_redirect_and_http_error(monkeypatch):
    monkeypatch.setenv("SERPENT_API_KEY", "test-only-key")
    tool = SerpentWebSearch()
    with patch("requests.get") as get:
        get.return_value.status_code = 302
        get.return_value.json.return_value = {"results": []}
        with pytest.raises(ValueError):
            tool.run(query="rail")
        assert get.call_args.kwargs["allow_redirects"] is False
        get.return_value.raise_for_status.side_effect = RuntimeError("request failed")
        with pytest.raises(RuntimeError):
            tool.run(query="rail")
