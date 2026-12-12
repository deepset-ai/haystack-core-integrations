# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from haystack import Document
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.utils import Secret

from haystack_integrations.components.converters.importly import ImportlyTranscriber

MODULE = "haystack_integrations.components.converters.importly.transcriber"

COMPLETED = {
    "success": True,
    "data": {
        "jobId": "job-1",
        "status": "completed",
        "result": {"text": "a few years ago I felt like I was stuck", "language": "en", "duration": 207},
    },
}
QUEUED = {"success": True, "data": {"jobId": "job-1", "status": "queued"}}
FAILED = {
    "success": True,
    "data": {"jobId": "job-1", "status": "failed", "message": "no captions", "code": "TRANSCRIPTION_PROVIDER_REQUIRED"},
}


def _mock_response(body):
    response = MagicMock()
    response.json.return_value = body
    return response


class TestImportlyTranscriber:
    def test_init_default(self, monkeypatch):
        monkeypatch.setenv("IMPORTLY_API_KEY", "test-key")
        tr = ImportlyTranscriber()
        assert tr.mode == "auto"
        assert tr.max_cost_dollars is None
        assert tr.base_url == "https://api.importly.io"
        assert tr.timeout == 60
        assert tr.max_retries == 3
        assert tr.poll_interval == 3.0
        assert tr.poll_timeout == 300.0
        assert tr.api_key.resolve_value() == "test-key"

    def test_init_with_params(self):
        tr = ImportlyTranscriber(
            api_key=Secret.from_token("custom-key"),
            mode="ai",
            max_cost_dollars=0.5,
            base_url="https://example.test",
            timeout=30,
            max_retries=5,
            poll_interval=1.0,
            poll_timeout=120.0,
        )
        assert tr.mode == "ai"
        assert tr.max_cost_dollars == 0.5
        assert tr.base_url == "https://example.test"
        assert tr.timeout == 30
        assert tr.max_retries == 5
        assert tr.poll_interval == 1.0
        assert tr.poll_timeout == 120.0

    def test_init_invalid_mode(self):
        with pytest.raises(ValueError, match="mode must be one of"):
            ImportlyTranscriber(api_key=Secret.from_token("k"), mode="verbatim")

    def test_to_dict(self, monkeypatch):
        monkeypatch.setenv("IMPORTLY_API_KEY", "test-key")
        tr = ImportlyTranscriber(mode="ai", max_cost_dollars=0.5, timeout=30)
        data = component_to_dict(tr, "ImportlyTranscriber")
        assert data["type"] == f"{MODULE}.ImportlyTranscriber"
        assert data["init_parameters"]["mode"] == "ai"
        assert data["init_parameters"]["max_cost_dollars"] == 0.5
        assert data["init_parameters"]["timeout"] == 30
        assert data["init_parameters"]["api_key"] == {
            "env_vars": ["IMPORTLY_API_KEY"],
            "strict": True,
            "type": "env_var",
        }

    def test_from_dict(self, monkeypatch):
        monkeypatch.setenv("IMPORTLY_API_KEY", "test-key")
        data = {
            "type": f"{MODULE}.ImportlyTranscriber",
            "init_parameters": {
                "mode": "captions",
                "max_cost_dollars": 1.0,
                "base_url": "https://example.test",
                "timeout": 45,
                "max_retries": 2,
                "poll_interval": 2.0,
                "poll_timeout": 60.0,
                "api_key": {"env_vars": ["IMPORTLY_API_KEY"], "strict": True, "type": "env_var"},
            },
        }
        tr = component_from_dict(ImportlyTranscriber, data, "ImportlyTranscriber")
        assert tr.mode == "captions"
        assert tr.max_cost_dollars == 1.0
        assert tr.base_url == "https://example.test"
        assert tr.timeout == 45
        assert tr.max_retries == 2
        assert tr.api_key.resolve_value() == "test-key"

    def test_run_returns_document(self, monkeypatch):
        monkeypatch.setenv("IMPORTLY_API_KEY", "test-key")
        tr = ImportlyTranscriber()
        with patch(f"{MODULE}.request_with_retry", return_value=_mock_response(COMPLETED)) as mock_req:
            result = tr.run(sources=["https://youtu.be/UNP03fDSj1U"])
        assert mock_req.call_count == 1  # already completed, no poll
        docs = result["documents"]
        assert len(docs) == 1
        assert isinstance(docs[0], Document)
        assert docs[0].content == "a few years ago I felt like I was stuck"
        assert docs[0].meta["url"] == "https://youtu.be/UNP03fDSj1U"
        assert docs[0].meta["language"] == "en"
        assert docs[0].meta["duration"] == 207

    def test_run_submits_mode_and_cost(self, monkeypatch):
        monkeypatch.setenv("IMPORTLY_API_KEY", "test-key")
        tr = ImportlyTranscriber(mode="ai", max_cost_dollars=0.5)
        with patch(f"{MODULE}.request_with_retry", return_value=_mock_response(COMPLETED)) as mock_req:
            tr.run(sources=["https://youtu.be/UNP03fDSj1U"])
        body = mock_req.call_args.kwargs["json"]
        assert body == {"url": "https://youtu.be/UNP03fDSj1U", "mode": "ai", "maxCostDollars": 0.5}

    def test_run_polls_until_complete(self, monkeypatch):
        monkeypatch.setenv("IMPORTLY_API_KEY", "test-key")
        tr = ImportlyTranscriber(poll_interval=0)
        with patch(
            f"{MODULE}.request_with_retry",
            side_effect=[_mock_response(QUEUED), _mock_response(COMPLETED)],
        ) as mock_req:
            result = tr.run(sources=["https://youtu.be/UNP03fDSj1U"])
        assert mock_req.call_count == 2  # submit, then one status poll
        assert mock_req.call_args.kwargs["params"] == {"id": "job-1"}
        assert result["documents"][0].content.startswith("a few years ago")

    def test_run_meta_single_dict(self, monkeypatch):
        monkeypatch.setenv("IMPORTLY_API_KEY", "test-key")
        tr = ImportlyTranscriber()
        with patch(f"{MODULE}.request_with_retry", return_value=_mock_response(COMPLETED)):
            result = tr.run(sources=["https://youtu.be/UNP03fDSj1U"], meta={"source": "podcast"})
        assert result["documents"][0].meta["source"] == "podcast"
        assert result["documents"][0].meta["language"] == "en"

    def test_run_skips_failed_job(self, monkeypatch):
        monkeypatch.setenv("IMPORTLY_API_KEY", "test-key")
        tr = ImportlyTranscriber()
        with patch(f"{MODULE}.request_with_retry", return_value=_mock_response(FAILED)):
            result = tr.run(sources=["https://youtu.be/UNP03fDSj1U"])
        assert result["documents"] == []

    def test_run_skips_on_http_error(self, monkeypatch):
        monkeypatch.setenv("IMPORTLY_API_KEY", "test-key")
        tr = ImportlyTranscriber()
        response = MagicMock()
        response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "402 Payment Required", request=MagicMock(), response=MagicMock()
        )
        with patch(f"{MODULE}.request_with_retry", return_value=response):
            result = tr.run(sources=["https://youtu.be/UNP03fDSj1U"])
        assert result["documents"] == []

    def test_run_one_bad_one_good(self, monkeypatch):
        monkeypatch.setenv("IMPORTLY_API_KEY", "test-key")
        tr = ImportlyTranscriber()
        with patch(
            f"{MODULE}.request_with_retry",
            side_effect=[_mock_response(FAILED), _mock_response(COMPLETED)],
        ):
            result = tr.run(sources=["https://bad.test/x", "https://youtu.be/UNP03fDSj1U"])
        assert len(result["documents"]) == 1
        assert result["documents"][0].meta["url"] == "https://youtu.be/UNP03fDSj1U"

    @pytest.mark.asyncio
    async def test_run_async_returns_document(self, monkeypatch):
        monkeypatch.setenv("IMPORTLY_API_KEY", "test-key")
        tr = ImportlyTranscriber()
        with patch(
            f"{MODULE}.async_request_with_retry",
            new_callable=AsyncMock,
            return_value=_mock_response(COMPLETED),
        ):
            result = await tr.run_async(sources=["https://youtu.be/UNP03fDSj1U"])
        assert len(result["documents"]) == 1
        assert result["documents"][0].meta["language"] == "en"

    @pytest.mark.skipif(
        not os.environ.get("IMPORTLY_API_KEY"),
        reason="Export IMPORTLY_API_KEY to run integration tests.",
    )
    @pytest.mark.integration
    def test_run_integration(self):
        tr = ImportlyTranscriber(api_key=Secret.from_env_var("IMPORTLY_API_KEY"))
        result = tr.run(sources=["https://www.youtube.com/watch?v=UNP03fDSj1U"])
        assert len(result["documents"]) == 1
        assert isinstance(result["documents"][0].content, str)
        assert result["documents"][0].content

    @pytest.mark.skipif(
        not os.environ.get("IMPORTLY_API_KEY"),
        reason="Export IMPORTLY_API_KEY to run integration tests.",
    )
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_run_async_integration(self):
        tr = ImportlyTranscriber(api_key=Secret.from_env_var("IMPORTLY_API_KEY"))
        result = await tr.run_async(sources=["https://www.youtube.com/watch?v=UNP03fDSj1U"])
        assert len(result["documents"]) == 1
        assert result["documents"][0].content
