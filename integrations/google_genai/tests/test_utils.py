# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
from google.genai import types
from haystack.utils import Secret

from haystack_integrations.common.google_genai.utils import _get_client


def test_get_client_invalid_api_raises():
    with pytest.raises(ValueError):
        _get_client(
            api_key=Secret.from_token("test-api-key"), api="invalid", vertex_ai_project=None, vertex_ai_location=None
        )


def test_get_client_vertex_no_credentials_raises(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    api_key = Secret.from_env_var("GOOGLE_API_KEY", strict=False)
    with pytest.raises(ValueError):
        _get_client(api_key=api_key, api="vertex", vertex_ai_project=None, vertex_ai_location=None)


def test_get_client_vertex_project_and_location(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    api_key = Secret.from_env_var("GOOGLE_API_KEY", strict=False)

    with patch("haystack_integrations.common.google_genai.utils.Client") as mock_client:
        client = _get_client(
            api_key=api_key, api="vertex", vertex_ai_project="test-project", vertex_ai_location="test-location"
        )
        mock_client.assert_called_once()
        _, kwargs = mock_client.call_args
        assert kwargs["vertexai"] is True
        assert kwargs["project"] == "test-project"
        assert kwargs["location"] == "test-location"
        assert isinstance(kwargs["http_options"], types.HttpOptions)
        assert kwargs["http_options"].headers is not None
        assert kwargs["http_options"].headers["user-agent"].startswith("google-genai-haystack")
    assert client is not None


def test_get_client_vertex_api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-api-key")
    api_key = Secret.from_env_var("GOOGLE_API_KEY", strict=False)

    with patch("haystack_integrations.common.google_genai.utils.Client") as mock_client:
        client = _get_client(api_key=api_key, api="vertex", vertex_ai_project=None, vertex_ai_location=None)
        mock_client.assert_called_once()
        _, kwargs = mock_client.call_args
        assert kwargs["vertexai"] is True
        assert kwargs["api_key"] == "test-api-key"
        assert isinstance(kwargs["http_options"], types.HttpOptions)
        assert kwargs["http_options"].headers is not None
        assert kwargs["http_options"].headers["user-agent"].startswith("google-genai-haystack")
    assert client is not None


def test_get_client_gemini_api_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")
    api_key = Secret.from_env_var("GEMINI_API_KEY", strict=False)

    with patch("haystack_integrations.common.google_genai.utils.Client") as mock_client:
        client = _get_client(api_key=api_key, api="gemini", vertex_ai_project=None, vertex_ai_location=None)
        mock_client.assert_called_once()
        _, kwargs = mock_client.call_args
        assert kwargs["api_key"] == "test-api-key"
        assert isinstance(kwargs["http_options"], types.HttpOptions)
        assert kwargs["http_options"].headers is not None
        assert kwargs["http_options"].headers["user-agent"].startswith("google-genai-haystack")
    assert client is not None


def test_get_async_client(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")
    api_key = Secret.from_env_var("GEMINI_API_KEY", strict=False)

    with patch("haystack_integrations.common.google_genai.utils.Client") as mock_client:
        client = _get_client(
            api_key=api_key,
            api="gemini",
            vertex_ai_project=None,
            vertex_ai_location=None,
            async_client=True,
        )

    assert client is mock_client.return_value.aio


def test_get_client_gemini_api_key_no_env_var_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    api_key = Secret.from_env_var("GEMINI_API_KEY", strict=False)
    with pytest.raises(ValueError):
        _get_client(api_key=api_key, api="gemini", vertex_ai_project=None, vertex_ai_location=None)


def test_get_client_forwards_timeout_and_max_retries(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")
    api_key = Secret.from_env_var("GEMINI_API_KEY", strict=False)

    with patch("haystack_integrations.common.google_genai.utils.Client") as mock_client:
        client = _get_client(
            api_key=api_key,
            api="gemini",
            vertex_ai_project=None,
            vertex_ai_location=None,
            timeout=30.0,
            max_retries=5,
        )
        mock_client.assert_called_once()
        _, kwargs = mock_client.call_args
        assert kwargs["api_key"] == "test-api-key"
        assert "http_options" in kwargs
        assert isinstance(kwargs["http_options"], types.HttpOptions)
        assert kwargs["http_options"].headers is not None
        assert kwargs["http_options"].headers["user-agent"].startswith("google-genai-haystack")
        assert kwargs["http_options"].timeout == 30000
        assert kwargs["http_options"].retry_options is not None
        assert kwargs["http_options"].retry_options.attempts == 6
    assert client is not None
