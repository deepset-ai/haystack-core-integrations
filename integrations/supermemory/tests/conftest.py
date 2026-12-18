# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock, Mock, patch

import pytest

from haystack_integrations.memory_stores.supermemory import SupermemoryMemoryStore


@pytest.fixture
def mock_supermemory_class():
    with patch("haystack_integrations.memory_stores.supermemory.memory_store.Supermemory") as mock_cls:
        mock_cls.return_value = Mock()
        yield mock_cls


@pytest.fixture
def mock_supermemory_client(mock_supermemory_class):
    return mock_supermemory_class.return_value


@pytest.fixture
def mock_async_supermemory_class():
    with patch("haystack_integrations.memory_stores.supermemory.memory_store.AsyncSupermemory") as mock_cls:
        mock_cls.return_value = AsyncMock()
        yield mock_cls


@pytest.fixture
def mock_async_supermemory_client(mock_async_supermemory_class):
    return mock_async_supermemory_class.return_value


@pytest.fixture
def store(monkeypatch, mock_supermemory_client, mock_async_supermemory_client):  # noqa: ARG001
    monkeypatch.setenv("SUPERMEMORY_API_KEY", "test-key")
    return SupermemoryMemoryStore()


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def is_async(request):
    return request.param


@pytest.fixture
def client(is_async, mock_supermemory_client, mock_async_supermemory_client):
    return mock_async_supermemory_client if is_async else mock_supermemory_client


@pytest.fixture
def call(is_async):
    async def _call(obj, method, *args, **kwargs):
        if is_async:
            return await getattr(obj, f"{method}_async")(*args, **kwargs)
        return getattr(obj, method)(*args, **kwargs)

    return _call


@pytest.fixture
def mock_store_method(store, is_async):
    def _mock(name, return_value=None):
        mock = AsyncMock(return_value=return_value) if is_async else Mock(return_value=return_value)
        setattr(store, f"{name}_async" if is_async else name, mock)
        return mock

    return _mock
