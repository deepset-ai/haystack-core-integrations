# SPDX-FileCopyrightText: 2024-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
from collections.abc import Generator
from typing import Any

import pytest
from haystack.utils import Secret
from requests_mock import Mocker

from haystack_integrations.utils.nvidia import Model, NimBackend

from .provider_outage import get_outage_reason


class MockBackend(NimBackend):
    def __init__(self, model: str, api_key: Secret | None = None, model_kwargs: dict[str, Any] | None = None):
        api_key = api_key or Secret.from_env_var("NVIDIA_API_KEY")
        super().__init__(api_url="", model=model, api_key=api_key, model_kwargs=model_kwargs or {})

    def embed(self, texts):
        inputs = texts
        data = [[0.1, 0.2, 0.3] for i in range(len(inputs))]
        return data, {"usage": {"total_tokens": 4, "prompt_tokens": 4}}

    def models(self):
        return [Model(id="aa")]

    def generate(self) -> tuple[list[str], list[dict[str, Any]]]:
        return (
            ["This is a mocked response."],
            [{"role": "assistant", "usage": {"prompt_tokens": 5, "total_tokens": 10, "completion_tokens": 5}}],
        )


@pytest.fixture
def mock_local_models(requests_mock: Mocker) -> None:
    requests_mock.get(
        "http://localhost:8080/v1/models",
        json={
            "data": [
                {
                    "id": "model1",
                    "object": "model",
                    "created": 1234567890,
                    "owned_by": "OWNER",
                    "root": "model1",
                },
            ]
        },
    )


@pytest.fixture(autouse=True)
def allow_deserialization_of_test_modules(monkeypatch):
    """
    haystack-ai >= 3.0 refuses to deserialize classes and callables from modules outside its
    trusted-module allowlist. Tools and callbacks defined in the test modules live outside that
    allowlist, so trust them explicitly; haystack-ai 2.x ignores this environment variable.
    """
    monkeypatch.setenv("HAYSTACK_DESERIALIZATION_ALLOWLIST", "tests,test_*")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """
    Skip an integration test if the NVIDIA API is still unavailable after the last retry.

    An outage is nothing we can fix, so it should not turn CI red.
    """
    report = yield
    if not report.failed or call.excinfo is None or item.get_closest_marker("integration") is None:
        return report

    # pytest-rerunfailures sets `execution_count`. Earlier attempts must stay failed, otherwise they are not retried.
    retries = item.config.getoption("reruns", default=None) or 0
    if getattr(item, "execution_count", 1) <= retries:
        return report

    if reason := get_outage_reason(call.excinfo.value):
        path, line, _ = item.location
        report.outcome = "skipped"
        report.longrepr = (path, (line or 0) + 1, f"Skipped: NVIDIA API unavailable: {reason}")
        if summary_path := os.getenv("GITHUB_STEP_SUMMARY"):
            with open(summary_path, "a", encoding="utf-8") as summary:
                summary.write(f"- ⚠️ `{item.name}` skipped, NVIDIA API unavailable: {reason}\n")
    return report
