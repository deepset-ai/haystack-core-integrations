# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from haystack import Pipeline
from haystack.tools import Tool
from haystack.tools.errors import ToolInvocationError
from haystack.utils import Secret

from haystack_integrations.components.generators.otari import OtariChatGenerator
from haystack_integrations.tools.otari import OtariWebFetchTool, OtariWebSearchTool

from .conftest import OTARI_API_BASE_URL, requires_api_key

HELPER_MODULES = (
    "haystack_integrations.components.websearch.otari.websearch",
    "haystack_integrations.components.fetchers.otari.fetcher",
)


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def request_mock(request):
    helper, mock = ("async_request_with_retry", AsyncMock()) if request.param else ("request_with_retry", Mock())
    with patch(f"{HELPER_MODULES[0]}.{helper}", mock), patch(f"{HELPER_MODULES[1]}.{helper}", mock):
        yield mock


async def invoke(tool, request_mock, **kwargs):
    if isinstance(request_mock, AsyncMock):
        return await tool.invoke_async(**kwargs)
    return tool.invoke(**kwargs)


@pytest.mark.parametrize("tool_type,field", [(OtariWebSearchTool, "query"), (OtariWebFetchTool, "url")])
def test_only_model_input_is_exposed(tool_type, field):
    tool = tool_type(api_key=Secret.from_token("project-secret"), user="trusted-user", end_user_budget_id="budget-id")
    assert isinstance(tool, Tool)
    assert list(tool.parameters["properties"]) == tool.parameters["required"] == [field]
    for private in ("trusted-user", "budget-id", "project-secret"):
        assert private not in repr(tool)
        assert private not in json.dumps(tool.tool_spec)


@pytest.mark.asyncio
async def test_fetch_rejects_options_from_the_model(request_mock):
    tool = OtariWebFetchTool(api_key=Secret.from_token("project-secret"))
    assert tool.parameters["additionalProperties"] is False
    for extra in ("api_key", "api_base_url", "user", "end_user_budget_id", "max_chars", "include_raw"):
        with pytest.raises(ToolInvocationError):
            await invoke(tool, request_mock, url="https://example.com", **{extra: "override"})
    for invalid in ("", None, 123):
        with pytest.raises(ToolInvocationError, match="Expected only a non-empty url string"):
            await invoke(tool, request_mock, url=invalid)
    request_mock.assert_not_called()


@pytest.mark.parametrize(
    "tool_type,default_name", [(OtariWebSearchTool, "otari_web_search"), (OtariWebFetchTool, "otari_web_fetch")]
)
def test_name_and_description(tool_type, default_name):
    default = tool_type()
    assert default.name == default_name
    assert "untrusted data" in default.description
    custom = tool_type(name="custom", description="Custom description.")
    restored = tool_type.from_dict(custom.to_dict())
    assert (restored.name, restored.description) == ("custom", "Custom description.")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"user": ""},
        {"user": "a" * 257},
        {"end_user_budget_id": "budget"},
        {"user": "id", "end_user_budget_id": ""},
        {"user": "id", "end_user_budget_id": " "},
        {"user": "id", "end_user_budget_id": "budget\r\nInjected: true"},
    ],
)
def test_invalid_attribution(kwargs):
    with pytest.raises(ValueError):
        OtariWebSearchTool(**kwargs)
    with pytest.raises(ValueError):
        OtariWebFetchTool(**kwargs)


@pytest.mark.parametrize(
    "tool_type,limit,maximum", [(OtariWebSearchTool, "top_k", 20), (OtariWebFetchTool, "max_chars", 50_000)]
)
def test_output_limits(tool_type, limit, maximum):
    for value in (0, maximum + 1):
        with pytest.raises(ValueError):
            tool_type(**{limit: value})
    with pytest.raises(TypeError):
        tool_type(**{limit: True})


@pytest.mark.asyncio
async def test_search_from_chat_serialized_in_pipeline(monkeypatch, request_mock):
    monkeypatch.setenv("OTARI_BASE_URL", "https://gateway.example/api/v1/")
    monkeypatch.setenv("CUSTOM_KEY", "project-secret")
    chat = OtariChatGenerator(api_key=Secret.from_env_var("CUSTOM_KEY"))
    monkeypatch.setenv("OTARI_BASE_URL", "https://other.example")
    monkeypatch.setenv("OTARI_API_KEY", "other-secret")
    tool = OtariWebSearchTool.from_chat(
        chat, top_k=1, user="id", end_user_budget_id="budget", timeout=10, max_retries=2
    )
    pipe = Pipeline()
    pipe.add_component("chat", OtariChatGenerator(tools=[tool]))
    serialized = pipe.dumps()
    assert "project-secret" not in serialized
    restored = Pipeline.loads(serialized).get_component("chat").tools[0]
    assert restored.to_dict() == tool.to_dict()
    item = {"title": "Title", "url": "https://example.com", "snippet": "x" * 2000}
    request_mock.return_value = httpx.Response(200, json={"results": [item, item], "raw": "private"})
    result = await invoke(restored, request_mock, query="otari")
    assert result["links"] == ["https://example.com"]
    to_string = restored.outputs_to_string["handler"]
    assert to_string(result["documents"]) == "Title\nhttps://example.com\n" + "x" * 1000
    request_mock.assert_called_once_with(
        method="POST",
        url="https://gateway.example/api/v1/search",
        headers={"Authorization": "Bearer project-secret", "Otari-End-User-Budget": "budget"},
        json={"query": "otari", "max_results": 1, "user": "id"},
        timeout=10,
        attempts=3,
        follow_redirects=False,
    )
    request_mock.return_value = httpx.Response(200, json={"results": []})
    assert to_string((await invoke(restored, request_mock, query="other"))["documents"]) == "No results found."


@pytest.mark.asyncio
@pytest.mark.parametrize("text,truncated", [("longer", False), ("long", True)])
async def test_fetch_from_chat(monkeypatch, request_mock, text, truncated):
    monkeypatch.setenv("OTARI_API_KEY", "other-secret")
    chat = OtariChatGenerator(api_key=Secret.from_token("chat-secret"), api_base_url="https://gateway.example/api/v1")
    tool = OtariWebFetchTool.from_chat(chat, max_chars=4)
    for override in ({"api_base_url": "https://other.example"}, {"api_key": Secret.from_token("override")}):
        with pytest.raises(ValueError, match="Configure the gateway"):
            OtariWebFetchTool.from_chat(chat, **override)
    with pytest.raises(ValueError):
        tool.to_dict()
    page = {
        "title": "Page",
        "final_url": "https://example.com/page",
        "text": text,
        "truncated": truncated,
        "raw": "private",
    }
    request_mock.return_value = httpx.Response(200, json=page)
    assert (
        await invoke(tool, request_mock, url="https://example.com")
        == "Page\nhttps://example.com/page\nlong\n[truncated]"
    )
    request_mock.assert_called_once_with(
        method="POST",
        url="https://gateway.example/api/v1/fetch",
        headers={"Authorization": "Bearer chat-secret"},
        json={"url": "https://example.com", "max_chars": 4},
        timeout=30,
        attempts=1,
        follow_redirects=False,
    )


@pytest.mark.asyncio
async def test_errors_do_not_expose_private_data(monkeypatch, request_mock, caplog):
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    monkeypatch.delenv("OTARI_API_KEY", raising=False)
    tool = OtariWebSearchTool()
    with pytest.raises(ToolInvocationError, match="OTARI_API_KEY"):
        await invoke(tool, request_mock, query="test")
    request_mock.assert_not_called()
    monkeypatch.setenv("OTARI_API_KEY", "project-secret")
    response = httpx.Response(403, json={"error": "private"}, request=httpx.Request("POST", "https://gateway.example"))
    request_mock.side_effect = [
        httpx.HTTPStatusError("private", request=response.request, response=response),
        httpx.ReadTimeout("private"),
        httpx.Response(200, json={"error": "private"}),
    ]
    for message in ("HTTP 403", r"request failed \(ReadTimeout\)", "Invalid Otari search response"):
        with pytest.raises(ToolInvocationError, match=message) as exc:
            await invoke(tool, request_mock, query="test")
        assert "project-secret" not in str(exc.value)
        assert "private" not in str(exc.value)
    assert f"Otari search failed (HTTP 403): {response.text}" in caplog.text


# CI picks the tests it runs against otari.ai by name, and "chat_generator" selects this one
@requires_api_key
@pytest.mark.skipif("otari.ai" not in OTARI_API_BASE_URL, reason="The local gateway has no web search or fetch.")
@pytest.mark.integration
def test_live_web_tools_from_chat_generator():
    chat = OtariChatGenerator(api_base_url=OTARI_API_BASE_URL)
    result = OtariWebSearchTool.from_chat(chat, top_k=2).invoke(query="What is Haystack by deepset?")
    assert 1 <= len(result["documents"]) <= 2
    assert result["documents"][0].content
    assert result["links"][0].startswith("http")
    assert "Example Domain" in OtariWebFetchTool.from_chat(chat).invoke(url="https://example.com")
