# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import httpx
import pytest
from haystack.utils import Secret
from pydantic import ValidationError

from haystack_integrations.common.otari import OtariCatalog, OtariModel

from .conftest import OTARI_API_BASE_URL, requires_api_key


@pytest.mark.asyncio
async def test_catalog(monkeypatch):
    entry = {
        "id": "vendor/chat",
        "owned_by": "vendor",
        "type": "chat",
        "context_window": 32000,
        "max_output_tokens": 4096,
        "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
        "supported_parameters": ["tools", "tool_choice", "response_format", "reasoning", "temperature", "future"],
        "future_field": "retained",
    }
    requests = []

    def send(_client, request, **kwargs):
        requests.append(request)
        assert not kwargs["follow_redirects"]
        assert request.extensions["timeout"] == httpx.Timeout(5).as_dict()
        assert request.method == "GET"
        assert request.headers["authorization"] == "Bearer catalog-secret"
        assert request.url.host == "gateway.example"
        if request.url.raw_path == b"/api/v1/models":
            return httpx.Response(200, request=request, json={"data": [entry]})
        assert request.url.raw_path == b"/api/v1/models/vendor%2Fchat"
        return httpx.Response(200, request=request, json=entry)

    async def send_async(client, request, **kwargs):
        return send(client, request, **kwargs)

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.AsyncClient, "send", send_async)
    monkeypatch.setenv("OTARI_BASE_URL", "https://gateway.example/api/v1/")
    monkeypatch.delenv("OTARI_API_KEY", raising=False)
    catalog = OtariCatalog(timeout=5, max_retries=0)
    assert not requests
    monkeypatch.setenv("OTARI_API_KEY", "catalog-secret")
    model = catalog.get_model("vendor/chat")
    assert await catalog.get_model_async("vendor/chat") == model
    assert catalog.list_models() == await catalog.list_models_async() == [model]
    assert len(requests) == 4
    assert model.model_dump()["future_field"] == "retained"
    assert model.profile == {
        "max_input_tokens": 32000,
        "max_output_tokens": 4096,
        "text_inputs": True,
        "image_inputs": True,
        "text_outputs": True,
        "tool_calling": True,
        "tool_choice": True,
        "structured_output": True,
        "reasoning_output": True,
        "temperature": True,
    }


@pytest.mark.asyncio
async def test_catalog_errors(monkeypatch):
    monkeypatch.delenv("OTARI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    with pytest.raises(ValueError, match="OTARI_API_KEY"):
        OtariCatalog().list_models()
    with pytest.raises(ValueError, match="OTARI_API_KEY"):
        await OtariCatalog().list_models_async()

    def send(_client, request, **_kwargs):
        assert request.headers["authorization"] == "Bearer explicit-secret"
        assert str(request.url) == "https://explicit.example/api/v1/models/provider%3Ax%3Fy%23z"
        return httpx.Response(404, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    catalog = OtariCatalog(api_base_url="https://explicit.example/api/v1", api_key=Secret.from_token("explicit-secret"))
    with pytest.raises(httpx.HTTPStatusError) as error:
        catalog.get_model("provider:x?y#z")
    assert "explicit-secret" not in str(error.value)
    for model in (" ", ".", "..", "vendor/../etc"):
        with pytest.raises(ValueError, match="model ID"):
            catalog.get_model(model)
        with pytest.raises(ValueError, match="model ID"):
            await catalog.get_model_async(model)


def test_partial_profiles():
    assert OtariModel(id="unknown", owned_by="vendor").profile == {}
    partial = OtariModel(id="partial", owned_by="vendor", context_window=512)
    assert partial.profile == {"max_input_tokens": 512}
    assert partial.model_copy(update={"owned_by": "otari", "supported_parameters": ["tools"]}).profile == {}
    assert partial.model_copy(update={"private_only": True}).profile == {}
    assert partial.model_copy(update={"type": "embedding"}).profile == {}
    with pytest.raises(ValidationError):
        OtariModel(id="invalid", owned_by="vendor", context_window=-1)


@requires_api_key
@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_catalog():
    catalog = OtariCatalog(api_base_url=OTARI_API_BASE_URL)
    models = catalog.list_models()
    assert models
    entry = await catalog.get_model_async(models[0].id)
    assert entry.id == models[0].id
    assert entry.owned_by == models[0].owned_by
