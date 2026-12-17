# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.utils.auth import Secret

from haystack_integrations.common.otari import routing_headers
from haystack_integrations.common.otari.utils import _validate_api_key
from haystack_integrations.components.embedders.otari import OtariDocumentEmbedder, OtariTextEmbedder
from haystack_integrations.components.generators.otari import OtariChatGenerator
from haystack_integrations.components.rankers.otari import OtariRanker


def test_warns_about_eu_key_on_default_url(caplog):
    _validate_api_key("otk_v1_eu_test", "https://api.otari.ai/api/v1")
    assert "belongs to otari.ai's EU region" in caplog.text
    assert "https://eu.api.otari.ai/api/v1" in caplog.text


@pytest.mark.parametrize(
    ("api_key", "api_base_url"),
    [
        ("otk_v1_eu_test", "https://eu.api.otari.ai/api/v1"),
        ("otk_v1_eu_test", "http://localhost:8000/api/v1"),
        ("otk_v1_us_test", "https://api.otari.ai/api/v1"),
        ("tk-local-gateway-key", "https://api.otari.ai/api/v1"),
    ],
)
def test_does_not_warn_otherwise(caplog, api_key, api_base_url):
    _validate_api_key(api_key, api_base_url)
    assert "EU region" not in caplog.text


@pytest.mark.parametrize("component", [OtariChatGenerator, OtariDocumentEmbedder, OtariTextEmbedder, OtariRanker])
def test_api_base_url_precedence_and_serialization(component, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.example.com/v1")
    for blank in ("", "  "):
        monkeypatch.setenv("OTARI_BASE_URL", blank)
        assert component().api_base_url == "https://api.otari.ai/api/v1"

    gateway = "http://localhost:8000/api/v1"
    monkeypatch.setenv("OTARI_BASE_URL", f" {gateway} ")
    instance = component()
    assert instance.api_base_url == gateway
    assert component(api_base_url="  ").api_base_url == gateway
    explicit = "https://api.otari.ai/api/v1"
    assert component(api_base_url=f" {explicit} ").api_base_url == explicit

    data = component_to_dict(instance, "otari")
    monkeypatch.delenv("OTARI_BASE_URL")
    restored = component_from_dict(component, data, "otari")
    assert restored.api_base_url == gateway


@pytest.mark.parametrize("component", [OtariChatGenerator, OtariDocumentEmbedder, OtariTextEmbedder])
@pytest.mark.parametrize("value", [None, "", " "])
@pytest.mark.asyncio
async def test_missing_otari_key_never_uses_openai_key(component, value, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    if value is None:
        monkeypatch.delenv("OTARI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OTARI_API_KEY", value)
    instance = component(api_key=Secret.from_env_var("OTARI_API_KEY", strict=False))
    with pytest.raises(ValueError, match="OTARI_API_KEY"):
        instance.warm_up()
    with pytest.raises(ValueError, match="OTARI_API_KEY"):
        await instance.warm_up_async()


def test_routing_headers():
    assert routing_headers(router="off", region="eu") == {"Otari-Router": "off", "Otari-Region": "eu"}
    assert routing_headers(region="us") == {"Otari-Region": "us"}
    assert routing_headers() == {}
    with pytest.raises(ValueError, match="router"):
        routing_headers(router="on")
    with pytest.raises(ValueError, match="region"):
        routing_headers(region="other")
