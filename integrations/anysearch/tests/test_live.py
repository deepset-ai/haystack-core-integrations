# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os

import httpx
import pytest
from haystack import Pipeline, logging

from haystack_integrations.common.anysearch import _client
from haystack_integrations.components.fetchers.anysearch import AnySearchFetcher
from haystack_integrations.components.websearch.anysearch import (
    AnySearchBatchSearch,
    AnySearchDiscovery,
    AnySearchWebSearch,
)

logger = logging.getLogger(__name__)
pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def record_live_requests(monkeypatch):
    request = _client.request_with_retry

    def recorded_request(**kwargs):
        try:
            response = request(**kwargs)
        except httpx.HTTPStatusError as error:
            response = error.response
            if response.status_code in {402, 429}:
                pytest.skip(f"AnySearch live quota or rate limit ({response.status_code})")
        envelope = response.json()
        logger.info(
            "AnySearch receipt method={method} url={url} inputs={inputs} auth={auth}"
            " status={status} code={code} request_id={request_id}",
            method=kwargs["method"],
            url=kwargs["url"],
            inputs=kwargs.get("json", kwargs.get("params")),
            auth=bool(kwargs["headers"].get("Authorization")),
            status=response.status_code,
            code=envelope.get("code"),
            request_id=envelope.get("request_id"),
        )
        return response

    monkeypatch.setattr(_client, "request_with_retry", recorded_request)


def test_live_keyless_pipeline_and_vertical_batch():
    discovery = AnySearchDiscovery(api_key=None)
    root = discovery.run()
    assert {"code", "agriculture"} <= {domain["domain"] for domain in root["domains"]}
    catalogs = discovery.run(domains=["code", "agriculture"])
    verticals = {
        vertical["sub_domain"]: vertical for domain in catalogs["domains"] for vertical in domain["sub_domains"]
    }
    code_vertical = verticals["code.doc"]
    agriculture_vertical = verticals["agriculture.stats"]
    assert not code_vertical["params"]["library"]["required"]
    assert agriculture_vertical["params"]["item"]["required"]

    pipeline = Pipeline()
    pipeline.add_component("search", AnySearchWebSearch(api_key=None, top_k=1))
    pipeline.add_component("fetch", AnySearchFetcher(api_key=None))
    pipeline.connect("search.links", "fetch.urls")
    result = Pipeline.loads(pipeline.dumps()).run(
        {
            "search": {
                "query": "Haystack Pipeline documentation site:docs.haystack.deepset.ai",
                "zone": "intl",
                "language": "en",
            }
        },
        include_outputs_from={"search"},
    )
    assert result["fetch"]["meta"]["failures"] == []
    link = result["search"]["links"][0]
    assert link.startswith("https://docs.haystack.deepset.ai/")
    document = result["fetch"]["documents"][0]
    assert document.meta["url"] == link
    assert "pipeline" in document.content.lower()

    agriculture_params = {"domain": "production", "area": "Brazil", "element": "Production", "year": "2023"}
    assert agriculture_params.keys() <= agriculture_vertical["params"].keys()
    batch = AnySearchBatchSearch(api_key=None).run(
        queries=[
            {
                "query": "How do I connect two Haystack pipeline components?",
                "tag": code_vertical["sub_domain"],
                "params": {"library": "deepset-ai/haystack", "precision": ""},
                "top_k": 1,
            },
            {
                "query": "FAOSTAT wheat production in Brazil in 2023",
                "tag": agriculture_vertical["sub_domain"],
                "params": {**agriculture_params, "item": "Wheat"},
                "top_k": 1,
            },
            {
                "query": "FAOSTAT wheat production in Brazil in 2023",
                "tag": agriculture_vertical["sub_domain"],
                "params": agriculture_params,
                "top_k": 1,
            },
        ]
    )
    code, agriculture, invalid = batch["results"]
    assert code["error"] is None
    assert any("github.com/deepset-ai/haystack" in link.lower() for link in code["links"])
    assert agriculture["error"] is None
    assert any("fao.org/faostat" in link.lower() for link in agriculture["links"])
    assert "wheat" in agriculture["documents"][0].content.lower()
    assert not invalid["documents"]
    assert "Missing required AnySearch parameters" in invalid["error"]
    assert "item" in invalid["error"]

    logger.info(
        "Verified sources general={general} extracted_chars={characters} code={code} agriculture={agriculture}",
        general=link,
        characters=len(document.content),
        code=code["links"],
        agriculture=agriculture["links"],
    )


@pytest.mark.skipif(not os.getenv("ANYSEARCH_API_KEY", "").strip(), reason="ANYSEARCH_API_KEY is unset")
def test_live_bearer_search():
    result = AnySearchWebSearch(top_k=1).run("Haystack Pipeline documentation")
    assert result["documents"]
    assert result["links"]
