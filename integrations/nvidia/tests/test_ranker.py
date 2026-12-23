# SPDX-FileCopyrightText: 2024-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
import re
from typing import Any
from unittest.mock import patch

import pytest
from haystack import Document, Pipeline
from haystack.core.serialization import component_from_dict
from haystack.utils import Secret

from haystack_integrations.components.rankers.nvidia import NvidiaRanker
from haystack_integrations.components.rankers.nvidia.truncate import RankerTruncateMode

_DEFAULT_MODEL = "nvidia/nv-rerankqa-mistral-4b-v3"


class TestInitialization:
    def test_init_default(self, monkeypatch):
        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        client = NvidiaRanker()
        assert client.model is None  # as default model logic is moved to backend
        assert client.api_key == Secret.from_env_var("NVIDIA_API_KEY")
        assert client.backend is None

    def test_init_with_parameters(self):
        client = NvidiaRanker(
            api_key=Secret.from_token("fake-api-key"),
            model=_DEFAULT_MODEL,
            top_k=3,
            truncate="END",
        )
        assert client.api_key == Secret.from_token("fake-api-key")
        assert client.model == _DEFAULT_MODEL
        assert client.top_k == 3
        assert client.truncate == RankerTruncateMode.END

    def test_init_pass_wo_api_key_w_api_url(self):
        url = "https://url.bogus/v1"
        client = NvidiaRanker(api_url=url)
        assert client.api_url == url


class TestSerialization:
    def test_to_dict(self) -> None:
        client = NvidiaRanker()
        assert client.to_dict() == {
            "type": "haystack_integrations.components.rankers.nvidia.ranker.NvidiaRanker",
            "init_parameters": {
                "model": None,
                "top_k": 5,
                "truncate": None,
                "api_url": "https://integrate.api.nvidia.com/v1",
                "api_key": {"type": "env_var", "env_vars": ["NVIDIA_API_KEY"], "strict": True},
                "query_prefix": "",
                "document_prefix": "",
                "meta_fields_to_embed": [],
                "embedding_separator": "\n",
                "timeout": 60.0,
            },
        }

    def test_to_dict_with_truncate(self) -> None:
        client = NvidiaRanker(truncate="END")
        data = client.to_dict()
        assert data["init_parameters"]["truncate"] == "END"
        assert type(data["init_parameters"]["truncate"]) is str

    def test_pipeline_yaml_roundtrip_with_truncate(self) -> None:
        pipeline = Pipeline()
        pipeline.add_component("ranker", NvidiaRanker(truncate=RankerTruncateMode.END))
        loaded = Pipeline.loads(pipeline.dumps())
        assert loaded.get_component("ranker").truncate == RankerTruncateMode.END

    def test_from_dict(self) -> None:
        client = component_from_dict(
            NvidiaRanker,
            {
                "type": "haystack_integrations.components.rankers.nvidia.ranker.NvidiaRanker",
                "init_parameters": {
                    "model": "nvidia/nv-rerankqa-mistral-4b-v3",
                    "top_k": 5,
                    "truncate": None,
                    "api_url": None,
                    "api_key": {"type": "env_var", "env_vars": ["NVIDIA_API_KEY"], "strict": True},
                    "query_prefix": "",
                    "document_prefix": "",
                    "meta_fields_to_embed": [],
                    "embedding_separator": "\n",
                    "timeout": 45.0,
                },
            },
            name="client",
        )
        assert client.model == "nvidia/nv-rerankqa-mistral-4b-v3"
        assert client.top_k == 5
        assert client.truncate is None
        assert client.api_url is None
        assert client.api_key == Secret.from_env_var("NVIDIA_API_KEY")
        assert client.query_prefix == ""
        assert client.document_prefix == ""
        assert client.meta_fields_to_embed == []
        assert client.embedding_separator == "\n"
        assert client.timeout == 45.0


class TestComponentLifecycle:
    def test_key_resolved_at_warm_up_not_init(self, monkeypatch):
        monkeypatch.delenv("MISSING_NVIDIA_API_KEY", raising=False)
        ranker = NvidiaRanker(api_key=Secret.from_env_var("MISSING_NVIDIA_API_KEY"))

        with pytest.raises(ValueError, match="MISSING_NVIDIA_API_KEY"):
            ranker.warm_up()

    @patch("haystack_integrations.components.rankers.nvidia.ranker.NimBackend")
    def test_sync_lifecycle(self, mock_backend):
        ranker = NvidiaRanker(model=_DEFAULT_MODEL, api_key=Secret.from_token("test-api-key"))
        backend = mock_backend.return_value

        ranker.warm_up()
        assert ranker.backend is backend

        ranker.close()
        backend.close.assert_called_once_with()
        assert ranker.backend is None

        ranker.warm_up()
        assert mock_backend.call_count == 2

    @patch("haystack_integrations.components.rankers.nvidia.ranker.NimBackend")
    def test_warm_up_is_idempotent(self, mock_backend):
        ranker = NvidiaRanker(model=_DEFAULT_MODEL, api_key=Secret.from_token("test-api-key"))
        ranker.warm_up()
        ranker.warm_up()
        mock_backend.assert_called_once()

    def test_close_is_safe_without_warm_up(self):
        ranker = NvidiaRanker(model=_DEFAULT_MODEL, api_key=Secret.from_token("test-api-key"))
        ranker.close()
        assert ranker.backend is None


class TestRun:
    @pytest.mark.parametrize(
        ("metadata", "expected_text"),
        [
            ({"value": 0}, "0 | document"),
            ({"value": 0.0}, "0.0 | document"),
            ({"value": False}, "False | document"),
            ({"value": ""}, " | document"),
            ({"value": "value"}, "value | document"),
            ({"value": None}, "document"),
            ({}, "document"),
        ],
    )
    def test_metadata_in_ranking_request(self, requests_mock, metadata, expected_text):
        requests_mock.post(re.compile(r".*ranking"), json={"rankings": [{"index": 0, "logit": 1.0}]})
        ranker = NvidiaRanker(
            model=_DEFAULT_MODEL,
            api_key=Secret.from_token("fake-api-key"),
            meta_fields_to_embed=["value"],
            embedding_separator=" | ",
            document_prefix="passage: ",
        )

        ranker.run(query="query", documents=[Document(content="document", meta=metadata)])

        assert requests_mock.last_request.json()["passages"] == [{"text": f"passage: {expected_text}"}]

    @pytest.mark.parametrize(
        "truncate",
        [
            None,
            "END",
            "NONE",
            RankerTruncateMode.END,
            RankerTruncateMode.NONE,
        ],
        ids=["None", "END-str", "NONE-str", "END-enum", "NONE-enum"],
    )
    def test_mocked(
        self,
        requests_mock,
        monkeypatch,
        truncate: RankerTruncateMode | str | None,
    ) -> None:
        query = "What is it?"
        documents = [
            Document(content="Nothing really."),
            Document(content="Maybe something."),
            Document(content="Not this."),
        ]

        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")

        requests_mock.post(
            re.compile(r".*ranking"),
            json={
                "rankings": [
                    {"index": 1, "logit": 4.2},
                    {"index": 0, "logit": 2.4},
                    {"index": 2, "logit": -4.2},
                ]
            },
        )

        truncate_param = {}
        if truncate:
            truncate_param = {"truncate": truncate}
        client = NvidiaRanker(
            top_k=2,
            **truncate_param,
        )
        client.warm_up()

        response = client.run(
            query=query,
            documents=documents,
        )["documents"]

        assert requests_mock.last_request is not None
        request_payload = requests_mock.last_request.json()
        if truncate is None:
            assert "truncate" not in request_payload
        else:
            assert "truncate" in request_payload
            assert request_payload["truncate"] == str(truncate)

        assert len(response) == 2
        assert response[0].content == documents[1].content
        assert response[0].score == 4.2
        assert response[1].content == documents[0].content
        assert response[1].score == 2.4

        response = client.run(
            query=query,
            documents=documents,
            top_k=1,
        )["documents"]
        assert len(response) == 1
        assert response[0].content == documents[1].content
        assert response[0].score == 4.2

    @pytest.mark.parametrize(
        ("model", "api_url", "expected_url"),
        [
            (
                _DEFAULT_MODEL,
                None,
                "https://ai.api.nvidia.com/v1/retrieval/nvidia/nv-rerankqa-mistral-4b-v3/reranking",
            ),
            (None, None, "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-1b/reranking"),
            ("custom-rerank-model", "http://localhost:8000/v1", "http://localhost:8000/v1/ranking"),
        ],
        ids=["hosted", "hosted-default-model", "local-nim"],
    )
    def test_ranking_url(self, requests_mock, monkeypatch, model, api_url, expected_url) -> None:
        # Hosted models are assigned a per-model endpoint that already includes the full path,
        # while local/self-hosted NIM deployments get no such override and need `/ranking`
        # appended to the base URL. Registering only the exact expected URL means any other
        # URL raises NoMockAddress instead of silently passing.
        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        requests_mock.post(expected_url, json={"rankings": [{"index": 0, "logit": 1.0}]}, complete_qs=True)

        api_url_param = {} if api_url is None else {"api_url": api_url}
        client = NvidiaRanker(model=model, top_k=1, **api_url_param)
        client.warm_up()

        response = client.run(query="q", documents=[Document(content="doc")])["documents"]

        assert len(response) == 1
        assert requests_mock.last_request is not None
        assert requests_mock.last_request.url == expected_url

    @pytest.mark.parametrize("truncate", [True, False, 1, 0, 1.0, "START", "BOGUS"])
    def test_truncate_invalid(self, truncate: Any) -> None:
        with pytest.raises(ValueError) as e:
            NvidiaRanker(truncate=truncate)
        assert "not a valid RankerTruncateMode" in str(e.value)

    @pytest.mark.parametrize("top_k", [1.0, "BOGUS"])
    def test_top_k_invalid(self, monkeypatch, top_k: Any) -> None:
        with pytest.raises(TypeError) as e:
            NvidiaRanker(top_k=top_k)
        assert "parameter to be an integer" in str(e.value)

        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        client = NvidiaRanker()
        client.warm_up()
        with pytest.raises(TypeError) as e:
            client.run("query", [Document(content="doc")], top_k=top_k)
        assert "parameter to be an integer" in str(e.value)

    @pytest.mark.skipif(
        not os.environ.get("NVIDIA_API_KEY", None),
        reason="Export an env var called NVIDIA_API_KEY containing the Nvidia API key to run this test.",
    )
    @pytest.mark.integration
    def test_integration(
        self,
    ) -> None:
        query = "Capital of France"
        documents = [
            Document(content="Lyon"),
            Document(content="Paris"),
            Document(content="London"),
        ]

        client = NvidiaRanker(top_k=2)
        client.warm_up()

        response = client.run(query=query, documents=documents)["documents"]

        assert len(response) == 2
        assert response[0].content == "Paris"
        assert response[1].content == "Lyon"

    @pytest.mark.skipif(
        not os.environ.get("NVIDIA_NIM_RANKER_MODEL", None)
        or not os.environ.get("NVIDIA_NIM_RANKER_ENDPOINT_URL", None),
        reason="Export an env var called NVIDIA_NIM_RANKER_MODEL containing the hosted model name and "
        "NVIDIA_NIM_RANKER_ENDPOINT_URL containing the local URL to call.",
    )
    @pytest.mark.integration
    def test_nim_integration(self):
        query = "What is it?"
        documents = [
            Document(content="Nothing really."),
            Document(content="Maybe something."),
            Document(content="Not this."),
        ]

        client = NvidiaRanker(
            model=os.environ["NVIDIA_NIM_RANKER_MODEL"],
            api_url=os.environ["NVIDIA_NIM_RANKER_ENDPOINT_URL"],
            api_key=None,
            top_k=2,
        )
        client.warm_up()

        response = client.run(query=query, documents=documents)["documents"]

        assert len(response) == 2
        assert {response[0].content, response[1].content} == {documents[0].content, documents[1].content}

    @pytest.mark.parametrize("top_k", [0, -1])
    def test_top_k_init_invalid(self, monkeypatch, top_k: int) -> None:
        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        with pytest.raises(ValueError, match=rf"top_k must be > 0, but got {top_k}"):
            NvidiaRanker(top_k=top_k)

    @pytest.mark.parametrize("top_k", [0, -1])
    def test_top_k_run_invalid(self, monkeypatch, top_k: int) -> None:
        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        client = NvidiaRanker()
        client.warm_up()
        with pytest.raises(ValueError, match=rf"top_k must be > 0, but got {top_k}"):
            client.run("query", [Document(content="doc")], top_k=top_k)

    def test_top_k_zero_at_run_does_not_fall_back_to_instance_top_k(self, monkeypatch) -> None:
        # a runtime top_k=0 must raise, not silently fall back to the instance top_k
        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        client = NvidiaRanker(top_k=5)
        client.warm_up()
        with pytest.raises(ValueError, match=r"top_k must be > 0, but got 0"):
            client.run("query", [Document(content="doc")], top_k=0)

    def test_model_typeerror(self) -> None:
        with pytest.raises(TypeError) as e:
            NvidiaRanker(model=1)
        assert "parameter to be a string" in str(e.value)

    def test_api_url_typeerror(self) -> None:
        with pytest.raises(TypeError) as e:
            NvidiaRanker(api_url=1)
        assert "parameter to be a string" in str(e.value)

    def test_query_typeerror(self, monkeypatch) -> None:
        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        client = NvidiaRanker()
        client.warm_up()
        with pytest.raises(TypeError) as e:
            client.run(1, [Document(content="doc")])
        assert "parameter to be a string" in str(e.value)

    def test_documents_typeerror(self, monkeypatch) -> None:
        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        client = NvidiaRanker()
        client.warm_up()
        with pytest.raises(TypeError) as e:
            client.run("query", "doc")
        assert "parameter to be a list" in str(e.value)

        with pytest.raises(TypeError) as e:
            client.run("query", [1])
        assert "list of Document objects" in str(e.value)

    def test_top_k_typeerror(self, monkeypatch) -> None:
        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        client = NvidiaRanker()
        client.warm_up()
        with pytest.raises(TypeError) as e:
            client.run("query", [Document(content="doc")], top_k="1")
        assert "parameter to be an integer" in str(e.value)

    def test_setting_timeout(self, monkeypatch):
        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        client = NvidiaRanker(timeout=10.0)
        client.warm_up()
        assert client.backend.timeout == 10.0

    def test_setting_timeout_env(self, monkeypatch):
        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        monkeypatch.setenv("NVIDIA_TIMEOUT", "45")
        client = NvidiaRanker()
        client.warm_up()
        assert client.backend.timeout == 45.0

    def test_run_on_empty_list(self, monkeypatch):
        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        client = NvidiaRanker()
        client.warm_up()
        assert client.run(query="q", documents=[]) == {"documents": []}

    def test_run_without_prior_warm_up(self, requests_mock, monkeypatch):
        monkeypatch.setenv("NVIDIA_API_KEY", "fake-api-key")
        requests_mock.post(re.compile(r".*ranking"), json={"rankings": [{"index": 0, "logit": 1.0}]})
        client = NvidiaRanker()
        result = client.run(query="q", documents=[Document(content="doc")])
        assert client.backend is not None
        assert len(result["documents"]) == 1

    def test_prepare_texts_to_embed_w_metadata(self):
        documents = [
            Document(content=f"document number {i}:\ncontent", meta={"meta_field": f"meta_value {i}"}) for i in range(5)
        ]

        ranker = NvidiaRanker(
            model=None,
            api_key=Secret.from_token("fake-api-key"),
            meta_fields_to_embed=["meta_field"],
            embedding_separator=" | ",
        )

        prepared_texts = ranker._prepare_documents_to_embed(documents)

        # note that newline is replaced by space
        assert prepared_texts == [
            "meta_value 0 | document number 0:\ncontent",
            "meta_value 1 | document number 1:\ncontent",
            "meta_value 2 | document number 2:\ncontent",
            "meta_value 3 | document number 3:\ncontent",
            "meta_value 4 | document number 4:\ncontent",
        ]
