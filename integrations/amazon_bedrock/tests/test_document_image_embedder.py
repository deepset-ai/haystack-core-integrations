# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import io
import json
import os
from typing import Any
from unittest.mock import patch

import pytest
from botocore.exceptions import ClientError
from haystack.components.converters.image.image_utils import _encode_image_to_base64
from haystack.dataclasses import ByteStream, Document
from haystack.utils import Secret

from haystack_integrations.common.amazon_bedrock.errors import (
    AmazonBedrockConfigurationError,
    AmazonBedrockInferenceError,
)
from haystack_integrations.components.embedders.amazon_bedrock import (
    AmazonBedrockDocumentImageEmbedder,
)

TYPE = (
    "haystack_integrations.components.embedders.amazon_bedrock."
    "document_image_embedder.AmazonBedrockDocumentImageEmbedder"
)
APPLICATION_INFERENCE_PROFILE_ARN = "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/a1b2c3d4e5f6"


@pytest.fixture
def image_paths(test_files_path):
    return [
        test_files_path / "apple.jpg",
        test_files_path / "haystack-logo.png",
        test_files_path / "sample_pdf_1.pdf",
    ]


class TestAmazonBedrockDocumentImageEmbedder:
    def test_init(self):
        embedder = AmazonBedrockDocumentImageEmbedder(model="cohere.embed-english-v3", input_type="fake_input_type")

        assert embedder.model == "cohere.embed-english-v3"
        assert embedder.kwargs == {"input_type": "fake_input_type"}
        assert embedder.progress_bar
        assert embedder._client is None

    def test_init_custom_parameters(self):
        embedder = AmazonBedrockDocumentImageEmbedder(
            model="cohere.embed-english-v3",
            embedding_types=["float"],
            progress_bar=False,
        )

        assert embedder.model == "cohere.embed-english-v3"
        assert embedder.kwargs == {"embedding_types": ["float"]}
        assert not embedder.progress_bar

    @pytest.mark.parametrize(
        "model",
        [
            "cohere.embed-english-v3",
            "amazon.titan-embed-image-v1",
            "arn:aws:bedrock:us-east-1::foundation-model/cohere.embed-english-v3",
        ],
    )
    def test_init_with_include_content_rejects_unsupported_models(self, model):
        with pytest.raises(ValueError, match="only for Cohere Embed v4"):
            AmazonBedrockDocumentImageEmbedder(model=model, include_content=True)

    def test_init_with_include_content_and_application_inference_profile(self):
        # the ARN doesn't name the model, so only the family can be checked
        embedder = AmazonBedrockDocumentImageEmbedder(
            model=APPLICATION_INFERENCE_PROFILE_ARN, model_family="cohere", include_content=True
        )
        assert embedder.include_content

        with pytest.raises(ValueError, match="only for Cohere Embed v4"):
            AmazonBedrockDocumentImageEmbedder(
                model=APPLICATION_INFERENCE_PROFILE_ARN, model_family="titan", include_content=True
            )

    @pytest.mark.parametrize("boto3_config", [None, {"read_timeout": 1000}])
    def test_to_dict(self, boto3_config: dict[str, Any] | None):
        embedder = AmazonBedrockDocumentImageEmbedder(
            model="cohere.embed-english-v3",
            embedding_types=["float"],
            boto3_config=boto3_config,
        )

        expected_dict = {
            "type": TYPE,
            "init_parameters": {
                "aws_access_key_id": {
                    "type": "env_var",
                    "env_vars": ["AWS_ACCESS_KEY_ID"],
                    "strict": False,
                },
                "aws_secret_access_key": {
                    "type": "env_var",
                    "env_vars": ["AWS_SECRET_ACCESS_KEY"],
                    "strict": False,
                },
                "aws_session_token": {
                    "type": "env_var",
                    "env_vars": ["AWS_SESSION_TOKEN"],
                    "strict": False,
                },
                "aws_region_name": {
                    "type": "env_var",
                    "env_vars": ["AWS_DEFAULT_REGION"],
                    "strict": False,
                },
                "aws_profile_name": {
                    "type": "env_var",
                    "env_vars": ["AWS_PROFILE"],
                    "strict": False,
                },
                "model": "cohere.embed-english-v3",
                "file_path_meta_field": "file_path",
                "embedding_types": ["float"],
                "progress_bar": True,
                "boto3_config": boto3_config,
                "root_path": "",
                "image_size": None,
                "model_family": None,
                "include_content": False,
                "meta_fields_to_embed": [],
                "embedding_separator": "\n",
            },
        }

        assert embedder.to_dict() == expected_dict

    @pytest.mark.parametrize("boto3_config", [None, {"read_timeout": 1000}])
    def test_from_dict(self, boto3_config: dict[str, Any] | None):
        data = {
            "type": TYPE,
            "init_parameters": {
                "aws_access_key_id": {
                    "type": "env_var",
                    "env_vars": ["AWS_ACCESS_KEY_ID"],
                    "strict": False,
                },
                "aws_secret_access_key": {
                    "type": "env_var",
                    "env_vars": ["AWS_SECRET_ACCESS_KEY"],
                    "strict": False,
                },
                "aws_session_token": {
                    "type": "env_var",
                    "env_vars": ["AWS_SESSION_TOKEN"],
                    "strict": False,
                },
                "aws_region_name": {
                    "type": "env_var",
                    "env_vars": ["AWS_DEFAULT_REGION"],
                    "strict": False,
                },
                "aws_profile_name": {
                    "type": "env_var",
                    "env_vars": ["AWS_PROFILE"],
                    "strict": False,
                },
                "model": "cohere.embed-english-v3",
                "embedding_types": ["float"],
                "root_path": None,
                "progress_bar": True,
                "boto3_config": boto3_config,
                "image_size": None,
                "include_content": False,
                "meta_fields_to_embed": [],
                "embedding_separator": "\n",
            },
        }

        embedder = AmazonBedrockDocumentImageEmbedder.from_dict(data)

        assert embedder.model == "cohere.embed-english-v3"
        assert embedder.kwargs == {"embedding_types": ["float"]}
        assert embedder.progress_bar
        assert embedder.boto3_config == boto3_config

    def test_from_dict_aws_region_name(self):
        """
        Test that aws_region_name as str value is correctly parsed
        """
        embedder = AmazonBedrockDocumentImageEmbedder.from_dict(
            {
                "type": TYPE,
                "init_parameters": {
                    "aws_region_name": "my-fake-region",
                    "model": "cohere.embed-english-v3",
                },
            }
        )
        assert embedder.model == "cohere.embed-english-v3"
        assert embedder.aws_region_name == "my-fake-region"

        serialized = embedder.to_dict()
        assert serialized["init_parameters"]["aws_region_name"] == "my-fake-region"

    def test_to_dict_from_dict_with_model_family(self):
        embedder = AmazonBedrockDocumentImageEmbedder(
            model=APPLICATION_INFERENCE_PROFILE_ARN, model_family="cohere", output_dimension=1024
        )

        serialized = embedder.to_dict()
        assert serialized["init_parameters"]["model_family"] == "cohere"
        assert serialized["init_parameters"]["output_dimension"] == 1024

        deserialized = AmazonBedrockDocumentImageEmbedder.from_dict(serialized)
        assert deserialized.model == APPLICATION_INFERENCE_PROFILE_ARN
        assert deserialized.model_family == "cohere"
        assert deserialized.kwargs == {"output_dimension": 1024}

    def test_init_invalid_model(self):
        with pytest.raises(ValueError):
            AmazonBedrockDocumentImageEmbedder(model="")

        with pytest.raises(ValueError):
            AmazonBedrockDocumentImageEmbedder(model="my-unsupported-model")

        # the ARN doesn't name the model, so the family can't be detected
        with pytest.raises(ValueError, match="set `model_family`"):
            AmazonBedrockDocumentImageEmbedder(model=APPLICATION_INFERENCE_PROFILE_ARN)

    def test_init_invalid_model_family(self):
        with pytest.raises(ValueError, match="Model family 'mistral' is not supported"):
            AmazonBedrockDocumentImageEmbedder(model=APPLICATION_INFERENCE_PROFILE_ARN, model_family="mistral")

    def test_run_wrong_type(self, mock_boto3_session):
        embedder = AmazonBedrockDocumentImageEmbedder(model="cohere.embed-english-v3")
        with pytest.raises(TypeError):
            embedder.run(documents="some string")

    def test_run_invocation_error(self, mock_boto3_session, image_paths):
        embedder = AmazonBedrockDocumentImageEmbedder(model="cohere.embed-english-v3")
        client = mock_boto3_session.return_value.client.return_value

        with patch.object(client, "invoke_model") as mock_invoke_model:
            mock_invoke_model.side_effect = ClientError(
                error_response={"Error": {"Code": "some_code", "Message": "some_message"}},
                operation_name="some_operation",
            )

            docs = [
                Document(content="some text", meta={"file_path": image_paths[0]}),
                Document(content="some other text", meta={"file_path": image_paths[0]}),
            ]

            with pytest.raises(AmazonBedrockInferenceError):
                embedder.run(documents=docs)

    @pytest.mark.parametrize(
        "response_body",
        [
            '{"embeddings": [[0.1, 0.2, 0.3]]}',  # embeddings as list of lists
            '{"embeddings": {"float": [[0.1, 0.2, 0.3]]}}',  # dict with embedding type as key
        ],
    )
    def test_embed_cohere(self, image_paths, response_body):
        embedder = AmazonBedrockDocumentImageEmbedder(model="cohere.embed-english-v3", embedding_types=["float"])

        with patch.object(embedder, "_client") as mock_client:
            mock_client.invoke_model.return_value = {
                "body": io.StringIO(response_body),
            }
            docs = [Document(content="some text", meta={"file_path": image_paths[0]})]
            base64_images = []
            for doc in docs:
                image_byte_stream = ByteStream.from_file_path(filepath=doc.meta["file_path"], mime_type="image/jpeg")
                mime_type, base64_image = _encode_image_to_base64(image_byte_stream)
                base64_images.append(f"data:{mime_type};base64,{base64_image}")

            result = embedder._embed_cohere(image_uris=base64_images, documents=docs)

        mock_client.invoke_model.assert_called_once_with(
            body=f'{{"images": ["{base64_images[0]}"], "input_type": "image", "embedding_types": ["float"]}}',
            modelId="cohere.embed-english-v3",
            accept="*/*",
            contentType="application/json",
        )

        assert result[0] == [0.1, 0.2, 0.3]

    def test_embed_cohere_v4_with_output_dimension(self):
        embedder = AmazonBedrockDocumentImageEmbedder(model="eu.cohere.embed-v4:0", output_dimension=1024)

        with patch.object(embedder, "_client") as mock_client:
            mock_client.invoke_model.return_value = {"body": io.StringIO('{"embeddings": {"float": [[0.1]]}}')}
            embedder._embed_cohere(image_uris=["data:image/png;base64,fake_base64"], documents=[Document(content="")])

        mock_client.invoke_model.assert_called_once_with(
            body='{"images": ["data:image/png;base64,fake_base64"], "input_type": "image", "output_dimension": 1024}',
            modelId="eu.cohere.embed-v4:0",
            accept="*/*",
            contentType="application/json",
        )

    @pytest.mark.parametrize(
        ("model_family", "expected_body_prefix", "response_body"),
        [
            ("cohere", '{"images": ["data:image/jpeg;base64,', '{"embeddings": [[0.1, 0.2, 0.3]]}'),
            ("titan", '{"inputImage": "', '{"embedding": [0.1, 0.2, 0.3]}'),
        ],
    )
    def test_run_application_inference_profile(self, image_paths, model_family, expected_body_prefix, response_body):
        embedder = AmazonBedrockDocumentImageEmbedder(
            model=APPLICATION_INFERENCE_PROFILE_ARN, model_family=model_family
        )

        with patch.object(embedder, "_client") as mock_client:
            mock_client.invoke_model.return_value = {"body": io.StringIO(response_body)}
            docs = [Document(content="apple", meta={"file_path": str(image_paths[0])})]
            result = embedder.run(documents=docs)

        call_kwargs = mock_client.invoke_model.call_args.kwargs
        assert call_kwargs["modelId"] == APPLICATION_INFERENCE_PROFILE_ARN
        # Cohere expects images as data URIs, Titan as plain base64
        assert call_kwargs["body"].startswith(expected_body_prefix)
        assert result["documents"][0].embedding == [0.1, 0.2, 0.3]

    def test_embed_titan(self, image_paths):
        embedder = AmazonBedrockDocumentImageEmbedder(model="amazon.titan-embed-image-v1")

        mock_response = {
            "body": io.StringIO('{"embedding": [0.1, 0.2, 0.3]}'),
        }

        def mock_invoke_model(*args, **kwargs):
            # since the response body is read in the method, we need to reset the StringIO object
            mock_response["body"].seek(0)
            return mock_response

        with patch.object(embedder, "_client") as mock_client:
            mock_client.invoke_model.side_effect = mock_invoke_model

            docs = [
                Document(content="some text", meta={"file_path": image_paths[0]}),
                Document(content="some other text", meta={"file_path": image_paths[1]}),
            ]
            base64_images = []
            # Process images directly
            for doc in docs:
                image_byte_stream = ByteStream.from_file_path(filepath=doc.meta["file_path"], mime_type="image/jpeg")
                _, base64_image = _encode_image_to_base64(image_byte_stream)
                base64_images.append(base64_image)

            result = embedder._embed_titan(images=base64_images)

        assert mock_client.invoke_model.call_count == 2
        assert mock_client.invoke_model.call_args_list[0][1]["modelId"] == "amazon.titan-embed-image-v1"
        assert mock_client.invoke_model.call_args_list[0][1]["body"] == f'{{"inputImage": "{base64_images[0]}"}}'
        assert mock_client.invoke_model.call_args_list[1][1]["modelId"] == "amazon.titan-embed-image-v1"
        assert mock_client.invoke_model.call_args_list[1][1]["body"] == f'{{"inputImage": "{base64_images[1]}"}}'

        assert result[0] == [0.1, 0.2, 0.3]
        assert result[1] == [0.1, 0.2, 0.3]

    def test_embed_cohere_multiple_embedding_types(self):
        with pytest.raises(ValueError):
            AmazonBedrockDocumentImageEmbedder(model="cohere.embed-english-v3", embedding_types=["float", "int8"])

    def test_run_cohere_end_to_end(self, image_paths):
        embedder = AmazonBedrockDocumentImageEmbedder(model="cohere.embed-english-v3")

        def mock_invoke_model(*args, **kwargs):
            return {"body": io.StringIO('{"embeddings": [[0.1, 0.2, 0.3]]}')}

        with patch.object(embedder, "_client") as mock_client:
            mock_client.invoke_model.side_effect = mock_invoke_model
            docs = [Document(content="cat", meta={"file_path": str(image_paths[0])})]
            result = embedder.run(documents=docs)

        assert len(result["documents"]) == 1
        assert result["documents"][0].embedding == [0.1, 0.2, 0.3]
        assert result["documents"][0].meta["embedding_source"] == {
            "type": "image",
            "file_path_meta_field": "file_path",
        }

    def test_run_cohere_interleaved_text_and_image(self, image_paths):
        embedder = AmazonBedrockDocumentImageEmbedder(
            model="cohere.embed-v4:0",
            include_content=True,
            meta_fields_to_embed=["file_name"],
            embedding_types=["float"],
            progress_bar=False,
        )
        docs = [Document(content="A page about cats", meta={"file_path": image_paths[0], "file_name": "cats.pdf"})]

        with patch.object(embedder, "_client") as mock_client:
            mock_client.invoke_model.return_value = {"body": io.StringIO('{"embeddings": {"float": [[0.1, 0.2]]}}')}
            result = embedder.run(documents=docs)

        request_body = json.loads(mock_client.invoke_model.call_args.kwargs["body"])
        assert mock_client.invoke_model.call_args.kwargs["modelId"] == "cohere.embed-v4:0"
        assert request_body["input_type"] == "search_document"
        assert request_body["embedding_types"] == ["float"]
        content = request_body["inputs"][0]["content"]
        assert content[0] == {"type": "text", "text": "cats.pdf\nA page about cats"}
        assert content[1]["type"] == "image_url"
        assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        assert result["documents"][0].embedding == [0.1, 0.2]

    def test_run_titan_end_to_end(self, image_paths):
        embedder = AmazonBedrockDocumentImageEmbedder(model="amazon.titan-embed-image-v1")

        def mock_invoke_model(*args, **kwargs):
            return {"body": io.StringIO('{"embedding": [0.4, 0.5]}')}

        with patch.object(embedder, "_client") as mock_client:
            mock_client.invoke_model.side_effect = mock_invoke_model
            docs = [Document(content="apple", meta={"file_path": str(image_paths[0])})]
            result = embedder.run(documents=docs)

        assert result["documents"][0].embedding == [0.4, 0.5]

    def test_run_with_pdf_cohere(self, image_paths):
        embedder = AmazonBedrockDocumentImageEmbedder(model="cohere.embed-english-v3")

        def mock_invoke_model(*args, **kwargs):
            return {"body": io.StringIO('{"embeddings": [[0.9]]}')}

        with patch.object(embedder, "_client") as mock_client:
            mock_client.invoke_model.side_effect = mock_invoke_model
            pdf_doc = Document(content="pdf", meta={"file_path": str(image_paths[2]), "page_number": 1})
            result = embedder.run(documents=[pdf_doc])

        assert result["documents"][0].embedding == [0.9]
        body_sent = mock_client.invoke_model.call_args.kwargs["body"]
        assert "data:image/jpeg;base64," in body_sent

    def test_run_with_pdf_application_inference_profile(self, image_paths):
        embedder = AmazonBedrockDocumentImageEmbedder(model=APPLICATION_INFERENCE_PROFILE_ARN, model_family="cohere")

        with patch.object(embedder, "_client") as mock_client:
            mock_client.invoke_model.return_value = {"body": io.StringIO('{"embeddings": [[0.9]]}')}
            pdf_doc = Document(content="pdf", meta={"file_path": str(image_paths[2]), "page_number": 1})
            result = embedder.run(documents=[pdf_doc])

        assert result["documents"][0].embedding == [0.9]
        assert "data:image/jpeg;base64," in mock_client.invoke_model.call_args.kwargs["body"]

    def test_embed_titan_with_embedding_config(self, image_paths):
        embedder = AmazonBedrockDocumentImageEmbedder(
            model="amazon.titan-embed-image-v1",
            embeddingConfig={"outputEmbeddingLength": 256},
        )

        def mock_invoke_model(*args, **kwargs):
            return {"body": io.StringIO('{"embedding": [0.1]}')}

        with patch.object(embedder, "_client") as mock_client:
            mock_client.invoke_model.side_effect = mock_invoke_model
            embedder._embed_titan(images=["fake_base64"])

        body_sent = mock_client.invoke_model.call_args.kwargs["body"]
        assert '"embeddingConfig": {"outputEmbeddingLength": 256}' in body_sent

    def test_embed_titan_invocation_error(self):
        embedder = AmazonBedrockDocumentImageEmbedder(model="amazon.titan-embed-image-v1")

        with patch.object(embedder, "_client") as mock_client:
            mock_client.invoke_model.side_effect = ClientError(
                error_response={"Error": {"Code": "x", "Message": "y"}},
                operation_name="invoke_model",
            )
            with pytest.raises(AmazonBedrockInferenceError):
                embedder._embed_titan(images=["fake_base64"])


class TestComponentLifecycle:
    def test_warm_up_uses_resolved_credentials(self, mock_boto3_session, set_env_variables):
        embedder = AmazonBedrockDocumentImageEmbedder(model="cohere.embed-english-v3")
        embedder.warm_up()
        mock_boto3_session.assert_called_once_with(
            aws_access_key_id="some_fake_id",
            aws_secret_access_key="some_fake_key",
            aws_session_token="some_fake_token",
            region_name="fake_region",
            profile_name="some_fake_profile",
        )

    def test_key_resolved_at_warm_up_not_init(self, monkeypatch):
        monkeypatch.delenv("MISSING_AWS_ACCESS_KEY", raising=False)
        embedder = AmazonBedrockDocumentImageEmbedder(
            model="cohere.embed-english-v3",
            aws_access_key_id=Secret.from_env_var("MISSING_AWS_ACCESS_KEY"),
        )
        with pytest.raises(AmazonBedrockConfigurationError):
            embedder.warm_up()

    def test_warm_up_connection_error(self, mock_boto3_session):
        mock_boto3_session.side_effect = Exception("some connection error")
        embedder = AmazonBedrockDocumentImageEmbedder(model="cohere.embed-english-v3")
        with pytest.raises(AmazonBedrockConfigurationError):
            embedder.warm_up()

    def test_sync_lifecycle(self, mock_boto3_session):
        embedder = AmazonBedrockDocumentImageEmbedder(model="cohere.embed-english-v3")
        client = mock_boto3_session.return_value.client.return_value
        embedder.warm_up()
        assert embedder._client is client
        embedder.close()
        client.close.assert_called_once_with()
        assert embedder._client is None
        embedder.warm_up()
        assert mock_boto3_session.call_count == 2

    def test_warm_up_is_idempotent(self, mock_boto3_session):
        embedder = AmazonBedrockDocumentImageEmbedder(model="cohere.embed-english-v3")
        embedder.warm_up()
        embedder.warm_up()
        mock_boto3_session.assert_called_once()

    def test_close_is_safe_without_warm_up(self):
        embedder = AmazonBedrockDocumentImageEmbedder(model="cohere.embed-english-v3")
        embedder.close()
        assert embedder._client is None


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("AWS_ACCESS_KEY_ID") or not os.getenv("AWS_SECRET_ACCESS_KEY") or not os.getenv("AWS_DEFAULT_REGION"),
    reason="AWS credentials are not set",
)
class TestAmazonBedrockDocumentImageEmbedderIntegration:
    @pytest.mark.parametrize("model", ["cohere.embed-v4:0", "cohere.embed-english-v3"])
    def test_live_run_with_cohere(self, image_paths, model):
        embedder = AmazonBedrockDocumentImageEmbedder(model=model, embedding_types=["int8"])

        documents = []
        for i, path in enumerate(image_paths):
            document = Document(content=f"document number {i}", meta={"file_path": path})
            if str(path).endswith(".pdf"):
                document.meta["page_number"] = 1
            documents.append(document)

        result = embedder.run(documents=documents)

        assert isinstance(result["documents"], list)
        assert len(result["documents"]) == len(documents)
        for doc, new_doc in zip(documents, result["documents"], strict=True):
            assert doc.embedding is None
            assert new_doc is not doc
            assert isinstance(new_doc, Document)
            assert isinstance(new_doc.embedding, list)
            assert isinstance(new_doc.embedding[0], int)
            assert "embedding_source" not in doc.meta
            assert "embedding_source" in new_doc.meta
            assert new_doc.meta["embedding_source"]["type"] == "image"
            assert "file_path_meta_field" in new_doc.meta["embedding_source"]

    def test_live_run_with_cohere_interleaved_text_and_image(self, image_paths):
        embedder = AmazonBedrockDocumentImageEmbedder(
            model="cohere.embed-v4:0",
            include_content=True,
            meta_fields_to_embed=["file_name"],
            embedding_separator=" | ",
            embedding_types=["float"],
        )
        documents = []
        for i, path in enumerate(image_paths):
            meta = {"file_path": path, "file_name": path.name}
            if path.suffix == ".pdf":
                meta["page_number"] = 1
            documents.append(Document(content=f"document number {i}", meta=meta))

        result = embedder.run(documents=documents)

        assert len(result["documents"]) == len(documents)
        for doc, new_doc in zip(documents, result["documents"], strict=True):
            assert doc.embedding is None
            assert new_doc is not doc
            assert new_doc.content == doc.content
            assert new_doc.embedding is not None
            assert len(new_doc.embedding) == 1536
            assert all(isinstance(value, float) for value in new_doc.embedding)
            assert "embedding_source" not in doc.meta
            assert new_doc.meta["file_name"] == doc.meta["file_name"]

    def test_live_run_with_titan(self, image_paths):
        embedder = AmazonBedrockDocumentImageEmbedder(model="amazon.titan-embed-image-v1", image_size=(100, 100))

        documents = []
        for i, path in enumerate(image_paths):
            document = Document(content=f"document number {i}", meta={"file_path": path})
            if str(path).endswith(".pdf"):
                document.meta["page_number"] = 1
            documents.append(document)

        result = embedder.run(documents=documents)

        assert isinstance(result["documents"], list)
        assert len(result["documents"]) == len(documents)
        for doc, new_doc in zip(documents, result["documents"], strict=True):
            assert doc.embedding is None
            assert new_doc is not doc
            assert isinstance(new_doc, Document)
            assert isinstance(new_doc.embedding, list)
            assert isinstance(new_doc.embedding[0], float)
            assert "embedding_source" not in doc.meta
            assert "embedding_source" in new_doc.meta
            assert new_doc.meta["embedding_source"]["type"] == "image"
            assert "file_path_meta_field" in new_doc.meta["embedding_source"]
