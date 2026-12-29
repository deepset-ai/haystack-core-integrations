# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0
import os
import tempfile
from unittest.mock import Mock, patch

import httpx
import pytest
from haystack import Document
from haystack.utils.auth import Secret
from PIL import Image

from haystack_integrations.components.embedders.jina.document_image_embedder import JinaDocumentImageEmbedder

MOCK_EMBEDDING_DIM = 512


class TestJinaDocumentImageEmbedder:
    def test_init_default(self, monkeypatch):
        monkeypatch.setenv("JINA_API_KEY", "fake-api-key")
        embedder = JinaDocumentImageEmbedder()
        assert embedder.model_name == "jina-clip-v2"
        assert embedder.base_url == "https://api.jina.ai/v1/embeddings"
        assert embedder.file_path_meta_field == "file_path"
        assert embedder.root_path == ""
        assert embedder.embedding_dimension is None
        assert embedder.image_size is None
        assert embedder.batch_size == 5
        assert embedder.api_key == Secret.from_env_var("JINA_API_KEY")

    def test_init_with_parameters(self):
        embedder = JinaDocumentImageEmbedder(
            api_key=Secret.from_token("fake-api-token"),
            model="jina-embeddings-v4",
            base_url="https://my.custom.url/v1/embeddings",
            file_path_meta_field="custom_file_path",
            root_path="/custom/root",
            embedding_dimension=256,
            image_size=(512, 512),
            batch_size=5,
        )
        assert embedder.model_name == "jina-embeddings-v4"
        assert embedder.base_url == "https://my.custom.url/v1/embeddings"
        assert embedder.file_path_meta_field == "custom_file_path"
        assert embedder.root_path == "/custom/root"
        assert embedder.embedding_dimension == 256
        assert embedder.image_size == (512, 512)
        assert embedder.batch_size == 5
        assert embedder.api_key == Secret.from_token("fake-api-token")

    def test_to_dict(self, monkeypatch):
        monkeypatch.setenv("JINA_API_KEY", "fake-api-key")
        component = JinaDocumentImageEmbedder(
            api_key=Secret.from_env_var("JINA_API_KEY"),
            model="jina-clip-v2",
            base_url="https://api.jina.ai/v1/embeddings",
            file_path_meta_field="image_path",
            root_path="/images",
            embedding_dimension=512,
            image_size=(256, 256),
            batch_size=5,
        )
        data = component.to_dict()
        expected = {
            "type": "haystack_integrations.components.embedders.jina.document_image_embedder.JinaDocumentImageEmbedder",
            "init_parameters": {
                "api_key": {"env_vars": ["JINA_API_KEY"], "strict": True, "type": "env_var"},
                "model": "jina-clip-v2",
                "base_url": "https://api.jina.ai/v1/embeddings",
                "file_path_meta_field": "image_path",
                "root_path": "/images",
                "embedding_dimension": 512,
                "image_size": (256, 256),
                "batch_size": 5,
            },
        }
        assert data == expected

    def test_from_dict(self, monkeypatch):
        monkeypatch.setenv("JINA_API_KEY", "fake-api-key")
        data = {
            "type": "haystack_integrations.components.embedders.jina.document_image_embedder.JinaDocumentImageEmbedder",
            "init_parameters": {
                "api_key": {"env_vars": ["JINA_API_KEY"], "strict": True, "type": "env_var"},
                "model": "jina-clip-v2",
                "base_url": "https://api.jina.ai/v1/embeddings",
                "file_path_meta_field": "image_path",
                "root_path": "/images",
                "embedding_dimension": 512,
                "image_size": (256, 256),
                "batch_size": 5,
            },
        }
        component = JinaDocumentImageEmbedder.from_dict(data)
        assert component.model_name == "jina-clip-v2"
        assert component.base_url == "https://api.jina.ai/v1/embeddings"
        assert component.file_path_meta_field == "image_path"
        assert component.root_path == "/images"
        assert component.embedding_dimension == 512
        assert component.image_size == (256, 256)
        assert component.batch_size == 5
        assert component.api_key == Secret.from_env_var("JINA_API_KEY")

    def test_run_wrong_input_format(self):
        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))
        list_integers_input = [1, 2, 3]
        with pytest.raises(TypeError, match="JinaDocumentImageEmbedder expects a list of Documents as input"):
            embedder.run(documents=list_integers_input)

        string_input = "text"
        with pytest.raises(TypeError, match="JinaDocumentImageEmbedder expects a list of Documents as input"):
            embedder.run(documents=string_input)

    def test_run_on_empty_list(self):
        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))
        empty_list_input = []
        result = embedder.run(documents=empty_list_input)
        assert result == {"documents": []}

    def test_run_with_successful_request(self):
        documents = [Document(content="Test image", meta={"file_path": "test.jpg"})]

        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))

        mock_response = httpx.Response(
            200,
            json={
                "data": [{"embedding": [1.0] * MOCK_EMBEDDING_DIM}],
                "model": "jina-clip-v2",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

        # Mock the _extract_images_to_embed method to return base64 image data
        with patch.object(embedder, "_extract_images_to_embed", return_value=["data:image/jpeg;base64,fake_base64"]):
            with patch("httpx.Client.post", return_value=mock_response):
                result = embedder.run(documents=documents)

                assert "documents" in result
                assert len(result["documents"]) == 1
                assert result["documents"][0].embedding == [1.0] * MOCK_EMBEDDING_DIM
                assert result["documents"][0].meta["embedding_source"]["type"] == "image"

    def test_run_with_api_error(self):
        documents = [Document(content="Test image", meta={"file_path": "test.jpg"})]

        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))

        mock_response = httpx.Response(400, json={"detail": "API Error occurred"})

        # Mock the _extract_images_to_embed method to return base64 image data
        with patch.object(embedder, "_extract_images_to_embed", return_value=["data:image/jpeg;base64,fake_base64"]):
            with patch("httpx.Client.post", return_value=mock_response):
                with pytest.raises(RuntimeError, match="Jina API error: API Error occurred"):
                    embedder.run(documents=documents)

    @patch("haystack_integrations.components.embedders.jina.document_image_embedder._extract_image_sources_info")
    @patch("haystack_integrations.components.embedders.jina.document_image_embedder._batch_convert_pdf_pages_to_images")
    def test_extract_images_to_embed_none_images(self, mock_batch_convert, mock_extract_info):
        documents = [Document(content="Test image", meta={"file_path": "test.jpg"})]
        mock_extract_info.return_value = [{"path": "test.jpg", "mime_type": "image/jpeg"}]
        mock_batch_convert.return_value = {}

        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))

        # Mock ByteStream to simulate complete failure
        mock_path = "haystack_integrations.components.embedders.jina.document_image_embedder.ByteStream"
        with patch(mock_path) as mock_bytestream:
            mock_bytestream.from_file_path.side_effect = Exception("File not found")
            with pytest.raises(Exception, match="File not found"):
                embedder._extract_images_to_embed(documents)

    @patch("haystack_integrations.components.embedders.jina.document_image_embedder._extract_image_sources_info")
    @patch("haystack_integrations.components.embedders.jina.document_image_embedder.ByteStream")
    @patch("haystack_integrations.components.embedders.jina.document_image_embedder._encode_image_to_base64")
    @patch("haystack_integrations.components.embedders.jina.document_image_embedder._batch_convert_pdf_pages_to_images")
    def test_extract_images_to_embed_conversion_failure(
        self, mock_batch_convert, mock_encode, mock_bytestream, mock_extract_info
    ):
        documents = [Document(content="Test image", meta={"file_path": "test.jpg"})]
        mock_extract_info.return_value = [{"path": "test.jpg", "mime_type": "image/jpeg"}]
        mock_bytestream.from_file_path.return_value = Mock()
        mock_encode.side_effect = Exception("Encoding failed")
        mock_batch_convert.return_value = {}

        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))

        with pytest.raises(Exception, match="Encoding failed"):
            embedder._extract_images_to_embed(documents)

    @patch("haystack_integrations.components.embedders.jina.document_image_embedder._extract_image_sources_info")
    @patch("haystack_integrations.components.embedders.jina.document_image_embedder.ByteStream")
    @patch("haystack_integrations.components.embedders.jina.document_image_embedder._encode_image_to_base64")
    def test_extract_images_to_embed_success(self, mock_encode, mock_bytestream, mock_extract_info):
        documents = [Document(content="Test image", meta={"file_path": "test.jpg"})]
        mock_extract_info.return_value = [{"path": "test.jpg", "mime_type": "image/jpeg"}]
        mock_bytestream.from_file_path.return_value = Mock()
        mock_encode.return_value = ("image/jpeg", "fake_base64_data")

        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))
        result = embedder._extract_images_to_embed(documents)

        assert result == ["data:image/jpeg;base64,fake_base64_data"]

    def test_run_with_connection_error(self):
        documents = [Document(content="Test image", meta={"file_path": "test.jpg"})]
        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))

        with patch.object(embedder, "_extract_images_to_embed", return_value=["data:image/jpeg;base64,fake_base64"]):
            with patch("httpx.Client.post", side_effect=Exception("Connection failed")):
                with pytest.raises(RuntimeError, match="Error calling Jina API: Connection failed"):
                    embedder.run(documents=documents)

    @pytest.mark.parametrize(
        "second", [{"index": 0}, {}, {"index": 2}, {"index": None}, {"index": "1"}, {"index": True}]
    )
    def test_invalid_image_indices(self, second):
        response = {"data": [{"index": 0, "embedding": [1.0]}, {**second, "embedding": [2.0]}]}
        with pytest.raises(RuntimeError, match="invalid image embedding indices"):
            JinaDocumentImageEmbedder._process_batch_response(response, [], expected_count=2)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_async", [False, True])
    async def test_rejects_short_batch_before_next_request(self, use_async):
        documents = [Document(meta={"file_path": f"test{i}.jpg"}) for i in range(3)]
        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"), batch_size=2)
        client = "httpx.AsyncClient.post" if use_async else "httpx.Client.post"
        response = httpx.Response(200, json={"data": [{"embedding": [1.0]}]})
        with patch.object(embedder, "_extract_images_to_embed", return_value=["a", "b", "c"]):
            with patch(client, return_value=response) as mock_post:
                with pytest.raises(RuntimeError, match="Expected 2 image embeddings, received 1"):
                    if use_async:
                        await embedder.run_async(documents=documents)
                    else:
                        embedder.run(documents=documents)
                mock_post.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_async", [False, True])
    @pytest.mark.parametrize("indexed", [False, True])
    async def test_run_with_batch_processing(self, use_async, indexed):
        # Test with more documents than batch size
        documents = [Document(content=f"Test image {i}", meta={"file_path": f"test{i}.jpg"}) for i in range(12)]
        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"), batch_size=5)

        fake_images = [f"data:image/jpeg;base64,fake_base64_{i}" for i in range(12)]

        def mock_response_func(*_args, **kwargs):
            batch = kwargs["json"]["input"]
            data = [{"embedding": [float(fake_images.index(image))]} for image in batch]
            if indexed:
                # Indices restart at zero for each request.
                data = [{"index": i, **item} for i, item in enumerate(data)][::-1]
            return httpx.Response(200, json={"data": data})

        with patch.object(embedder, "_extract_images_to_embed", return_value=fake_images):
            client = "httpx.AsyncClient.post" if use_async else "httpx.Client.post"
            with patch(client, side_effect=mock_response_func) as mock_post:
                if use_async:
                    result = await embedder.run_async(documents=documents)
                else:
                    result = embedder.run(documents=documents)

                # Should have made 3 API calls (12 images / 5 batch_size = 3 batches: 5, 5, 2)
                assert mock_post.call_count == 3
                assert [doc.embedding for doc in result["documents"]] == [[float(i)] for i in range(12)]

                # Check batch sizes: first two should be 5, last should be 2
                call_args_list = mock_post.call_args_list
                assert len(call_args_list[0][1]["json"]["input"]) == 5  # First batch: 5 images
                assert len(call_args_list[1][1]["json"]["input"]) == 5  # Second batch: 5 images
                assert len(call_args_list[2][1]["json"]["input"]) == 2  # Third batch: 2 images

    @patch("haystack_integrations.components.embedders.jina.document_image_embedder._extract_image_sources_info")
    def test_extract_images_pdf_missing_page_number_raises_value_error(self, mock_extract_info):
        documents = [Document(content="PDF doc", meta={"file_path": "test.pdf"})]
        mock_extract_info.return_value = [{"path": "test.pdf", "mime_type": "application/pdf"}]

        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))
        with pytest.raises(ValueError, match="Page number is required for PDF document at index 0"):
            embedder._extract_images_to_embed(documents)

    @patch("haystack_integrations.components.embedders.jina.document_image_embedder._extract_image_sources_info")
    @patch("haystack_integrations.components.embedders.jina.document_image_embedder._batch_convert_pdf_pages_to_images")
    def test_extract_images_pdf_conversion_silent_failure_raises_runtime_error(
        self, mock_batch_convert, mock_extract_info
    ):
        documents = [Document(content="PDF doc", meta={"file_path": "test.pdf", "page_number": 1})]
        mock_extract_info.return_value = [{"path": "test.pdf", "mime_type": "application/pdf", "page_number": 1}]
        # PDF conversion returns empty dict: image stays None without raising
        mock_batch_convert.return_value = {}

        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))
        with pytest.raises(RuntimeError, match="Conversion failed for some documents"):
            embedder._extract_images_to_embed(documents)

    @pytest.mark.asyncio
    async def test_run_async_with_connection_error(self):
        documents = [Document(content="img", meta={"file_path": "test.jpg"})]
        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))

        with patch.object(embedder, "_extract_images_to_embed", return_value=["data:image/jpeg;base64,x"]):
            with patch("httpx.AsyncClient.post", side_effect=Exception("Connection failed")):
                with pytest.raises(RuntimeError, match="Error calling Jina API: Connection failed"):
                    await embedder.run_async(documents=documents)

    @pytest.mark.asyncio
    async def test_run_async_with_successful_request(self):
        documents = [Document(content="Test image", meta={"file_path": "test.jpg"})]

        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))

        mock_response = httpx.Response(
            200,
            json={
                "data": [{"embedding": [1.0] * MOCK_EMBEDDING_DIM}],
                "model": "jina-clip-v2",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

        with patch.object(embedder, "_extract_images_to_embed", return_value=["data:image/jpeg;base64,fake_base64"]):
            with patch("httpx.AsyncClient.post", return_value=mock_response):
                result = await embedder.run_async(documents=documents)

                assert "documents" in result
                assert len(result["documents"]) == 1
                assert result["documents"][0].embedding == [1.0] * MOCK_EMBEDDING_DIM
                assert result["documents"][0].meta["embedding_source"]["type"] == "image"

    @pytest.mark.asyncio
    async def test_run_async_on_empty_list(self):
        embedder = JinaDocumentImageEmbedder(api_key=Secret.from_token("fake-api-key"))
        result = await embedder.run_async(documents=[])
        assert result == {"documents": []}

    @pytest.mark.skipif(not os.environ.get("JINA_API_KEY", None), reason="JINA_API_KEY not set")
    @pytest.mark.integration
    def test_run_integration(self):
        """Integration test for JinaDocumentImageEmbedder."""
        embedder = JinaDocumentImageEmbedder(model="jina-clip-v2")

        # Create a simple test image
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_file:
            # Create a simple RGB image (100x100 red square)
            test_image = Image.new("RGB", (100, 100), color="red")
            test_image.save(tmp_file.name, "JPEG")

            # Create document with the test image
            documents = [Document(content="A red square", meta={"file_path": tmp_file.name})]

            # Run the embedder
            result = embedder.run(documents=documents)

            # Verify the results
            assert "documents" in result
            assert len(result["documents"]) == 1

            doc = result["documents"][0]
            assert doc.embedding is not None
            assert isinstance(doc.embedding, list)
            assert len(doc.embedding) > 0  # Should have embedding dimensions
            assert all(isinstance(x, (int, float)) for x in doc.embedding)
            assert doc.meta["embedding_source"]["type"] == "image"
