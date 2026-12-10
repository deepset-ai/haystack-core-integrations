# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from haystack import component, default_from_dict, default_to_dict, logging
from haystack.lazy_imports import LazyImport
from haystack.utils import Secret
from haystack.utils.url_validation import is_valid_http_url
from huggingface_hub import AsyncInferenceClient, InferenceClient

from haystack_integrations.common.huggingface_api.utils import (
    HFEmbeddingAPIType,
    HFModelType,
    _build_grpc_embedding_request,
    _check_valid_model,
    _check_valid_model_async,
    _grpc_metadata,
)

with LazyImport("Run 'pip install \"huggingface-api-haystack[grpc]\"' for grpc support.") as grpc_import:
    from grpc_requests import Client
    from grpc_requests.aio import AsyncClient


logger = logging.getLogger(__name__)

# embeddings returned by the API can have shape (embedding_dim,) or (1, embedding_dim)
_MAX_EMBEDDING_NDIM = 2


@component
class HuggingFaceAPITextEmbedder:
    """
    Embeds strings using Hugging Face APIs.

    Use it with the following Hugging Face APIs:
    - [Inference Providers](https://huggingface.co/docs/inference-providers/index)
    - [Inference Endpoints](https://huggingface.co/inference-endpoints)
    - [Self-hosted Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference)

    ### Usage examples

    #### With Inference Providers

    ```python
    from haystack_integrations.components.embedders.huggingface_api import HuggingFaceAPITextEmbedder
    from haystack.utils import Secret

    text_embedder = HuggingFaceAPITextEmbedder(api_type="serverless_inference_api",
                                               api_params={"model": "BAAI/bge-small-en-v1.5"},
                                               token=Secret.from_token("<your-api-key>"))

    print(text_embedder.run("I love pizza!"))

    # {'embedding': [0.017020374536514282, -0.023255806416273117, ...],
    ```

    #### With Inference Endpoints

    ```python
    from haystack_integrations.components.embedders.huggingface_api import HuggingFaceAPITextEmbedder
    from haystack.utils import Secret
    text_embedder = HuggingFaceAPITextEmbedder(api_type="inference_endpoints",
                                               api_params={"model": "BAAI/bge-small-en-v1.5"},
                                               token=Secret.from_token("<your-api-key>"))

    print(text_embedder.run("I love pizza!"))

    # {'embedding': [0.017020374536514282, -0.023255806416273117, ...],
    ```

    #### With self-hosted text embeddings inference

    ```python
    from haystack_integrations.components.embedders.huggingface_api import HuggingFaceAPITextEmbedder
    from haystack.utils import Secret

    text_embedder = HuggingFaceAPITextEmbedder(api_type="text_embeddings_inference",
                                               api_params={"url": "http://localhost:8080"})

    print(text_embedder.run("I love pizza!"))

    # {'embedding': [0.017020374536514282, -0.023255806416273117, ...],
    ```
    """

    def __init__(
        self,
        api_type: HFEmbeddingAPIType | str,
        api_params: dict[str, str],
        token: Secret | None = Secret.from_env_var(["HF_API_TOKEN", "HF_TOKEN"], strict=False),
        prefix: str = "",
        suffix: str = "",
        truncate: bool | None = True,
        normalize: bool | None = False,
        use_grpc: bool = False,
    ) -> None:
        """
        Creates a HuggingFaceAPITextEmbedder component.

        :param api_type:
            The type of Hugging Face API to use.
        :param api_params:
            A dictionary with the following keys:
            - `model`: Hugging Face model ID. Required when `api_type` is `SERVERLESS_INFERENCE_API`.
            - `url`: URL of the inference endpoint, or gRPC target. Required when `api_type` is
            `INFERENCE_ENDPOINTS` or `TEXT_EMBEDDINGS_INFERENCE`.
        :param token: The Hugging Face token to use as bearer authorization.
            Check your HF token in your [account settings](https://huggingface.co/settings/tokens).
        :param prefix:
            A string to add at the beginning of each text.
        :param suffix:
            A string to add at the end of each text.
        :param truncate:
            Truncates the input text to the maximum length supported by the model.
            Applicable when `api_type` is `TEXT_EMBEDDINGS_INFERENCE`, or `INFERENCE_ENDPOINTS`
            if the backend uses Text Embeddings Inference.
            If `api_type` is `SERVERLESS_INFERENCE_API`, this parameter is ignored.
        :param normalize:
            Normalizes the embeddings to unit length.
            Applicable when `api_type` is `TEXT_EMBEDDINGS_INFERENCE`, or `INFERENCE_ENDPOINTS`
            if the backend uses Text Embeddings Inference.
            If `api_type` is `SERVERLESS_INFERENCE_API`, this parameter is ignored.
        :param use_grpc:
            Use gRPC instead of HTTP. Requires `huggingface-api-haystack[grpc]`.
        :raises ValueError:
            If the required `model` or `url` is missing from `api_params`, the HTTP `url` is invalid,
            or the `api_type` is unknown or is `SERVERLESS_INFERENCE_API` with `use_grpc=True`.
        """
        if isinstance(api_type, str):
            api_type = HFEmbeddingAPIType.from_str(api_type)

        if use_grpc and api_type == HFEmbeddingAPIType.SERVERLESS_INFERENCE_API:
            msg = "gRPC is not supported by Hugging Face Inference Providers."
            raise ValueError(msg)

        if api_type == HFEmbeddingAPIType.SERVERLESS_INFERENCE_API:
            model = api_params.get("model")
            if model is None:
                msg = (
                    "To use Hugging Face Inference Providers, you need to specify the `model` parameter "
                    "in `api_params`."
                )
                raise ValueError(msg)
            model_or_url = model
        elif api_type in [HFEmbeddingAPIType.INFERENCE_ENDPOINTS, HFEmbeddingAPIType.TEXT_EMBEDDINGS_INFERENCE]:
            url = api_params.get("url")
            if url is None:
                msg = (
                    "To use Text Embeddings Inference or Inference Endpoints, you need to specify the `url` "
                    "parameter in `api_params`."
                )
                raise ValueError(msg)
            if not use_grpc and not is_valid_http_url(url):
                msg = f"Invalid URL: {url}"
                raise ValueError(msg)
            model_or_url = url
        else:
            msg = f"Unknown api_type {api_type}"
            raise ValueError(msg)

        if use_grpc:
            grpc_import.check()

        self.api_type = api_type
        self.api_params = api_params
        self.token = token
        self.prefix = prefix
        self.suffix = suffix
        self.truncate = truncate
        self.normalize = normalize
        self._model_or_url = model_or_url
        self.use_grpc = use_grpc
        self._client: InferenceClient | None = None
        self._async_client: AsyncInferenceClient | None = None
        self._grpc_client: Client | None = None
        self._async_grpc_client: AsyncClient | None = None

    def _client_kwargs(self) -> dict[str, Any]:
        """Build the keyword arguments used to create Hugging Face clients."""
        return {"model": self._model_or_url, "token": self.token.resolve_value() if self.token else None}

    def warm_up(self) -> None:
        """Create the synchronous client."""
        if self.use_grpc:
            if self._grpc_client is None:
                self._grpc_client = Client(self._model_or_url)
            return

        if self._client is None:
            if self.api_type == HFEmbeddingAPIType.SERVERLESS_INFERENCE_API:
                _check_valid_model(self._model_or_url, HFModelType.EMBEDDING, self.token)
            self._client = InferenceClient(**self._client_kwargs())

    async def warm_up_async(self) -> None:
        """Create the asynchronous client."""
        if self.use_grpc:
            if self._async_grpc_client is None:
                self._async_grpc_client = await AsyncClient.create(self._model_or_url)
            return

        if self._async_client is None:
            if self.api_type == HFEmbeddingAPIType.SERVERLESS_INFERENCE_API:
                await _check_valid_model_async(self._model_or_url, HFModelType.EMBEDDING, self.token)
            self._async_client = AsyncInferenceClient(**self._client_kwargs())

    def close(self) -> None:
        """Close the synchronous client."""
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._grpc_client is not None:
            self._grpc_client.channel.close()
            self._grpc_client = None

    async def close_async(self) -> None:
        """Close the asynchronous client."""
        if self._async_client is not None:
            await self._async_client.close()
            self._async_client = None
        if self._async_grpc_client is not None:
            await self._async_grpc_client.channel.close()
            self._async_grpc_client = None

    def _prepare_input(self, text: str) -> tuple[str, bool | None, bool | None]:
        if not isinstance(text, str):
            msg = (
                "HuggingFaceAPITextEmbedder expects a string as an input."
                "In case you want to embed a list of Documents, please use the HuggingFaceAPIDocumentEmbedder."
            )
            raise TypeError(msg)

        truncate = self.truncate
        normalize = self.normalize

        if self.api_type == HFEmbeddingAPIType.SERVERLESS_INFERENCE_API:
            if truncate is not None:
                msg = "`truncate` parameter is not supported for Hugging Face Inference Providers. It will be ignored."
                logger.warning(msg)
                truncate = None
            if normalize is not None:
                msg = "`normalize` parameter is not supported for Hugging Face Inference Providers. It will be ignored."
                logger.warning(msg)
                normalize = None

        text_to_embed = self.prefix + text + self.suffix

        return text_to_embed, truncate, normalize

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            api_type=str(self.api_type),
            api_params=self.api_params,
            prefix=self.prefix,
            suffix=self.suffix,
            token=self.token,
            truncate=self.truncate,
            normalize=self.normalize,
            use_grpc=self.use_grpc,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HuggingFaceAPITextEmbedder":
        """
        Deserializes the component from a dictionary.

        :param data:
            Dictionary to deserialize from.
        :returns:
            Deserialized component.
        """
        return default_from_dict(cls, data)

    @component.output_types(embedding=list[float])
    def run(self, text: str) -> dict[str, Any]:
        """
        Embeds a single string.

        :param text:
            Text to embed.

        :raises TypeError:
            If `text` is not a string.
        :raises ValueError:
            If the embedding returned by the API has an unexpected shape.
        :returns:
            A dictionary with the following keys:
            - `embedding`: The embedding of the input text.
        """
        self.warm_up()
        text_to_embed, truncate_val, normalize_val = self._prepare_input(text)

        if self.use_grpc:
            assert self._grpc_client is not None  # noqa: S101
            response = self._grpc_client.unary_unary(
                "tei.v1.Embed",
                "Embed",
                _build_grpc_embedding_request(text_to_embed, truncate_val, normalize_val),
                metadata=_grpc_metadata(self.token),
            )
            return {"embedding": response["embeddings"]}

        assert self._client is not None  # noqa: S101
        np_embedding = self._client.feature_extraction(
            text=text_to_embed, truncate=truncate_val, normalize=normalize_val
        )

        error_msg = f"Expected embedding shape (1, embedding_dim) or (embedding_dim,), got {np_embedding.shape}"
        if np_embedding.ndim > _MAX_EMBEDDING_NDIM:
            raise ValueError(error_msg)
        if np_embedding.ndim == _MAX_EMBEDDING_NDIM and np_embedding.shape[0] != 1:
            raise ValueError(error_msg)

        embedding = np_embedding.flatten().tolist()

        return {"embedding": embedding}

    @component.output_types(embedding=list[float])
    async def run_async(self, text: str) -> dict[str, Any]:
        """
        Embeds a single string asynchronously.

        :param text:
            Text to embed.

        :raises TypeError:
            If `text` is not a string.
        :raises ValueError:
            If the embedding returned by the API has an unexpected shape.
        :returns:
            A dictionary with the following keys:
            - `embedding`: The embedding of the input text.
        """
        await self.warm_up_async()
        text_to_embed, truncate_val, normalize_val = self._prepare_input(text)

        if self.use_grpc:
            assert self._async_grpc_client is not None  # noqa: S101
            response = await self._async_grpc_client.unary_unary(
                "tei.v1.Embed",
                "Embed",
                _build_grpc_embedding_request(text_to_embed, truncate_val, normalize_val),
                metadata=_grpc_metadata(self.token),
            )
            return {"embedding": response["embeddings"]}

        assert self._async_client is not None  # noqa: S101
        np_embedding = await self._async_client.feature_extraction(
            text=text_to_embed, truncate=truncate_val, normalize=normalize_val
        )

        error_msg = f"Expected embedding shape (1, embedding_dim) or (embedding_dim,), got {np_embedding.shape}"
        if np_embedding.ndim > _MAX_EMBEDDING_NDIM:
            raise ValueError(error_msg)
        if np_embedding.ndim == _MAX_EMBEDDING_NDIM and np_embedding.shape[0] != 1:
            raise ValueError(error_msg)

        embedding = np_embedding.flatten().tolist()

        return {"embedding": embedding}
