# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from haystack import Document, component, logging
from haystack.dataclasses import SparseEmbedding
from haystack.utils import Secret
from more_itertools import batched
from openai import APIError, AsyncOpenAI, OpenAI
from tqdm import tqdm
from tqdm.asyncio import tqdm as async_tqdm

from haystack_integrations.common.vllm.utils import (
    _create_async_openai_client,
    _create_openai_client,
    _to_sparse_embedding,
)

logger = logging.getLogger(__name__)


@component
class VLLMSparseDocumentEmbedder:
    """
    A component for computing sparse Document embeddings using models served with [vLLM](https://docs.vllm.ai/).

    The sparse embedding of each Document is stored in the `sparse_embedding` field of the Document.
    It expects a vLLM server to be running and accessible at the `api_base_url` parameter and uses the
    OpenAI-compatible Embeddings API exposed by vLLM.
    The model must be a SPLADE model served with vLLM's `BertSpladeSparseEmbeddingModel` architecture, which returns
    one weight per vocabulary token. The component keeps the nonzero weights as a `SparseEmbedding`.

    ### Starting the vLLM server

    Before using this component, start a vLLM server with a SPLADE model:

    ```bash
    vllm serve prithivida/Splade_PP_en_v1 --runner pooling \\
        --hf-overrides '{"architectures": ["BertSpladeSparseEmbeddingModel"]}'
    ```

    For details on server options, see the [vLLM CLI docs](https://docs.vllm.ai/en/stable/cli/serve/).

    ### Usage example

    ```python
    from haystack import Document
    from haystack_integrations.components.embedders.vllm import VLLMSparseDocumentEmbedder

    doc = Document(content="I love pizza!")

    document_embedder = VLLMSparseDocumentEmbedder(model="prithivida/Splade_PP_en_v1")

    result = document_embedder.run([doc])
    print(result["documents"][0].sparse_embedding)

    # SparseEmbedding(indices=[...], values=[...])
    ```

    ### Usage example with vLLM-specific parameters

    Pass vLLM-specific parameters via the `extra_parameters` dictionary. They are forwarded as `extra_body`
    to the OpenAI-compatible endpoint.

    vLLM rejects texts longer than the model's context length, which is 512 tokens for BERT-based SPLADE models.
    Set `truncate_prompt_tokens` to truncate longer texts instead:

    ```python
    document_embedder = VLLMSparseDocumentEmbedder(
        model="prithivida/Splade_PP_en_v1",
        extra_parameters={"truncate_prompt_tokens": 256},
    )
    ```
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: Secret | None = Secret.from_env_var("VLLM_API_KEY", strict=False),
        api_base_url: str = "http://localhost:8000/v1",
        prefix: str = "",
        suffix: str = "",
        batch_size: int = 32,
        progress_bar: bool = True,
        meta_fields_to_embed: list[str] | None = None,
        embedding_separator: str = "\n",
        timeout: float | None = None,
        max_retries: int | None = None,
        http_client_kwargs: dict[str, Any] | None = None,
        raise_on_failure: bool = False,
        extra_parameters: dict[str, Any] | None = None,
    ) -> None:
        """
        Creates an instance of VLLMSparseDocumentEmbedder.

        :param model: The name of the SPLADE model served by vLLM (e.g., "prithivida/Splade_PP_en_v1").
        :param api_key: The vLLM API key. Defaults to the `VLLM_API_KEY` environment variable.
            Only required if the vLLM server was started with `--api-key`.
        :param api_base_url: The base URL of the vLLM server.
        :param prefix: A string to add at the beginning of each text.
        :param suffix: A string to add at the end of each text.
        :param batch_size: Number of documents to encode at once.
        :param progress_bar: Whether to show a progress bar.
        :param meta_fields_to_embed: List of meta fields to embed along with the document text.
        :param embedding_separator: Separator used to concatenate the meta fields to the document text.
        :param timeout: Timeout in seconds for vLLM client calls. If not set, the OpenAI client default applies.
        :param max_retries: Maximum number of retries for failed requests. If not set, the OpenAI client
            default applies.
        :param http_client_kwargs: A dictionary of keyword arguments to configure a custom `httpx.Client` or
            `httpx.AsyncClient`. For more information, see the
            [HTTPX documentation](https://www.python-httpx.org/api/#client).
        :param raise_on_failure: Whether to raise an exception if the embedding request fails. If `False`,
            the component logs the error and continues processing the remaining documents. Documents of a
            failed batch are returned without a sparse embedding.
        :param extra_parameters: Additional parameters forwarded as `extra_body` to the vLLM embeddings
            endpoint. Use this to pass parameters not part of the standard OpenAI Embeddings API, such as
            `truncate_prompt_tokens`. Leave `truncation_side` unset: with it, vLLM truncates after adding the
            special tokens, and a SPLADE model returns weights unrelated to the text once the final `[SEP]`
            token is cut off. See the
            [vLLM Embeddings API docs](https://docs.vllm.ai/en/stable/models/pooling_models/embed/#openai-compatible-embeddings-api).
        """
        self.model = model
        self.api_key = api_key
        self.api_base_url = api_base_url
        self.prefix = prefix
        self.suffix = suffix
        self.batch_size = batch_size
        self.progress_bar = progress_bar
        self.meta_fields_to_embed = meta_fields_to_embed or []
        self.embedding_separator = embedding_separator
        self.timeout = timeout
        self.max_retries = max_retries
        self.http_client_kwargs = http_client_kwargs
        self.raise_on_failure = raise_on_failure
        self.extra_parameters = extra_parameters

        self._client: OpenAI | None = None
        self._async_client: AsyncOpenAI | None = None

    def warm_up(self) -> None:
        """Create the synchronous OpenAI client."""
        if self._client is None:
            self._client = _create_openai_client(
                api_key=self.api_key,
                api_base_url=self.api_base_url,
                timeout=self.timeout,
                max_retries=self.max_retries,
                http_client_kwargs=self.http_client_kwargs,
            )

    async def warm_up_async(self) -> None:
        """Create the asynchronous OpenAI client."""
        if self._async_client is None:
            self._async_client = _create_async_openai_client(
                api_key=self.api_key,
                api_base_url=self.api_base_url,
                timeout=self.timeout,
                max_retries=self.max_retries,
                http_client_kwargs=self.http_client_kwargs,
            )

    def close(self) -> None:
        """Close the synchronous OpenAI client."""
        if self._client is not None:
            self._client.close()
            self._client = None

    async def close_async(self) -> None:
        """Close the asynchronous OpenAI client."""
        if self._async_client is not None:
            await self._async_client.close()
            self._async_client = None

    def _prepare_texts_to_embed(self, documents: Sequence[Document]) -> list[str]:
        """Concatenate each Document's text with the selected meta fields."""
        texts_to_embed = []
        for doc in documents:
            meta_values_to_embed = [
                str(doc.meta[key]) for key in self.meta_fields_to_embed if key in doc.meta and doc.meta[key] is not None
            ]
            texts_to_embed.append(
                self.prefix + self.embedding_separator.join([*meta_values_to_embed, doc.content or ""]) + self.suffix
            )
        return texts_to_embed

    def _prepare_input(self, inputs: list[str]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self.model, "input": inputs, "encoding_format": "float"}
        if self.extra_parameters:
            kwargs["extra_body"] = self.extra_parameters
        return kwargs

    @staticmethod
    def _update_meta(meta: dict[str, Any], response: Any) -> None:
        if "model" not in meta:
            meta["model"] = response.model
        if "usage" not in meta:
            meta["usage"] = dict(response.usage)
        else:
            meta["usage"]["prompt_tokens"] += response.usage.prompt_tokens
            meta["usage"]["total_tokens"] += response.usage.total_tokens

    def _embed_batch(
        self, documents: list[Document], batch_size: int
    ) -> tuple[list[SparseEmbedding | None], dict[str, Any]]:
        assert self._client is not None  # noqa: S101
        embeddings: list[SparseEmbedding | None] = []
        meta: dict[str, Any] = {}

        for batch in tqdm(
            batched(documents, batch_size),
            disable=not self.progress_bar,
            desc="Calculating sparse embeddings",
        ):
            kwargs = self._prepare_input(self._prepare_texts_to_embed(batch))
            try:
                response = self._client.embeddings.create(**kwargs)
            except APIError as exc:
                ids = ", ".join(doc.id for doc in batch)
                logger.exception("Failed embedding of documents {ids} caused by {exc}", ids=ids, exc=exc)
                if self.raise_on_failure:
                    raise
                embeddings.extend([None] * len(batch))
                continue

            batch_embeddings = [_to_sparse_embedding(el.embedding) for el in response.data]
            if len(batch_embeddings) != len(batch):
                msg = f"Expected {len(batch)} sparse embeddings, got {len(batch_embeddings)}"
                raise ValueError(msg)
            embeddings.extend(batch_embeddings)
            self._update_meta(meta, response)

        return embeddings, meta

    async def _embed_batch_async(
        self, documents: list[Document], batch_size: int
    ) -> tuple[list[SparseEmbedding | None], dict[str, Any]]:
        assert self._async_client is not None  # noqa: S101
        embeddings: list[SparseEmbedding | None] = []
        meta: dict[str, Any] = {}

        batches = list(batched(documents, batch_size))
        iterator = async_tqdm(batches, desc="Calculating sparse embeddings") if self.progress_bar else batches

        for batch in iterator:
            kwargs = self._prepare_input(self._prepare_texts_to_embed(batch))
            try:
                response = await self._async_client.embeddings.create(**kwargs)
            except APIError as exc:
                ids = ", ".join(doc.id for doc in batch)
                logger.exception("Failed embedding of documents {ids} caused by {exc}", ids=ids, exc=exc)
                if self.raise_on_failure:
                    raise
                embeddings.extend([None] * len(batch))
                continue

            batch_embeddings = [_to_sparse_embedding(el.embedding) for el in response.data]
            if len(batch_embeddings) != len(batch):
                msg = f"Expected {len(batch)} sparse embeddings, got {len(batch_embeddings)}"
                raise ValueError(msg)
            embeddings.extend(batch_embeddings)
            self._update_meta(meta, response)

        return embeddings, meta

    @staticmethod
    def _validate_documents(documents: list[Document]) -> None:
        if not isinstance(documents, list) or (documents and not isinstance(documents[0], Document)):
            msg = (
                "VLLMSparseDocumentEmbedder expects a list of Documents as input. "
                "In case you want to embed a string, please use the VLLMSparseTextEmbedder."
            )
            raise TypeError(msg)

    @component.output_types(documents=list[Document], meta=dict[str, Any])
    def run(self, documents: list[Document]) -> dict[str, list[Document] | dict[str, Any]]:
        """
        Compute sparse embeddings for a list of Documents.

        :param documents: Documents to embed. Each input is handled independently, including repeated document IDs.
        :returns: A dictionary with:
            - `documents`: The input documents with their `sparse_embedding` field populated.
            - `meta`: Information about the usage of the model.
        :raises TypeError: `documents` is not a list of Documents.
        :raises openai.APIError: An embedding request fails and `raise_on_failure` is `True`.
        """
        self._validate_documents(documents)
        if not documents:
            return {"documents": [], "meta": {}}

        self.warm_up()
        assert self._client is not None  # noqa: S101

        embeddings, meta = self._embed_batch(documents, self.batch_size)
        new_documents = [
            replace(doc, sparse_embedding=embedding) if embedding is not None else replace(doc)
            for doc, embedding in zip(documents, embeddings, strict=True)
        ]
        return {"documents": new_documents, "meta": meta}

    @component.output_types(documents=list[Document], meta=dict[str, Any])
    async def run_async(self, documents: list[Document]) -> dict[str, list[Document] | dict[str, Any]]:
        """
        Asynchronously compute sparse embeddings for a list of Documents.

        :param documents: Documents to embed. Each input is handled independently, including repeated document IDs.
        :returns: A dictionary with:
            - `documents`: The input documents with their `sparse_embedding` field populated.
            - `meta`: Information about the usage of the model.
        :raises TypeError: `documents` is not a list of Documents.
        :raises openai.APIError: An embedding request fails and `raise_on_failure` is `True`.
        """
        self._validate_documents(documents)
        if not documents:
            return {"documents": [], "meta": {}}

        await self.warm_up_async()
        assert self._async_client is not None  # noqa: S101

        embeddings, meta = await self._embed_batch_async(documents, self.batch_size)
        new_documents = [
            replace(doc, sparse_embedding=embedding) if embedding is not None else replace(doc)
            for doc, embedding in zip(documents, embeddings, strict=True)
        ]
        return {"documents": new_documents, "meta": meta}
