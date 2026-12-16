import asyncio
from dataclasses import replace
from typing import Any

from haystack import Document, component
from tqdm import tqdm

from ollama import AsyncClient, Client


@component
class OllamaDocumentEmbedder:
    """
    Computes the embeddings of a list of Documents and stores the obtained vectors in each Document's embedding field.

    It uses embedding models compatible with the Ollama Library.

    Usage example:
    ```python
    from haystack import Document
    from haystack_integrations.components.embedders.ollama import OllamaDocumentEmbedder

    doc = Document(content="What do llamas say once you have thanked them? No probllama!")
    document_embedder = OllamaDocumentEmbedder()

    result = document_embedder.run([doc])
    print(result['documents'][0].embedding)
    ```
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        url: str = "http://localhost:11434",
        generation_kwargs: dict[str, Any] | None = None,
        timeout: float = 120,
        keep_alive: float | str | None = None,
        prefix: str = "",
        suffix: str = "",
        progress_bar: bool = True,
        meta_fields_to_embed: list[str] | None = None,
        embedding_separator: str = "\n",
        batch_size: int = 32,
        dimensions: int | None = None,
    ) -> None:
        """
        Create a new OllamaDocumentEmbedder instance.

        :param model:
            The name of the model to use. The model should be available in the running Ollama instance.

        :param url:
            The URL of a running Ollama instance.
        :param generation_kwargs:
            Optional arguments to pass to the Ollama generation endpoint, such as temperature, top_p, and others.
            See the available arguments in
            [Ollama docs](https://github.com/jmorganca/ollama/blob/main/docs/modelfile.md#valid-parameters-and-values).
        :param timeout:
            The number of seconds before throwing a timeout error from the Ollama API.
        :param keep_alive:
            The option that controls how long the model will stay loaded into memory following the request.
            If not set, it will use the default value from the Ollama (5 minutes).
            The value can be set to:
            - a duration string (such as "10m" or "24h")
            - a number in seconds (such as 3600)
            - any negative number which will keep the model loaded in memory (e.g. -1 or "-1m")
            - '0' which will unload the model immediately after generating a response.
        :param prefix:
            A string to add at the beginning of each text.
        :param suffix:
            A string to add at the end of each text.
        :param progress_bar:
            If `True`, shows a progress bar when running.
        :param meta_fields_to_embed:
            List of metadata fields to embed along with the document text.
        :param embedding_separator:
            Separator used to concatenate the metadata fields to the document text.
        :param batch_size:
            Number of documents to process at once.
        :param dimensions:
            The desired number of dimensions in the embedding output. Only supported by models
            that implement Matryoshka Representation Learning (MRL), such as nomic-embed-text-v1.5,
            mxbai-embed-large, and qwen3-embedding. If None (default), the full vector is returned.
            Requires ollama-python >= 0.6.2.
        """
        self.keep_alive = keep_alive
        self.timeout = timeout
        self.generation_kwargs = generation_kwargs or {}
        self.url = url
        self.model = model
        self.batch_size = batch_size
        self.progress_bar = progress_bar
        self.meta_fields_to_embed = meta_fields_to_embed
        self.embedding_separator = embedding_separator
        self.suffix = suffix
        self.prefix = prefix
        self.dimensions = dimensions

        self._client: Client | None = None
        self._async_client: AsyncClient | None = None

    def warm_up(self) -> None:
        """Create the synchronous Ollama client."""
        if self._client is None:
            self._client = Client(host=self.url, timeout=self.timeout)

    async def warm_up_async(self) -> None:
        """Create the asynchronous Ollama client."""
        if self._async_client is None:
            self._async_client = AsyncClient(host=self.url, timeout=self.timeout)

    def close(self) -> None:
        """Close the synchronous Ollama client."""
        if self._client is not None:
            self._client.close()
            self._client = None

    async def close_async(self) -> None:
        """Close the asynchronous Ollama client."""
        if self._async_client is not None:
            await self._async_client.close()
            self._async_client = None

    def _prepare_input(self, documents: list[Document]) -> list[Document]:
        """
        Prepares the list of documents to embed by appropriate validation.
        """
        if not isinstance(documents, list) or (documents and not isinstance(documents[0], Document)):
            msg = (
                "OllamaDocumentEmbedder expects a list of Documents as input."
                "In case you want to embed a list of strings, please use the OllamaTextEmbedder."
            )
            raise TypeError(msg)

        return documents

    def _prepare_texts_to_embed(self, documents: list[Document]) -> list[str]:
        """
        Prepares the texts to embed by concatenating the Document text with the metadata fields to embed.
        """
        texts_to_embed = []
        for doc in documents:
            if self.meta_fields_to_embed is not None:
                meta_values_to_embed = [
                    str(doc.meta[key])
                    for key in self.meta_fields_to_embed
                    if key in doc.meta and doc.meta[key] is not None
                ]
            else:
                meta_values_to_embed = []

            text_to_embed = (
                self.prefix + self.embedding_separator.join([*meta_values_to_embed, doc.content or ""]) + self.suffix
            ).replace("\n", " ")

            texts_to_embed.append(text_to_embed)
        return texts_to_embed

    def _embed_batch(
        self, texts_to_embed: list[str], batch_size: int, generation_kwargs: dict[str, Any] | None = None
    ) -> list[list[float]]:
        """
        Internal method to embed a batch of texts.
        """

        assert self._client is not None  # noqa: S101
        all_embeddings = []

        for i in tqdm(
            range(0, len(texts_to_embed), batch_size), disable=not self.progress_bar, desc="Calculating embeddings"
        ):
            batch = texts_to_embed[i : i + batch_size]
            result = self._client.embed(
                model=self.model,
                input=batch,
                options=generation_kwargs,
                keep_alive=self.keep_alive,
                dimensions=self.dimensions,
            )
            all_embeddings.extend(result["embeddings"])

        return all_embeddings

    async def _embed_batch_async(
        self, texts_to_embed: list[str], batch_size: int, generation_kwargs: dict[str, Any] | None = None
    ) -> list[list[float]]:
        """
        Internal method to embed a batch of texts asynchronously.
        """
        assert self._async_client is not None  # noqa: S101
        all_embeddings = []

        batches = [texts_to_embed[i : i + batch_size] for i in range(0, len(texts_to_embed), batch_size)]

        tasks = [
            self._async_client.embed(
                model=self.model,
                input=batch,
                options=generation_kwargs,
                keep_alive=self.keep_alive,
                dimensions=self.dimensions,
            )
            for batch in batches
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for idx, res in enumerate(results):
            if isinstance(res, BaseException):
                err_msg = f"Embedding batch {idx} raised an exception: {res}"
                raise RuntimeError(err_msg) from res
            all_embeddings.extend(res["embeddings"])

        return all_embeddings

    @component.output_types(documents=list[Document], meta=dict[str, Any])
    def run(
        self, documents: list[Document], generation_kwargs: dict[str, Any] | None = None
    ) -> dict[str, list[Document] | dict[str, Any]]:
        """
        Runs an Ollama Model to compute embeddings of the provided documents.

        :param documents:
            Documents to be converted to an embedding.
        :param generation_kwargs:
            Per-call overrides for Ollama inference options, merged on top of the `generation_kwargs` passed at
            initialization. See the
            [Ollama docs](https://github.com/jmorganca/ollama/blob/main/docs/modelfile.md#valid-parameters-and-values).
        :returns: A dictionary with the following keys:
            - `documents`: Documents with embedding information attached
            - `meta`: The metadata collected during the embedding process
        """
        self.warm_up()
        assert self._client is not None  # noqa: S101

        documents = self._prepare_input(documents=documents)

        if not documents:
            # return early if we were passed an empty list
            return {"documents": [], "meta": {}}

        generation_kwargs = {**self.generation_kwargs, **(generation_kwargs or {})}

        texts_to_embed = self._prepare_texts_to_embed(documents=documents)
        embeddings = self._embed_batch(
            texts_to_embed=texts_to_embed, batch_size=self.batch_size, generation_kwargs=generation_kwargs
        )

        documents = [replace(doc, embedding=emb) for doc, emb in zip(documents, embeddings, strict=True)]

        return {"documents": documents, "meta": {"model": self.model}}

    @component.output_types(documents=list[Document], meta=dict[str, Any])
    async def run_async(
        self, documents: list[Document], generation_kwargs: dict[str, Any] | None = None
    ) -> dict[str, list[Document] | dict[str, Any]]:
        """
        Asynchronously run an Ollama Model to compute embeddings of the provided documents.

        :param documents:
            Documents to be converted to an embedding.
        :param generation_kwargs:
            Per-call overrides for Ollama inference options, merged on top of the `generation_kwargs` passed at
            initialization. See the
            [Ollama docs](https://github.com/jmorganca/ollama/blob/main/docs/modelfile.md#valid-parameters-and-values).
        :returns: A dictionary with the following keys:
            - `documents`: Documents with embedding information attached
            - `meta`: The metadata collected during the embedding process
        """

        await self.warm_up_async()
        assert self._async_client is not None  # noqa: S101

        documents = self._prepare_input(documents=documents)

        if not documents:
            # return early if we were passed an empty list
            return {"documents": [], "meta": {}}

        generation_kwargs = {**self.generation_kwargs, **(generation_kwargs or {})}

        texts_to_embed = self._prepare_texts_to_embed(documents=documents)
        embeddings = await self._embed_batch_async(
            texts_to_embed=texts_to_embed, batch_size=self.batch_size, generation_kwargs=generation_kwargs
        )

        documents = [replace(doc, embedding=emb) for doc, emb in zip(documents, embeddings, strict=True)]

        return {"documents": documents, "meta": {"model": self.model}}
