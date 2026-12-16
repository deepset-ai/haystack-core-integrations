from typing import Any

from haystack import component

from ollama import AsyncClient, Client


@component
class OllamaTextEmbedder:
    """
    Computes the embeddings of a string using embedding models compatible with the Ollama Library.

    Usage example:
    ```python
    from haystack_integrations.components.embedders.ollama import OllamaTextEmbedder

    embedder = OllamaTextEmbedder()
    result = embedder.run(text="What do llamas say once you have thanked them? No probllama!")
    print(result['embedding'])
    ```
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        url: str = "http://localhost:11434",
        generation_kwargs: dict[str, Any] | None = None,
        timeout: float = 120,
        keep_alive: float | str | None = None,
        dimensions: int | None = None,
    ) -> None:
        """
        Create a new OllamaTextEmbedder instance.

        :param model:
            The name of the model to use. The model should be available in the running Ollama instance.
        :param url:
            The URL of a running Ollama instance.
        :param generation_kwargs:
            Optional arguments to pass to the Ollama generation endpoint, such as temperature,
            top_p, and others. See the available arguments in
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
        :param dimensions:
            The desired number of dimensions in the embedding output. Only supported by models
            that implement Matryoshka Representation Learning (MRL), such as nomic-embed-text-v1.5,
            mxbai-embed-large, and qwen3-embedding. If None (default), the full vector is returned.
        """
        self.keep_alive = keep_alive
        self.timeout = timeout
        self.generation_kwargs = generation_kwargs or {}
        self.url = url
        self.model = model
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

    @component.output_types(embedding=list[float], meta=dict[str, Any])
    def run(
        self, text: str, generation_kwargs: dict[str, Any] | None = None
    ) -> dict[str, list[float] | dict[str, Any]]:
        """
        Runs an Ollama Model to compute embeddings of the provided text.

        :param text:
            Text to be converted to an embedding.
        :param generation_kwargs:
            Per-call overrides for Ollama inference options, merged on top of the `generation_kwargs` passed at
            initialization. See the
            [Ollama docs](https://github.com/jmorganca/ollama/blob/main/docs/modelfile.md#valid-parameters-and-values).
        :returns: A dictionary with the following keys:
            - `embedding`: The computed embeddings
            - `meta`: The metadata collected during the embedding process
        """
        self.warm_up()
        assert self._client is not None  # noqa: S101

        result = self._client.embed(
            model=self.model,
            input=text,
            options={**self.generation_kwargs, **(generation_kwargs or {})},
            keep_alive=self.keep_alive,
            dimensions=self.dimensions,
        )

        return {"embedding": result["embeddings"][0], "meta": {"model": self.model}}

    @component.output_types(embedding=list[float], meta=dict[str, Any])
    async def run_async(
        self, text: str, generation_kwargs: dict[str, Any] | None = None
    ) -> dict[str, list[float] | dict[str, Any]]:
        """
        Asynchronously run an Ollama Model to compute embeddings of the provided text.

        :param text:
            Text to be converted to an embedding.
        :param generation_kwargs:
            Per-call overrides for Ollama inference options, merged on top of the `generation_kwargs` passed at
            initialization. See the
            [Ollama docs](https://github.com/jmorganca/ollama/blob/main/docs/modelfile.md#valid-parameters-and-values).
        :returns: A dictionary with the following keys:
            - `embedding`: The computed embeddings
            - `meta`: The metadata collected during the embedding process
        """
        await self.warm_up_async()
        assert self._async_client is not None  # noqa: S101

        result = await self._async_client.embed(
            model=self.model,
            input=text,
            options={**self.generation_kwargs, **(generation_kwargs or {})},
            keep_alive=self.keep_alive,
            dimensions=self.dimensions,
        )

        return {"embedding": result["embeddings"][0], "meta": {"model": self.model}}
