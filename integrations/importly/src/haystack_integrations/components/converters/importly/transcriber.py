# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import time
from typing import Any
from urllib.parse import urljoin

import httpx
from haystack import Document, component, logging
from haystack.components.converters.utils import normalize_metadata
from haystack.utils import Secret
from haystack.utils.requests_utils import async_request_with_retry, request_with_retry

logger = logging.getLogger(__name__)

VALID_MODES = ("auto", "captions", "ai")
_TERMINAL_STATES = ("completed", "failed")


class ImportlyError(Exception):
    """Raised when Importly reports a job failure or an unexpected response."""


@component
class ImportlyTranscriber:
    """
    A component that uses Importly to turn video and audio links into transcript Documents.

    Importly takes any video, audio or podcast URL (YouTube, TikTok, X, Spotify and 1,000+ other
    sites) and returns a transcript through one REST API, so it keeps working from servers and
    agent sandboxes where direct fetches get blocked. Each source becomes one `Document` whose
    content is the transcript text; the detected language, duration in seconds and source URL are
    stored in the Document's metadata.

    You need an Importly API key from [importly.io](https://www.importly.io/login?mode=signup)
    (free to try, no card required).

    ### Usage example

    ```python
    from haystack.utils import Secret
    from haystack_integrations.components.converters.importly import ImportlyTranscriber

    transcriber = ImportlyTranscriber(api_key=Secret.from_env_var("IMPORTLY_API_KEY"))
    result = transcriber.run(sources=["https://www.youtube.com/watch?v=UNP03fDSj1U"])
    documents = result["documents"]
    print(documents[0].content)
    print(documents[0].meta["language"])
    ```
    """

    def __init__(
        self,
        api_key: Secret = Secret.from_env_var("IMPORTLY_API_KEY"),
        mode: str = "auto",
        max_cost_dollars: float | None = None,
        base_url: str = "https://api.importly.io",
        timeout: int = 60,
        max_retries: int = 3,
        poll_interval: float = 3.0,
        poll_timeout: float = 300.0,
    ) -> None:
        """
        Initialize the ImportlyTranscriber component.

        :param api_key:
            Importly API key. Defaults to the `IMPORTLY_API_KEY` environment variable.
        :param mode:
            How to produce the transcript: `"auto"` (the source's own captions when it has them,
            speech-to-text when it does not), `"captions"` (captions only, never speech-to-text) or
            `"ai"` (always speech-to-text).
        :param max_cost_dollars:
            Optional cap on the charge for a single transcription, in US dollars. A job whose
            estimate is over the cap fails instead of running, at no charge. `None` sends no cap.
        :param base_url:
            Base URL of the Importly API.
        :param timeout:
            Timeout in seconds for each HTTP request. Defaults to 60.
        :param max_retries:
            Maximum number of retry attempts on transient HTTP failures. Defaults to 3.
        :param poll_interval:
            Seconds to wait between polls while a transcription job runs. Defaults to 3.
        :param poll_timeout:
            Maximum seconds to wait for a single transcription job to finish. Defaults to 300.
        :raises ValueError:
            If `mode` is not one of `"auto"`, `"captions"` or `"ai"`.
        """
        if mode not in VALID_MODES:
            msg = f"mode must be one of {VALID_MODES}, got {mode!r}."
            raise ValueError(msg)
        self.api_key = api_key
        self.mode = mode
        self.max_cost_dollars = max_cost_dollars
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout

    @component.output_types(documents=list[Document])
    def run(
        self,
        sources: list[str],
        meta: dict[str, Any] | list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Transcribe the given links and return the transcripts as Documents.

        A source that cannot be transcribed (a failed job, an unreachable link or an HTTP error) is
        logged as a warning and skipped, so one bad link does not drop the rest of the batch.

        :param sources:
            List of absolute http(s) links to video, audio or podcast media.
        :param meta:
            Optional metadata to attach to the produced Documents. A single dictionary is added to
            every Document; a list must have one entry per source.
        :returns: A dictionary with the following keys:
            - `documents`: List of Documents, one per successfully transcribed source, with the
              transcript as content and `url`, `language` and `duration` in the metadata.
        """
        meta_list = normalize_metadata(meta=meta, sources_count=len(sources))
        documents: list[Document] = []
        for url, metadata in zip(sources, meta_list, strict=True):
            try:
                data = self._submit(url)
                data = self._poll(data)
                documents.append(self._document(url, data, metadata))
            except (httpx.HTTPError, ImportlyError) as error:
                logger.warning("Could not transcribe {url}. Skipping it. Error: {error}", url=url, error=error)
                continue
        return {"documents": documents}

    @component.output_types(documents=list[Document])
    async def run_async(
        self,
        sources: list[str],
        meta: dict[str, Any] | list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Asynchronously transcribe the given links and return the transcripts as Documents.

        A source that cannot be transcribed (a failed job, an unreachable link or an HTTP error) is
        logged as a warning and skipped, so one bad link does not drop the rest of the batch.

        :param sources:
            List of absolute http(s) links to video, audio or podcast media.
        :param meta:
            Optional metadata to attach to the produced Documents. A single dictionary is added to
            every Document; a list must have one entry per source.
        :returns: A dictionary with the following keys:
            - `documents`: List of Documents, one per successfully transcribed source, with the
              transcript as content and `url`, `language` and `duration` in the metadata.
        """
        meta_list = normalize_metadata(meta=meta, sources_count=len(sources))
        documents: list[Document] = []
        for url, metadata in zip(sources, meta_list, strict=True):
            try:
                data = await self._submit_async(url)
                data = await self._poll_async(data)
                documents.append(self._document(url, data, metadata))
            except (httpx.HTTPError, ImportlyError) as error:
                logger.warning("Could not transcribe {url}. Skipping it. Error: {error}", url=url, error=error)
                continue
        return {"documents": documents}

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key.resolve_value() or ''}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "haystack-importly",
        }

    def _submit_body(self, url: str) -> dict[str, Any]:
        body: dict[str, Any] = {"url": url, "mode": self.mode}
        if self.max_cost_dollars is not None:
            body["maxCostDollars"] = self.max_cost_dollars
        return body

    def _submit(self, url: str) -> dict[str, Any]:
        response = request_with_retry(
            attempts=self.max_retries,
            method="POST",
            url=urljoin(self.base_url, "/transcribe"),
            json=self._submit_body(url),
            headers=self._headers(),
            timeout=self.timeout,
        )
        response.raise_for_status()
        return self._data(response.json())

    async def _submit_async(self, url: str) -> dict[str, Any]:
        response = await async_request_with_retry(
            attempts=self.max_retries,
            method="POST",
            url=urljoin(self.base_url, "/transcribe"),
            json=self._submit_body(url),
            headers=self._headers(),
            timeout=self.timeout,
        )
        response.raise_for_status()
        return self._data(response.json())

    def _status(self, job_id: str) -> dict[str, Any]:
        response = request_with_retry(
            attempts=self.max_retries,
            method="GET",
            url=urljoin(self.base_url, "/transcribe/status"),
            params={"id": job_id},
            headers=self._headers(),
            timeout=self.timeout,
        )
        response.raise_for_status()
        return self._data(response.json())

    async def _status_async(self, job_id: str) -> dict[str, Any]:
        response = await async_request_with_retry(
            attempts=self.max_retries,
            method="GET",
            url=urljoin(self.base_url, "/transcribe/status"),
            params={"id": job_id},
            headers=self._headers(),
            timeout=self.timeout,
        )
        response.raise_for_status()
        return self._data(response.json())

    def _poll(self, data: dict[str, Any]) -> dict[str, Any]:
        job_id = self._job_id(data)
        deadline = time.monotonic() + self.poll_timeout
        while data.get("status") not in _TERMINAL_STATES:
            if time.monotonic() >= deadline:
                msg = f"Importly job {job_id} was still running after {self.poll_timeout:g} seconds."
                raise ImportlyError(msg)
            time.sleep(self.poll_interval)
            data = self._status(job_id)
        return data

    async def _poll_async(self, data: dict[str, Any]) -> dict[str, Any]:
        job_id = self._job_id(data)
        deadline = time.monotonic() + self.poll_timeout
        while data.get("status") not in _TERMINAL_STATES:
            if time.monotonic() >= deadline:
                msg = f"Importly job {job_id} was still running after {self.poll_timeout:g} seconds."
                raise ImportlyError(msg)
            await asyncio.sleep(self.poll_interval)
            data = await self._status_async(job_id)
        return data

    @staticmethod
    def _data(body: Any) -> dict[str, Any]:
        """Return the `data` object from an Importly response, or raise if the response is not one."""
        if not isinstance(body, dict) or body.get("success") is False or not isinstance(body.get("data"), dict):
            code = body.get("code") if isinstance(body, dict) else None
            detail = body.get("error") if isinstance(body, dict) else None
            msg = f"Importly returned an error: {detail or code or 'unexpected response'}."
            raise ImportlyError(msg)
        return body["data"]

    @staticmethod
    def _job_id(data: dict[str, Any]) -> str:
        job_id = data.get("jobId")
        if not job_id:
            msg = "Importly did not return a jobId to poll."
            raise ImportlyError(msg)
        return str(job_id)

    @staticmethod
    def _document(url: str, data: dict[str, Any], metadata: dict[str, Any]) -> Document:
        """Build a Document from a finished transcription job, or raise if it failed."""
        if data.get("status") == "failed":
            message = data.get("message") or "the transcription job failed"
            code = data.get("code")
            msg = f"Importly job failed: {message}" + (f" [{code}]" if code else "")
            raise ImportlyError(msg)
        result = data.get("result") or {}
        text = result.get("text")
        if not isinstance(text, str):
            msg = "Importly finished the job but returned no transcript text."
            raise ImportlyError(msg)
        job_meta = {"url": url, "language": result.get("language"), "duration": result.get("duration")}
        return Document(content=text, meta={**job_meta, **metadata})
