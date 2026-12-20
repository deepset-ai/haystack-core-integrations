# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from importlib.metadata import PackageNotFoundError, version
from typing import Literal, overload

from google.genai import Client, types
from google.genai.client import AsyncClient
from haystack import logging
from haystack.utils import Secret

logger = logging.getLogger(__name__)

# The Decisions API is served from v1beta
_DECISIONS_API_VERSION = "v1beta"


def _get_user_agent() -> str:
    try:
        pkg_version = version("google-genai-haystack")
    except PackageNotFoundError:
        return "google-genai-haystack"
    return f"google-genai-haystack/{pkg_version}"


@overload
def _get_client(
    api_key: Secret,
    api: Literal["gemini", "vertex"],
    vertex_ai_project: str | None,
    vertex_ai_location: str | None,
    timeout: float | None = None,
    max_retries: int | None = None,
    *,
    async_client: Literal[False] = False,
) -> Client: ...


@overload
def _get_client(
    api_key: Secret,
    api: Literal["gemini", "vertex"],
    vertex_ai_project: str | None,
    vertex_ai_location: str | None,
    timeout: float | None = None,
    max_retries: int | None = None,
    *,
    async_client: Literal[True] = True,
) -> AsyncClient: ...


def _get_client(
    api_key: Secret,
    api: Literal["gemini", "vertex"],
    vertex_ai_project: str | None,
    vertex_ai_location: str | None,
    timeout: float | None = None,
    max_retries: int | None = None,
    *,
    async_client: bool = False,
) -> Client | AsyncClient:
    """
    Internal utility function to get a Google GenAI client.

    Supports:
    - Gemini Developer API (API Key Authentication)
    - Vertex AI (Application Default Credentials)
    - Vertex AI (API Key Authentication).

    :param api_key: Google API key, defaults to the `GOOGLE_API_KEY` and `GEMINI_API_KEY` environment variables.
    :param api: Which API to use. Either "gemini" for the Gemini Developer API or "vertex" for Vertex AI.
    :param vertex_ai_project: Google Cloud project ID for Vertex AI. Required when using Vertex AI with
        Application Default Credentials.
    :param vertex_ai_location: Google Cloud location for Vertex AI (e.g., "us-central1", "europe-west1"). Required
        when using Vertex AI with Application Default Credentials.
    :param timeout: Timeout for Google GenAI client calls.
    :param max_retries: Maximum number of retries to attempt for failed requests.
    :param async_client: Whether to return the asynchronous client.

    :returns: A Google GenAI client.

    :raises: ValueError if Gemini API is used without providing an API key or if Vertex AI is used without providing
        an API key or both vertex_ai_project and vertex_ai_location.
    """

    if api not in ["gemini", "vertex"]:
        msg = f"Invalid API: {api}. Must be either 'gemini' or 'vertex'."
        raise ValueError(msg)

    resolved_api_key = api_key.resolve_value()
    timeout_ms: int | None = int(timeout * 1000) if timeout is not None else None
    retry_options: types.HttpRetryOptions | None = (
        types.HttpRetryOptions(attempts=max_retries + 1) if max_retries is not None else None
    )
    http_options = types.HttpOptions(
        headers={"user-agent": _get_user_agent()},
        timeout=timeout_ms,
        retry_options=retry_options,
    )

    if api == "vertex":
        if not resolved_api_key and not (vertex_ai_project and vertex_ai_location):
            msg = (
                "To use Vertex AI, you must provide both vertex_ai_project and vertex_ai_location or export "
                "the GOOGLE_API_KEY or GEMINI_API_KEY environment variable."
            )
            raise ValueError(msg)

        if vertex_ai_project and vertex_ai_location:
            logger.info("Using vertex_ai_project and vertex_ai_location for authentication.")
            client = Client(
                vertexai=True,
                project=vertex_ai_project,
                location=vertex_ai_location,
                http_options=http_options,
            )
        else:
            logger.info(
                "No vertex_ai_project or vertex_ai_location provided for Vertex AI. Using the API key for "
                "authentication."
            )
            client = Client(vertexai=True, api_key=resolved_api_key, http_options=http_options)
    else:
        # Gemini API
        if not resolved_api_key:
            msg = "To use Gemini API, you must export the GOOGLE_API_KEY or GEMINI_API_KEY environment variable."
            raise ValueError(msg)

        client = Client(api_key=resolved_api_key, http_options=http_options)

    # the async client is an attribute of the sync client object
    # https://github.com/googleapis/python-genai/blob/main/README.md#close-a-client.
    return client.aio if async_client else client


def _decisions_model_name(model: str) -> str:
    """
    Returns the model name in the `models/{model}` format the Decisions API expects.
    """
    return model if model.startswith("models/") else f"models/{model}"
