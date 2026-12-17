# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any
from urllib.parse import quote

from haystack.utils import Secret
from haystack.utils.requests_utils import async_request_with_retry, request_with_retry
from pydantic import BaseModel, ConfigDict, PositiveInt

from .utils import _request_kwargs, _resolve_api_base_url

_PARAMETER_FLAGS = {
    "tools": "tool_calling",
    "tool_choice": "tool_choice",
    "response_format": "structured_output",
    "reasoning": "reasoning_output",
    "temperature": "temperature",
}


class _Architecture(BaseModel):
    input_modalities: list[str] | None = None
    output_modalities: list[str] | None = None


class OtariModel(BaseModel):
    """A model, alias or policy visible to the API key, retaining deployment-specific fields."""

    model_config = ConfigDict(extra="allow", strict=True)

    id: str
    owned_by: str
    private_only: bool | None = None
    type: str | None = None
    context_window: PositiveInt | None = None
    max_output_tokens: PositiveInt | None = None
    supported_parameters: list[str] | None = None
    architecture: _Architecture | None = None

    @property
    def profile(self) -> dict[str, int | bool]:
        """Return advertised chat limits and capabilities. An absent flag can mean unknown."""
        # Aliases and policies may route to different models on each call.
        if self.private_only or self.owned_by == "otari" or self.type not in (None, "chat"):
            return {}

        profile: dict[str, int | bool] = {}
        if self.context_window is not None:
            profile["max_input_tokens"] = self.context_window
        if self.max_output_tokens is not None:
            profile["max_output_tokens"] = self.max_output_tokens
        for parameter in self.supported_parameters or []:
            if parameter in _PARAMETER_FLAGS:
                profile[_PARAMETER_FLAGS[parameter]] = True
        if self.architecture:
            for modality in self.architecture.input_modalities or []:
                if modality in ("text", "image", "audio", "video", "pdf"):
                    profile[f"{modality}_inputs"] = True
            for modality in self.architecture.output_modalities or []:
                if modality in ("text", "image", "audio", "video"):
                    profile[f"{modality}_outputs"] = True
        return profile


class _ModelList(BaseModel):
    data: list[OtariModel]


class OtariCatalog:
    """Discover available models on demand without making a generation request."""

    def __init__(
        self,
        *,
        api_key: Secret = Secret.from_env_var("OTARI_API_KEY"),
        api_base_url: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        """
        Configure access to the Otari model catalog.

        :param api_key: Otari credential resolved at request time.
        :param api_base_url: Gateway API root including `/api/v1`. Defaults to `OTARI_BASE_URL` or the otari.ai gateway.
        :param timeout: Timeout in seconds per request.
        :param max_retries: Number of retries after a transient failure.
        """
        self.api_key = api_key
        self.api_base_url = _resolve_api_base_url(api_base_url)
        self.timeout = timeout
        self.max_retries = max_retries

    def _request(self, path: str = "/models") -> dict[str, Any]:
        return _request_kwargs(
            api_key=self.api_key,
            api_base_url=self.api_base_url,
            path=path,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    @staticmethod
    def _model_path(model: str) -> str:
        if not model.strip() or any(segment in (".", "..") for segment in model.split("/")):
            msg = "Expected a model ID or selector"
            raise ValueError(msg)
        return "/models/" + quote(model, safe="")

    def list_models(self) -> list[OtariModel]:
        """List the models, aliases and policies visible to the key."""
        response = request_with_retry(method="GET", **self._request())
        return _ModelList.model_validate_json(response.content).data

    async def list_models_async(self) -> list[OtariModel]:
        """Asynchronously list the models, aliases and policies visible to the key."""
        response = await async_request_with_retry(method="GET", **self._request())
        return _ModelList.model_validate_json(response.content).data

    def get_model(self, model: str) -> OtariModel:
        """
        Look up one catalog entry.

        :param model: Model ID, alias or provider selector.
        :returns: The corresponding catalog entry.
        :raises ValueError: The selector is empty or contains a relative path segment.
        """
        response = request_with_retry(method="GET", **self._request(self._model_path(model)))
        return OtariModel.model_validate_json(response.content)

    async def get_model_async(self, model: str) -> OtariModel:
        """
        Asynchronously look up one catalog entry.

        :param model: Model ID, alias or provider selector.
        :returns: The corresponding catalog entry.
        :raises ValueError: The selector is empty or contains a relative path segment.
        """
        response = await async_request_with_retry(method="GET", **self._request(self._model_path(model)))
        return OtariModel.model_validate_json(response.content)
