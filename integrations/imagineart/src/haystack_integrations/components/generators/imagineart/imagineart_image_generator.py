# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import time
from typing import Any
from urllib.parse import quote

from haystack import component, default_from_dict, default_to_dict, logging
from haystack.utils import Secret
from haystack.utils.requests_utils import async_request_with_retry, request_with_retry

logger = logging.getLogger(__name__)

SUPPORTED_MODELS = ("imagineart-2.0", "imagineart-1.5-pro", "imagineart-1.5", "z-image-turbo")
_STYLE_MODELS = frozenset({"imagineart-1.5-pro", "imagineart-1.5"})
_TERMINAL_STATUSES = frozenset({"completed", "failed"})


@component
class ImagineArtImageGenerator:
    """
    Generate images from a text prompt with the ImagineArt API.

    ImagineArt generations are asynchronous: this component submits the prompt, then polls the
    generation status until it completes, fails, or `max_poll_time` runs out. It returns the
    signed image URLs from the completed generation. Those URLs expire, so download anything
    you want to keep.

    You need an ImagineArt API key. See the
    [ImagineArt API documentation](https://docs.imagine.art/api/model-reference) for the
    supported models and their inputs.

    ### Usage example

    ```python
    from haystack.utils import Secret
    from haystack_integrations.components.generators.imagineart import ImagineArtImageGenerator

    generator = ImagineArtImageGenerator(api_key=Secret.from_env_var("IMAGINE_API_KEY"))
    result = generator.run(prompt="a lighthouse at dawn, watercolor", aspect_ratio="16:9")
    print(result["images"][0])
    ```
    """

    def __init__(
        self,
        api_key: Secret = Secret.from_env_var("IMAGINE_API_KEY"),
        model: str = "imagineart-2.0",
        aspect_ratio: str | None = None,
        style: str | None = None,
        api_base_url: str = "https://api.imagine.art/v1",
        timeout: int = 30,
        max_retries: int = 3,
        poll_interval: float = 3.0,
        max_poll_time: float = 600.0,
    ) -> None:
        """
        Initialize the ImagineArtImageGenerator component.

        :param api_key:
            ImagineArt API key. Defaults to the `IMAGINE_API_KEY` environment variable.
        :param model:
            Text-to-image model ID. One of `imagineart-2.0`, `imagineart-1.5-pro`,
            `imagineart-1.5`, or `z-image-turbo`.
        :param aspect_ratio:
            Aspect ratio sent with every prompt, for example `"16:9"`. The values each model
            accepts are listed in the ImagineArt model reference. If not set, the API default
            is used.
        :param style:
            Built-in style for the `imagineart-1.5` and `imagineart-1.5-pro` models, for
            example `"vivid"`. Other models reject it.
        :param api_base_url:
            Base URL of the ImagineArt API.
        :param timeout:
            Timeout in seconds for each HTTP request.
        :param max_retries:
            Maximum number of retry attempts on transient HTTP failures.
        :param poll_interval:
            Seconds to wait between generation status checks.
        :param max_poll_time:
            Maximum seconds to wait for a generation to finish before raising `TimeoutError`.
        :raises ValueError:
            If `model` is not a supported text-to-image model, `style` is set for a model that
            does not accept one, or a timing value is not positive.
        """
        if model not in SUPPORTED_MODELS:
            msg = f"Unsupported model {model!r}. Supported models: {', '.join(SUPPORTED_MODELS)}."
            raise ValueError(msg)
        if style is not None and model not in _STYLE_MODELS:
            msg = f"Model {model!r} does not accept a style. Styles work with imagineart-1.5 and imagineart-1.5-pro."
            raise ValueError(msg)
        if poll_interval <= 0 or max_poll_time <= 0:
            msg = "poll_interval and max_poll_time must be positive."
            raise ValueError(msg)
        self.api_key = api_key
        self.model = model
        self.aspect_ratio = aspect_ratio
        self.style = style
        self.api_base_url = api_base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.poll_interval = poll_interval
        self.max_poll_time = max_poll_time

    def to_dict(self) -> dict[str, Any]:
        """Serialize the component, retaining the Secret reference rather than the resolved key."""
        return default_to_dict(
            self,
            api_key=self.api_key,
            model=self.model,
            aspect_ratio=self.aspect_ratio,
            style=self.style,
            api_base_url=self.api_base_url,
            timeout=self.timeout,
            max_retries=self.max_retries,
            poll_interval=self.poll_interval,
            max_poll_time=self.max_poll_time,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ImagineArtImageGenerator":
        """Deserialize the component."""
        return default_from_dict(cls, data)

    @component.output_types(images=list[str], meta=dict[str, Any])
    def run(
        self,
        prompt: str,
        aspect_ratio: str | None = None,
        style: str | None = None,
    ) -> dict[str, Any]:
        """
        Generate an image from a prompt and wait for it to finish.

        :param prompt:
            What to create, up to 2,000 characters.
        :param aspect_ratio:
            Optional per-run override of the aspect ratio.
        :param style:
            Optional per-run override of the style. Only the `imagineart-1.5` models accept one.
        :returns: A dictionary with:
            - `images`: Signed URLs of the generated images.
            - `meta`: The generation `id`, `model`, and final `status`.
        :raises ValueError:
            If the prompt is empty or a style is passed for a model that does not accept one.
        :raises RuntimeError:
            If the generation fails or the API returns no image URLs.
        :raises TimeoutError:
            If the generation does not finish within `max_poll_time` seconds.
        """
        payload = self._payload(prompt, aspect_ratio, style)
        generation = self._request("POST", "/image/generate", json=payload)
        deadline = time.monotonic() + self.max_poll_time
        while generation.get("status") not in _TERMINAL_STATUSES:
            if time.monotonic() >= deadline:
                msg = (
                    f"ImagineArt generation {generation.get('id')} did not finish "
                    f"within {self.max_poll_time} seconds."
                )
                raise TimeoutError(msg)
            time.sleep(self.poll_interval)
            generation = self._request("GET", f"/generations/{quote(str(generation['id']), safe='')}/status")
        return self._result(generation)

    @component.output_types(images=list[str], meta=dict[str, Any])
    async def run_async(
        self,
        prompt: str,
        aspect_ratio: str | None = None,
        style: str | None = None,
    ) -> dict[str, Any]:
        """
        Asynchronously generate an image from a prompt and wait for it to finish.

        :param prompt:
            What to create, up to 2,000 characters.
        :param aspect_ratio:
            Optional per-run override of the aspect ratio.
        :param style:
            Optional per-run override of the style. Only the `imagineart-1.5` models accept one.
        :returns: A dictionary with:
            - `images`: Signed URLs of the generated images.
            - `meta`: The generation `id`, `model`, and final `status`.
        :raises ValueError:
            If the prompt is empty or a style is passed for a model that does not accept one.
        :raises RuntimeError:
            If the generation fails or the API returns no image URLs.
        :raises TimeoutError:
            If the generation does not finish within `max_poll_time` seconds.
        """
        payload = self._payload(prompt, aspect_ratio, style)
        generation = await self._request_async("POST", "/image/generate", json=payload)
        deadline = time.monotonic() + self.max_poll_time
        while generation.get("status") not in _TERMINAL_STATUSES:
            if time.monotonic() >= deadline:
                msg = (
                    f"ImagineArt generation {generation.get('id')} did not finish "
                    f"within {self.max_poll_time} seconds."
                )
                raise TimeoutError(msg)
            await asyncio.sleep(self.poll_interval)
            generation = await self._request_async(
                "GET", f"/generations/{quote(str(generation['id']), safe='')}/status"
            )
        return self._result(generation)

    def _payload(self, prompt: str, aspect_ratio: str | None, style: str | None) -> dict[str, Any]:
        if not prompt.strip():
            msg = "prompt must not be empty."
            raise ValueError(msg)
        effective_style = style if style is not None else self.style
        if effective_style is not None and self.model not in _STYLE_MODELS:
            msg = f"Model {self.model!r} does not accept a style."
            raise ValueError(msg)
        image_input: dict[str, Any] = {"prompt": prompt}
        effective_ratio = aspect_ratio if aspect_ratio is not None else self.aspect_ratio
        if effective_ratio is not None:
            image_input["aspect_ratio"] = effective_ratio
        if effective_style is not None:
            image_input["style"] = effective_style
        return {"model": self.model, "input": image_input}

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key.resolve_value() or ''}",
            "Content-Type": "application/json",
        }

    def _request(self, method: str, path: str, json: dict[str, Any] | None = None) -> dict[str, Any]:
        response = request_with_retry(
            attempts=self.max_retries,
            method=method,
            url=f"{self.api_base_url}{path}",
            headers=self._headers(),
            json=json,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json().get("data", {})

    async def _request_async(self, method: str, path: str, json: dict[str, Any] | None = None) -> dict[str, Any]:
        response = await async_request_with_retry(
            attempts=self.max_retries,
            method=method,
            url=f"{self.api_base_url}{path}",
            headers=self._headers(),
            json=json,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json().get("data", {})

    def _result(self, generation: dict[str, Any]) -> dict[str, Any]:
        if generation.get("status") == "failed":
            detail = generation.get("error") or "no error detail returned"
            msg = f"ImagineArt generation {generation.get('id')} failed: {detail}"
            raise RuntimeError(msg)
        images = [
            entry if isinstance(entry, str) else entry.get("url") or entry.get("image_url")
            for entry in generation.get("images", [])
        ]
        images = [url for url in images if url]
        if not images:
            msg = f"ImagineArt generation {generation.get('id')} completed without image URLs."
            raise RuntimeError(msg)
        logger.debug(
            "ImagineArt generation {generation_id} completed with {count} image(s)",
            generation_id=generation.get("id"),
            count=len(images),
        )
        meta = {"id": generation.get("id"), "model": generation.get("model", self.model), "status": "completed"}
        return {"images": images, "meta": meta}
