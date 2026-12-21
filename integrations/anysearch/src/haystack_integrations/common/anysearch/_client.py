# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import math
import re
from importlib.metadata import version
from typing import Any

import httpx
from haystack import ComponentError
from haystack.utils import Secret
from haystack.utils.requests_utils import async_request_with_retry, request_with_retry
from haystack.utils.url_validation import is_valid_http_url

_BASE_URL = "https://api.anysearch.com/v1"
_DEFAULT_API_KEY = Secret.from_env_var("ANYSEARCH_API_KEY", strict=False)


class AnySearchError(ComponentError):
    """A request to AnySearch failed or returned an invalid response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: int | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
    ) -> None:
        """
        Creates an AnySearch error with sanitized provider diagnostics.

        :param message: Description of the failure.
        :param status_code: HTTP response status, when available.
        :param code: Numeric AnySearch business code, when available.
        :param error_code: Stable provider error identifier, when available.
        :param request_id: Provider request identifier, when available.
        """
        self.status_code = status_code
        self.code = code
        self.error_code = error_code
        self.request_id = request_id
        details = ", ".join(
            f"{name}={value}"
            for name, value in (
                ("status", status_code),
                ("code", code),
                ("error_code", error_code),
                ("request_id", request_id),
            )
            if value is not None
        )
        super().__init__(f"{message} ({details})" if details else message)


def _is_http_url(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return is_valid_http_url(value)
    except ValueError:
        return False


def _identifier(value: object) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
        return value
    return None


def _response_data(response: httpx.Response) -> dict[str, Any]:
    try:
        envelope = response.json()
    except ValueError:
        envelope = None
    if not isinstance(envelope, dict):
        envelope = {}

    code = envelope.get("code")
    data = envelope.get("data")
    request_id = _identifier(envelope.get("request_id")) or _identifier(response.headers.get("X-Request-ID"))
    if response.is_success and type(code) is int and code == 0 and isinstance(data, dict):
        return data
    message = "AnySearch returned an invalid response."
    if not response.is_success or (type(code) is int and code != 0):
        message = "AnySearch rejected the request."
    raise AnySearchError(
        message,
        status_code=response.status_code,
        code=code if type(code) is int else None,
        error_code=_identifier(envelope.get("error_code")),
        request_id=request_id,
    )


class _AnySearchComponent:
    def __init__(
        self,
        *,
        api_key: Secret | None = _DEFAULT_API_KEY,
        timeout: float = 60.0,
        max_retries: int = 0,
    ) -> None:
        """
        Configures an AnySearch component.

        :param api_key: Optional Bearer key, read from `ANYSEARCH_API_KEY` by default. An absent or blank key uses
            anonymous access.
        :param timeout: Positive HTTP timeout in seconds.
        :param max_retries: Extra attempts on retryable HTTP or transport errors. Increasing this value can repeat
            billable requests.
        """
        if not math.isfinite(timeout) or timeout <= 0:
            msg = "timeout must be finite and greater than zero."
            raise ValueError(msg)
        if type(max_retries) is not int:
            msg = "max_retries must be an integer."
            raise TypeError(msg)
        if max_retries < 0:
            msg = "max_retries must be zero or greater."
            raise ValueError(msg)

        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self._headers: dict[str, str] | None = None

    def warm_up(self) -> None:
        """Resolve the credential and prepare request headers."""
        if self._headers is not None:
            return
        token = self.api_key.resolve_value() if self.api_key is not None else None
        headers = {"X-Anysearch-Client": f"haystack/{version('anysearch-haystack')}"}
        if token and token.strip():
            headers["Authorization"] = f"Bearer {token.strip()}"
        self._headers = headers

    def _request_kwargs(self, method: str, endpoint: str, **options: Any) -> dict[str, Any]:
        self.warm_up()
        return {
            "method": method,
            "url": f"{_BASE_URL}/{endpoint}",
            "headers": self._headers,
            "timeout": self.timeout,
            "attempts": self.max_retries + 1,
            **options,
        }

    def _request(self, method: str, endpoint: str, **options: Any) -> dict[str, Any]:
        try:
            response = request_with_retry(**self._request_kwargs(method, endpoint, **options))
        except httpx.HTTPStatusError as error:
            response = error.response
        except httpx.RequestError as error:
            msg = f"AnySearch request failed ({type(error).__name__})."
            raise AnySearchError(msg) from None
        return _response_data(response)

    async def _request_async(self, method: str, endpoint: str, **options: Any) -> dict[str, Any]:
        try:
            response = await async_request_with_retry(**self._request_kwargs(method, endpoint, **options))
        except httpx.HTTPStatusError as error:
            response = error.response
        except httpx.RequestError as error:
            msg = f"AnySearch request failed ({type(error).__name__})."
            raise AnySearchError(msg) from None
        return _response_data(response)
