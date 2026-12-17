# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
from typing import Any, Literal

from haystack import logging
from haystack.utils import Secret

logger = logging.getLogger(__name__)

_DEFAULT_API_BASE_URL = "https://api.otari.ai/api/v1"
_EU_API_BASE_URL = "https://eu.api.otari.ai/api/v1"
_EU_API_KEY_PREFIX = "otk_v1_eu_"


def _resolve_api_base_url(api_base_url: str | None) -> str:
    return (api_base_url or "").strip() or os.getenv("OTARI_BASE_URL", "").strip() or _DEFAULT_API_BASE_URL


def _validate_api_key(api_key: str | None, api_base_url: str | None) -> None:
    # An unresolved non-strict Secret would let the OpenAI client fall back to OPENAI_API_KEY.
    if not api_key or not api_key.strip():
        msg = "The Otari API key must be non-empty. Check the configured Secret (OTARI_API_KEY by default)."
        raise ValueError(msg)
    if api_base_url == _DEFAULT_API_BASE_URL and api_key.startswith(_EU_API_KEY_PREFIX):
        logger.warning(
            "The Otari API key belongs to otari.ai's EU region, which {default_url} rejects. "
            "Set api_base_url to {eu_url}.",
            default_url=_DEFAULT_API_BASE_URL,
            eu_url=_EU_API_BASE_URL,
        )


def _request_kwargs(
    *, api_key: Secret, api_base_url: str, path: str, timeout: float, max_retries: int
) -> dict[str, Any]:
    token = api_key.resolve_value()
    _validate_api_key(token, api_base_url)
    return {
        "url": f"{api_base_url.rstrip('/')}{path}",
        "headers": {"Authorization": f"Bearer {token}"},
        "timeout": timeout,
        "attempts": max_retries + 1,
        "follow_redirects": False,
    }


def routing_headers(
    *, router: Literal["off"] | None = None, region: Literal["us", "eu"] | None = None
) -> dict[str, str]:
    """
    Build routing preferences for a single call via `generation_kwargs["extra_headers"]`.

    :param router: Set to `"off"` to disable automatic routing for this call.
    :param region: Prefer `"us"` or `"eu"`. The gateway can fall back to another region.
    :returns: The requested Otari headers, omitting unset preferences.
    :raises ValueError: A routing preference is unsupported.
    """
    headers: dict[str, str] = {}
    if router is not None:
        if router != "off":
            msg = "router must be 'off'"
            raise ValueError(msg)
        headers["Otari-Router"] = router
    if region is not None:
        if region not in ("us", "eu"):
            msg = "region must be 'us' or 'eu'"
            raise ValueError(msg)
        headers["Otari-Region"] = region
    return headers
