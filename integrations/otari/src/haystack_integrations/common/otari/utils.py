# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os

from haystack import logging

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
