# SPDX-FileCopyrightText: 2024-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import openai
import requests

# NVIDIA answers with status 400 and this message when a hosted model has no healthy instance
_DEGRADED_MESSAGE = "DEGRADED function cannot be invoked"


def get_outage_reason(exc: BaseException | None) -> str | None:
    """
    Return why `exc` means that the NVIDIA API is unavailable, or None if it doesn't.

    Problems that need a fix on our side, such as an invalid API key (401, 403) or a retired model (404, 410), are
    not outages.
    """
    while exc is not None:
        if isinstance(exc, (requests.Timeout, openai.APITimeoutError)):
            return "request timed out"
        if isinstance(exc, (requests.HTTPError, openai.APIStatusError)) and exc.response is not None:
            if _DEGRADED_MESSAGE in exc.response.text:
                return _DEGRADED_MESSAGE
            if exc.response.status_code >= 500:
                return f"server error {exc.response.status_code}"
        exc = exc.__cause__
    return None
