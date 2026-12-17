# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
from haystack import logging
from haystack.utils import Secret

from .utils import _request_kwargs

logger = logging.getLogger(__name__)

_MAX_USER_LENGTH = 256


def _validate_web_options(
    *, limit_name: str, limit: int, max_limit: int, user: str | None, end_user_budget_id: str | None
) -> None:
    if type(limit) is not int:
        msg = f"{limit_name} must be an integer."
        raise TypeError(msg)
    if not 1 <= limit <= max_limit:
        msg = f"{limit_name} must be between 1 and {max_limit}."
        raise ValueError(msg)
    if user is not None and (not isinstance(user, str) or not 1 <= len(user) <= _MAX_USER_LENGTH):
        msg = f"user must be a string of 1 to {_MAX_USER_LENGTH} characters."
        raise ValueError(msg)
    if end_user_budget_id is not None:
        if user is None:
            msg = "end_user_budget_id requires a user."
            raise ValueError(msg)
        if not re.fullmatch(r"[!-~]+", end_user_budget_id):
            msg = "end_user_budget_id must contain only visible ASCII characters."
            raise ValueError(msg)


def _web_request_kwargs(
    *,
    endpoint: str,
    body: dict[str, Any],
    api_key: Secret,
    api_base_url: str,
    user: str | None,
    end_user_budget_id: str | None,
    timeout: float,
    max_retries: int,
) -> dict[str, Any]:
    kwargs = _request_kwargs(
        api_key=api_key, api_base_url=api_base_url, path=f"/{endpoint}", timeout=timeout, max_retries=max_retries
    )
    if user is not None:
        body = {**body, "user": user}
    if end_user_budget_id is not None:
        kwargs["headers"]["Otari-End-User-Budget"] = end_user_budget_id
    return {"method": "POST", "json": body, **kwargs}


@contextmanager
def _web_request_errors(endpoint: str) -> Iterator[None]:
    # Tool errors can be sent back to the model, so gateway response bodies only go to the log.
    # Some transport errors quote the Authorization header, so only their type is reported.
    try:
        yield
    except httpx.HTTPStatusError as exc:
        logger.warning(
            "Otari {endpoint} failed (HTTP {status}): {detail}",
            endpoint=endpoint,
            status=exc.response.status_code,
            detail=exc.response.text[:500],
        )
        msg = f"Otari {endpoint} failed (HTTP {exc.response.status_code})."
        raise RuntimeError(msg) from None
    except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, UnicodeError) as exc:
        msg = f"Otari {endpoint} request failed ({type(exc).__name__})."
        raise RuntimeError(msg) from None
