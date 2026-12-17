# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

_MAX_TAGS = 16
_MAX_KEY_LENGTH = 64
_MAX_VALUE_LENGTH = 512


def _validate_attribution(conversation_id: str | None, tags: dict[str, str] | None) -> None:
    if conversation_id is not None and not (
        isinstance(conversation_id, str)
        and 1 <= len(conversation_id) <= _MAX_VALUE_LENGTH
        and conversation_id.isascii()
        and conversation_id.isprintable()
        and conversation_id.strip() == conversation_id
    ):
        msg = "conversation_id must contain 1-512 printable ASCII characters without surrounding spaces."
        raise ValueError(msg)
    if tags is None:
        return
    if not isinstance(tags, dict) or len(tags) > _MAX_TAGS:
        msg = "otari_tags must be a dictionary with at most 16 entries."
        raise ValueError(msg)
    if "session_id" in tags:
        msg = "session_id is reserved. Use conversation_id to group requests."
        raise ValueError(msg)
    for key, value in tags.items():
        if not (
            isinstance(key, str)
            and 1 <= len(key) <= _MAX_KEY_LENGTH
            and isinstance(value, str)
            and len(value) <= _MAX_VALUE_LENGTH
        ):
            msg = "Otari tag keys must be strings of 1-64 characters and values strings of up to 512 characters."
            raise ValueError(msg)


def _add_attribution(args: dict[str, Any], conversation_id: str | None, tags: dict[str, str] | None) -> None:
    _validate_attribution(conversation_id, tags)
    headers = {}
    if conversation_id is not None:
        headers["Otari-Conversation-Id"] = conversation_id
    if tags:
        # The SDK overlays extra_body before sending. Otari counts distinct tags across both sources.
        metadata = (args.get("extra_body") or {}).get("metadata", args.get("metadata"))
        if isinstance(metadata, Mapping):
            keys = {k for k, v in metadata.items() if k != "spend_logs_metadata" and v is not None}
            nested = metadata.get("spend_logs_metadata")
            if isinstance(nested, Mapping):
                keys.update(k for k, v in nested.items() if v is not None)
            if len(keys.union(tags)) > _MAX_TAGS:
                msg = "otari_tags and request metadata allow at most 16 distinct tags combined."
                raise ValueError(msg)
        headers["Otari-Tags"] = ",".join(f"{quote(k, safe='')}={quote(v, safe='')}" for k, v in tags.items())
    if headers:
        extra = args.get("extra_headers") or {}
        names = {name.lower() for name in headers}
        args["extra_headers"] = {k: v for k, v in extra.items() if k.lower() not in names} | headers
