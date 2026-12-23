# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import importlib.metadata

from haystack.utils import Secret

_INTEGRATION_SLUG = "haystack"
_PACKAGE_NAME = "parallel-haystack"


def build_headers(api_key: Secret) -> dict[str, str]:
    try:
        version = importlib.metadata.version(_PACKAGE_NAME)
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return {
        "x-api-key": api_key.resolve_value() or "",
        "Content-Type": "application/json",
        "x-parallel-integration": f"{_INTEGRATION_SLUG}/{version}",
    }
