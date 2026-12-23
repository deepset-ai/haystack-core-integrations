# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0


def _validate_top_k(top_k: int) -> None:
    max_top_k = 1000
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= max_top_k:
        msg = "top_k must be an integer between 1 and 1000."
        raise ValueError(msg)
