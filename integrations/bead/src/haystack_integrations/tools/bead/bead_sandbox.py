# SPDX-FileCopyrightText: 2026-present bead contributors
#
# SPDX-License-Identifier: Apache-2.0

import os
from typing import ClassVar

from e2b import Sandbox
from haystack.utils import Secret
from haystack_integrations.tools.e2b.e2b_sandbox import E2BSandbox


class BeadSandbox(E2BSandbox):
    """Manage an E2B-compatible bead sandbox at the bead API endpoint."""

    domain: ClassVar[str] = "bead.run"
    api_url: ClassVar[str] = "https://api.bead.run"

    def __init__(
        self,
        api_key: Secret = Secret.from_env_var("BEAD_API_KEY", strict=True),
        sandbox_template: str = "base",
        timeout: int = 120,
        environment_vars: dict[str, str] | None = None,
        instance_id: str | None = None,
    ) -> None:
        """
        Create a BeadSandbox.

        :param api_key: bead API key.
        :param sandbox_template: Template name or ID.
        :param timeout: Sandbox lifetime in seconds.
        :param environment_vars: Environment variables for commands.
        :param instance_id: Stable ID preserved by serialization.
        """
        super().__init__(
            api_key=api_key,
            sandbox_template=sandbox_template,
            timeout=timeout,
            environment_vars=environment_vars,
            instance_id=instance_id,
        )

    def warm_up(self) -> None:
        """Start the sandbox using bead's fixed domain and API URL."""
        if self._sandbox is not None:
            return
        if os.getenv("E2B_SANDBOX_URL"):
            raise ValueError("Unset E2B_SANDBOX_URL before connecting to bead.")
        try:
            self._sandbox = Sandbox.create(
                api_key=self.api_key.resolve_value(),
                template=self.sandbox_template,
                timeout=self.timeout,
                envs=self.environment_vars if self.environment_vars else None,
                domain=self.domain,
                api_url=self.api_url,
                debug=False,
            )
        except Exception as error:
            self._sandbox = None
            raise RuntimeError(f"Failed to start bead sandbox: {error}") from error
