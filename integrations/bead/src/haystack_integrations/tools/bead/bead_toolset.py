# SPDX-FileCopyrightText: 2026-present bead contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from haystack.core.serialization import generate_qualified_class_name
from haystack.tools import Toolset
from haystack.utils import Secret, deserialize_secrets_inplace
from haystack_integrations.tools.e2b.bash_tool import RunBashCommandTool
from haystack_integrations.tools.e2b.list_directory_tool import ListDirectoryTool
from haystack_integrations.tools.e2b.read_file_tool import ReadFileTool
from haystack_integrations.tools.e2b.write_file_tool import WriteFileTool

from haystack_integrations.tools.bead.bead_sandbox import BeadSandbox


class BeadToolset(Toolset):
    """Bundle the E2B command and file tools for bead."""

    def __init__(
        self,
        api_key: Secret = Secret.from_env_var("BEAD_API_KEY", strict=True),
        sandbox_template: str = "base",
        timeout: int = 120,
        environment_vars: dict[str, str] | None = None,
        instance_id: str | None = None,
    ) -> None:
        """
        Create a BeadToolset.

        :param api_key: bead API key.
        :param sandbox_template: Template name or ID.
        :param timeout: Sandbox lifetime in seconds.
        :param environment_vars: Environment variables for commands.
        :param instance_id: Stable ID preserved by serialization.
        """
        self.sandbox = BeadSandbox(
            api_key=api_key,
            sandbox_template=sandbox_template,
            timeout=timeout,
            environment_vars=environment_vars,
            instance_id=instance_id,
        )
        super().__init__(
            tools=[
                RunBashCommandTool(sandbox=self.sandbox),
                ReadFileTool(sandbox=self.sandbox),
                WriteFileTool(sandbox=self.sandbox),
                ListDirectoryTool(sandbox=self.sandbox),
            ]
        )

    def warm_up(self) -> None:
        """Start the shared sandbox."""
        self.sandbox.warm_up()

    def close(self) -> None:
        """Close the shared sandbox."""
        self.sandbox.close()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the toolset configuration."""
        return {"type": generate_qualified_class_name(type(self)), "data": self.sandbox.to_dict()["data"]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BeadToolset":
        """Deserialize a BeadToolset configuration."""
        inner = data["data"]
        deserialize_secrets_inplace(inner, keys=["api_key"])
        return cls(
            api_key=inner["api_key"],
            sandbox_template=inner.get("sandbox_template", "base"),
            timeout=inner.get("timeout", 120),
            environment_vars=inner.get("environment_vars", {}),
            instance_id=inner.get("instance_id"),
        )
