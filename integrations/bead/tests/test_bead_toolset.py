# SPDX-FileCopyrightText: 2026-present bead contributors
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock, patch

import pytest

from haystack.utils import Secret

from haystack_integrations.tools.bead import BeadSandbox, BeadToolset


def _toolset(**kwargs) -> BeadToolset:
    values = {"api_key": Secret.from_token("test-api-key")}
    values.update(kwargs)
    return BeadToolset(**values)


def _mock_sandbox() -> MagicMock:
    sandbox = MagicMock()
    sandbox.sandbox_id = "sandbox-test-123"
    return sandbox


class TestBeadSandbox:
    def test_fixed_endpoint(self):
        sandbox = BeadSandbox(api_key=Secret.from_token("test-api-key"))
        assert sandbox.domain == "bead.run"
        assert sandbox.api_url == "https://api.bead.run"

    @patch("haystack_integrations.tools.bead.bead_sandbox.Sandbox.create")
    def test_warm_up_uses_fixed_endpoint(self, create):
        create.return_value = _mock_sandbox()
        BeadSandbox(api_key=Secret.from_token("test-api-key"), timeout=300).warm_up()
        create.assert_called_once_with(
            api_key="test-api-key",
            template="base",
            timeout=300,
            envs=None,
            domain="bead.run",
            api_url="https://api.bead.run",
            debug=False,
        )


    @patch("haystack_integrations.tools.bead.bead_sandbox.Sandbox.create")
    def test_warm_up_rejects_an_e2b_guest_override(self, create, monkeypatch):
        monkeypatch.setenv("E2B_SANDBOX_URL", "https://example.com")
        sandbox = BeadSandbox(api_key=Secret.from_token("test-api-key"))
        with pytest.raises(ValueError, match="Unset E2B_SANDBOX_URL"):
            sandbox.warm_up()
        create.assert_not_called()


class TestBeadToolset:
    def test_tools_share_bead_sandbox(self):
        toolset = _toolset()
        assert {tool.name for tool in toolset} == {"run_bash_command", "read_file", "write_file", "list_directory"}
        assert all(tool._e2b_sandbox is toolset.sandbox for tool in toolset)

    def test_round_trip(self, monkeypatch):
        monkeypatch.setenv("BEAD_API_KEY", "test-api-key")
        original = BeadToolset(sandbox_template="custom", timeout=600, environment_vars={"MODE": "test"})
        restored = BeadToolset.from_dict(original.to_dict())
        assert restored.sandbox.instance_id == original.sandbox.instance_id
        assert restored.sandbox.sandbox_template == "custom"
        assert restored.sandbox.timeout == 600
        assert restored.sandbox.environment_vars == {"MODE": "test"}
