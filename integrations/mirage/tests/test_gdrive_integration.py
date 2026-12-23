# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0
"""
Live Google Drive integration test.

CI provisions a Google service account (the `GOOGLE_DRIVE_SA_KEY` secret) and mints a short-lived
`drive.readonly` *access token* from it, exposed to the test run as `GOOGLE_DRIVE_ACCESS_TOKEN` (see
`.github/workflows/mirage.yml`). Mirage's Google Drive backend takes that pre-minted token as its
`access_token` config, so every Drive API call goes out over the network with it.
"""

import os

import pytest
from haystack.utils import Secret

from haystack_integrations.tools.mirage import MirageMount, MirageShellTool, MirageWorkspace


@pytest.mark.integration
@pytest.mark.skipif(
    not os.environ.get("GOOGLE_DRIVE_ACCESS_TOKEN"),
    reason="GOOGLE_DRIVE_ACCESS_TOKEN not set",
)
class TestLiveGoogleDrive:
    @staticmethod
    def _workspace() -> MirageWorkspace:
        return MirageWorkspace(
            mounts=[
                MirageMount(
                    path="/gdrive",
                    resource="gdrive",
                    config={"access_token": Secret.from_env_var("GOOGLE_DRIVE_ACCESS_TOKEN")},
                    read_only=True,
                )
            ]
        )

    def test_workspace_lists_drive_root(self):
        ws = self._workspace()
        try:
            out = ws.run("ls /gdrive")
        finally:
            ws.close()
        # A successful readdir exits 0; an auth/API failure would append "[exit code N]" (see _to_text).
        # Content is not pinned because what the service account can see (its own Drive plus files shared
        # with it) varies, so we assert the round-trip succeeded rather than specific file names.
        assert isinstance(out, str)
        assert "[exit code" not in out

    def test_shell_tool_lists_drive_root(self):
        # Exercise the actual product surface: an allowlisted MirageShellTool over the Drive mount.
        ws = self._workspace()
        tool = MirageShellTool(ws, allowed_commands=["ls"])
        try:
            out = tool._invoke("ls /gdrive")
        finally:
            tool.close()
        assert isinstance(out, str)
        assert "[exit code" not in out
