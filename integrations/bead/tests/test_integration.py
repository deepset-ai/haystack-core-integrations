# SPDX-FileCopyrightText: 2026-present bead contributors
#
# SPDX-License-Identifier: Apache-2.0

import os

import pytest

from haystack_integrations.tools.bead import BeadToolset

pytestmark = pytest.mark.skipif(not os.environ.get("BEAD_API_KEY"), reason="BEAD_API_KEY not set")


@pytest.mark.integration
def test_bead_toolset_executes_and_reads_files():
    toolset = BeadToolset(timeout=300)
    toolset.warm_up()
    try:
        tools = {tool.name: tool for tool in toolset}
        result = tools["run_bash_command"].invoke(command="printf bead-provider")
        assert "exit_code: 0" in result and "bead-provider" in result
        tools["write_file"].invoke(path="/tmp/bead-provider.txt", content="provider")
        assert tools["read_file"].invoke(path="/tmp/bead-provider.txt") == "provider"
    finally:
        toolset.close()
