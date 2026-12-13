# bead-haystack

[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/bead-haystack.svg)](https://pypi.org/project/bead-haystack)

Haystack tools for bead sandboxes. The package provides a `BeadToolset` that
uses the E2B-compatible bead API at `https://api.bead.run`.

## Installation

```console
pip install bead-haystack
```

Set `BEAD_API_KEY` before constructing the toolset.

```python
from haystack_integrations.tools.bead import BeadToolset

toolset = BeadToolset(sandbox_template="base")
toolset.warm_up()
try:
    result = next(tool for tool in toolset if tool.name == "run_bash_command").invoke(command="echo bead")
    print(result)
finally:
    toolset.close()
```

Refer to the [Contribution Guidelines](https://github.com/deepset-ai/haystack-core-integrations/blob/main/CONTRIBUTING.md).
