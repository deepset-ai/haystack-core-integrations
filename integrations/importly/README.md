# importly-haystack

[![PyPI - Version](https://img.shields.io/pypi/v/importly-haystack.svg)](https://pypi.org/project/importly-haystack)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/importly-haystack.svg)](https://pypi.org/project/importly-haystack)

- [Integration page](https://haystack.deepset.ai/integrations/importly)
- [Changelog](https://github.com/deepset-ai/haystack-core-integrations/blob/main/integrations/importly/CHANGELOG.md)

---

## Contributing

Refer to the general [Contribution Guidelines](https://github.com/deepset-ai/haystack-core-integrations/blob/main/CONTRIBUTING.md).

## Integration tests

The integration tests call the live Importly API. Export an API key before running them:

```sh
export IMPORTLY_API_KEY="<your-key>"
hatch run test:integration
```

Get a key at [importly.io](https://www.importly.io/login?mode=signup) (free to try, no card required).
