# webrouter-haystack

[![PyPI - Version](https://img.shields.io/pypi/v/webrouter-haystack.svg)](https://pypi.org/project/webrouter-haystack)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/webrouter-haystack.svg)](https://pypi.org/project/webrouter-haystack)

- [Integration page](https://haystack.deepset.ai/integrations/webrouter)
- [Changelog](https://github.com/deepset-ai/haystack-core-integrations/blob/main/integrations/webrouter/CHANGELOG.md)

---

## Contributing

Refer to the general [Contribution Guidelines](https://github.com/deepset-ai/haystack-core-integrations/blob/main/CONTRIBUTING.md).

Integration tests call live providers and need no API key. Both components use WebRouter 0.17 or later with
`use_environment=False`: the default uses keyless providers without discovering credentials from the process environment.
For keyed use, pass `provider_keys={"exa": Secret.from_env_var("MY_EXA_KEY")}` with Haystack's `Secret` type.
Only explicitly named Secrets are resolved, during warm-up, and forwarded through `provider_config`.
