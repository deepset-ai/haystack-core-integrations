# otari-haystack

[![PyPI - Version](https://img.shields.io/pypi/v/otari-haystack.svg)](https://pypi.org/project/otari-haystack)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/otari-haystack.svg)](https://pypi.org/project/otari-haystack)

Run [Haystack](https://haystack.deepset.ai/) pipelines through
[Otari](https://github.com/mozilla-ai/otari), an open-source AI gateway that applies budgets, tracks usage,
routes requests using your fallback policies, and enforces guardrails.

```bash
pip install otari-haystack
export OTARI_API_KEY="<your-otari-key>"
# For a self-hosted gateway, include the /api/v1 path
# export OTARI_BASE_URL=http://localhost:8000/api/v1
```

```python
from haystack_integrations.components.generators.otari import OtariChatGenerator

generator = OtariChatGenerator(model="openai:gpt-6.1-terra")
reply = generator.run("Say hello in one sentence.")["replies"][0]
print(reply.text)
print(reply.meta["usage"])
```

- Choose a [model](https://github.com/mozilla-ai/otari/blob/main/docs/models.md) using `provider:model`, a model
  alias, or a routing policy name. `OtariChatGenerator` supports tools, structured output, and async calls.
- Chat, embedding, and ranking components accept `api_key` (a Haystack `Secret`) and `api_base_url` to override
  the environment. They never fall back to `OPENAI_API_KEY`.
- The default gateway is `https://api.otari.ai/api/v1`. For EU accounts, set
  `OTARI_BASE_URL=https://eu.api.otari.ai/api/v1` before creating components. Saved pipelines retain the resolved URL.
- Streaming requests include usage by default. To opt out, pass
  `generation_kwargs={"stream_options": {"include_usage": False}}`.

- [Integration page](https://haystack.deepset.ai/integrations/otari)
- [Changelog](https://github.com/deepset-ai/haystack-core-integrations/blob/main/integrations/otari/CHANGELOG.md)

---

## Contributing

Refer to the general [Contribution Guidelines](https://github.com/deepset-ai/haystack-core-integrations/blob/main/CONTRIBUTING.md).

The integration tests run against a local Otari gateway. To start one, export `OPENAI_API_KEY`, `COHERE_API_KEY`, and
`ANTHROPIC_API_KEY` for the providers it routes to, and a new API key as `OTARI_API_KEY`, which the gateway accepts and
the tests send. The gateway doesn't start while one of these is unset; for a provider you don't test, any placeholder
value works. Then start the gateway and run the integration tests:

```bash
export OTARI_API_KEY="tk-$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
docker compose up -d --wait
hatch run test:integration
```

Stop the gateway afterward with `docker compose down`.

To run the chat generator and embedder tests against otari.ai instead, export an otari.ai API key as `OTARI_API_KEY`
and set the test suite’s separate `OTARI_API_BASE_URL` variable to your regional API root. For example,
for the EU region, run

```bash
export OTARI_API_BASE_URL=https://eu.api.otari.ai/api/v1
hatch run test:integration -k "(chat_generator or embedder) and not cohere and not anthropic"
```
