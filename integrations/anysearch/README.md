# anysearch-haystack

[![PyPI - Version](https://img.shields.io/pypi/v/anysearch-haystack.svg)](https://pypi.org/project/anysearch-haystack)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/anysearch-haystack.svg)](https://pypi.org/project/anysearch-haystack)

Use AnySearch to discover vertical search filters, search the web, run batches, and extract public pages in Haystack.
See the [AnySearch REST API](https://www.anysearch.com/docs/api-endpoints) for supported filters and
[quota and rate limits](https://www.anysearch.com/docs/usage-and-rate-limits).

```python
from haystack import Pipeline
from haystack_integrations.components.fetchers.anysearch import AnySearchFetcher
from haystack_integrations.components.websearch.anysearch import AnySearchWebSearch

pipeline = Pipeline()
pipeline.add_component("search", AnySearchWebSearch(top_k=1))
pipeline.add_component("fetch", AnySearchFetcher())
pipeline.connect("search.links", "fetch.urls")

result = pipeline.run({"search": {"query": "Haystack Pipeline documentation site:docs.haystack.deepset.ai"}})
print(result["fetch"]["documents"])
```

For vertical search, call `AnySearchDiscovery` to read the current tags and parameters, then pass the chosen tag and
parameters to `AnySearchWebSearch`. For example, request the `code` domain, find `code.doc`, and use the `library`
parameter to scope the search to a repository. `AnySearchBatchSearch` accepts one to five searches.

## Contributing

See the [contribution guidelines](https://github.com/deepset-ai/haystack-core-integrations/blob/main/CONTRIBUTING.md).
Run `hatch run test:unit` and `hatch run test:integration -o log_cli=true --log-cli-level=INFO` from this directory.
Live tests use the public AnySearch API. Set `ANYSEARCH_API_KEY` to enable the additional Bearer authentication check.
