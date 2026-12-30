# Serpent web search for Haystack

From this directory, install the component with `pip install -e .` and set `SERPENT_API_KEY` in your environment. Searches may incur API charges.

```python
from haystack_integrations.components.websearch.serpent import SerpentWebSearch

search = SerpentWebSearch(country="de", limit=5)
for document in search.run(query="rail passes")["documents"]:
    print(document.meta.get("url"), document.content)
```

The component returns up to ten documents in search order. Each document contains a snippet when available and includes the country, plus the title, URL and position when present. A successful search with no matches returns an empty list. Request errors raise exceptions.

The tests use local fixtures and require no account.
