from http import HTTPStatus

import requests
from haystack import Document, component, default_from_dict, default_to_dict
from haystack.utils import Secret, deserialize_secrets_inplace

MAX_RESULTS = 10


@component
class SerpentWebSearch:
    """Return ranked Serpent web results as Haystack documents."""

    def __init__(self, *, country: str = "us", limit: int = 5, api_key: Secret | None = None) -> None:
        """Configure a country code, maximum result count and API credential."""
        if not 1 <= limit <= MAX_RESULTS:
            msg = "Choose a limit between 1 and 10."
            raise ValueError(msg)
        self.country = country
        self.limit = limit
        self.api_key = api_key or Secret.from_env_var("SERPENT_API_KEY")

    def to_dict(self) -> dict:
        """Serialize component configuration without credential values."""
        return default_to_dict(self, country=self.country, limit=self.limit, api_key=self.api_key.to_dict())

    @classmethod
    def from_dict(cls, data: dict) -> "SerpentWebSearch":
        """Restore component configuration."""
        deserialize_secrets_inplace(data["init_parameters"], keys=["api_key"])
        return default_from_dict(cls, data)

    @component.output_types(documents=list[Document])
    def run(self, query: str) -> dict[str, list[Document]]:
        """Search for the query and return documents in rank order."""
        response = requests.get(
            "https://apiserpent.com/api/search/quick",
            headers={"X-API-Key": self.api_key.resolve_value()},
            params={"q": query, "country": self.country, "num": self.limit, "format": "full"},
            timeout=60,
            allow_redirects=False,
        )
        response.raise_for_status()
        if not HTTPStatus.OK <= response.status_code < HTTPStatus.MULTIPLE_CHOICES:
            msg = "Unexpected Serpent response status."
            raise ValueError(msg)
        data = response.json()
        if not isinstance(data, dict) or data.get("success") is False:
            msg = "Serpent search failed."
            raise ValueError(msg)
        rows = data.get("results")
        if isinstance(rows, dict):
            rows = rows.get("organic")
        if not isinstance(rows, list):
            msg = "Unexpected Serpent search response."
            raise ValueError(msg)
        documents = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            content = next((row[k] for k in ("snippet", "title", "url") if isinstance(row.get(k), str) and row[k]), "")
            if not content:
                continue
            meta = {k: row[k] for k in ("title", "url", "position") if isinstance(row.get(k), (str, int))}
            documents.append(Document(content=content, meta={**meta, "country": self.country}))
            if len(documents) == self.limit:
                break
        return {"documents": documents}
