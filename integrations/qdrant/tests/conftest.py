import numpy as np
import pytest
from haystack import Document
from haystack.dataclasses import SparseEmbedding
from qdrant_client.http import models


@pytest.fixture
def documents_with_reordered_metadata() -> list[Document]:
    return [
        Document(content="one", meta={"obj": {"a": 1, "b": 2}, "items": [{"x": 1, "y": 2}]}),
        Document(content="two", meta={"obj": {"b": 2, "a": 1}, "items": [{"y": 2, "x": 1}]}),
    ]


@pytest.fixture
def native_filter_case() -> tuple[list[Document], models.Filter]:
    documents = [
        Document(content="one", embedding=[1.0, 0.0], meta={"tags": ["red"]}),
        Document(content="two", embedding=[0.0, 1.0], meta={"tags": ["red", "blue"]}),
    ]
    native = models.Filter(must=[models.FieldCondition(key="meta.tags", values_count=models.ValuesCount(gte=2))])
    return documents, native


@pytest.fixture(scope="session")
def generate_sparse_embedding():
    """
    This fixture returns a function that generates a random SparseEmbedding each time it is called.
    """

    def _generate_random_sparse_embedding():
        random_indice_length = np.random.randint(3, 15)
        indices = list(range(random_indice_length))
        values = [np.random.random_sample() for _ in range(random_indice_length)]
        return SparseEmbedding(indices=indices, values=values)

    return _generate_random_sparse_embedding
