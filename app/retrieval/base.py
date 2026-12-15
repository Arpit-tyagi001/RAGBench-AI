from abc import ABC, abstractmethod

from app.models.schemas import SearchResult


class Retriever(ABC):
    """Contract every retrieval module must follow."""
    name: str = "base"

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        ...