import logging

from app.models.schemas import SearchResult
from app.retrieval.base import Retriever

logger = logging.getLogger(__name__)


class RetrievalService:
    """Picks which retriever module to use. Contains no search logic itself."""

    def __init__(self, retrievers: dict[str, Retriever], default_mode: str):
        if default_mode not in retrievers:
            raise ValueError(f"RETRIEVAL_MODE must be one of {list(retrievers)}, got {default_mode!r}")
        self.retrievers = retrievers
        self.default_mode = default_mode

    def retrieve(self, query: str, k: int, mode: str | None = None) -> list[SearchResult]:
        name = mode or self.default_mode
        logger.info("Retrieving with '%s' (k=%d)", name, k)
        return self.retrievers[name].retrieve(query, k)

    def compare(self, query: str, k: int) -> dict[str, list[SearchResult]]:
        return {name: r.retrieve(query, k) for name, r in self.retrievers.items()}