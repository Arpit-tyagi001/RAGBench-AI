import logging

from app.core.exceptions import RetrievalError
from app.models.schemas import SearchResult
from app.repositories.chunk_repository import ChunkRepository
from app.retrieval.base import Retriever
from app.retrieval.fusion import FusionFn

logger = logging.getLogger(__name__)


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(self, retrievers: list[Retriever], fusion: FusionFn,
                 chunk_repo: ChunkRepository, candidate_k: int = 20):
        self.retrievers = retrievers
        self.fusion = fusion
        self.chunk_repo = chunk_repo
        self.candidate_k = candidate_k

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        ranked_lists = []
        for retriever in self.retrievers:
            try:
                results = retriever.retrieve(query, self.candidate_k)
            except Exception as e:
                logger.warning("Retriever '%s' failed, continuing without it: %s", retriever.name, e)
                continue
            ranked_lists.append([(r.chunk.chunk_id, r.score) for r in results])

        if not ranked_lists:
            raise RetrievalError("All retrievers failed")

        fused = self.fusion(ranked_lists)
        return [SearchResult(self.chunk_repo.get(cid), score) for cid, score in fused[:k]]