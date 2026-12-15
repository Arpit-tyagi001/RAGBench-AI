from app.models.schemas import SearchResult
from app.repositories.bm25_repository import BM25Repository
from app.repositories.chunk_repository import ChunkRepository
from app.retrieval.base import Retriever


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, chunk_repo: ChunkRepository, bm25_repo: BM25Repository):
        self.chunk_repo = chunk_repo
        self.bm25_repo = bm25_repo

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        hits = self.bm25_repo.search(query, k)
        return [SearchResult(self.chunk_repo.get(cid), score) for cid, score in hits]