from app.embeddings.embedder import Embedder
from app.models.schemas import SearchResult
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.vector_repository import VectorRepository
from app.retrieval.base import Retriever


class SemanticRetriever(Retriever):
    name = "semantic"

    def __init__(self, chunk_repo: ChunkRepository, vector_repo: VectorRepository, embedder: Embedder):
        self.chunk_repo = chunk_repo
        self.vector_repo = vector_repo
        self.embedder = embedder

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        query_vec = self.embedder.embed([query])
        hits = self.vector_repo.search(query_vec, k)
        return [SearchResult(self.chunk_repo.get(cid), score) for cid, score in hits]