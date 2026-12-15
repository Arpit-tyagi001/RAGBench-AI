import logging
from pathlib import Path

from app.core.config import settings
from app.embeddings.embedder import Embedder
from app.ingestion.chunker import chunk_pages
from app.ingestion.loader import load_pages
from app.repositories.bm25_repository import BM25Repository
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.vector_repository import VectorRepository

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(self, chunk_repo: ChunkRepository, vector_repo: VectorRepository,
                 bm25_repo: BM25Repository, embedder: Embedder):
        self.chunk_repo = chunk_repo
        self.vector_repo = vector_repo
        self.bm25_repo = bm25_repo
        self.embedder = embedder

    def ingest(self, path: Path, source_name: str) -> int:
        pages = load_pages(path)
        chunks = chunk_pages(
            pages, source_name,
            settings.chunk_size, settings.chunk_overlap,
            start_id=self.chunk_repo.count(),
        )
        texts = [c.text for c in chunks]
        vectors = self.embedder.embed(texts)     # may fail -> nothing stored yet
        self.vector_repo.add(vectors)
        self.bm25_repo.add(texts)
        self.chunk_repo.add_many(chunks)
        logger.info("Ingested %s: %d pages, %d chunks", source_name, len(pages), len(chunks))
        return len(chunks)