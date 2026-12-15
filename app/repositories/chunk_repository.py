from app.models.schemas import Chunk


class ChunkRepository:
    """Stores the chunk text + metadata. Position in the list == chunk_id."""

    def __init__(self):
        self._chunks: list[Chunk] = []

    def add_many(self, chunks: list[Chunk]) -> None:
        self._chunks.extend(chunks)

    def get(self, chunk_id: int) -> Chunk:
        return self._chunks[chunk_id]

    def count(self) -> int:
        return len(self._chunks)