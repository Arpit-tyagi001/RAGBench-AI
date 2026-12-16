from app.pipeline.ingestor import RawDocument
from app.schemas.contracts import Chunk


class TextChunker:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_documents(self, documents: list[RawDocument]) -> list[Chunk]:
        all_chunks: list[Chunk] = []
        for doc in documents:
            doc_chunks = self._chunk_single(doc)
            all_chunks.extend(doc_chunks)
        return all_chunks

    def _chunk_single(self, doc: RawDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        step = self.chunk_size - self.chunk_overlap
        text = doc.text

        for idx, start in enumerate(range(0, len(text), step)):
            end = start + self.chunk_size
            chunk_text = text[start:end].strip()
            if not chunk_text:
                continue

            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}_chunk_{idx}",
                    doc_id=doc.doc_id,
                    text=chunk_text,
                    metadata={**doc.metadata, "chunk_index": idx},
                )
            )

            if end >= len(text):
                break

        return chunks