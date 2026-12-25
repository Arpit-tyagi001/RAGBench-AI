from typing import Literal
import tiktoken
from app.pipeline.ingestor import RawDocument
from app.schemas.contracts import Chunk


class TextChunker:
    SEPARATORS = ["\n\n", "\n", ". ", " "]

    def __init__(
        self,
        chunk_size: int = 200,
        chunk_overlap: int = 40,
        strategy: Literal["fixed", "recursive_token", "parent_child"] = "recursive_token",
        parent_chunk_size: int = 500,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        self.parent_chunk_size = parent_chunk_size
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def chunk_documents(self, documents: list[RawDocument]) -> list[Chunk]:
        all_chunks: list[Chunk] = []
        for doc in documents:
            if self.strategy == "fixed":
                doc_chunks = self._chunk_fixed(doc)
            elif self.strategy == "recursive_token":
                doc_chunks = self._chunk_recursive_token(doc)
            else:
                doc_chunks = self._chunk_parent_child(doc)
            all_chunks.extend(doc_chunks)
        return all_chunks

    def _chunk_fixed(self, doc: RawDocument) -> list[Chunk]:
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
                    metadata={**doc.metadata, "chunk_index": idx, "strategy": "fixed"},
                )
            )
            if end >= len(text):
                break
        return chunks

    def _chunk_recursive_token(self, doc: RawDocument) -> list[Chunk]:
        texts = self._split_text_by_tokens(doc.text, self.chunk_size, self.chunk_overlap)
        chunks: list[Chunk] = []
        for idx, chunk_text in enumerate(texts):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}_chunk_{idx}",
                    doc_id=doc.doc_id,
                    text=chunk_text,
                    metadata={**doc.metadata, "chunk_index": idx, "strategy": "recursive_token"},
                )
            )
        return chunks

    def _chunk_parent_child(self, doc: RawDocument) -> list[Chunk]:
        parent_texts = self._split_text_by_tokens(doc.text, self.parent_chunk_size, overlap=0)
        chunks: list[Chunk] = []
        child_counter = 0

        for p_idx, parent_text in enumerate(parent_texts):
            parent_id = f"{doc.doc_id}_parent_{p_idx}"
            child_texts = self._split_text_by_tokens(parent_text, self.chunk_size, self.chunk_overlap)

            for child_text in child_texts:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}_child_{child_counter}",
                        doc_id=doc.doc_id,
                        text=child_text,
                        metadata={
                            **doc.metadata,
                            "chunk_index": child_counter,
                            "strategy": "parent_child",
                            "parent_id": parent_id,
                            "parent_text": parent_text,
                        },
                    )
                )
                child_counter += 1
        return chunks

    def _split_text_by_tokens(self, text: str, max_tokens: int, overlap: int) -> list[str]:
        pieces = self._split_recursive(text.strip(), max_tokens, self.SEPARATORS)
        return self._merge_with_overlap(pieces, max_tokens, overlap)

    def _split_recursive(self, text: str, max_tokens: int, separators: list[str]) -> list[str]:
        if not text:
            return []
        if self.count_tokens(text) <= max_tokens or not separators:
            return [text]

        sep = separators[0]
        parts = text.split(sep)
        result: list[str] = []

        for part in parts:
            part = part.strip()
            if not part:
                continue
            if self.count_tokens(part) <= max_tokens:
                result.append(part)
            else:
                result.extend(self._split_recursive(part, max_tokens, separators[1:]))
        return result

    def _merge_with_overlap(self, pieces: list[str], max_tokens: int, overlap: int) -> list[str]:
        chunks: list[str] = []
        current_tokens: list[int] = []
        sep_tokens = self.tokenizer.encode(" ")

        for piece in pieces:
            piece_tokens = self.tokenizer.encode(piece)

            # Slice oversized single pieces that lack natural separators
            if len(piece_tokens) > max_tokens:
                if current_tokens:
                    chunks.append(self.tokenizer.decode(current_tokens).strip())
                    current_tokens = []
                step = max(1, max_tokens - overlap)
                for start in range(0, len(piece_tokens), step):
                    window = piece_tokens[start : start + max_tokens]
                    chunks.append(self.tokenizer.decode(window).strip())
                    if start + max_tokens >= len(piece_tokens):
                        break
                continue

            join_len = len(sep_tokens) if current_tokens else 0
            if current_tokens and len(current_tokens) + join_len + len(piece_tokens) > max_tokens:
                chunks.append(self.tokenizer.decode(current_tokens).strip())
                current_tokens = current_tokens[-overlap:] if overlap > 0 else []

            if current_tokens:
                current_tokens.extend(sep_tokens)
            current_tokens.extend(piece_tokens)

        if current_tokens:
            chunks.append(self.tokenizer.decode(current_tokens).strip())
        return [c for c in chunks if c]