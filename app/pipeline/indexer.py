import pickle 
from pathlib import Path
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from app.pipeline.tokenizer import tokenize_bm25
from app.schemas.contracts import Chunk

class HybridIndex:
    def __init__(self, embedding_model_name: str) -> None:
        self.embedding_model_name = embedding_model_name
        self.embedder = SentenceTransformer(embedding_model_name)
        self.chunks: list[Chunk] = []
        self.faiss_index: faiss.Index | None = None
        self.bm25_index: BM25Okapi | None = None

    def build(self, chunks: list[Chunk]) -> None:
        if not chunks: 
            raise ValueError("Cannot build index with empty chunks list.")

        self.chunks = chunks
        texts = [c.text for c in chunks]

        embeddings = self.embedder.encode(texts, convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(embeddings)

        tokenized_corpus = [tokenize_bm25(text) for text in texts]
        self.bm25_index = BM25Okapi(tokenized_corpus)

    def save(self, index_dir: str | Path) -> None:
        if self.faiss_index is None or self.bm25_index is None:
            raise ValueError("Index must be built before saving")
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        chunks_path = out_dir / "chunks.jsonl"
        lines = [chunk.model_dump_json() for chunk in self.chunks]
        chunks_path.write_text("\n".join(lines), encoding="utf-8")

        faiss.write_index(self.faiss_index, str(out_dir / "faiss.index"))
        with open(out_dir / "bm25.pkl", "wb") as f:
            pickle.dump(self.bm25_index, f)

    def load(self, index_dir: str | Path) -> None:
        in_dir = Path(index_dir)

        chunks_path = in_dir / "chunks.jsonl"
        raw_lines = chunks_path.read_text(encoding="utf-8").splitlines()
        self.chunks = [Chunk.model_validate_json(line) for line in raw_lines if line.strip()]

        self.faiss_index = faiss.read_index(str(in_dir / "faiss.index"))
        with open(in_dir / "bm25.pkl", "rb") as f:
            self.bm25_index = pickle.load(f)
