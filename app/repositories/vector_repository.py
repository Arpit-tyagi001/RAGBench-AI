import faiss
import numpy as np


class VectorRepository:
    """Wraps the FAISS index. Row i in FAISS == chunk with chunk_id i."""

    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)   # IP = inner product

    def add(self, vectors: np.ndarray) -> None:
        self.index.add(vectors)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self.index.ntotal == 0:
            return []
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(query_vec, k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]