from typing import Literal
import faiss
import numpy as np
from app.pipeline.indexer import HybridIndex
from app.pipeline.reranker import CrossEncoderReranker
from app.pipeline.tokenizer import tokenize_bm25
from app.schemas.contracts import Chunk, RetrievedPassage
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

class HybridRetriever:
    def __init__(
        self,
        index: HybridIndex,
        retriever_type: Literal["dense", "bm25", "hybrid"] = "hybrid",
        top_k: int = 5,
        reranker: CrossEncoderReranker | None = None,
        rerank_candidates: int = 15,
        expand_parents: bool = False,
    ) -> None:
        self.index = index
        self.retriever_type = retriever_type
        self.top_k = top_k
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates
        self.expand_parents = expand_parents

    def retrieve(self, query: str) -> list[RetrievedPassage]:
        if self.index.faiss_index is None or self.index.bm25_index is None:
            raise ValueError("Index must be built or loaded before retrieving")

        total_chunks = len(self.index.chunks)
        if total_chunks == 0:
            return []

        target_k = max(self.top_k, self.rerank_candidates) if self.reranker else self.top_k
        k = min(target_k, total_chunks)

        if self.retriever_type == "dense":
            hits = self._dense_search(query, k)
        elif self.retriever_type == "bm25":
            hits = self._bm25_search(query, k)
        else:
            dense_hits = self._dense_search(query, k * 2)
            bm25_hits = self._bm25_search(query, k * 2)
            hits = self._rrf_fuse(dense_hits, bm25_hits, k)

        passages: list[RetrievedPassage] = []
        for rank, (chunk_idx, score) in enumerate(hits, start=1):
            passages.append(
                RetrievedPassage(
                    chunk=self.index.chunks[chunk_idx],
                    score=float(score),
                    rank=rank,
                    retriever_type=self.retriever_type,
                )
            )

        if self.reranker is not None:
            passages = self.reranker.rerank(query, passages, top_k=self.top_k)

        if self.expand_parents:
            passages = self._expand_to_parents(passages)

        return passages

    def _expand_to_parents(self, passages: list[RetrievedPassage]) -> list[RetrievedPassage]:
        expanded: list[RetrievedPassage] = []
        seen_parents: set[str] = set()

        for p in passages:
            parent_id = p.chunk.metadata.get("parent_id")
            parent_text = p.chunk.metadata.get("parent_text")

            if parent_id and parent_text:
                if parent_id in seen_parents:
                    continue
                seen_parents.add(parent_id)
                chunk = Chunk(
                    chunk_id=parent_id,
                    doc_id=p.chunk.doc_id,
                    text=parent_text,
                    metadata=p.chunk.metadata,
                )
            else:
                chunk = p.chunk

            expanded.append(
                RetrievedPassage(
                    chunk=chunk,
                    score=p.score,
                    rank=len(expanded) + 1,
                    retriever_type=p.retriever_type,
                )
            )
        return expanded

    def _dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        k = min(k, len(self.index.chunks))
        query_vec = self.index.embedder.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(query_vec)
        scores, indices = self.index.faiss_index.search(query_vec, k)
        return [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0]) if idx != -1]

    def _bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        k = min(k, len(self.index.chunks))
        tokens = tokenize_bm25(query)
        scores = self.index.bm25_index.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def _rrf_fuse(
        self,
        dense_hits: list[tuple[int, float]],
        bm25_hits: list[tuple[int, float]],
        k: int,
        rrf_k: int = 60,
    ) -> list[tuple[int, float]]:
        fused_scores: dict[int, float] = {}

        for rank, (idx, _) in enumerate(dense_hits, start=1):
            fused_scores[idx] = fused_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            fused_scores[idx] = fused_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        sorted_hits = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
        return sorted_hits[:k]
    def tokenize_bm25(text: str) -> list[str]:
        return _TOKEN_RE.findall(text.lower())