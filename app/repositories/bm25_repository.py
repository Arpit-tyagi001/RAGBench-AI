import math
from collections import Counter

from app.ingestion.tokenizer import tokenize


class BM25Repository:
    """BM25 keyword index. Document position i == chunk_id i (same as FAISS)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, remove_stopwords: bool = False):
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.doc_tfs: list[Counter] = []
        self.doc_lens: list[int] = []
        self.doc_freq: Counter = Counter()
        self.total_len = 0

    def add(self, texts: list[str]) -> None:
        for text in texts:
            tokens = tokenize(text, self.remove_stopwords)
            tf = Counter(tokens)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(tokens))
            self.total_len += len(tokens)
            self.doc_freq.update(tf.keys())

    def _idf(self, term: str) -> float:
        n = self.doc_freq.get(term, 0)
        N = len(self.doc_tfs)
        return math.log(1 + (N - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        N = len(self.doc_tfs)
        if N == 0:
            return []
        avgdl = self.total_len / N
        if avgdl == 0:
            return []

        q_terms = set(tokenize(query, self.remove_stopwords))
        scores: list[tuple[int, float]] = []

        for idx, tf in enumerate(self.doc_tfs):
            norm = 1 - self.b + self.b * self.doc_lens[idx] / avgdl
            score = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                score += self._idf(term) * f * (self.k1 + 1) / (f + self.k1 * norm)
            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:k]