from sentence_transformers import CrossEncoder
from app.schemas.contracts import RetrievedPassage


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        passages: list[RetrievedPassage],
        top_k: int,
    ) -> list[RetrievedPassage]:
        if not passages:
            return []

        pairs = [(query, p.chunk.text) for p in passages]
        scores = self.model.predict(pairs)

        scored = sorted(zip(passages, scores), key=lambda item: float(item[1]), reverse=True)

        reranked: list[RetrievedPassage] = []
        for new_rank, (passage, new_score) in enumerate(scored[:top_k], start=1):
            reranked.append(
                RetrievedPassage(
                    chunk=passage.chunk,
                    score=float(new_score),
                    rank=new_rank,
                    retriever_type=passage.retriever_type,
                )
            )
        return reranked