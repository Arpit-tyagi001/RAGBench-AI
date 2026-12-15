from app.core.exceptions import EmptyQueryError
from app.models.schemas import AskRequest, AskResponse, SourceOut
from app.services.rag_service import RAGService


class ChatController:
    def __init__(self, rag_service: RAGService):
        self.rag_service = rag_service

    def ask(self, req: AskRequest) -> AskResponse:
        question = req.question.strip()
        if not question:
            raise EmptyQueryError("Question cannot be empty")

        answer, results = self.rag_service.answer(question, req.top_k, req.mode)
        sources = [
            SourceOut(
                chunk_id=r.chunk.chunk_id, source=r.chunk.source,
                page=r.chunk.page, score=round(r.score, 4), text=r.chunk.text,
            )
            for r in results
        ]
        return AskResponse(answer=answer, sources=sources)