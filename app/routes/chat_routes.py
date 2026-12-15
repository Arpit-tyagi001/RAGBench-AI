from fastapi import APIRouter

from app.container import chat_controller
from app.models.schemas import AskRequest, AskResponse

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    return chat_controller.ask(req)