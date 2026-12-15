from fastapi import APIRouter, File, UploadFile

from app.container import document_controller
from app.models.schemas import UploadResponse

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=UploadResponse)
def upload(file: UploadFile = File(...)):
    return document_controller.upload(file)