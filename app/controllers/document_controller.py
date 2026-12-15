from pathlib import Path

from fastapi import UploadFile

from app.core.config import settings
from app.core.exceptions import InvalidDocumentError
from app.models.schemas import UploadResponse
from app.services.ingestion_service import IngestionService

ALLOWED = {".pdf", ".txt"}


class DocumentController:
    def __init__(self, ingestion_service: IngestionService):
        self.ingestion_service = ingestion_service

    def upload(self, file: UploadFile) -> UploadResponse:
        if not file.filename:
            raise InvalidDocumentError("No filename provided")
        name = Path(file.filename).name                  # strips any ../ tricks
        if Path(name).suffix.lower() not in ALLOWED:
            raise InvalidDocumentError("Only .pdf and .txt files are allowed")

        data = file.file.read()
        if not data:
            raise InvalidDocumentError("Uploaded file is empty")

        dest = Path(settings.upload_dir) / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

        count = self.ingestion_service.ingest(dest, name)
        return UploadResponse(filename=name, chunks_created=count)