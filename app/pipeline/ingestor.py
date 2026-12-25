from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field
from pypdf import PdfReader


class RawDocument(BaseModel):
    doc_id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentIngestor:
    SUPPORTED_EXTENSION = {".md", ".txt", ".pdf"}

    def load_directory(self, directory_path: str | Path) -> list[RawDocument]:
        root = Path(directory_path)
        documents: list[RawDocument] = []

        for file_path in sorted(root.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in self.SUPPORTED_EXTENSION:
                continue

            text = self._read_file(file_path).strip()
            if not text:
                continue

            rel_id = file_path.relative_to(root).with_suffix("").as_posix().replace("/", "_")
            documents.append(
                RawDocument(
                    doc_id=rel_id,
                    text=text,
                    metadata={"source_path": str(file_path), "extension": file_path.suffix.lower()},
                )
            )
        return documents

    def _read_file(self, file_path: Path) -> str:
        ext = file_path.suffix.lower()
        if ext in {".md", ".txt"}:
            return file_path.read_text(encoding="utf-8")
        if ext == ".pdf":
            reader = PdfReader(str(file_path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages)

        return ""
