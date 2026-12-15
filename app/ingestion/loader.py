from pathlib import Path

import pymupdf  # PyMuPDF

from app.core.exceptions import InvalidDocumentError


def load_pages(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for a PDF or TXT file."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            with pymupdf.open(path) as doc:
                pages = [(i + 1, page.get_text()) for i, page in enumerate(doc)]
        elif suffix == ".txt":
            pages = [(1, path.read_text(encoding="utf-8", errors="ignore"))]
        else:
            raise InvalidDocumentError(f"Unsupported file type: {suffix}")
    except InvalidDocumentError:
        raise
    except Exception as e:
        raise InvalidDocumentError(f"Could not read file: {e}") from e

    pages = [(n, t) for n, t in pages if t.strip()]
    if not pages:
        raise InvalidDocumentError("Document has no extractable text")
    return pages