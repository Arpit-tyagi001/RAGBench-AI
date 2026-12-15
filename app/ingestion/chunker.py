import re

from app.models.schemas import Chunk


def chunk_pages(pages, source: str, size: int, overlap: int, start_id: int = 0) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    chunk_id = start_id
    step = size - overlap

    for page_no, text in pages:
        for para in re.split(r"\n\s*\n", text):    # split on blank lines
            para = " ".join(para.split())          # collapse whitespace
            if not para:
                continue
            for start in range(0, len(para), step):
                piece = para[start:start + size].strip()
                if piece:
                    chunks.append(Chunk(chunk_id, piece, source, page_no))
                    chunk_id += 1
                if start + size >= len(para):
                    break
    return chunks