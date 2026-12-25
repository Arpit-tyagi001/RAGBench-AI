import re

# Matches lowercase alphanumeric words and preserves hyphenated codes like "e-402"
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize_bm25(text: str) -> list[str]:
    """Lowercase and extract clean word/code tokens for BM25 indexing and retrieval."""
    return _TOKEN_RE.findall(text.lower())
