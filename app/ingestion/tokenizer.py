import re

_WORD = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am",
    "do", "does", "did", "can", "could", "will", "would", "should", "may",
    "i", "you", "he", "she", "it", "we", "they", "my", "your",
    "how", "what", "who", "when", "where", "why", "which", "much", "many",
    "of", "to", "in", "on", "for", "and", "or", "with", "by", "at",
    "from", "as", "that", "this", "get",
}


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    tokens = _WORD.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens