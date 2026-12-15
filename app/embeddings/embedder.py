import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.exceptions import EmbeddingError


class Embedder:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        try:
            return self.model.encode(
                texts, normalize_embeddings=True, convert_to_numpy=True
            ).astype("float32")
        except Exception as e:
            raise EmbeddingError(f"Embedding failed: {e}") from e