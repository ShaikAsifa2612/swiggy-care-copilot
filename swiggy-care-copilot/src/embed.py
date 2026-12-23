"""Shared sentence-embedding model (used by Parts C, D and E)."""
from functools import lru_cache

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer  # downloaded once, then cached
    return SentenceTransformer(MODEL_NAME, device="cpu")


def encode(texts: list) -> np.ndarray:
    """Return an (n, 384) matrix of sentence embeddings."""
    matrix = np.asarray(_model().encode(list(texts), show_progress_bar=False), dtype=np.float32)
    assert matrix.ndim == 2 and matrix.shape[1] == 384, f"expected 384 columns, got {matrix.shape}"
    return matrix
