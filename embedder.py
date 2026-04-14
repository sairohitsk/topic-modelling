"""
Stage 2 — Sentence embedding
Uses sentence-transformers to produce dense vectors for each complaint.
Model: all-MiniLM-L6-v2 (fast, good quality, 384-dim)
"""

import logging
import numpy as np
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        log.info(f"Loading embedding model: {_MODEL_NAME}")
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def embed_complaints(
    texts: list[str], batch_size: int = 64, show_progress: bool = True
) -> np.ndarray:
    """
    Embed a list of complaint strings.
    Returns ndarray of shape (N, 384).
    """
    model = _get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,   # cosine similarity = dot product
        convert_to_numpy=True,
    )
    return embeddings
