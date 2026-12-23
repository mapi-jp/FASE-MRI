"""Cosine similarity and AnonScore."""

from __future__ import annotations

import numpy as np

# Mean cosine similarity of genuine pairs (same patient, different examinations)
# and impostor pairs (different patients), estimated on the validation set.
MU_GEN = 0.861
MU_IMP = 0.032


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Cosine similarity between two embedding vectors."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    denom = max(np.linalg.norm(a), eps) * max(np.linalg.norm(b), eps)
    return float(np.dot(a, b) / denom)


def cosine_similarity_matrix(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Pairwise cosine similarity of the rows of an (N, D) array."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError(f"Expected an (N, D) array, got shape {vectors.shape}")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=eps)
    unit = vectors / norms
    return unit @ unit.T


def anon_score(
    similarity,
    mu_gen: float = MU_GEN,
    mu_imp: float = MU_IMP,
    clip: bool = True,
):
    """Convert cosine similarity into AnonScore.

    AnonScore = 1 - (s - mu_imp) / (mu_gen - mu_imp)

    ``s`` is the cosine similarity between the embeddings of the original and
    the anonymized rendering. A score of 0 means the pair is as similar as an
    average genuine pair (same person); 1 means it is as dissimilar as an
    average impostor pair (different people). With ``clip=True`` (default) the
    result is clipped to [0, 1]. Accepts a scalar or an array.
    """
    if mu_gen <= mu_imp:
        raise ValueError(f"mu_gen ({mu_gen}) must be greater than mu_imp ({mu_imp})")
    s = np.asarray(similarity, dtype=np.float64)
    score = 1.0 - (s - mu_imp) / (mu_gen - mu_imp)
    if clip:
        score = np.clip(score, 0.0, 1.0)
    return float(score) if score.ndim == 0 else score
