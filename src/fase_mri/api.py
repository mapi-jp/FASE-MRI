"""High-level interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch

from .model import load_model
from .preprocess import preprocess
from .scoring import MU_GEN, MU_IMP, anon_score, cosine_similarity

Image = Union[str, Path, np.ndarray]


@dataclass(frozen=True)
class ScoreResult:
    similarity: float
    anon_score: float


class FaseMRI:
    """Embed face renderings of head MRI and score their similarity.

    Args:
        weights: Path to the weight file. If omitted, the ``FASE_MRI_WEIGHTS``
            environment variable or the Hugging Face Hub is used.
        device: ``"cuda"``, ``"cpu"``, ... Defaults to CUDA when available.
    """

    def __init__(
        self,
        weights: Union[str, Path, None] = None,
        device: Optional[str] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = load_model(weights, self.device)

    @torch.no_grad()
    def embed(self, images: Union[Image, Sequence[Image]], batch_size: int = 16) -> np.ndarray:
        """Return the 1024-d embedding of one image, or an (N, 1024) array.

        Images are file paths or RGB uint8 arrays of shape (H, W, 3).
        """
        single = isinstance(images, (str, Path, np.ndarray))
        items = [images] if single else list(images)

        outputs = []
        for start in range(0, len(items), batch_size):
            batch = torch.stack([preprocess(item) for item in items[start : start + batch_size]])
            outputs.append(self.model(batch.to(self.device)).float().cpu().numpy())
        vectors = np.concatenate(outputs, axis=0) if outputs else np.empty((0, 0), np.float32)
        return vectors[0] if single else vectors

    def similarity(self, image_a: Image, image_b: Image) -> float:
        """Cosine similarity between the embeddings of two renderings."""
        vec_a, vec_b = self.embed([image_a, image_b])
        return cosine_similarity(vec_a, vec_b)

    def score(
        self,
        original: Image,
        anonymized: Image,
        mu_gen: float = MU_GEN,
        mu_imp: float = MU_IMP,
    ) -> ScoreResult:
        """Cosine similarity and AnonScore for an original/anonymized pair."""
        s = self.similarity(original, anonymized)
        return ScoreResult(similarity=s, anon_score=anon_score(s, mu_gen, mu_imp))
