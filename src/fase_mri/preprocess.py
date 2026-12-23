"""Image loading and preprocessing.

The steps here reproduce the validation-time preprocessing used when the
released weights were trained. Changing them changes the embeddings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np
import torch

INPUT_SIZE = 384
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.0

PathLike = Union[str, Path]


def load_image(path: PathLike) -> np.ndarray:
    """Read an image file as an RGB uint8 array of shape (H, W, 3)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop_face(img_rgb: np.ndarray) -> np.ndarray:
    """Crop the rendering to the bounding box of the face.

    The face is assumed to be darker than a light, uniform background. It is
    segmented by Otsu thresholding, cleaned up with morphological closing and
    opening, and the bounding box of the largest connected region is returned.
    """
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) image, got shape {img_rgb.shape}")

    # NOTE: the BGR conversion code is applied to an RGB array on purpose. The
    # released weights were trained with this exact grayscale conversion, and
    # it is kept so that the crop matches the training pipeline.
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No face region was found in the image.")

    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return img_rgb[y : y + h, x : x + w]


def to_tensor(img_rgb: np.ndarray, size: int = INPUT_SIZE) -> torch.Tensor:
    """Resize to ``size`` x ``size``, apply ImageNet normalization, return CHW."""
    resized = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    normalized = (resized.astype(np.float32) - _MEAN) / _STD
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))


def preprocess(image: Union[PathLike, np.ndarray]) -> torch.Tensor:
    """Full pipeline: load (if a path is given), crop the face, make a tensor.

    Arrays must be RGB uint8 with shape (H, W, 3).
    """
    if not isinstance(image, np.ndarray):
        image = load_image(image)
    return to_tensor(crop_face(image))
