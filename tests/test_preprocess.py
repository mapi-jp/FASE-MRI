import numpy as np
import pytest
import torch

from fase_mri.preprocess import INPUT_SIZE, crop_face, preprocess, to_tensor


def _synthetic_rendering() -> np.ndarray:
    """Gray rectangle (the "face") on a white background."""
    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    img[50:250, 120:280] = 150
    return img


def test_crop_face_returns_bounding_box():
    crop = crop_face(_synthetic_rendering())
    assert crop.shape == (200, 160, 3)
    assert (crop == 150).all()


def test_crop_face_without_object_raises():
    blank = np.full((100, 100, 3), 255, dtype=np.uint8)
    with pytest.raises(RuntimeError):
        crop_face(blank)


def test_to_tensor_shape_and_normalization():
    img = np.full((50, 80, 3), 255, dtype=np.uint8)
    tensor = to_tensor(img)
    assert tensor.shape == (3, INPUT_SIZE, INPUT_SIZE)
    assert tensor.dtype == torch.float32
    expected = (1.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    np.testing.assert_allclose(tensor[:, 0, 0].numpy(), expected, rtol=1e-5)


def test_preprocess_accepts_array():
    assert preprocess(_synthetic_rendering()).shape == (3, INPUT_SIZE, INPUT_SIZE)
