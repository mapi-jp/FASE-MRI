"""Embedding network and weight loading."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import timm
import torch
import torch.nn as nn

BACKBONE = "tf_efficientnetv2_s.in1k"
EMBEDDING_DIM = 1024

# Hugging Face repository that hosts the released weights.
HF_REPO_ID: Optional[str] = "mapi-jp/FASE-MRI"
HF_FILENAME = "model.safetensors"

ENV_WEIGHTS = "FASE_MRI_WEIGHTS"
ENV_HF_REPO = "FASE_MRI_HF_REPO"


class FaseEncoder(nn.Module):
    """EfficientNetV2-S backbone followed by a linear projection to 1024-d."""

    def __init__(self, backbone: str = BACKBONE, embedding_dim: int = EMBEDDING_DIM):
        super().__init__()
        # Attribute names ("model", "linear") match the released state dict.
        self.model = timm.create_model(backbone, pretrained=False, num_classes=0)
        self.linear = nn.Linear(self.model.num_features, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.model(x))


def resolve_weights(weights: Union[str, Path, None] = None) -> Path:
    """Locate the weight file.

    Order of precedence: the ``weights`` argument, the ``FASE_MRI_WEIGHTS``
    environment variable, then a download from the Hugging Face Hub.
    """
    local = weights or os.environ.get(ENV_WEIGHTS)
    if local:
        path = Path(local).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Weight file not found: {path}")
        return path

    repo_id = os.environ.get(ENV_HF_REPO) or HF_REPO_ID
    if not repo_id:
        raise RuntimeError(
            "No weights specified. Pass a weight file (--weights / weights=...) "
            f"or set the {ENV_WEIGHTS} environment variable."
        )
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    try:
        return Path(hf_hub_download(repo_id=repo_id, filename=HF_FILENAME))
    except GatedRepoError as exc:
        raise RuntimeError(
            f"The weights at https://huggingface.co/{repo_id} require an access "
            "request. Open that page while logged in to Hugging Face, accept the "
            "terms, then run `hf auth login` on this machine and try again."
        ) from exc


def _load_state_dict(path: Path) -> dict:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))

    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def load_model(
    weights: Union[str, Path, None] = None,
    device: Union[str, torch.device] = "cpu",
) -> FaseEncoder:
    """Build the encoder, load the weights and switch to eval mode."""
    model = FaseEncoder()
    model.load_state_dict(_load_state_dict(resolve_weights(weights)), strict=True)
    return model.eval().to(device)
