#!/usr/bin/env python3
"""
Tymczasowe mocki Grad-CAM na potrzeby rozwoju panelu diagnostycznego GUI.

Docelowy moduł XAI wizji komputerowej nie jest jeszcze zmergowany do `main`,
dlatego potok wnioskowania pojedynczej próbki korzysta tymczasowo z lokalnych
funkcji pomocniczych opartych o `pytorch-grad-cam`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn

_DEFAULT_MEAN = (0.485, 0.456, 0.406)
_DEFAULT_STD = (0.229, 0.224, 0.225)


def unnormalize_rgb_tensor(
    tensor: Union[torch.Tensor, np.ndarray],
    mean: Sequence[float] = _DEFAULT_MEAN,
    std: Sequence[float] = _DEFAULT_STD,
) -> np.ndarray:
    """Odwraca normalizację ImageNet tensora CHW/NCHW do tablicy RGB float32 w [0, 1]."""
    arr = tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise ValueError(f"Oczekiwano tensora RGB (3, H, W), otrzymano {arr.shape}.")
    mean_v = np.asarray(mean, dtype=np.float32)[:, None, None]
    std_v = np.asarray(std, dtype=np.float32)[:, None, None]
    rgb = np.transpose(arr * std_v + mean_v, (1, 2, 0))
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def _select_cam_layers(model: nn.Module) -> List[nn.Module]:
    if hasattr(model, "features") and hasattr(model.features, "norm5"):
        return [model.features.norm5]
    if hasattr(model, "bn2"):
        return [model.bn2]
    if hasattr(model, "conv_head"):
        return [model.conv_head]
    raise ValueError("Nie rozpoznano warstwy docelowej Grad-CAM dla podanej architektury CNN.")


def render_gradcam_overlay(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_idx: Optional[int] = None,
    mean: Sequence[float] = _DEFAULT_MEAN,
    std: Sequence[float] = _DEFAULT_STD,
) -> np.ndarray:
    """Generuje nałożoną mapę cieplną Grad-CAM (`uint8`, RGB) dla wybranej klasy."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    model.eval()
    rgb_float = unnormalize_rgb_tensor(input_tensor, mean=mean, std=std)
    targets = None if target_idx is None else [ClassifierOutputTarget(int(target_idx))]
    with GradCAM(model=model, target_layers=_select_cam_layers(model)) as cam_engine:
        grayscale_map = cam_engine(input_tensor=input_tensor, targets=targets)[0]
    overlay = show_cam_on_image(rgb_float, grayscale_map, use_rgb=True)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def hstack_original_and_cam(
    original_rgb: np.ndarray,
    cam_uint8: np.ndarray,
    separator_px: int = 4,
) -> np.ndarray:
    """Zestawia zdenormalizowany obraz wejściowy i mapę Grad-CAM obok siebie."""
    orig_uint8 = np.clip(np.round(original_rgb * 255.0), 0, 255).astype(np.uint8)
    sep = np.full((orig_uint8.shape[0], separator_px, 3), 255, dtype=np.uint8)
    return np.concatenate([orig_uint8, sep, cam_uint8], axis=1)


def load_checkpoint_state(weights_path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    """Wczytuje słownik `state_dict` z pliku `.pth` (obsługuje zagnieżdżone klucze i prefiksy)."""
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    if not isinstance(ckpt, dict):
        raise ValueError("Nieprawidłowy format pliku checkpointu CNN.")
    for prefix in ("module.", "model."):
        if ckpt and all(str(k).startswith(prefix) for k in ckpt):
            ckpt = {str(k)[len(prefix):]: v for k, v in ckpt.items()}
    return ckpt
