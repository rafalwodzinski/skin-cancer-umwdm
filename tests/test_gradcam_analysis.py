import numpy as np
import pytest
import torch

from src.models.gradcam_analysis import denormalize_image, resolve_mel_index, resolve_target_layers


def test_denormalize_image_restores_rgb_range():
    normalized = torch.zeros(1, 3, 2, 2)
    rgb = denormalize_image(normalized)
    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.float32
    assert rgb.min() >= 0.0
    assert rgb.max() <= 1.0


def test_resolve_mel_index_supports_long_name():
    assert resolve_mel_index(["Benign", "Malignant melanocytic proliferations (Melanoma)"]) == 1


def test_resolve_mel_index_prefers_melanoma_over_benign_melanocytic():
    names = ["Benign melanocytic proliferations", "Malignant melanocytic proliferations (Melanoma)"]
    assert resolve_mel_index(names) == 1


def test_resolve_mel_index_rejects_missing_mel():
    with pytest.raises(ValueError, match="MEL/Melanoma"):
        resolve_mel_index(["AK", "BCC", "NV"])
