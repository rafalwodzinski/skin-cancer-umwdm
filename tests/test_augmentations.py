import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.data.augmentations import (
    get_classification_transforms,
    get_unet_preprocessing_transforms,
)
from src.data.dataset import IMG_SIZE
from src.data.visualize_augmentations import (
    create_synthetic_lesion_image,
    generate_augmentation_preview,
)


def test_classification_train_transforms_structure_and_output():
    """
    Sprawdza, czy potok treningowy zawiera PadIfNeeded, HorizontalFlip, VerticalFlip,
    Rotate oraz ToTensorV2, a także czy nie zawiera szkodliwych artefaktów.
    """
    pipeline = get_classification_transforms(split="train", img_size=IMG_SIZE)
    transform_types = [type(t) for t in pipeline.transforms]

    assert A.PadIfNeeded in transform_types
    assert A.HorizontalFlip in transform_types
    assert A.VerticalFlip in transform_types
    assert A.Rotate in transform_types
    assert ToTensorV2 in transform_types

    # Upewnienie się, że nie ma szkodliwych odblasków / sztucznych okluzji
    forbidden = {A.RandomSunFlare, A.CoarseDropout}
    assert forbidden.isdisjoint(set(transform_types))

    img = create_synthetic_lesion_image(height=150, width=190, seed=7)
    out = pipeline(image=img)["image"]

    assert isinstance(out, torch.Tensor)
    assert out.shape == (3, IMG_SIZE, IMG_SIZE)
    assert out.dtype == torch.float32

    # Weryfikacja skalowania w dół dla obrazów większych niż img_size (bez błędu stack w batchu)
    large_img = create_synthetic_lesion_image(height=450, width=320, seed=9)
    large_out = pipeline(image=large_img)["image"]
    assert large_out.shape == (3, IMG_SIZE, IMG_SIZE)


@pytest.mark.parametrize("split", ["val", "test"])
def test_classification_val_test_transforms_deterministic_dod(split):
    """
    Weryfikacja DoD dla issue #16:
    Potok walidacyjny/testowy stosuje wyłącznie PadIfNeeded (bez losowych augmentacji)
    i uruchomiony dwukrotnie na tym samym zdjęciu daje identyczny tensor.
    """
    pipeline = get_classification_transforms(split=split, img_size=IMG_SIZE)
    transform_types = [type(t) for t in pipeline.transforms]

    assert A.PadIfNeeded in transform_types
    assert A.HorizontalFlip not in transform_types
    assert A.VerticalFlip not in transform_types
    assert A.Rotate not in transform_types
    assert ToTensorV2 in transform_types

    img = create_synthetic_lesion_image(height=180, width=220, seed=123)
    tensor_1 = pipeline(image=img)["image"]
    tensor_2 = pipeline(image=img)["image"]

    assert isinstance(tensor_1, torch.Tensor)
    assert tensor_1.shape == (3, IMG_SIZE, IMG_SIZE)
    assert torch.equal(tensor_1, tensor_2)


def test_classification_transforms_invalid_split_raises():
    with pytest.raises(ValueError):
        get_classification_transforms(split="invalid_split")


def test_unet_preprocessing_transforms_gauss_and_clahe():
    """
    Sprawdza potok preprocessingowy pod U-Net: zawiera GaussianBlur oraz CLAHE,
    jest deterministyczny i modyfikuje obraz względem surowego PadIfNeeded.
    """
    unet_pipeline = get_unet_preprocessing_transforms(img_size=IMG_SIZE)
    transform_types = [type(t) for t in unet_pipeline.transforms]

    assert A.GaussianBlur in transform_types
    assert A.CLAHE in transform_types
    assert ToTensorV2 in transform_types

    img = create_synthetic_lesion_image(height=180, width=220, seed=42)
    out_1 = unet_pipeline(image=img)["image"]
    out_2 = unet_pipeline(image=img)["image"]

    assert isinstance(out_1, torch.Tensor)
    assert out_1.shape == (3, IMG_SIZE, IMG_SIZE)
    assert out_1.dtype == torch.float32
    assert torch.equal(out_1, out_2)

    # Porównanie z samym PadIfNeeded – Gauss + CLAHE powinno zmienić wartości pikseli
    val_pipeline = get_classification_transforms(split="val", img_size=IMG_SIZE)
    val_out = val_pipeline(image=img)["image"]
    assert not torch.equal(out_1, val_out)


def test_generate_augmentation_preview_creates_valid_png(tmp_path):
    """
    Weryfikacja generowania pliku siatki transformacji (PNG).
    """
    out_file = tmp_path / "augmentation_preview.png"
    saved_path = generate_augmentation_preview(output_path=out_file, img_size=IMG_SIZE, seed=42)

    assert Path(saved_path).exists()
    assert Path(saved_path).stat().st_size > 0

    with Image.open(saved_path) as preview_img:
        assert preview_img.format == "PNG"
        assert preview_img.width > 0 and preview_img.height > 0
