import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import (
    ISICDataset,
    normalize_rgb_by_brightness,
    get_pad_to_16_transforms,
    pad_batch_to_16_collate_fn,
    get_train_transforms,
    get_val_transforms,
    denormalize,
    get_fold_data,
    IMG_SIZE,
    UNET_IMG_SIZE,
    PAD_DIVISOR,
    NORM_MEAN,
    NORM_STD,
)


def test_isic_dataset_and_dataloader_shapes(mock_dataset_dir):
    img_dir, df = mock_dataset_dir
    transform = get_val_transforms(img_size=IMG_SIZE)

    dataset = ISICDataset(dataframe=df, root_dir=str(img_dir), transform=transform)
    assert len(dataset) == len(df)

    img, label = dataset[0]
    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, IMG_SIZE, IMG_SIZE)
    assert isinstance(label, int)
    assert label == df.iloc[0]['target']

    batch_size = 4
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    batch_images, batch_labels = next(iter(loader))

    assert batch_images.shape == (batch_size, 3, IMG_SIZE, IMG_SIZE)
    assert batch_labels.shape == (batch_size,)
    assert batch_labels.dtype == torch.int64


def test_train_transforms_shape(mock_dataset_dir):
    img_dir, df = mock_dataset_dir
    transform = get_train_transforms(img_size=IMG_SIZE)

    dataset = ISICDataset(dataframe=df, root_dir=str(img_dir), transform=transform)
    img, _ = dataset[0]

    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, IMG_SIZE, IMG_SIZE)


def test_denormalize_math():
    mean = [0.5, 0.5, 0.5]
    std = [0.5, 0.5, 0.5]
    # Stwórz tensor znormalizowany: (orig - mean) / std = (1.0 - 0.5) / 0.5 = 1.0
    normalized = torch.ones(3, 10, 10)
    denorm = denormalize(normalized, mean=mean, std=std)

    # Oczekiwany wynik: 1.0 * 0.5 + 0.5 = 1.0
    expected = torch.ones(3, 10, 10)
    assert torch.allclose(denorm, expected, atol=1e-6)

    # Inny test: tensor zerowy -> 0.0 * 0.5 + 0.5 = 0.5
    zero_tensor = torch.zeros(3, 10, 10)
    denorm_zero = denormalize(zero_tensor, mean=mean, std=std)
    assert torch.allclose(denorm_zero, torch.full((3, 10, 10), 0.5), atol=1e-6)


def test_get_fold_data_split(mock_dataset_dir):
    img_dir, df = mock_dataset_dir
    fold_idx = 1
    batch_size = 2

    train_loader, val_loader, train_df = get_fold_data(
        df=df,
        fold_idx=fold_idx,
        processed_dir=str(img_dir),
        batch_size=batch_size,
        num_workers=0
    )

    # Walidacja powinna zawierać tylko próbki z nr_podzbioru == fold_idx
    val_indices = df[df['nr_podzbioru'] == fold_idx]
    assert len(val_loader.dataset) == len(val_indices)

    # Trening powinien zawierać tylko próbki z nr_podzbioru != fold_idx
    train_indices = df[df['nr_podzbioru'] != fold_idx]
    assert len(train_df) == len(train_indices)
    assert len(train_loader.dataset) == len(train_indices)
    assert fold_idx not in train_df['nr_podzbioru'].values


def test_normalize_rgb_by_brightness_equalizes_and_handles_black():
    """
    Sprawdza wyrównywanie oświetlenia RGB przez średnią jasność zdjęcia:
    - ciemne i jasne zdjęcia o tej samej chromatyczności zostają wyrównane do wspólnej jasności,
    - proporcje kanałów R:G:B zostają zachowane,
    - całkowicie czarny obraz (same zera) nie produkuje NaN ani Inf.
    """
    dark_img = np.full((32, 32, 3), [40, 30, 20], dtype=np.uint8)
    bright_img = np.full((32, 32, 3), [120, 90, 60], dtype=np.uint8)

    norm_dark = normalize_rgb_by_brightness(dark_img, target_brightness=120.0)
    norm_bright = normalize_rgb_by_brightness(bright_img, target_brightness=120.0)

    assert norm_dark.dtype == np.uint8
    assert norm_bright.dtype == np.uint8
    assert np.allclose(norm_dark.mean(), 120.0, atol=2.0)
    assert np.allclose(norm_bright.mean(), 120.0, atol=2.0)
    # Te same proporcje R:G:B -> identyczny znormalizowany wynik
    assert np.allclose(norm_dark.astype(float), norm_bright.astype(float), atol=1.0)

    black_img = np.zeros((16, 16, 3), dtype=np.uint8)
    norm_black = normalize_rgb_by_brightness(black_img)
    assert norm_black.shape == (16, 16, 3)
    assert not np.isnan(norm_black).any()
    assert int(norm_black.sum()) == 0


@pytest.mark.parametrize("shape", [(137, 137), (180, 250), (310, 195), (95, 143), (400, 300)])
def test_get_pad_to_16_transforms_divisibility_and_no_stretch(shape):
    """
    Weryfikuje bezpieczny Resize po najdłuższym boku + czarny padding do wielokrotności 16
    zarówno w trybie stałego kwadratu (max_size=300 -> 304x304), jak i minimalnym (pad_to_square=False).
    """
    h, w = shape
    img = np.full((h, w, 3), 200, dtype=np.uint8)

    tf_sq = get_pad_to_16_transforms(max_size=300, pad_divisor=16, pad_to_square=True)
    out_sq = tf_sq(image=img)["image"]
    assert out_sq.shape == (3, 304, 304)
    assert out_sq.shape[1] % 16 == 0 and out_sq.shape[2] % 16 == 0
    assert not torch.isnan(out_sq).any()

    # Dla niekwadratowego obrazu w trybie bez normalizacji sprawdzamy obecność czarnych ramek (0)
    if h != w:
        tf_vis = get_pad_to_16_transforms(
            max_size=256, pad_divisor=16, pad_to_square=True, normalize=False, to_tensor=False
        )
        padded_vis = tf_vis(image=img)["image"]
        assert padded_vis.shape == (256, 256, 3)
        # Krótszy bok musi mieć czarne ramki na krawędzi (brak rozciągania obrazu)
        assert int(padded_vis.min()) == 0

    tf_dyn = get_pad_to_16_transforms(max_size=256, pad_divisor=16, pad_to_square=False)
    out_dyn = tf_dyn(image=img)["image"]
    assert out_dyn.shape[1] % 16 == 0 and out_dyn.shape[2] % 16 == 0
    assert not torch.isnan(out_dyn).any()


def test_isic_dataset_multimodal_clinical_and_masks(tmp_path):
    """
    Weryfikuje ISICDataset w trybie Issue #15:
    - opcjonalne maski segmentacyjne z `masks_dir`,
    - zwracanie tensora obrazu, (opcjonalnie) maski, tensora metadanych klinicznych i etykiety,
    - wymiary podzielne przez 16 i brak NaNów (nawet przy brakach w metadanych).
    """
    img_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()

    shapes = [(137, 137), (180, 250), (310, 195), (95, 143)]
    rows = []
    rng = np.random.default_rng(7)
    for i, (h, w) in enumerate(shapes):
        isic_id = f"ISIC_{i:06d}"
        Image.fromarray(rng.integers(20, 230, size=(h, w, 3), dtype=np.uint8)).save(img_dir / f"{isic_id}.jpg")
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 255
        Image.fromarray(mask).save(mask_dir / f"{isic_id}.png")
        rows.append({
            "isic_id": isic_id,
            "age_approx": np.nan if i == 2 else float(40 + i * 10),
            "age_is_missing": 1 if i == 2 else 0,
            "sex": "male" if i % 2 == 0 else "female",
            "sex_is_missing": 0,
            "target": i % 3,
        })

    df = pd.DataFrame(rows)
    tf = get_pad_to_16_transforms(max_size=UNET_IMG_SIZE, pad_divisor=PAD_DIVISOR, pad_to_square=True)

    # 1. Bez masek: (image, clinical, label)
    ds_no_mask = ISICDataset(dataframe=df, root_dir=img_dir, transform=tf)
    loader_no_mask = DataLoader(ds_no_mask, batch_size=4, shuffle=False)
    imgs, clin, lbls = next(iter(loader_no_mask))

    assert imgs.shape == (4, 3, UNET_IMG_SIZE, UNET_IMG_SIZE)
    assert imgs.shape[2] % 16 == 0 and imgs.shape[3] % 16 == 0
    assert clin.shape == (4, 4)
    assert clin.dtype == torch.float32
    assert lbls.shape == (4,)
    assert not torch.isnan(imgs).any()
    assert not torch.isnan(clin).any()

    # 2. Z maskami: (image, mask, clinical, label)
    ds_with_mask = ISICDataset(dataframe=df, root_dir=img_dir, masks_dir=mask_dir, transform=tf)
    loader_with_mask = DataLoader(ds_with_mask, batch_size=4, shuffle=False)
    imgs_m, masks_m, clin_m, lbls_m = next(iter(loader_with_mask))

    assert imgs_m.shape == (4, 3, UNET_IMG_SIZE, UNET_IMG_SIZE)
    assert masks_m.shape == (4, 1, UNET_IMG_SIZE, UNET_IMG_SIZE)
    assert masks_m.shape[2] % 16 == 0 and masks_m.shape[3] % 16 == 0
    assert float(masks_m.min()) >= 0.0 and float(masks_m.max()) <= 1.0
    assert not torch.isnan(masks_m).any()
    assert clin_m.shape == (4, 4)
    assert lbls_m.shape == (4,)

    # 3. Zmienne proporcje (pad_to_square=False) + pad_batch_to_16_collate_fn
    tf_dyn = get_pad_to_16_transforms(max_size=256, pad_divisor=16, pad_to_square=False)
    ds_dyn = ISICDataset(dataframe=df, root_dir=img_dir, masks_dir=mask_dir, transform=tf_dyn)
    loader_dyn = DataLoader(ds_dyn, batch_size=4, shuffle=False, collate_fn=pad_batch_to_16_collate_fn)
    d_imgs, d_masks, d_clin, d_lbls = next(iter(loader_dyn))

    assert d_imgs.shape[0] == 4 and d_imgs.shape[1] == 3
    assert d_imgs.shape[2] % 16 == 0 and d_imgs.shape[3] % 16 == 0
    assert d_masks.shape[2:] == d_imgs.shape[2:]
    assert not torch.isnan(d_imgs).any()
    assert not torch.isnan(d_masks).any()


def test_isic_dataset_apply_mask_blacks_pixels_outside_lesion(tmp_path):
    images_dir = tmp_path / "images"
    masks_dir = tmp_path / "masks"
    images_dir.mkdir()
    masks_dir.mkdir()
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[:, :32] = 255
    Image.fromarray(image).save(images_dir / "ISIC_MASKED.jpg")
    Image.fromarray(mask).save(masks_dir / "ISIC_MASKED.png")
    dataframe = pd.DataFrame([{"isic_id": "ISIC_MASKED", "target": 0}])

    dataset = ISICDataset(
        dataframe=dataframe,
        root_dir=images_dir,
        transform=get_pad_to_16_transforms(
            max_size=64,
            normalize=False,
            to_tensor=True,
        ),
        masks_dir=masks_dir,
        apply_mask=True,
        normalize_illumination=False,
    )
    masked_image, returned_mask, _, _ = dataset[0]

    assert torch.all(masked_image[:, :, 32:] == 0)
    assert torch.all(masked_image[:, :, :32] > 0)
    assert returned_mask[:, :, :32].min() == 1
    assert returned_mask[:, :, 32:].max() == 0

    with pytest.raises(ValueError, match="wymaga podania"):
        ISICDataset(
            dataframe=dataframe,
            root_dir=images_dir,
            apply_mask=True,
        )


def test_get_fold_data_with_new_splits_schema_and_masks(tmp_path):
    """
    Sprawdza get_fold_data() dla nowego schematu z splits_metadata.csv (split/fold)
    wraz z maskami – domyślnie powinno używać bezpiecznego paddingu do 16 (Albumentations).
    """
    img_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()

    rng = np.random.default_rng(11)
    rows = []
    for i in range(6):
        isic_id = f"ISIC_S_{i:04d}"
        h, w = (140, 190) if i % 2 == 0 else (210, 150)
        Image.fromarray(rng.integers(20, 220, size=(h, w, 3), dtype=np.uint8)).save(img_dir / f"{isic_id}.jpg")
        Image.fromarray(np.full((h, w), 255, dtype=np.uint8)).save(mask_dir / f"{isic_id}.png")
        rows.append({
            "isic_id": isic_id,
            "age_approx": 55.0,
            "age_is_missing": 0,
            "sex": "female",
            "sex_is_missing": 0,
            "target": i % 2,
            "split": "test" if i == 5 else "train_val",
            "fold": -1 if i == 5 else (i % 2),
        })

    df = pd.DataFrame(rows)
    train_loader, val_loader, train_df = get_fold_data(
        df=df,
        fold_idx=0,
        processed_dir=str(img_dir),
        batch_size=2,
        num_workers=0,
        masks_dir=str(mask_dir),
    )

    assert "test" not in train_df["split"].values
    imgs, masks, clin, lbls = next(iter(val_loader))
    assert imgs.shape[2] % 16 == 0 and imgs.shape[3] % 16 == 0
    assert masks.shape[2:] == imgs.shape[2:]
    assert not torch.isnan(imgs).any() and not torch.isnan(masks).any() and not torch.isnan(clin).any()


def test_cli_python_m_src_data_dataset_dod():
    """
    Weryfikacja DoD dla Issue #15:
    `python -m src.data.dataset` kończy się kodem 0 i drukuje kształt batcha
    podzielny przez 16 oraz potwierdzenie braku NaNów.
    """
    result = subprocess.run(
        [sys.executable, "-m", "src.data.dataset"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Błąd python -m src.data.dataset: {result.stderr}"
    assert "H%16=0, W%16=0" in result.stdout
    assert "Brak NaNów: images=True, clinical=True, labels=True" in result.stdout
