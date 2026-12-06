#!/usr/bin/env python3
"""
Skrypt wizualizacyjny porównujący:
- obraz surowy,
- preprocessing U-Net (GaussianBlur + CLAHE),
- potok walidacyjny (PadIfNeeded),
- przykładowe augmentacje treningowe (PadIfNeeded + HorizontalFlip + VerticalFlip + Rotate).

Zapisuje gotową siatkę porównawczą do `figures/augmentation_preview.png`.
"""

import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Umożliwia uruchamianie zarówno jako `python src/data/visualize_augmentations.py`, jak i moduł
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.augmentations import (
    get_classification_transforms,
    get_unet_preprocessing_transforms,
)
from src.data.dataset import IMG_SIZE


def create_synthetic_lesion_image(
    height: int = 180,
    width: int = 220,
    seed: int = 42,
) -> np.ndarray:
    """
    Generuje syntetyczny obraz RGB imitujący wycinek dermatoskopowy zmiany skórnej.
    Używany jako bezpieczny fallback, gdy lokalnie nie pobrano jeszcze surowych obrazów ISIC.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]

    # Tło w odcieniu skóry z delikatnym gradientem oświetlenia
    grad = ((xx / max(width - 1, 1)) - 0.5) * 18.0 + ((yy / max(height - 1, 1)) - 0.5) * 12.0
    skin = np.zeros((height, width, 3), dtype=np.float32)
    skin[:, :, 0] = 212.0 + grad
    skin[:, :, 1] = 166.0 + grad * 0.8
    skin[:, :, 2] = 142.0 + grad * 0.7

    # Asymetryczna zmiana barwnikowa z rozmytymi granicami i strukturą wewnętrzną
    cy, cx = height * 0.48, width * 0.52
    dy = (yy - cy) / (height * 0.24)
    dx = (xx - cx) / (width * 0.20)
    angle = np.arctan2(dy, dx)
    radial_mod = 1.0 + 0.18 * np.sin(3 * angle + 0.4) + 0.12 * np.cos(5 * angle - 0.7)
    dist = np.sqrt(dx**2 + dy**2) / radial_mod

    lesion_mask = np.clip(1.0 - (dist - 0.65) / 0.45, 0.0, 1.0)
    core_mask = np.clip(1.0 - (dist - 0.25) / 0.45, 0.0, 1.0)

    # Przyciemnienie w obszarze zmiany (barwnik brązowo-ciemny)
    skin[:, :, 0] = skin[:, :, 0] * (1.0 - 0.52 * lesion_mask) + 35.0 * core_mask * (-0.4)
    skin[:, :, 1] = skin[:, :, 1] * (1.0 - 0.64 * lesion_mask)
    skin[:, :, 2] = skin[:, :, 2] * (1.0 - 0.68 * lesion_mask)

    # Drobny szum matrycy (aby działanie GaussianBlur + CLAHE było wyraźnie widoczne)
    noise = rng.normal(0.0, 7.5, size=(height, width, 3))
    image = np.clip(skin + noise, 0, 255).astype(np.uint8)
    return image


def _find_sample_raw_image(raw_dir: Path) -> Optional[Path]:
    """Wyszukuje pierwszy dostępny obrazek w `data/raw/` (jeśli został pobrany)."""
    if not raw_dir.exists():
        return None
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        matches = sorted(raw_dir.rglob(ext))
        if matches:
            return matches[0]
    return None


def generate_augmentation_preview(
    image_path: Optional[str | Path] = None,
    output_path: str | Path = PROJECT_ROOT / "figures" / "augmentation_preview.png",
    img_size: int = IMG_SIZE,
    seed: int = 42,
) -> Path:
    """
    Generuje siatkę porównawczą transformacji Albumentations i zapisuje ją jako PNG.

    Porównuje:
    1. Obraz surowy
    2. Preprocessing U-Net (GaussianBlur + CLAHE)
    3. Walidacja / Test (PadIfNeeded)
    4-6. Trzy losowe przykłady augmentacji treningowej (PadIfNeeded + Flip + Rotate)

    Args:
        image_path (str lub Path, optional): Ścieżka do obrazu wejściowego. Jeśli None,
            szuka próbki w `data/raw/`, a w razie braku tworzy obraz syntetyczny.
        output_path (str lub Path): Ścieżka docelowa pliku PNG.
        img_size (int): Docelowy wymiar dla `PadIfNeeded`.
        seed (int): Ziarno losowości dla powtarzalności wizualizacji.

    Returns:
        Path: Ścieżka do zapisanego pliku PNG.
    """
    if image_path is not None:
        src_path = Path(image_path)
        raw_image = np.array(Image.open(src_path).convert("RGB"))
        source_label = src_path.name
    else:
        discovered = _find_sample_raw_image(PROJECT_ROOT / "data" / "raw")
        if discovered is not None:
            raw_image = np.array(Image.open(discovered).convert("RGB"))
            source_label = discovered.name
        else:
            raw_image = create_synthetic_lesion_image(seed=seed)
            source_label = "obraz syntetyczny (brak danych lokalnych w data/raw)"

    unet_tf = get_unet_preprocessing_transforms(
        img_size=img_size,
        normalize=False,
        to_tensor=False,
    )
    val_tf = get_classification_transforms(
        split="val",
        img_size=img_size,
        normalize=False,
        to_tensor=False,
    )
    train_tf = get_classification_transforms(
        split="train",
        img_size=img_size,
        normalize=False,
        to_tensor=False,
    )

    unet_img = unet_tf(image=raw_image)["image"]
    val_img = val_tf(image=raw_image)["image"]

    # Generujemy 3 przykłady z potoku treningowego z ustalonymi ziarnami
    train_samples = []
    for offset in range(3):
        train_tf.set_random_seed(seed + offset + 1)
        train_samples.append(train_tf(image=raw_image)["image"])

    panels = [
        (raw_image, f"1. Obraz surowy\n({raw_image.shape[1]}x{raw_image.shape[0]})"),
        (unet_img, f"2. Preprocessing U-Net\n(GaussianBlur + CLAHE + Pad {img_size}x{img_size})"),
        (val_img, f"3. Walidacja / Test\n(tylko PadIfNeeded {img_size}x{img_size})"),
        (train_samples[0], "4. Augmentacja treningowa #1\n(Pad + Flip / Rotate)"),
        (train_samples[1], "5. Augmentacja treningowa #2\n(Pad + Flip / Rotate)"),
        (train_samples[2], "6. Augmentacja treningowa #3\n(Pad + Flip / Rotate)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for ax, (img, title) in zip(axes.flat, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        f"Podgląd potoków Albumentations – źródło: {source_label}",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return out_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generuje siatkę porównawczą transformacji Albumentations (figures/augmentation_preview.png)."
    )
    parser.add_argument(
        "--image-path",
        type=str,
        default=None,
        help="Opcjonalna ścieżka do obrazu wejściowego (domyślnie szuka w data/raw/ lub używa obrazu syntetycznego).",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=str(PROJECT_ROOT / "figures" / "augmentation_preview.png"),
        help="Ścieżka docelowa wygenerowanego pliku PNG.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=IMG_SIZE,
        help=f"Docelowy wymiar obrazu dla PadIfNeeded (domyślnie: {IMG_SIZE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Ziarno losowości dla powtarzalności przykładów treningowych.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    saved = generate_augmentation_preview(
        image_path=args.image_path,
        output_path=args.output_path,
        img_size=args.img_size,
        seed=args.seed,
    )
    print(f"[INFO] Zapisano podgląd augmentacji w: {saved}")


if __name__ == "__main__":
    main()
