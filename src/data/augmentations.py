"""
Potoki augmentacji i preprocessingu obrazów dermatologicznych w bibliotece Albumentations.

Moduł implementuje dwa niezależne potoki zgodne z zaleceniami badawczymi:
1. Potok klasyfikacyjny (`get_classification_transforms`):
   - dla treningu: PadIfNeeded, HorizontalFlip, VerticalFlip, Rotate (bez szkodliwych
     sztucznych włosów i odblasków),
   - dla walidacji/testu: wyłącznie deterministyczny PadIfNeeded.
2. Potok preprocessingowy pod segmentację U-Net (`get_unet_preprocessing_transforms`):
   - redukcja szumu (GaussianBlur) oraz wyrównanie kontrastu granic zmiany (CLAHE).
"""

import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from typing import Optional, Sequence, Tuple, Union
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.data.dataset import IMG_SIZE, NORM_MEAN, NORM_STD


def get_classification_transforms(
    split: str = "train",
    img_size: int = IMG_SIZE,
    mean: Sequence[float] = NORM_MEAN,
    std: Sequence[float] = NORM_STD,
    normalize: bool = True,
    to_tensor: bool = True,
) -> A.Compose:
    """
    Tworzy potok transformacji Albumentations dla klasyfikacji zmian skórnych.

    Usunięto szkodliwe augmentacje generujące sztuczne włosy lub odblaski.
    Dla zbioru treningowego stosowane są bezpieczne transformacje geometryczne
    (odbicia, rotacje) oraz wyrównanie wymiarów przez dopełnienie (`PadIfNeeded`).
    Dla walidacji i testu stosowany jest wyłącznie deterministyczny `PadIfNeeded`.

    Args:
        split (str): Nazwa podzbioru: `"train"`, `"val"` lub `"test"`.
        img_size (int): Minimalna wysokość i szerokość obrazu po `PadIfNeeded`.
        mean (Sequence[float]): Średnie kanałów RGB do normalizacji (domyślnie ImageNet).
        std (Sequence[float]): Odchylenia standardowe kanałów RGB do normalizacji.
        normalize (bool): Czy dodać warstwę `A.Normalize` (domyślnie True).
        to_tensor (bool): Czy dodać konwersję `ToTensorV2()` (domyślnie True).

    Returns:
        A.Compose: Skonfigurowany potok transformacji Albumentations.

    Raises:
        ValueError: Jeśli `split` nie należy do `{"train", "val", "test"}`.
    """
    split_lower = split.lower()
    if split_lower not in {"train", "val", "test"}:
        raise ValueError(
            f"Nieobsługiwany split='{split}'. Dozwolone wartości: 'train', 'val', 'test'."
        )

    transforms_list = [
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(
            min_height=img_size,
            min_width=img_size,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
        ),
    ]

    if split_lower == "train":
        transforms_list.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(
                limit=90,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.5,
            ),
        ])

    if normalize:
        transforms_list.append(A.Normalize(mean=tuple(mean), std=tuple(std)))

    if to_tensor:
        transforms_list.append(ToTensorV2())

    return A.Compose(transforms_list)


def get_unet_preprocessing_transforms(
    img_size: Optional[int] = IMG_SIZE,
    blur_limit: Tuple[int, int] = (3, 3),
    clip_limit: Union[float, Tuple[float, float]] = (2.0, 2.0),
    tile_grid_size: Tuple[int, int] = (8, 8),
    mean: Sequence[float] = NORM_MEAN,
    std: Sequence[float] = NORM_STD,
    normalize: bool = True,
    to_tensor: bool = True,
) -> A.Compose:
    """
    Tworzy deterministyczny potok preprocessingu pod segmentację U-Net.

    Łączy filtrację Gaussa (`A.GaussianBlur`) w celu redukcji drobnego szumu skóry
    z adaptacyjnym wyrównaniem histogramu (`A.CLAHE`), które uwydatnia granice zmiany
    skórnej względem otaczającej tkanki.

    Args:
        img_size (int, optional): Minimalny wymiar po `PadIfNeeded`. Jeśli None, pomija padding.
        blur_limit (Tuple[int, int]): Rozmiar jądra rozmycia Gaussa (domyślnie `(3, 3)`).
        clip_limit (float lub Tuple[float, float]): Próg obcinania kontrastu w algorytmie CLAHE.
            Podanie pojedynczej liczby jest zamieniane na `(clip_limit, clip_limit)` dla
            zapewnienia deterministyczności preprocessingu (domyślnie `(2.0, 2.0)`).
        tile_grid_size (Tuple[int, int]): Rozmiar siatki kafelków CLAHE (domyślnie `(8, 8)`).
        mean (Sequence[float]): Średnie kanałów RGB do normalizacji.
        std (Sequence[float]): Odchylenia standardowe kanałów RGB do normalizacji.
        normalize (bool): Czy dodać warstwę `A.Normalize` (domyślnie True).
        to_tensor (bool): Czy dodać konwersję `ToTensorV2()` (domyślnie True).

    Returns:
        A.Compose: Skonfigurowany potok preprocessingu U-Net.
    """
    resolved_clip_limit = (
        (float(clip_limit), float(clip_limit))
        if isinstance(clip_limit, (int, float))
        else clip_limit
    )

    transforms_list = [
        A.GaussianBlur(blur_limit=blur_limit, sigma_limit=(0.8, 0.8), p=1.0),
        A.CLAHE(clip_limit=resolved_clip_limit, tile_grid_size=tile_grid_size, p=1.0),
    ]

    if img_size is not None:
        transforms_list.extend(
            [
                A.LongestMaxSize(max_size=img_size),
                A.PadIfNeeded(
                    min_height=img_size,
                    min_width=img_size,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0,
                ),
            ]
        )

    if normalize:
        transforms_list.append(A.Normalize(mean=tuple(mean), std=tuple(std)))

    if to_tensor:
        transforms_list.append(ToTensorV2())

    return A.Compose(transforms_list)
