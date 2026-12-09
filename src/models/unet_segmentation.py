#!/usr/bin/env python3
"""Trenuje U-Net, generuje maski zmian i porównuje klasyfikację z maskowaniem."""

import argparse
import json
import logging
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import albumentations as A
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.augmentations import get_unet_preprocessing_transforms  # noqa: E402
from src.data.dataset import NORM_MEAN, NORM_STD, UNET_IMG_SIZE  # noqa: E402
from src.utils.device_check import get_device  # noqa: E402
from src.utils.metrics import compute_medical_metrics  # noqa: E402

LOGGER = logging.getLogger("unet_segmentation")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
DEFAULT_MASKS_DIR = PROJECT_ROOT / "unet_masks"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "unet_segmentation"
DEFAULT_EXAMPLES_PATH = PROJECT_ROOT / "figures" / "unet_segmentation_examples.png"
DEFAULT_COMPARISON_PATH = PROJECT_ROOT / "reports" / "unet_cv_comparison.csv"


def _set_seed(seed: int) -> None:
    """Ustawia ziarna generatorów losowych dla powtarzalnych eksperymentów."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _read_rgb(path: Path) -> np.ndarray:
    """Wczytuje obraz z dysku i zwraca go w formacie RGB."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _resolve_metadata_image(row: pd.Series, images_dir: Path) -> Path:
    """Znajduje plik obrazu wskazany przez wiersz metadanych ISIC."""
    if "nazwa_pliku" in row.index and pd.notna(row["nazwa_pliku"]):
        image_name = str(row["nazwa_pliku"])
        direct_path = images_dir / image_name
        if direct_path.is_file():
            return direct_path
        stem = Path(image_name).stem
    elif "isic_id" in row.index and pd.notna(row["isic_id"]):
        stem = str(row["isic_id"])
    else:
        raise ValueError("Metadane muszą zawierać `isic_id` lub `nazwa_pliku`.")

    for extension in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Nie znaleziono obrazu '{stem}' w katalogu '{images_dir}'.")


def _find_mask_path(image_path: Path, masks_dir: Path) -> Path:
    """Wyszukuje maskę referencyjną zgodną nazwą z obrazem."""
    stem = image_path.stem
    candidates = [
        masks_dir / f"{stem}.png",
        masks_dir / f"{stem}_segmentation.png",
        masks_dir / f"{stem}_mask.png",
        masks_dir / f"{stem}.jpg",
        masks_dir / f"{stem}_segmentation.jpg",
        masks_dir / f"{stem}_mask.jpg",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Brak maski dla obrazu '{image_path.name}' w katalogu '{masks_dir}'."
    )


def _photometric_preprocessing() -> A.Compose:
    """Tworzy deterministyczny preprocessing Gauss + CLAHE z Issue #16."""
    return get_unet_preprocessing_transforms(
        img_size=None,
        normalize=False,
        to_tensor=False,
    )


def _resize_and_pad(
    image: np.ndarray,
    mask: Optional[np.ndarray],
    img_size: int,
) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[int, int, int, int]]:
    """Skaluje obraz i maskę bez zmiany proporcji, a następnie centruje je w kwadracie."""
    if img_size < 1:
        raise ValueError("Rozmiar wejścia U-Net musi być dodatni.")
    height, width = image.shape[:2]
    scale = min(img_size / height, img_size / width)
    resized_height = max(1, min(img_size, int(round(height * scale))))
    resized_width = max(1, min(img_size, int(round(width * scale))))
    resized_image = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )

    top = (img_size - resized_height) // 2
    left = (img_size - resized_width) // 2
    padded_image = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    padded_image[top : top + resized_height, left : left + resized_width] = resized_image

    padded_mask: Optional[np.ndarray] = None
    if mask is not None:
        resized_mask = cv2.resize(
            mask.astype(np.uint8),
            (resized_width, resized_height),
            interpolation=cv2.INTER_NEAREST,
        )
        padded_mask = np.zeros((img_size, img_size), dtype=np.uint8)
        padded_mask[top : top + resized_height, left : left + resized_width] = resized_mask

    geometry = (top, left, resized_height, resized_width)
    return padded_image, padded_mask, geometry


def _image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Normalizuje obraz wartościami ImageNet i konwertuje go na tensor CHW."""
    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0
    mean = torch.tensor(NORM_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(NORM_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


class SegmentationDataset(Dataset):
    """Dostarcza obrazy ISIC sparowane z binarnymi maskami do treningu U-Net."""

    def __init__(
        self,
        records: Sequence[Tuple[Path, Path]],
        img_size: int = UNET_IMG_SIZE,
        training: bool = False,
    ):
        self.records = list(records)
        self.img_size = int(img_size)
        self.training = bool(training)
        self.photometric = _photometric_preprocessing()
        self.spatial_augmentation = (
            A.Compose(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.Rotate(
                        limit=90,
                        border_mode=cv2.BORDER_CONSTANT,
                        fill=0,
                        fill_mask=0,
                        p=0.5,
                    ),
                ]
            )
            if self.training
            else None
        )

    def __len__(self) -> int:
        """Zwraca liczbę par obraz–maska."""
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Wczytuje, wspólnie augmentuje i przygotowuje obraz oraz jego maskę."""
        image_path, mask_path = self.records[index]
        image = _read_rgb(image_path)
        with Image.open(mask_path) as source_mask:
            mask = np.asarray(source_mask.convert("L"))
        if mask.shape != image.shape[:2]:
            mask = cv2.resize(
                mask,
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        mask = (mask > 127).astype(np.uint8)

        if self.spatial_augmentation is not None:
            augmented = self.spatial_augmentation(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]
        image = self.photometric(image=image)["image"]
        image, mask, _ = _resize_and_pad(image, mask, self.img_size)

        image_tensor = _image_to_tensor(image)
        mask_tensor = torch.from_numpy(mask.copy()).float().unsqueeze(0)
        return image_tensor, mask_tensor


class MaskInferenceDataset(Dataset):
    """Przygotowuje obrazy do inferencji i zachowuje geometrię do odtworzenia maski."""

    def __init__(
        self,
        image_paths: Sequence[Path],
        img_size: int = UNET_IMG_SIZE,
    ):
        self.image_paths = list(image_paths)
        self.img_size = int(img_size)
        self.photometric = _photometric_preprocessing()

    def __len__(self) -> int:
        """Zwraca liczbę obrazów przeznaczonych do segmentacji."""
        return len(self.image_paths)

    def __getitem__(self, index: int):
        """Zwraca tensor obrazu, wymiary oryginału i parametry skalowania/paddingu."""
        image_path = self.image_paths[index]
        image = _read_rgb(image_path)
        original_height, original_width = image.shape[:2]
        image = self.photometric(image=image)["image"]
        image, _, geometry = _resize_and_pad(image, None, self.img_size)
        top, left, resized_height, resized_width = geometry
        return (
            _image_to_tensor(image),
            original_height,
            original_width,
            top,
            left,
            resized_height,
            resized_width,
            image_path.stem,
        )


def find_segmentation_pairs(
    images_dir: Path,
    masks_dir: Path,
) -> List[Tuple[Path, Path]]:
    """Dopasowuje obrazy treningowe do dostępnych masek referencyjnych."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Brak katalogu obrazów segmentacyjnych: {images_dir}")
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Brak katalogu masek referencyjnych: {masks_dir}")

    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"Nie znaleziono obrazów w katalogu: {images_dir}")

    records: List[Tuple[Path, Path]] = []
    missing: List[str] = []
    for image_path in image_paths:
        try:
            mask_path = _find_mask_path(image_path, masks_dir)
        except FileNotFoundError:
            missing.append(image_path.name)
            continue
        records.append((image_path, mask_path))

    if not records:
        raise ValueError(
            f"Nie dopasowano żadnej pary obraz/maska z {images_dir} i {masks_dir}."
        )
    if missing:
        LOGGER.warning(
            "Pominięto %d obrazów bez maski referencyjnej (np. %s).",
            len(missing),
            ", ".join(missing[:5]),
        )
    return records


def _build_unet(encoder_name: str, encoder_weights: Optional[str]):
    """Tworzy jednokanałowy model U-Net z encoderem wskazanym przez użytkownika."""
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "Brak `segmentation-models-pytorch`. Zainstaluj zależności przez "
            "`pip install -r requirements.txt`."
        ) from exc

    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
        activation=None,
    )


def _checkpoint_state_dict(checkpoint: object) -> Dict[str, torch.Tensor]:
    """Wyodrębnia słownik wag z obsługiwanych formatów checkpointu PyTorch."""
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint U-Net musi zawierać słownik wag.")
    for key in ("state_dict", "model_state_dict", "model"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, dict):
            checkpoint = candidate
            break
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint nie zawiera słownika `state_dict`.")

    state_dict = {}
    for key, value in checkpoint.items():
        if isinstance(value, torch.Tensor):
            normalized_key = key.removeprefix("module.")
            state_dict[normalized_key] = value
    if not state_dict:
        raise ValueError("Checkpoint nie zawiera tensorów wag.")
    return state_dict


def load_unet_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
    device: torch.device,
    require_complete: bool = False,
) -> int:
    """Wczytuje zgodne wagi checkpointu i zwraca liczbę dopasowanych tensorów."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono checkpointu U-Net: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    state_dict = _checkpoint_state_dict(checkpoint)
    model_state = model.state_dict()
    compatible = {
        key: value
        for key, value in state_dict.items()
        if key in model_state and model_state[key].shape == value.shape
    }
    if not compatible:
        raise ValueError(
            f"Checkpoint {checkpoint_path} nie zawiera wag zgodnych z architekturą U-Net."
        )
    if require_complete and len(compatible) != len(model_state):
        raise ValueError(
            f"Checkpoint {checkpoint_path} zawiera {len(compatible)}/{len(model_state)} "
            "tensorów modelu; do inferencji wymagany jest kompletny checkpoint U-Net."
        )
    model.load_state_dict(compatible, strict=False)
    LOGGER.info(
        "Załadowano %d/%d zgodnych tensorów z checkpointu %s.",
        len(compatible),
        len(model_state),
        checkpoint_path,
    )
    return len(compatible)


def segmentation_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Oblicza sumę straty BCE i miękkiej straty Dice dla masek binarnych."""
    if logits.shape != targets.shape:
        raise ValueError(
            f"Kształt logitów {tuple(logits.shape)} nie pasuje do masek {tuple(targets.shape)}."
        )
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probabilities = torch.sigmoid(logits)
    spatial_dims = tuple(range(1, probabilities.ndim))
    intersection = (probabilities * targets).sum(dim=spatial_dims)
    denominator = probabilities.sum(dim=spatial_dims) + targets.sum(dim=spatial_dims)
    dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
    return bce + (1.0 - dice).mean()


def _mean_dice(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Wyznacza średni wynik Dice po progowaniu logitów w batchu."""
    predictions = torch.sigmoid(logits) >= 0.5
    targets = targets >= 0.5
    spatial_dims = tuple(range(1, predictions.ndim))
    intersection = (predictions & targets).sum(dim=spatial_dims).float()
    denominator = predictions.sum(dim=spatial_dims) + targets.sum(dim=spatial_dims)
    scores = (2.0 * intersection + 1.0) / (denominator.float() + 1.0)
    return float(scores.mean().item())


def train_unet(
    images_dir: Path,
    masks_dir: Path,
    checkpoint_out: Path,
    device: torch.device,
    encoder_name: str = "resnet34",
    encoder_weights: Optional[str] = "imagenet",
    initial_checkpoint: Optional[Path] = None,
    epochs: int = 10,
    batch_size: int = 16,
    num_workers: int = 2,
    img_size: int = UNET_IMG_SIZE,
    seed: int = 42,
) -> torch.nn.Module:
    """Dostraja U-Net przez zadany czas i zapisuje checkpoint o najlepszym Dice walidacyjnym."""
    if epochs < 1:
        raise ValueError("Liczba epok U-Net musi wynosić co najmniej 1.")
    if img_size % 32 != 0:
        raise ValueError("`img_size` musi być podzielny przez 32 dla stabilnego wyjścia U-Net.")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("Batch size musi być dodatni, a liczba workerów nieujemna.")
    records = find_segmentation_pairs(images_dir, masks_dir)
    if len(records) < 2:
        raise ValueError("Do treningu U-Net potrzeba co najmniej 2 par obraz/maska.")

    _set_seed(seed)
    indices = np.random.default_rng(seed).permutation(len(records))
    val_count = max(1, int(round(len(records) * 0.1)))
    val_count = min(val_count, len(records) - 1)
    val_indices = indices[:val_count].tolist()
    train_indices = indices[val_count:].tolist()

    dataset = SegmentationDataset(records, img_size=img_size)
    train_dataset = SegmentationDataset(
        [records[index] for index in train_indices],
        img_size=img_size,
        training=True,
    )
    val_dataset = Subset(dataset, val_indices)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = _build_unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights if initial_checkpoint is None else None,
    ).to(device)
    if initial_checkpoint is not None:
        load_unet_checkpoint(model, initial_checkpoint, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    use_cuda_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_cuda_amp else None
    best_val_dice = -float("inf")
    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for images, masks in train_loader:
            images = images.to(device, non_blocking=pin_memory)
            masks = masks.to(device, non_blocking=pin_memory)
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast(device_type="cuda"):
                    loss = segmentation_loss(model(images), masks)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = segmentation_loss(model(images), masks)
                loss.backward()
                optimizer.step()
            train_losses.append(float(loss.detach().item()))

        model.eval()
        val_losses = []
        val_dice = []
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=pin_memory)
                masks = masks.to(device, non_blocking=pin_memory)
                if use_cuda_amp:
                    with torch.amp.autocast(device_type="cuda"):
                        logits = model(images)
                else:
                    logits = model(images)
                logits = logits.float()
                val_losses.append(float(segmentation_loss(logits, masks).item()))
                val_dice.append(_mean_dice(logits, masks))

        mean_val_dice = float(np.mean(val_dice))
        LOGGER.info(
            "U-Net epoka %d/%d: train_loss=%.4f val_loss=%.4f val_dice=%.4f",
            epoch + 1,
            epochs,
            float(np.mean(train_losses)),
            float(np.mean(val_losses)),
            mean_val_dice,
        )
        if mean_val_dice > best_val_dice:
            best_val_dice = mean_val_dice
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "val_dice": best_val_dice,
                    "encoder_name": encoder_name,
                    "img_size": img_size,
                },
                checkpoint_out,
            )

    load_unet_checkpoint(model, checkpoint_out, device, require_complete=True)
    return model


def _restore_probability_map(
    probability_map: np.ndarray,
    original_height: int,
    original_width: int,
    geometry: Tuple[int, int, int, int],
) -> np.ndarray:
    """Przycina padding predykcji i skaluje mapę prawdopodobieństwa do rozmiaru oryginału."""
    top, left, resized_height, resized_width = geometry
    content = probability_map[
        top : top + resized_height,
        left : left + resized_width,
    ]
    if content.shape != (resized_height, resized_width):
        raise ValueError("Wycięcie predykcji U-Net nie pasuje do wymiarów obrazu.")
    return cv2.resize(
        content.astype(np.float32),
        (original_width, original_height),
        interpolation=cv2.INTER_LINEAR,
    )


def dilate_binary_mask(
    probability_map: np.ndarray,
    threshold: float = 0.5,
    kernel_size: int = 3,
    iterations: int = 1,
) -> np.ndarray:
    """Progowanie binarnej maski z opcjonalną lekką dylatacją przez OpenCV."""
    if probability_map.ndim != 2:
        raise ValueError("Mapa prawdopodobieństwa maski musi być dwuwymiarowa.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Próg maski musi należeć do zakresu [0, 1].")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Rozmiar jądra dylatacji musi być dodatnią liczbą nieparzystą.")
    if iterations < 0:
        raise ValueError("Liczba iteracji dylatacji nie może być ujemna.")

    binary = (probability_map >= threshold).astype(np.uint8) * 255
    if iterations == 0:
        return binary
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.dilate(binary, kernel, iterations=iterations)


def _resolve_metadata_image_paths(metadata: pd.DataFrame, images_dir: Path) -> List[Path]:
    """Szybkie, wektoryzowane mapowanie kolumn `nazwa_pliku` / `isic_id` na ścieżki obrazów."""
    has_nazwa = "nazwa_pliku" in metadata.columns
    has_isic = "isic_id" in metadata.columns
    if not (has_nazwa or has_isic):
        raise ValueError("Metadane muszą zawierać `isic_id` lub `nazwa_pliku`.")

    nazwa_vals = metadata["nazwa_pliku"].tolist() if has_nazwa else [None] * len(metadata)
    isic_vals = metadata["isic_id"].tolist() if has_isic else [None] * len(metadata)

    # Jednorazowy indeks katalogu (O(N) zamiast 3*N wywołań stat() przy 400k plików)
    files_by_name: Dict[str, Path] = {}
    files_by_stem: Dict[str, Path] = {}
    for entry in images_dir.iterdir():
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
            files_by_name[entry.name] = entry
            files_by_stem.setdefault(entry.stem, entry)

    resolved: List[Path] = []
    for nazwa, isic_id in zip(nazwa_vals, isic_vals):
        stem: Optional[str] = None
        if nazwa is not None and pd.notna(nazwa):
            image_name = str(nazwa)
            if image_name in files_by_name:
                resolved.append(files_by_name[image_name])
                continue
            stem = Path(image_name).stem
        elif isic_id is not None and pd.notna(isic_id):
            stem = str(isic_id)
        else:
            raise ValueError("Metadane muszą zawierać niepusty `isic_id` lub `nazwa_pliku`.")

        if stem in files_by_stem:
            resolved.append(files_by_stem[stem])
        else:
            raise FileNotFoundError(f"Nie znaleziono obrazu '{stem}' w katalogu '{images_dir}'.")
    return resolved


def generate_masks(
    metadata: pd.DataFrame,
    images_dir: Path,
    masks_dir: Path,
    model: torch.nn.Module,
    device: torch.device,
    img_size: int = UNET_IMG_SIZE,
    batch_size: int = 32,
    num_workers: int = 2,
    threshold: float = 0.5,
    dilation_kernel: int = 3,
    dilation_iterations: int = 1,
    overwrite: bool = False,
) -> List[Path]:
    """Generuje i zapisuje zdylatowane maski dla wszystkich obrazów z metadanych (z opcją wznowienia)."""
    if img_size % 32 != 0:
        raise ValueError("`img_size` musi być podzielny przez 32 dla stabilnego wyjścia U-Net.")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("Batch size musi być dodatni, a liczba workerów nieujemna.")
    if metadata.empty:
        raise ValueError("Metadane nie zawierają próbek do segmentacji.")
    if not ({"isic_id", "nazwa_pliku"} & set(metadata.columns)):
        raise ValueError("Metadane muszą zawierać `isic_id` lub `nazwa_pliku`.")

    image_paths = _resolve_metadata_image_paths(metadata, images_dir)
    stems = [path.stem for path in image_paths]
    if len(set(stems)) != len(stems):
        raise ValueError("Metadane zawierają powtarzające się identyfikatory obrazów.")

    masks_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []
    pending_paths: List[Path] = []
    for image_path in image_paths:
        target_mask = masks_dir / f"{image_path.stem}.png"
        if not overwrite and target_mask.is_file() and target_mask.stat().st_size > 0:
            saved_paths.append(target_mask)
        else:
            pending_paths.append(image_path)

    if saved_paths and pending_paths:
        LOGGER.info(
            "Wznowienie generowania masek: pominięto %d gotowych, do wygenerowania %d.",
            len(saved_paths),
            len(pending_paths),
        )
    elif saved_paths and not pending_paths:
        LOGGER.info("Wszystkie %d masek już istnieją w %s — pomijam inferencję.", len(saved_paths), masks_dir)
        return saved_paths

    dataset = MaskInferenceDataset(pending_paths, img_size=img_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    use_cuda_amp = device.type == "cuda"
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="  Generowanie masek U-Net", leave=False):
            (
                images,
                original_heights,
                original_widths,
                tops,
                lefts,
                resized_heights,
                resized_widths,
                batch_stems,
            ) = batch
            images = images.to(device, non_blocking=use_cuda_amp)
            if use_cuda_amp:
                with torch.amp.autocast(device_type="cuda"):
                    logits = model(images)
            else:
                logits = model(images)
            probabilities = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()

            for index, stem in enumerate(batch_stems):
                original_height = int(original_heights[index])
                original_width = int(original_widths[index])
                geometry = (
                    int(tops[index]),
                    int(lefts[index]),
                    int(resized_heights[index]),
                    int(resized_widths[index]),
                )
                restored = _restore_probability_map(
                    probabilities[index],
                    original_height,
                    original_width,
                    geometry,
                )
                mask = dilate_binary_mask(
                    restored,
                    threshold=threshold,
                    kernel_size=dilation_kernel,
                    iterations=dilation_iterations,
                )
                mask_path = masks_dir / f"{stem}.png"
                if not cv2.imwrite(str(mask_path), mask):
                    raise OSError(f"Nie udało się zapisać maski: {mask_path}")
                saved_paths.append(mask_path)

    if len(saved_paths) != len(metadata):
        raise RuntimeError(
            f"Zapisano {len(saved_paths)} masek dla {len(metadata)} rekordów metadanych."
        )
    return saved_paths


def create_segmentation_examples(
    metadata: pd.DataFrame,
    images_dir: Path,
    masks_dir: Path,
    output_path: Path,
    img_size: int = UNET_IMG_SIZE,
    sample_count: int = 4,
    seed: int = 42,
) -> Path:
    """Zapisuje siatkę obrazów: oryginał, Gauss+CLAHE, maska i obraz wymaskowany."""
    if sample_count < 1:
        raise ValueError("Liczba przykładów wizualizacyjnych musi wynosić co najmniej 1.")
    if metadata.empty:
        raise ValueError("Nie można wygenerować siatki dla pustych metadanych.")
    sample = metadata.sample(
        n=min(sample_count, len(metadata)),
        random_state=seed,
    ).reset_index(drop=True)
    preprocessing = _photometric_preprocessing()

    figure, axes = plt.subplots(
        len(sample),
        4,
        figsize=(14, 3.5 * len(sample)),
        squeeze=False,
    )
    column_titles = ["Obraz", "Gauss + CLAHE", "Maska", "Wymaskowany"]
    for row_index, (_, row) in enumerate(sample.iterrows()):
        image_path = _resolve_metadata_image(row, images_dir)
        original = _read_rgb(image_path)
        processed = preprocessing(image=original)["image"]
        mask_path = masks_dir / f"{image_path.stem}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Nie znaleziono wygenerowanej maski: {mask_path}")
        mask = np.asarray(Image.open(mask_path).convert("L")) > 127
        if mask.shape != original.shape[:2]:
            raise ValueError(f"Wymiary maski nie zgadzają się z obrazem: {image_path.name}")

        display_processed, _, _ = _resize_and_pad(processed, None, img_size)
        for col_index, panel in enumerate(
            (original, display_processed, mask.astype(np.uint8) * 255, original * mask[..., None])
        ):
            axes[row_index, col_index].imshow(panel, cmap="gray" if panel.ndim == 2 else None)
            axes[row_index, col_index].axis("off")
            if row_index == 0:
                axes[row_index, col_index].set_title(column_titles[col_index])
        axes[row_index, 0].set_ylabel(image_path.stem, rotation=0, labelpad=55, va="center")

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _read_fold_predictions(prediction_path: Path) -> Dict[str, object]:
    """Wczytuje i sprawdza plik predykcji walidacyjnych jednego foldu."""
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Brak predykcji walidacyjnych: {prediction_path}")
    payload = json.loads(prediction_path.read_text(encoding="utf-8"))
    required = {"y_true", "y_prob", "class_names"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"Plik predykcji {prediction_path} nie zawiera pól {sorted(missing)}.")
    return payload


def _metrics_from_predictions(payload: Dict[str, object]) -> Dict[str, float]:
    """Oblicza metryki medyczne z etykiet i prawdopodobieństw jednego foldu."""
    y_true = np.asarray(payload["y_true"], dtype=np.int64)
    y_prob = np.asarray(payload["y_prob"], dtype=np.float64)
    class_names = [str(name) for name in payload["class_names"]]
    if y_prob.ndim != 2 or y_prob.shape != (len(y_true), len(class_names)):
        raise ValueError("Wymiary `y_prob`, `y_true` i `class_names` są niespójne.")
    metrics = compute_medical_metrics(y_true, y_prob, class_names)
    return {
        metric: float(metrics[metric])
        for metric in (
            "accuracy",
            "f1_macro",
            "mcc",
            "sensitivity_macro",
            "sensitivity_MEL",
            "specificity_macro",
            "roc_auc_ovr",
            "pr_auc_macro",
        )
    }


def _resolve_fold_prediction_path(base_dir: Path, fold: int, filename: str) -> Path:
    """Obsługuje zarówno zagnieżdżony układ `base_dir/fold_{k}/<plik>`, jak i płaski `base_dir/<plik>`."""
    nested = base_dir / f"fold_{fold}" / filename
    if nested.is_file():
        return nested
    flat = base_dir / filename
    if flat.is_file():
        return flat
    return nested


def build_comparison_table(
    baseline_dir: Path,
    masked_dir: Path,
    folds: Sequence[int],
    output_path: Path,
) -> pd.DataFrame:
    """Porównuje baseline i wariant maskowany, zapisując metryki CV i ich różnice."""
    metric_names = (
        "accuracy",
        "f1_macro",
        "mcc",
        "sensitivity_macro",
        "sensitivity_MEL",
        "specificity_macro",
        "roc_auc_ovr",
        "pr_auc_macro",
    )
    rows = []
    for fold in folds:
        filename = f"DenseNet-121_predykcje_fold_{fold}.json"
        baseline = _read_fold_predictions(_resolve_fold_prediction_path(baseline_dir, fold, filename))
        masked = _read_fold_predictions(_resolve_fold_prediction_path(masked_dir, fold, filename))
        if baseline["class_names"] != masked["class_names"]:
            raise ValueError(f"Fold {fold}: klasy baseline i masked nie są zgodne.")
        if baseline["y_true"] != masked["y_true"]:
            raise ValueError(f"Fold {fold}: etykiety baseline i masked nie są zgodne.")

        row: Dict[str, object] = {"fold": fold}
        baseline_metrics = _metrics_from_predictions(baseline)
        masked_metrics = _metrics_from_predictions(masked)
        for metric in metric_names:
            before = baseline_metrics[metric]
            after = masked_metrics[metric]
            row[f"baseline_{metric}"] = before
            row[f"masked_{metric}"] = after
            row[f"delta_{metric}"] = after - before
        rows.append(row)

    if not rows:
        raise ValueError("Nie podano foldów do porównania.")
    fold_frame = pd.DataFrame(rows)
    metric_columns = [column for column in fold_frame.columns if column != "fold"]
    aggregate_rows = []
    for aggregate in ("mean", "std"):
        aggregate_row: Dict[str, object] = {"fold": aggregate}
        for column in metric_columns:
            value = (
                fold_frame[column].mean()
                if aggregate == "mean"
                else (fold_frame[column].std(ddof=1) if len(fold_frame) > 1 else 0.0)
            )
            aggregate_row[column] = float(value)
        aggregate_rows.append(aggregate_row)

    result = pd.concat(
        [fold_frame, pd.DataFrame(aggregate_rows)],
        ignore_index=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def _classifier_command(
    args: argparse.Namespace,
    train_script: Path,
    output_dir: Path,
    fold: int,
    masked: bool,
) -> List[str]:
    """Buduje polecenie `train.py` ze wspólną konfiguracją dla obu wariantów."""
    command = [
        sys.executable,
        str(train_script),
        "--metadata-path",
        str(args.metadata_path),
        "--images-dir",
        str(args.images_dir),
        "--output-dir",
        str(output_dir / f"fold_{fold}"),
        "--fold",
        str(fold),
        "--img-size",
        str(args.img_size),
        "--val-max-majority",
        str(args.val_max_majority),
        "--batch-size",
        str(args.classifier_batch_size),
        "--num-workers",
        str(args.num_workers),
        "--warmup-epochs",
        str(args.warmup_epochs),
        "--finetune-epochs",
        str(args.finetune_epochs),
        "--warmup-lr",
        str(args.warmup_lr),
        "--finetune-lr",
        str(args.finetune_lr),
        "--warmup-patience",
        str(args.warmup_patience),
        "--finetune-patience",
        str(args.finetune_patience),
        "--weight-decay",
        str(args.weight_decay),
        "--weight-strategy",
        args.weight_strategy,
        "--seed",
        str(args.seed),
    ]
    if args.device:
        command.extend(["--device", args.device])
    if args.class_weights_path:
        command.extend(["--class-weights-path", str(args.class_weights_path)])
    if args.label_smoothing is not None:
        command.extend(["--label-smoothing", str(args.label_smoothing)])
    if args.max_majority_ratio is not None:
        command.extend(
            [
                "--max-majority-ratio",
                str(args.max_majority_ratio),
                "--minority-repeat",
                str(args.minority_repeat),
            ]
        )
    if args.no_pretrained:
        command.append("--no-pretrained")
    if masked:
        command.extend(["--masks-dir", str(args.masks_dir), "--apply-mask"])
    return command


def run_classifier_cv(args: argparse.Namespace, folds: Sequence[int]) -> None:
    """Trenuje baseline (lub wykorzystuje istniejący `--baseline-dir`) i wariant maskowany na tych samych foldach."""
    train_script = PROJECT_ROOT / "train.py"
    masked_dir = args.output_dir / "classifier_masked"

    reuse_baseline = args.baseline_dir is not None
    baseline_dir = args.baseline_dir if reuse_baseline else (args.output_dir / "classifier_baseline")
    if reuse_baseline:
        missing = [
            fold
            for fold in folds
            if not _resolve_fold_prediction_path(
                baseline_dir, fold, f"DenseNet-121_predykcje_fold_{fold}.json"
            ).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Wskazano --baseline-dir={baseline_dir}, ale brakuje predykcji DenseNet-121 "
                f"dla foldów: {missing}."
            )
        LOGGER.info("Ponowne wykorzystanie istniejących predykcji baseline z: %s", baseline_dir)

    for fold in folds:
        variants = [(True, masked_dir)] if reuse_baseline else [(False, baseline_dir), (True, masked_dir)]
        for masked, output_dir in variants:
            command = _classifier_command(
                args=args,
                train_script=train_script,
                output_dir=output_dir,
                fold=fold,
                masked=masked,
            )
            LOGGER.info(
                "Uruchamiam klasyfikator %s, fold %d.",
                "po maskowaniu" if masked else "baseline",
                fold,
            )
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    build_comparison_table(
        baseline_dir=baseline_dir,
        masked_dir=masked_dir,
        folds=folds,
        output_path=args.comparison_csv,
    )


def _parse_folds(value: str) -> List[int]:
    """Parsuje listę unikalnych, nieujemnych numerów foldów z argumentu CLI."""
    try:
        folds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Foldy muszą być liczbami całkowitymi.") from exc
    if not folds or len(set(folds)) != len(folds) or any(fold < 0 for fold in folds):
        raise argparse.ArgumentTypeError("Podaj unikalne, nieujemne numery foldów.")
    return folds


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Definiuje i parsuje argumenty wiersza poleceń pipeline'u segmentacji."""
    parser = argparse.ArgumentParser(
        description=(
            "Trenuje U-Net na obrazach z maskami, generuje maski całego zbioru "
            "i porównuje klasyfikację DenseNet przed/po maskowaniu."
        )
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "splits_metadata.csv",
        help="Podziały ISIC; inferencja obejmuje wszystkie rekordy, także split=test.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "ISIC_2024_Training_Input",
        help="Katalog obrazów ISIC klasyfikacyjnego zbioru 2024.",
    )
    parser.add_argument(
        "--segmentation-images-dir",
        type=Path,
        default=None,
        help="Obrazy z referencyjnymi maskami (np. ISIC 2018 Task 1).",
    )
    parser.add_argument(
        "--segmentation-masks-dir",
        type=Path,
        default=None,
        help="Katalog masek referencyjnych, np. ISIC_*_segmentation.png.",
    )
    parser.add_argument(
        "--masks-dir",
        type=Path,
        default=DEFAULT_MASKS_DIR,
        help="Katalog zapisu masek predykowanych dla zbioru klasyfikacyjnego.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Katalog checkpointu U-Net i treningów klasyfikatora.",
    )
    parser.add_argument(
        "--unet-checkpoint",
        type=Path,
        default=None,
        help="Opcjonalny checkpoint U-Net do wznowienia lub dalszego dostrajania.",
    )
    parser.add_argument(
        "--skip-unet-training",
        action="store_true",
        help="Użyj istniejącego --unet-checkpoint bez dalszego treningu.",
    )
    parser.add_argument(
        "--encoder-name",
        type=str,
        default="resnet34",
        help="Nazwa enkodera obsługiwanego przez bibliotekę segmentation_models_pytorch.",
    )
    parser.add_argument(
        "--encoder-weights",
        type=str,
        default="imagenet",
        help="Wstępnie wytrenowane wagi encodera SMP (domyślnie ImageNet; `none` je wyłącza).",
    )
    parser.add_argument(
        "--unet-epochs",
        type=int,
        default=10,
        help="Liczba epok dostrajania U-Net (domyślnie wymagane 10).",
    )
    parser.add_argument(
        "--unet-batch-size",
        type=int,
        default=16,
        help="Wielkość partii w treningu i inferencji U-Net.",
    )
    parser.add_argument(
        "--classifier-batch-size",
        type=int,
        default=64,
        help="Wielkość partii klasyfikatora DenseNet.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Liczba procesów pomocniczych wczytujących dane.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=UNET_IMG_SIZE,
        help="Kwadratowy rozmiar wejścia U-Net i DenseNet; musi być wielokrotnością 32.",
    )
    parser.add_argument(
        "--dilation-kernel",
        type=int,
        default=3,
        help="Nieparzysty rozmiar jądra dylatacji maski w pikselach.",
    )
    parser.add_argument(
        "--dilation-iterations",
        type=int,
        default=1,
        help="Liczba iteracji dylatacji maski.",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.5,
        help="Próg prawdopodobieństwa U-Net używany do binarnego maskowania.",
    )
    parser.add_argument(
        "--folds",
        type=_parse_folds,
        default=_parse_folds("0,1,2,3,4"),
        help="Numery foldów walidacji krzyżowej, np. 0,1,2,3,4.",
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=DEFAULT_COMPARISON_PATH,
        help="Plik CSV z wynikami każdego foldu, średnią i odchyleniem standardowym.",
    )
    parser.add_argument(
        "--examples-path",
        type=Path,
        default=DEFAULT_EXAMPLES_PATH,
        help="Ścieżka do siatki Obraz | Gauss+CLAHE | Maska | Wymaskowany.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Ziarno losowości eksperymentu.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Urządzenie obliczeniowe: cuda, mps lub cpu (domyślnie wykrywane automatycznie).",
    )

    parser.add_argument("--warmup-epochs", type=int, default=3, help="Liczba epok treningu głowicy DenseNet.")
    parser.add_argument("--finetune-epochs", type=int, default=12, help="Liczba epok dostrajania DenseNet.")
    parser.add_argument("--warmup-lr", type=float, default=1e-3, help="Współczynnik uczenia głowicy DenseNet.")
    parser.add_argument("--finetune-lr", type=float, default=3e-5, help="Współczynnik uczenia dostrajania DenseNet.")
    parser.add_argument("--warmup-patience", type=int, default=2, help="Cierpliwość zatrzymania treningu głowicy.")
    parser.add_argument("--finetune-patience", type=int, default=4, help="Cierpliwość zatrzymania dostrajania.")
    parser.add_argument(
        "--val-max-majority",
        type=int,
        default=10000,
        help="Limit próbek klasy dominującej w szybkiej walidacji międzyepokowej (<=0 wyłącza).",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=None,
        help="Opcjonalny katalog z gotowymi predykcjami baseline (np. models/), pomijający ponowny trening baseline.",
    )
    parser.add_argument(
        "--overwrite-masks",
        action="store_true",
        help="Wymusza nadpisanie istniejących masek w --masks-dir zamiast wznawiania.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="Współczynnik regularyzacji L2.")
    parser.add_argument(
        "--weight-strategy",
        choices=["auto", "json", "json_sqrt", "sqrt", "balanced", "none"],
        default="auto",
        help="Strategia ważenia klas DenseNet.",
    )
    parser.add_argument(
        "--class-weights-path",
        type=Path,
        default=None,
        help="Opcjonalna ścieżka do wag klas; domyślnie wykrywane obok pliku metadanych.",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=None,
        help="Wygładzanie etykiet DenseNet; domyślna wartość zależy od schematu danych.",
    )
    parser.add_argument(
        "--max-majority-ratio",
        type=float,
        default=15.0,
        help="Limit stosunku klasy dominującej do klas mniejszościowych; 0 wyłącza sampler.",
    )
    parser.add_argument(
        "--minority-repeat",
        type=int,
        default=2,
        help="Liczba powtórzeń klas mniejszościowych w epoce samplera.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Nie używaj wag ImageNet w klasyfikatorze DenseNet.",
    )
    parser.add_argument(
        "--skip-classifier-cv",
        action="store_true",
        help="Pomiń trening klasyfikatora i zapis tabeli porównawczej CV.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Uruchamia trening/inferencję U-Net, wizualizację oraz porównanie klasyfikacji CV."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    _set_seed(args.seed)
    device = torch.device(args.device) if args.device else get_device()
    for path_attribute in (
        "metadata_path",
        "images_dir",
        "masks_dir",
        "output_dir",
        "comparison_csv",
        "examples_path",
    ):
        setattr(args, path_attribute, getattr(args, path_attribute).resolve())
    for path_attribute in (
        "segmentation_images_dir",
        "segmentation_masks_dir",
        "unet_checkpoint",
        "class_weights_path",
        "baseline_dir",
    ):
        path = getattr(args, path_attribute)
        if path is not None:
            setattr(args, path_attribute, path.resolve())
    LOGGER.info("Urządzenie obliczeniowe: %s", device)

    metadata_path = args.metadata_path
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku metadanych: {metadata_path}")
    if not args.images_dir.is_dir():
        raise FileNotFoundError(f"Nie znaleziono katalogu obrazów: {args.images_dir}")
    metadata = pd.read_csv(metadata_path, low_memory=False)
    if metadata.empty:
        raise ValueError("Plik metadanych nie zawiera rekordów.")
    if not {"target", "split", "fold"}.issubset(metadata.columns):
        raise ValueError(
            "Benchmark CV wymaga kolumn `target`, `split` i `fold` w metadanych."
        )
    available_folds = set(
        metadata.loc[metadata["split"] == "train_val", "fold"].dropna().astype(int).tolist()
    )
    missing_folds = sorted(set(args.folds) - available_folds)
    if missing_folds and not args.skip_classifier_cv:
        raise ValueError(f"W metadanych nie ma żądanych foldów CV: {missing_folds}.")
    if args.img_size < 32 or args.img_size % 32 != 0:
        raise ValueError("--img-size musi być dodatnią wielokrotnością 32.")

    if args.skip_unet_training:
        if args.unet_checkpoint is None:
            raise ValueError("--skip-unet-training wymaga --unet-checkpoint.")
        checkpoint_path = args.unet_checkpoint
        model = _build_unet(
            encoder_name=args.encoder_name,
            encoder_weights=None,
        ).to(device)
        load_unet_checkpoint(model, checkpoint_path, device, require_complete=True)
    else:
        if args.segmentation_images_dir is None or args.segmentation_masks_dir is None:
            raise ValueError(
                "Trening U-Net wymaga --segmentation-images-dir oraz "
                "--segmentation-masks-dir z prawdziwymi maskami referencyjnymi."
            )
        checkpoint_path = args.output_dir / "unet_segmentation.pth"
        encoder_weights = (
            None if args.encoder_weights.casefold() == "none" else args.encoder_weights
        )
        model = train_unet(
            images_dir=args.segmentation_images_dir,
            masks_dir=args.segmentation_masks_dir,
            checkpoint_out=checkpoint_path,
            device=device,
            encoder_name=args.encoder_name,
            encoder_weights=encoder_weights,
            initial_checkpoint=args.unet_checkpoint,
            epochs=args.unet_epochs,
            batch_size=args.unet_batch_size,
            num_workers=args.num_workers,
            img_size=args.img_size,
            seed=args.seed,
        )

    saved_masks = generate_masks(
        metadata=metadata,
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        model=model,
        device=device,
        img_size=args.img_size,
        batch_size=args.unet_batch_size,
        num_workers=args.num_workers,
        threshold=args.mask_threshold,
        dilation_kernel=args.dilation_kernel,
        dilation_iterations=args.dilation_iterations,
        overwrite=args.overwrite_masks,
    )
    LOGGER.info(
        "Wygenerowano %d masek (w tym dla testu) w %s.",
        len(saved_masks),
        args.masks_dir,
    )

    create_segmentation_examples(
        metadata=metadata,
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        output_path=args.examples_path,
        img_size=args.img_size,
        seed=args.seed,
    )
    LOGGER.info("Zapisano siatkę wizualizacyjną: %s", args.examples_path)

    if not args.skip_classifier_cv:
        run_classifier_cv(args, args.folds)
        LOGGER.info("Zapisano porównanie CV: %s", args.comparison_csv)

    LOGGER.info("Checkpoint U-Net: %s", checkpoint_path)


if __name__ == "__main__":
    main()
