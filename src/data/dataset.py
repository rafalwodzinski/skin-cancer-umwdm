import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from pathlib import Path
import tempfile
from typing import Any, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Parametry transformacji obrazów
IMG_SIZE = 300                      # domyślny wymiar dla klasycznego potoku torchvision
UNET_IMG_SIZE = 256                 # wymiar podzielny przez 16 pod U-Net / klasyfikatory
PAD_DIVISOR = 16                    # wymagany dzielnik wymiarów (architektura U-Net)
NORM_MEAN = [0.485, 0.456, 0.406]   # wartości średniej ImageNet do normalizacji
NORM_STD = [0.229, 0.224, 0.225]    # wartości odchyleń ImageNet do normalizacji

DEFAULT_CLINICAL_COLS: Tuple[str, ...] = (
    "age_approx",
    "age_is_missing",
    "sex",
    "sex_is_missing",
)


def normalize_rgb_by_brightness(
    image: np.ndarray,
    target_brightness: float = 128.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Normalizuje kanały RGB obrazu przez średnią jasność zdjęcia, wyrównując
    różnice w oświetleniu dermatoskopu przy jednoczesnym zachowaniu proporcji
    kolorów R:G:B (kluczowych w diagnostyce ABCDE zmian skórnych).

    Operacja powinna być wykonywana PRZED dodaniem czarnych ramek (`PadIfNeeded`),
    aby sztuczne tło (piksele o wartości 0) nie zaniżało średniej jasności.

    Args:
        image (np.ndarray): Obraz RGB o kształcie `(H, W, 3)` (`uint8` lub `float`).
        target_brightness (float): Docelowa średnia jasność po wyrównaniu (domyślnie `128.0`).
        eps (float): Mała stała chroniąca przed dzieleniem przez zero.

    Returns:
        np.ndarray: Obraz RGB `uint8` o wyrównanym oświetleniu, wolny od wartości NaN/Inf.
    """
    img_arr = np.asarray(image, dtype=np.float32)
    if img_arr.size == 0:
        return np.zeros_like(image, dtype=np.uint8)

    img_arr = np.nan_to_num(img_arr, nan=0.0, posinf=255.0, neginf=0.0)
    mean_brightness = float(img_arr.mean())

    if mean_brightness <= eps:
        return np.zeros(img_arr.shape, dtype=np.uint8)

    normalized = (img_arr / (mean_brightness + eps)) * float(target_brightness)
    normalized = np.clip(normalized, 0.0, 255.0)
    return normalized.astype(np.uint8)


def get_pad_to_16_transforms(
    max_size: int = UNET_IMG_SIZE,
    pad_divisor: int = PAD_DIVISOR,
    pad_to_square: bool = True,
    mean: Sequence[float] = NORM_MEAN,
    std: Sequence[float] = NORM_STD,
    normalize: bool = True,
    to_tensor: bool = True,
) -> A.Compose:
    """
    Tworzy bezpieczny potok Albumentations skalujący obraz po najdłuższym boku
    (`LongestMaxSize`) bez deformacji proporcji i dopełniający go czarnymi ramkami
    (`PadIfNeeded`) do wymiarów idealnie podzielnych przez `pad_divisor` (domyślnie 16).

    Args:
        max_size (int): Docelowa długość najdłuższego boku obrazu.
        pad_divisor (int): Dzielnik wysokości i szerokości wymagany m.in. przez U-Net (16).
        pad_to_square (bool): Jeśli True, dopełnia do kwadratu o boku będącym
            najmniejszą wielokrotnością `pad_divisor` >= `max_size` (umożliwia proste
            łączenie obrazów o różnych proporcjach w batch w `DataLoader`).
            Jeśli False, używa minimalnego paddingu (`pad_height_divisor=pad_divisor`,
            `pad_width_divisor=pad_divisor`).
        mean (Sequence[float]): Średnie kanałów RGB do normalizacji.
        std (Sequence[float]): Odchylenia standardowe kanałów RGB do normalizacji.
        normalize (bool): Czy dodać `A.Normalize` (domyślnie True).
        to_tensor (bool): Czy dodać `ToTensorV2()` (domyślnie True).

    Returns:
        A.Compose: Potok transformacji Albumentations (obsługujący jednocześnie `image` i `mask`).
    """
    ops: List[Any] = [A.LongestMaxSize(max_size=max_size)]

    if pad_to_square:
        padded_side = ((max_size + pad_divisor - 1) // pad_divisor) * pad_divisor
        ops.append(
            A.PadIfNeeded(
                min_height=padded_side,
                min_width=padded_side,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
            )
        )
    else:
        ops.append(
            A.PadIfNeeded(
                min_height=None,
                min_width=None,
                pad_height_divisor=pad_divisor,
                pad_width_divisor=pad_divisor,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
            )
        )

    if normalize:
        ops.append(A.Normalize(mean=tuple(mean), std=tuple(std)))

    if to_tensor:
        ops.append(ToTensorV2())

    return A.Compose(ops)


def pad_batch_to_16_collate_fn(batch: Sequence[Tuple[Any, ...]]) -> Tuple[torch.Tensor, ...]:
    """
    Funkcja `collate_fn` dla `DataLoader`, pozwalająca łączyć w jeden batch obrazy
    (i opcjonalne maski) o różnych proporcjach boków (np. przy `pad_to_square=False`).
    Dopełnia każdy tensor w batchu zerami do wspólnego rozmiaru `(H, W)` podzielnego przez 16.
    """
    first = batch[0]
    n_elems = len(first)

    images = [item[0] for item in batch]
    max_h = max(img.shape[-2] for img in images)
    max_w = max(img.shape[-1] for img in images)
    target_h = ((max_h + PAD_DIVISOR - 1) // PAD_DIVISOR) * PAD_DIVISOR
    target_w = ((max_w + PAD_DIVISOR - 1) // PAD_DIVISOR) * PAD_DIVISOR

    def _pad_spatial(t: torch.Tensor) -> torch.Tensor:
        pad_h = target_h - t.shape[-2]
        pad_w = target_w - t.shape[-1]
        if pad_h == 0 and pad_w == 0:
            return t
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        return F.pad(t, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)

    padded_images = torch.stack([_pad_spatial(img) for img in images], dim=0)

    if n_elems == 2:
        labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
        return padded_images, labels
    if n_elems == 3:
        clinical = torch.stack([item[1] for item in batch], dim=0)
        labels = torch.tensor([item[2] for item in batch], dtype=torch.long)
        return padded_images, clinical, labels
    if n_elems == 4:
        masks = torch.stack([_pad_spatial(item[1]) for item in batch], dim=0)
        clinical = torch.stack([item[2] for item in batch], dim=0)
        labels = torch.tensor([item[3] for item in batch], dtype=torch.long)
        return padded_images, masks, clinical, labels

    raise ValueError(f"Nieoczekiwana liczba elementów w próbce batcha: {n_elems}")


def _encode_clinical_value(col_name: str, val: Any) -> float:
    """Konwertuje pojedynczą wartość cechy klinicznej na bezpieczny float (bez NaN)."""
    if pd.isna(val):
        return 0.0
    if isinstance(val, (int, float, np.number, bool, np.bool_)):
        fval = float(val)
        return 0.0 if (np.isnan(fval) or np.isinf(fval)) else fval

    text = str(val).strip().lower()
    if col_name == "sex":
        if text in {"male", "m", "1"}:
            return 1.0
        if text in {"female", "f", "0"}:
            return 0.0
        return 0.5

    try:
        fval = float(text)
        return 0.0 if (np.isnan(fval) or np.isinf(fval)) else fval
    except ValueError:
        return 0.0


class ISICDataset(Dataset):
    """
    Niestandardowy Dataset PyTorch do wczytywania obrazów dermatologicznych ISIC,
    opcjonalnych masek segmentacyjnych oraz cech klinicznych (metadanych).

    Obsługuje dwa tryby pracy:
    1. **Tryb multimodalny / ISIC 2024 (Issue #15)** – aktywowany automatycznie przy
       ramkach z `splits_metadata.csv` (`isic_id` + kolumny kliniczne), podaniu
       `masks_dir`, `clinical_cols` lub `return_metadata=True`:
       - wyrównuje oświetlenie kanałów RGB przez średnią jasność zdjęcia (przed paddingiem),
       - wspiera potoki Albumentations (m.in. `LongestMaxSize` + `PadIfNeeded` do 16),
       - opcjonalnie wczytuje maski segmentacyjne z `masks_dir` (z zsynchronizowaną transformacją),
       - zwraca `(image, clinical_tensor, label)` lub `(image, mask, clinical_tensor, label)`.
    2. **Tryb kompatybilności wstecznej (ISIC 2019 / `train.py`)** – dla klasycznych ramek
       z kolumną `'nazwa_pliku'` bez cech klinicznych i masek zwraca `(image, label)`.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        root_dir: Union[str, Path],
        transform: Optional[Any] = None,
        masks_dir: Optional[Union[str, Path]] = None,
        clinical_cols: Optional[Sequence[str]] = None,
        return_metadata: Optional[bool] = None,
        normalize_illumination: Optional[bool] = None,
        target_brightness: float = 128.0,
        apply_mask: bool = False,
    ):
        """
        Inicjalizuje dataset.

        Args:
            dataframe (pd.DataFrame): Ramka danych zawierająca kolumnę identyfikującą plik
                (`'nazwa_pliku'` lub `'isic_id'`) oraz etykietę (`'target'` lub `'malignant'`).
            root_dir (str lub Path): Katalog główny z obrazami.
            transform (callable, optional): Transformacja Albumentations (`A.Compose`) lub
                Torchvision (`transforms.Compose`). Jeśli None w trybie multimodalnym,
                stosowany jest domyślny `get_pad_to_16_transforms()`.
            masks_dir (str lub Path, optional): Opcjonalny katalog z maskami segmentacyjnymi.
            apply_mask (bool): Jeśli True, zeruje piksele obrazu poza maską przed transformacją.
            clinical_cols (Sequence[str], optional): Lista kolumn metadanych klinicznych
                zwracanych jako tensor float32.
            return_metadata (bool, optional): Czy zwracać tensor metadanych klinicznych.
                Gdy None, tryb jest wykrywany automatycznie na podstawie schematu ramki.
            normalize_illumination (bool, optional): Czy wyrównywać oświetlenie RGB przez
                średnią jasność zdjęcia przed transformacjami. Gdy None, równe `return_metadata`.
            target_brightness (float): Docelowa średnia jasność dla `normalize_rgb_by_brightness`.
        """
        self.df = dataframe.reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.masks_dir = Path(masks_dir) if masks_dir is not None else None
        self.apply_mask = bool(apply_mask)
        if self.apply_mask and self.masks_dir is None:
            raise ValueError("`apply_mask=True` wymaga podania `masks_dir`.")
        self.target_brightness = float(target_brightness)

        has_default_clinical = any(c in self.df.columns for c in DEFAULT_CLINICAL_COLS)
        if return_metadata is None:
            self.return_metadata = bool(
                clinical_cols is not None
                or self.masks_dir is not None
                or ("isic_id" in self.df.columns and has_default_clinical)
            )
        else:
            self.return_metadata = bool(return_metadata)

        if clinical_cols is not None:
            self.clinical_cols = list(clinical_cols)
        elif self.return_metadata:
            self.clinical_cols = [c for c in DEFAULT_CLINICAL_COLS if c in self.df.columns]
        else:
            self.clinical_cols = []

        if normalize_illumination is None:
            self.normalize_illumination = self.return_metadata
        else:
            self.normalize_illumination = bool(normalize_illumination)

        if transform is None and self.return_metadata:
            self.transform = get_pad_to_16_transforms()
        else:
            self.transform = transform

        self._is_albumentations = isinstance(self.transform, (A.BasicTransform, A.BaseCompose))

    def __len__(self) -> int:
        """Zwraca całkowitą liczbę próbek w zbiorze."""
        return len(self.df)

    def _resolve_image_path(self, row: pd.Series) -> Path:
        if "nazwa_pliku" in row.index and pd.notna(row["nazwa_pliku"]):
            return self.root_dir / str(row["nazwa_pliku"])

        if "isic_id" in row.index and pd.notna(row["isic_id"]):
            isic_id = str(row["isic_id"])
            for ext in (".jpg", ".png", ".jpeg"):
                candidate = self.root_dir / f"{isic_id}{ext}"
                if candidate.exists():
                    return candidate
            return self.root_dir / f"{isic_id}.jpg"

        raise KeyError("Ramka danych musi zawierać kolumnę 'nazwa_pliku' lub 'isic_id'.")

    def _resolve_mask_path(self, img_path: Path) -> Path:
        assert self.masks_dir is not None
        stem = img_path.stem
        candidates = [
            self.masks_dir / f"{stem}.png",
            self.masks_dir / f"{stem}_segmentation.png",
            self.masks_dir / f"{stem}_mask.png",
            self.masks_dir / f"{stem}.jpg",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            f"Nie znaleziono maski dla obrazu '{img_path.name}' w katalogu '{self.masks_dir}'."
        )

    def _extract_clinical_tensor(self, row: pd.Series) -> torch.Tensor:
        if not self.clinical_cols:
            return torch.zeros(0, dtype=torch.float32)
        values = [_encode_clinical_value(col, row.get(col, 0.0)) for col in self.clinical_cols]
        tensor = torch.tensor(values, dtype=torch.float32)
        return torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)

    def _extract_label(self, row: pd.Series) -> int:
        if "target" in row.index and pd.notna(row["target"]):
            return int(row["target"])
        if "malignant" in row.index and pd.notna(row["malignant"]):
            return int(row["malignant"])
        raise KeyError("Ramka danych musi zawierać kolumnę 'target' lub 'malignant'.")

    def __getitem__(self, idx) -> Tuple[Any, ...]:
        """
        Pobiera pojedynczą próbkę danych o podanym indeksie.

        Returns:
            - Tryb legacy: `(image, label)`
            - Tryb multimodalny bez masek: `(image, clinical_tensor, label)`
            - Tryb multimodalny z maskami: `(image, mask_tensor, clinical_tensor, label)`
        """
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.df.iloc[idx]
        img_path = self._resolve_image_path(row)
        label = self._extract_label(row)

        pil_image = Image.open(img_path).convert("RGB")
        img_np = np.array(pil_image)

        if self.normalize_illumination:
            img_np = normalize_rgb_by_brightness(
                img_np,
                target_brightness=self.target_brightness,
            )

        mask_np: Optional[np.ndarray] = None
        if self.masks_dir is not None:
            mask_path = self._resolve_mask_path(img_path)
            mask_arr = np.array(Image.open(mask_path).convert("L"))
            mask_np = (mask_arr > 127).astype(np.uint8)
            if mask_np.shape != img_np.shape[:2]:
                raise ValueError(
                    f"Wymiary maski {mask_np.shape} nie pasują do obrazu "
                    f"{img_path.name} o wymiarach {img_np.shape[:2]}."
                )
            if self.apply_mask:
                img_np = img_np * mask_np[:, :, np.newaxis]

        if self.transform is not None:
            if self._is_albumentations:
                if mask_np is not None:
                    augmented = self.transform(image=img_np, mask=mask_np)
                    image_out: Any = augmented["image"]
                    mask_out_raw: Any = augmented["mask"]
                else:
                    augmented = self.transform(image=img_np)
                    image_out = augmented["image"]
                    mask_out_raw = None
            else:
                pil_for_tv = Image.fromarray(img_np)
                image_out = self.transform(pil_for_tv)
                mask_out_raw = mask_np
        else:
            image_out = Image.fromarray(img_np) if not self.return_metadata else (
                torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
            )
            mask_out_raw = mask_np

        if isinstance(image_out, torch.Tensor):
            image_out = torch.nan_to_num(image_out.float(), nan=0.0, posinf=0.0, neginf=0.0)

        if not self.return_metadata and self.masks_dir is None:
            return image_out, label

        clinical_tensor = self._extract_clinical_tensor(row)

        if self.masks_dir is not None:
            if isinstance(mask_out_raw, torch.Tensor):
                mask_tensor = mask_out_raw.float()
            else:
                mask_tensor = torch.from_numpy(np.asarray(mask_out_raw, dtype=np.float32))
            if mask_tensor.ndim == 2:
                mask_tensor = mask_tensor.unsqueeze(0)
            mask_tensor = torch.nan_to_num(mask_tensor, nan=0.0, posinf=1.0, neginf=0.0)
            return image_out, mask_tensor, clinical_tensor, label

        return image_out, clinical_tensor, label


def get_train_transforms(img_size: int = IMG_SIZE, mean=NORM_MEAN, std=NORM_STD) -> transforms.Compose:
    """
    Tworzy pipeline transformacji treningowych z augmentacją danych (Torchvision).

    Args:
        img_size (int): Docelowy rozmiar boku obrazu kwadratowego.
        mean (list): Średnie kanałów RGB dla normalizacji.
        std (list): Odchylenia standardowe kanałów RGB dla normalizacji.

    Returns:
        transforms.Compose: Kompozycja transformacji Torchvision.
    """
    working_size = int(img_size * 1.25)

    return transforms.Compose([
        # losujemy wycinek od 80% do 100% powierzchni oryginalnego obrazu
        transforms.RandomResizedCrop(working_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),

        # losowe odbicia lustrzane pionowo i poziomo
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),

        # delikatna zmiana koloru
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.0),

        # obrót zdjęcia o kąt z przedziału (-15 stopni, 15 stopni)
        transforms.RandomRotation(15),

        # wycinamy środek obrazu w docelowych wymiarach
        transforms.CenterCrop(img_size),

        # przeniesienie na tensor i normalizacja
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])


def get_val_transforms(img_size: int = IMG_SIZE, mean=NORM_MEAN, std=NORM_STD) -> transforms.Compose:
    """
    Tworzy pipeline transformacji walidacyjnych/testowych bez losowej augmentacji (Torchvision).

    Args:
        img_size (int): Docelowy rozmiar boku obrazu kwadratowego.
        mean (list): Średnie kanałów RGB dla normalizacji.
        std (list): Odchylenia standardowe kanałów RGB dla normalizacji.

    Returns:
        transforms.Compose: Kompozycja transformacji Torchvision.
    """
    working_size = int(img_size * 1.25)

    return transforms.Compose([
        # zmiana wymiarów
        transforms.Resize(working_size),
        # wycinamy środek obrazu w docelowych wymiarach
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])


def denormalize(tensor: torch.Tensor, mean=NORM_MEAN, std=NORM_STD) -> torch.Tensor:
    """
    Cofnięcie procesu normalizacji na tensorze obrazu (przywrócenie oryginalnej skali kolorów).

    Args:
        tensor (torch.Tensor): Tensor obrazu o kształcie (C, H, W).
        mean (tuple/list): Średnie użyte do normalizacji dla każdego kanału (R, G, B).
        std (tuple/list): Odchylenia standardowe użyte do normalizacji dla każdego kanału (R, G, B).

    Returns:
        torch.Tensor: Zdenormalizowany tensor gotowy do konwersji na format obrazu (np. PIL lub NumPy).
    """
    tensor = tensor.clone()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor


def get_fold_data(
    df: pd.DataFrame,
    fold_idx: int,
    processed_dir: str,
    batch_size: int = 64,
    num_workers: int = 4,
    train_transforms=None,
    val_transforms=None,
    masks_dir: Optional[str] = None,
    apply_mask: bool = False,
) -> Tuple[DataLoader, DataLoader, pd.DataFrame]:
    """
    Inicjalizuje generatory danych (DataLoaders) dla określonego foldu walidacji krzyżowej.

    Obsługuje zarówno nowy schemat z `splits_metadata.csv` (kolumny `'split'` i `'fold'`),
    jak i klasyczny schemat (`'typ_puli'` i `'nr_podzbioru'`).
    """
    uses_new_splits = "split" in df.columns and "fold" in df.columns
    if uses_new_splits:
        train_df = df[(df["split"] == "train_val") & (df["fold"] != fold_idx)].reset_index(drop=True)
        val_df = df[(df["split"] == "train_val") & (df["fold"] == fold_idx)].reset_index(drop=True)
    else:
        train_df = df[(df["typ_puli"] == "trening") & (df["nr_podzbioru"] != fold_idx)].reset_index(drop=True)
        val_df = df[(df["typ_puli"] == "trening") & (df["nr_podzbioru"] == fold_idx)].reset_index(drop=True)

    use_pad16_defaults = uses_new_splits or (masks_dir is not None)
    if train_transforms is None:
        train_transforms = get_pad_to_16_transforms() if use_pad16_defaults else get_train_transforms()
    if val_transforms is None:
        val_transforms = get_pad_to_16_transforms() if use_pad16_defaults else get_val_transforms()

    train_ds = ISICDataset(
        train_df,
        processed_dir,
        transform=train_transforms,
        masks_dir=masks_dir,
        apply_mask=apply_mask,
    )
    val_ds = ISICDataset(
        val_df,
        processed_dir,
        transform=val_transforms,
        masks_dir=masks_dir,
        apply_mask=apply_mask,
    )

    pin_memory = torch.cuda.is_available()
    drop_last = len(train_ds) > batch_size

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, val_loader, train_df


def _run_smoke_demo() -> None:
    """
    Punkt wejścia dla `python -m src.data.dataset` (weryfikacja DoD dla Issue #15):
    tworzy DataLoader z bezpiecznym Resize/Pad podzielnym przez 16 i wyrównaniem jasności RGB,
    pobiera batch i weryfikuje, że wysokość i szerokość dzielą się przez 16 oraz brak NaNów.
    """
    project_root = Path(__file__).resolve().parents[2]
    splits_csv = project_root / "data" / "processed" / "splits_metadata.csv"
    raw_images_dir = project_root / "data" / "raw" / "ISIC_2024_Training_Input"

    batch_size = 4
    transform = get_pad_to_16_transforms(max_size=UNET_IMG_SIZE, pad_divisor=PAD_DIVISOR, pad_to_square=True)

    # Próba użycia rzeczywistych plików, jeśli pobrano pełny zestaw obrazów lokalnie
    used_real_batch = False
    if splits_csv.exists() and raw_images_dir.exists():
        sample_df = pd.read_csv(splits_csv, nrows=2000, low_memory=False)
        existing_mask = sample_df["isic_id"].apply(
            lambda x: (raw_images_dir / f"{x}.jpg").exists()
        )
        available_df = sample_df[existing_mask].head(batch_size).reset_index(drop=True)
        if len(available_df) >= batch_size:
            dataset = ISICDataset(
                dataframe=available_df,
                root_dir=raw_images_dir,
                transform=transform,
                return_metadata=True,
                normalize_illumination=True,
            )
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
            images, clinical, labels = next(iter(loader))
            used_real_batch = True
            source_desc = f"rzeczywiste obrazy ISIC 2024 ({raw_images_dir})"

    if not used_real_batch:
        # Gdy lokalnie nie pobrano pełnych obrazów, używamy próbki o zróżnicowanych proporcjach
        # (dołączając ewentualny istniejący plik z data/raw/ + obrazy testowe)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            img_dir = tmp_path / "images"
            mask_dir = tmp_path / "masks"
            img_dir.mkdir()
            mask_dir.mkdir()

            rng = np.random.default_rng(42)
            diverse_shapes = [(137, 137), (180, 250), (310, 195), (95, 143)]
            rows = []

            # Jeśli istnieje przynajmniej 1 prawdziwe zdjęcie w data/raw, wykorzystajmy je jako próbkę 0
            real_imgs = sorted(raw_images_dir.glob("*.jpg")) if raw_images_dir.exists() else []
            for i, (h, w) in enumerate(diverse_shapes):
                isic_id = f"ISIC_DEMO_{i:04d}"
                if i == 0 and real_imgs:
                    real_img = Image.open(real_imgs[0]).convert("RGB")
                    real_img.save(img_dir / f"{isic_id}.jpg")
                    rh, rw = real_img.size[1], real_img.size[0]
                    mask_arr = np.zeros((rh, rw), dtype=np.uint8)
                    mask_arr[rh // 4 : 3 * rh // 4, rw // 4 : 3 * rw // 4] = 255
                else:
                    arr = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
                    Image.fromarray(arr).save(img_dir / f"{isic_id}.jpg")
                    mask_arr = np.zeros((h, w), dtype=np.uint8)
                    mask_arr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 255

                Image.fromarray(mask_arr).save(mask_dir / f"{isic_id}.png")
                rows.append({
                    "isic_id": isic_id,
                    "age_approx": 60.0 if i % 2 == 0 else 45.0,
                    "age_is_missing": 1 if i == 3 else 0,
                    "sex": "male" if i % 2 == 0 else "female",
                    "sex_is_missing": 0,
                    "target": i % 3,
                })

            demo_df = pd.DataFrame(rows)
            dataset = ISICDataset(
                dataframe=demo_df,
                root_dir=img_dir,
                transform=transform,
                masks_dir=mask_dir,
                return_metadata=True,
                normalize_illumination=True,
            )
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
            images, masks, clinical, labels = next(iter(loader))
            source_desc = "próbka demonstracyjna o różnych proporcjach boków (+ maski)"

            assert masks.shape[-2] % PAD_DIVISOR == 0 and masks.shape[-1] % PAD_DIVISOR == 0
            assert not torch.isnan(masks).any(), "Wykryto NaN w tensorze masek!"
            print(f"[INFO] Kształt batcha masek:       {tuple(masks.shape)}")

    h_out, w_out = images.shape[-2], images.shape[-1]
    has_nan_img = bool(torch.isnan(images).any())
    has_nan_clin = bool(torch.isnan(clinical).any())
    has_nan_lbl = bool(torch.isnan(labels.float()).any())

    assert h_out % PAD_DIVISOR == 0, f"Wysokość {h_out} nie jest podzielna przez {PAD_DIVISOR}!"
    assert w_out % PAD_DIVISOR == 0, f"Szerokość {w_out} nie jest podzielna przez {PAD_DIVISOR}!"
    assert not has_nan_img, "Wykryto NaN w tensorze obrazów!"
    assert not has_nan_clin, "Wykryto NaN w tensorze metadanych klinicznych!"
    assert not has_nan_lbl, "Wykryto NaN w tensorze etykiet!"

    print(f"[INFO] Źródło danych:              {source_desc}")
    print(f"[INFO] Kształt batcha obrazów:     {tuple(images.shape)} (H%16={h_out % 16}, W%16={w_out % 16})")
    print(f"[INFO] Kształt batcha metadanych:  {tuple(clinical.shape)}")
    print(f"[INFO] Kształt batcha etykiet:     {tuple(labels.shape)}")
    print(f"[OK] Brak NaNów: images={not has_nan_img}, clinical={not has_nan_clin}, labels={not has_nan_lbl}")


if __name__ == "__main__":
    _run_smoke_demo()
