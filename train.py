#!/usr/bin/env python3
"""
CLI treningu modeli wizyjnych DenseNet-121 oraz EfficientNet-B4 (`timm`).

Po treningu zapisuje checkpoint, logi CSV, macierz pomyłek, predykcje JSON i
foldowy plik OOF Parquet z prawdopodobieństwami oraz embeddingami.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import argparse
import json
import random
from pathlib import Path
from typing import List, Optional, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

DEFAULT_ISIC2024_IMG_SIZE = 160

from src.data.dataset import (
    ISICDataset,
    NORM_MEAN,
    NORM_STD,
    PAD_DIVISOR,
    UNET_IMG_SIZE,
    get_fold_data,
    get_pad_to_16_transforms,
)
from src.data.prepare_splits import get_fold_splits
from src.models.densenet import get_model
from src.models.extract_features import (
    build_oof_dataframe,
    extract_and_save_oof_parquet,
    extract_image_ids,
    save_oof_parquet,
)
from src.models.trainer import (
    BalancedEpochSampler,
    Trainer,
    get_loss,
    load_class_weights_from_json,
)
from src.utils.device_check import get_device
from src.utils.logger import CSVLogger
from src.utils.metrics import plot_confusion_matrix


def set_seed(seed: int = 42) -> None:
    """Ustawia ziarno losowości dla pełnej reprodukowalności wyników."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_isic2024_train_transforms(img_size: int = UNET_IMG_SIZE) -> A.Compose:
    """
    Bezpieczny potok augmentacji treningowych Albumentations:
    skalowanie po najdłuższym boku (`LongestMaxSize`) + padding do wielokrotności 16
    + bezpieczne transformacje geometryczne bez sztucznych artefaktów (włosy/odblaski).
    """
    padded_side = ((img_size + PAD_DIVISOR - 1) // PAD_DIVISOR) * PAD_DIVISOR
    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(
                min_height=padded_side,
                min_width=padded_side,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
            ),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=90, border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.5),
            A.Normalize(mean=tuple(NORM_MEAN), std=tuple(NORM_STD)),
            ToTensorV2(),
        ]
    )


def infer_classes_metadata(
    df: pd.DataFrame,
    class_weights_path: Optional[Path] = None,
) -> Tuple[int, List[str]]:
    """
    Wyznacza dynamicznie `(num_classes, class_names)` z `class_weights.json`
    lub kolumn ramki danych (bez sztywnego wiązania do 8 klas).
    """
    if class_weights_path is not None and class_weights_path.is_file():
        _, ordered_names = load_class_weights_from_json(class_weights_path)
        if ordered_names:
            return len(ordered_names), ordered_names

    for col in ("iddx_1", "iddx_2", "iddx_3", "diagnosis"):
        if col in df.columns and "target" in df.columns:
            pairs = df[[col, "target"]].dropna().drop_duplicates()
            if len(pairs) > 0 and len(pairs) == df["target"].nunique():
                ordered = sorted(pairs.itertuples(index=False), key=lambda r: int(r[1]))
                num_classes = max(len(ordered), int(df["target"].max()) + 1)
                names = [str(r[0]) for r in ordered]
                while len(names) < num_classes:
                    names.append(f"class_{len(names)}")
                return num_classes, names

    num_classes = int(df["target"].max()) + 1
    return num_classes, [f"class_{i}" for i in range(num_classes)]


def _select_stratified_val_indices(
    targets: np.ndarray,
    val_max_majority: Optional[int],
    seed: int = 42,
) -> Optional[List[int]]:
    """
    Tworzy deterministyczny podzbiór walidacyjny do szybkiej ewaluacji międzyepokowej:
    zachowuje 100% wszystkich próbek klas mniejszościowych/nowotworowych oraz
    `val_max_majority` losowo (deterministycznie) wybranych próbek klasy dominującej.
    Zwraca `None`, gdy podpróbkowanie nie jest aktywne lub zbiór jest już mniejszy.
    """
    if val_max_majority is None or val_max_majority <= 0 or len(targets) == 0:
        return None
    unique, counts = np.unique(targets, return_counts=True)
    if len(unique) < 2:
        return None
    maj_class = unique[int(np.argmax(counts))]
    maj_idx = np.flatnonzero(targets == maj_class)
    if len(maj_idx) <= val_max_majority:
        return None
    min_idx = np.flatnonzero(targets != maj_class)
    rng = np.random.default_rng(seed)
    sampled_maj = rng.choice(maj_idx, size=int(val_max_majority), replace=False)
    combined = np.sort(np.concatenate([sampled_maj, min_idx]))
    return combined.tolist()


def build_dataloaders_for_fold(
    df: pd.DataFrame,
    fold_idx: int,
    images_dir: Path,
    batch_size: int,
    num_workers: int,
    img_size: int,
    device: torch.device,
    max_majority_ratio: Optional[float] = None,
    minority_repeat: int = 1,
    seed: int = 42,
    masks_dir: Optional[Path] = None,
    apply_mask: bool = False,
    normalize_illumination: bool = False,
    val_max_majority: Optional[int] = None,
    use_persistent_workers: bool = False,
) -> Tuple[DataLoader, DataLoader, pd.DataFrame, pd.DataFrame, Optional[BalancedEpochSampler]]:
    """
    Tworzy loadery `(train_loader, val_loader, train_df, val_df, train_sampler)` obsługując oba schematy:
    - nowy schemat ISIC 2024 (`splits_metadata.csv`: `isic_id`, `split`, `fold`)
      z rygorystyczną fold-specyficzną imputacją zero-leakage (`get_fold_splits`)
      oraz opcjonalnym `BalancedEpochSampler`,
    - schemat legacy ISIC 2019 (`nazwa_pliku`, `typ_puli`, `nr_podzbioru`).
    """
    uses_new_splits = {"isic_id", "target", "split", "fold"}.issubset(df.columns)
    uses_legacy_splits = {"nazwa_pliku", "target", "typ_puli", "nr_podzbioru"}.issubset(df.columns)

    if uses_new_splits:
        can_use_fold_imputation = {"lesion_id", "age_approx", "sex"}.issubset(df.columns)
        if can_use_fold_imputation:
            train_df, val_df, _, _ = get_fold_splits(df, fold_idx=fold_idx)
        else:
            train_df = df[(df["split"] == "train_val") & (df["fold"] != fold_idx)].reset_index(drop=True)
            val_df = df[(df["split"] == "train_val") & (df["fold"] == fold_idx)].reset_index(drop=True)

        train_tf = build_isic2024_train_transforms(img_size=img_size)
        val_tf = get_pad_to_16_transforms(max_size=img_size, pad_to_square=True)

        train_ds = ISICDataset(
            train_df,
            root_dir=images_dir,
            transform=train_tf,
            masks_dir=masks_dir,
            apply_mask=apply_mask,
            normalize_illumination=normalize_illumination,
        )
        val_ds = ISICDataset(
            val_df,
            root_dir=images_dir,
            transform=val_tf,
            masks_dir=masks_dir,
            apply_mask=apply_mask,
            normalize_illumination=normalize_illumination,
        )

        train_sampler: Optional[BalancedEpochSampler] = None
        if max_majority_ratio is not None and max_majority_ratio > 0:
            candidate_sampler = BalancedEpochSampler(
                targets=train_df["target"].to_numpy(),
                max_majority_ratio=max_majority_ratio,
                minority_repeat=minority_repeat,
                seed=seed,
            )
            if candidate_sampler.is_active:
                train_sampler = candidate_sampler

        pin_memory = device.type == "cuda"
        persistent = bool(use_persistent_workers and num_workers > 0)
        effective_train_len = len(train_sampler) if train_sampler is not None else len(train_ds)
        drop_last = effective_train_len > batch_size

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
            drop_last=drop_last,
        )
        val_subset_indices = _select_stratified_val_indices(
            targets=val_df["target"].to_numpy(),
            val_max_majority=val_max_majority,
            seed=seed + fold_idx,
        )
        fast_val_ds = Subset(val_ds, val_subset_indices) if val_subset_indices is not None else val_ds
        val_loader = DataLoader(
            fast_val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
        )
        val_loader.full_val_dataset = val_ds  # type: ignore[attr-defined]
        return train_loader, val_loader, train_df, val_df, train_sampler

    if uses_legacy_splits:
        train_loader, val_loader, train_df = get_fold_data(
            df=df,
            fold_idx=fold_idx,
            processed_dir=str(images_dir),
            batch_size=batch_size,
            num_workers=num_workers,
            masks_dir=str(masks_dir) if masks_dir is not None else None,
            apply_mask=apply_mask,
        )
        val_df = df[(df["typ_puli"] == "trening") & (df["nr_podzbioru"] == fold_idx)].reset_index(drop=True)
        return train_loader, val_loader, train_df, val_df, None

    raise ValueError(
        "Ramka metadanych nie zawiera wymaganego schematu kolumn: "
        "oczekiwano ISIC 2024 {'isic_id', 'target', 'split', 'fold'} "
        "lub legacy {'nazwa_pliku', 'target', 'typ_puli', 'nr_podzbioru'}."
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trening jednego foldu klasyfikatora wizyjnego z biblioteki timm."
    )
    parser.add_argument(
        "--architecture",
        type=str,
        default="densenet121",
        choices=["densenet121", "efficientnet_b4"],
        help="Architektura obrazu do treningu (domyślnie: densenet121).",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Indeks foldu walidacji krzyżowej do wytrenowania (domyślnie: 0).",
    )
    parser.add_argument(
        "--metadata-path",
        type=str,
        default="data/processed/splits_metadata.csv",
        help="Ścieżka do przetworzonego pliku CSV z metadanymi i podziałem na foldy.",
    )
    parser.add_argument(
        "--class-weights-path",
        type=str,
        default=None,
        help="Ścieżka do pliku class_weights.json (domyślnie wykrywany obok metadata-path, jeśli istnieje).",
    )
    parser.add_argument(
        "--weight-strategy",
        type=str,
        default="auto",
        choices=["auto", "json", "json_sqrt", "sqrt", "balanced", "none"],
        help="Strategia ważenia klas w CrossEntropyLoss (domyślnie: auto).",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=None,
        help="Wygładzanie etykiet w CrossEntropyLoss (domyślnie: 0.0 dla ISIC 2024, 0.1 dla legacy ISIC 2019).",
    )
    parser.add_argument(
        "--max-majority-ratio",
        type=float,
        default=None,
        help=(
            "Aktywuje BalancedEpochSampler: maksymalny stosunek klasy dominującej (Benign) "
            "do sumy klas mniejszościowych w każdej epoce (np. 15.0 -> świeża podpróbka Benign "
            "co epokę + 100%% klas rzadkich, przy pełnej walidacji)."
        ),
    )
    parser.add_argument(
        "--minority-repeat",
        type=int,
        default=1,
        help="Krotność powtórzenia klas mniejszościowych w epoce przy --max-majority-ratio (domyślnie: 1).",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default="data/raw/ISIC_2024_Training_Input",
        help="Ścieżka do katalogu zawierającego obrazy wejściowe.",
    )
    parser.add_argument(
        "--masks-dir",
        type=str,
        default=None,
        help="Opcjonalny katalog binarnych masek obrazu o nazwach zgodnych z isic_id.",
    )
    parser.add_argument(
        "--apply-mask",
        action="store_true",
        help="Zeruje piksele poza maską przed augmentacją (wymaga --masks-dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Katalog do zapisu wag modelu (.pth), logów CSV, OOF .parquet i raportów JSON.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=DEFAULT_ISIC2024_IMG_SIZE,
        help=f"Docelowy rozmiar boku obrazu dla trybu ISIC 2024 (domyślnie: {DEFAULT_ISIC2024_IMG_SIZE}, podzielny przez 16 i 32).",
    )
    parser.add_argument(
        "--normalize-illumination",
        action="store_true",
        help="Włącza wyrównywanie średniej jasności RGB (domyślnie wyłączone, aby zachować ciemność czerniaka).",
    )
    parser.add_argument(
        "--val-max-majority",
        type=int,
        default=10000,
        help=(
            "Limit próbek klasy dominującej w szybkiej walidacji międzyepokowej "
            "(100%% klas rzadkich zachowane; końcowy OOF zawsze na 100%% pełnego foldu; <=0 wyłącza)."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Rozmiar partii danych (batch size).",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Liczba batchy akumulowanych przed krokiem optymalizatora (domyślnie: 1).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="Liczba procesów pomocniczych DataLoader (num_workers).",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=10,
        help="Liczba epok rozgrzewki dla głowicy klasyfikacyjnej (etap 1).",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=60,
        help="Liczba epok dostrajania głębokiego (etap 2).",
    )
    parser.add_argument(
        "--warmup-lr",
        type=float,
        default=1e-3,
        help="Współczynnik uczenia w etapie 1 (rozgrzewka).",
    )
    parser.add_argument(
        "--finetune-lr",
        type=float,
        default=3e-5,
        help="Współczynnik uczenia w etapie 2 (dostrajanie).",
    )
    parser.add_argument(
        "--warmup-patience",
        type=int,
        default=5,
        help="Cierpliwość wczesnego zatrzymania w etapie 1.",
    )
    parser.add_argument(
        "--finetune-patience",
        type=int,
        default=12,
        help="Cierpliwość wczesnego zatrzymania w etapie 2.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-2,
        help="Współczynnik kary L2 (weight decay) dla optymalizatora AdamW.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Wartość ziarna losowości (seed).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Wymuszone urządzenie obliczeniowe ('cuda', 'cpu', 'mps'). Domyślnie automatyczne.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Wyłącza wczytywanie wstępnie wytrenowanych wag ImageNet (inicjalizacja losowa).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Tryb testowy: uruchamia po 1 epoce z małą liczbą kroków w celu weryfikacji pipeline'u.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Opcjonalny limit batchy na epokę (przydatne do szybkich testów smoke-test).",
    )
    parser.add_argument(
        "--skip-oof-parquet",
        action="store_true",
        help="Pomija eksport pliku OOF .parquet z embeddingami i prawdopodobieństwami.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device) if args.device else get_device()
    print(f"Urządzenie obliczeniowe: {device}")
    print(f"Rozpoczynanie przygotowania treningu dla foldu: {args.fold}")
    architecture_configs = {
        "densenet121": ("DenseNet-121", "densenet121", "densenet121.pth"),
        "efficientnet_b4": ("EfficientNet-B4", "efficientnet_b4", "efficientnet_b4.pth"),
    }
    model_label, model_key, checkpoint_name = architecture_configs[args.architecture]

    metadata_path = Path(args.metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Nie odnaleziono pliku metadanych pod ścieżką: {metadata_path.resolve()}\n"
            "Uruchom najpierw `python src/data/prepare_splits.py` lub wskaż plik parametrem --metadata-path."
        )

    images_dir = Path(args.images_dir)
    if not images_dir.exists():
        raise FileNotFoundError(
            f"Nie odnaleziono katalogu z obrazami: {images_dir.resolve()}\n"
            "Podaj poprawną ścieżkę parametrem --images-dir."
        )
    masks_dir = Path(args.masks_dir) if args.masks_dir else None
    if args.apply_mask:
        if masks_dir is None:
            raise ValueError("--apply-mask wymaga podania --masks-dir.")
        if not masks_dir.is_dir():
            raise FileNotFoundError(f"Nie odnaleziono katalogu masek: {masks_dir.resolve()}")

    df = pd.read_csv(metadata_path, low_memory=False)

    # Automatyczne wykrycie class_weights.json obok pliku metadanych (jeśli nie podano jawnie)
    if args.class_weights_path:
        class_weights_path: Optional[Path] = Path(args.class_weights_path)
    else:
        sibling_weights = metadata_path.parent / "class_weights.json"
        class_weights_path = sibling_weights if sibling_weights.is_file() else None

    num_classes, class_names = infer_classes_metadata(df, class_weights_path=class_weights_path)
    print(f"Wykryta liczba klas: {num_classes} -> {class_names}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, train_df, val_df, train_sampler = build_dataloaders_for_fold(
        df=df,
        fold_idx=args.fold,
        images_dir=images_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=args.img_size,
        device=device,
        max_majority_ratio=args.max_majority_ratio,
        minority_repeat=args.minority_repeat,
        seed=args.seed,
        masks_dir=masks_dir,
        apply_mask=args.apply_mask,
        normalize_illumination=args.normalize_illumination,
        val_max_majority=(args.val_max_majority if args.val_max_majority > 0 else None),
        use_persistent_workers=(not args.dry_run and args.max_batches is None),
    )
    full_val_ds = getattr(val_loader, "full_val_dataset", None)
    if full_val_ds is not None and len(val_loader.dataset) < len(full_val_ds):
        oof_loader = DataLoader(
            full_val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        val_info = (
            f"{len(val_loader.dataset)} próbek walidacji międzyepokowej "
            f"(100% klas rzadkich + {args.val_max_majority} dominującej), "
            f"{len(val_df)} próbek w końcowym OOF (100% pełny fold)"
        )
    else:
        oof_loader = val_loader
        val_info = f"{len(val_loader.dataset)} próbek walidacyjnych (100% pełny fold)"

    if train_sampler is not None:
        print(
            f"Dane załadowane: {len(train_loader.dataset)} próbek w puli treningowej "
            f"(BalancedEpochSampler: {len(train_sampler)} próbek/epokę = "
            f"{train_sampler.n_majority_epoch} dominującej + {train_sampler.n_minority_epoch} mniejszościowych), "
            f"{val_info}."
        )
    else:
        print(f"Dane załadowane: {len(train_loader.dataset)} próbek treningowych, {val_info}.")

    model = get_model(
        num_classes=num_classes,
        device=device,
        pretrained=(not args.no_pretrained),
        model_name=model_key,
    )

    uses_new_splits = {"isic_id", "target", "split", "fold"}.issubset(df.columns)
    effective_label_smoothing = (
        args.label_smoothing
        if args.label_smoothing is not None
        else (0.0 if uses_new_splits else 0.1)
    )
    effective_counts = (
        train_sampler.effective_class_counts(num_classes)
        if train_sampler is not None
        else None
    )

    criterion = get_loss(
        train_df=train_df,
        device=device,
        num_classes=num_classes,
        class_weights_path=class_weights_path,
        fold_idx=args.fold,
        weight_strategy=args.weight_strategy,
        label_smoothing=effective_label_smoothing,
        effective_class_counts=effective_counts,
    )
    if train_sampler is not None and args.weight_strategy in {"auto", "sqrt", "balanced"}:
        print(
            f"Wagi klas dopasowane do rozkładu BalancedEpochSampler "
            f"(strategia: {args.weight_strategy}, label_smoothing={effective_label_smoothing})."
        )
    elif class_weights_path and args.weight_strategy in {"auto", "json", "json_sqrt"}:
        print(
            f"Wczytano wagi klas z pliku: {class_weights_path} "
            f"(strategia: {args.weight_strategy}, label_smoothing={effective_label_smoothing})."
        )

    warmup_epochs = 1 if args.dry_run else args.warmup_epochs
    finetune_epochs = 1 if args.dry_run else args.finetune_epochs
    max_batches = args.max_batches if args.max_batches is not None else (2 if args.dry_run else None)

    csv_logger = CSVLogger(output_dir / f"metrics_history_fold_{args.fold}.csv")

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        num_classes=num_classes,
        class_names=class_names,
        save_dir=str(output_dir),
        model_name=model_label,
        fold_idx=args.fold,
        warmup_epochs=warmup_epochs,
        warmup_lr=args.warmup_lr,
        warmup_patience=args.warmup_patience,
        finetune_epochs=finetune_epochs,
        finetune_lr=args.finetune_lr,
        finetune_patience=args.finetune_patience,
        weight_decay=args.weight_decay,
        use_amp=True,
        csv_logger=csv_logger,
        canonical_checkpoint_name=checkpoint_name,
        max_batches=max_batches,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        oof_loader=oof_loader,
    )

    history, fold_predictions = trainer.train()

    # Zapis wyników i predykcji JSON (kompatybilność wsteczna)
    results_path = output_dir / f"{model_label}_wyniki_treningu_fold_{args.fold}.json"
    preds_path = output_dir / f"{model_label}_predykcje_fold_{args.fold}.json"

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4, ensure_ascii=False)
    print(f"Zapisano historię treningu do: {results_path}")

    with open(preds_path, "w", encoding="utf-8") as f:
        json.dump(fold_predictions, f, indent=4, ensure_ascii=False)
    print(f"Zapisano predykcje do: {preds_path}")

    # Generowanie macierzy pomyłek dla najlepszego modelu foldu
    cm_path = output_dir / f"confusion_matrix_fold_{args.fold}.png"
    plot_confusion_matrix(
        y_true=fold_predictions["y_true"],
        y_pred=fold_predictions["y_pred"],
        class_names=class_names,
        save_path=cm_path,
        title=f"{model_label} — Macierz pomyłek (Fold {args.fold})",
    )
    print(f"Zapisano macierz pomyłek do: {cm_path}")

    # Eksport OOF z embeddingami, prawdopodobieństwami i image_id.
    if not args.skip_oof_parquet:
        oof_path = output_dir / f"oof_{model_key}_fold_{args.fold}.parquet"
        if trainer.last_oof_data is not None:
            y_true_oof, _, y_prob_oof, embeddings_oof = trainer.last_oof_data
            oof_df = build_oof_dataframe(
                image_ids=extract_image_ids(val_df)[: len(y_true_oof)],
                y_true=y_true_oof,
                y_prob=y_prob_oof,
                embeddings=embeddings_oof,
                class_names=class_names,
                fold_idx=args.fold,
            )
            save_oof_parquet(oof_df, oof_path)
        else:
            extract_and_save_oof_parquet(
                model=trainer.model,
                dataloader=oof_loader,
                device=device,
                image_ids=extract_image_ids(val_df),
                class_names=class_names,
                output_path=oof_path,
                fold_idx=args.fold,
                use_amp=(device.type == "cuda"),
            )
        print(f"Zapisano embeddingi i prawdopodobieństwa OOF do: {oof_path}")

    print(f"\nTrening foldu {args.fold} zakończony sukcesem!")
    print(f"Model zapisany jako: {output_dir / checkpoint_name}")
    print(f"Najlepszy uzyskany wynik MCC: {history.get('najlepsze_mcc', 'N/A')}")


if __name__ == "__main__":
    main()
