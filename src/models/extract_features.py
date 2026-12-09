#!/usr/bin/env python3
"""
Skrypt i moduł ekstrakcji embeddingów o wymiarze zależnym od architektury oraz
wektorów prawdopodobieństw Out-Of-Fold (OOF) do pliku `.parquet`.

Zapisany plik `.parquet` odblokowuje równoległą pracę nad Late Fusion (klasyfikatory
tabelaryczne/hybrydowe na embeddingach + prawdopodobieństwach) oraz XAI.

Przykłady użycia CLI:
  # 1. Ekstrakcja z wytrenowanego checkpointu na foldzie 0:
  python -m src.models.extract_features \\
      --weights-path models/densenet121.pth \\
      --metadata-path data/processed/splits_metadata.csv \\
      --images-dir data/raw/ISIC_2024_Training_Input \\
      --fold 0 \\
      --output-path models/oof_densenet121_fold_0.parquet

  # 2. Wygenerowanie pliku mock (prawdopodobieństwa + 1024 cechy) dla zespołu:
  python -m src.models.extract_features --mock --output-path models/oof_densenet121_mock.parquet
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ISICDataset, UNET_IMG_SIZE, get_pad_to_16_transforms
from src.models.densenet import (
    EMBEDDING_DIM,
    _load_state_dict_safe,
    extract_embeddings_and_logits,
    get_embedding_dim,
    get_model,
)
from src.models.trainer import _unpack_batch
from src.utils.device_check import get_device

DEFAULT_ISIC2024_CLASSES: Tuple[str, ...] = ("Benign", "Indeterminate", "Malignant")


def sanitize_class_column_name(class_name: str) -> str:
    """Zamienia nazwę klasy na bezpieczną nazwę kolumny `prob_<nazwa>` w pliku Parquet."""
    cleaned = re.sub(r"[^0-9A-Za-z_]+", "_", str(class_name).strip()).strip("_")
    return f"prob_{cleaned or 'class'}"


def extract_image_ids(df: pd.DataFrame) -> List[str]:
    """Wydobywa listę identyfikatorów obrazów (`isic_id` lub `nazwa_pliku`) z ramki metadanych."""
    if "isic_id" in df.columns:
        return df["isic_id"].astype(str).tolist()
    if "nazwa_pliku" in df.columns:
        return df["nazwa_pliku"].astype(str).tolist()
    return [f"img_{i:06d}" for i in range(len(df))]


def build_oof_dataframe(
    image_ids: Sequence[str],
    y_true: Sequence[int],
    y_prob: np.ndarray,
    embeddings: np.ndarray,
    class_names: Sequence[str],
    fold_idx: Union[int, Sequence[int]] = 0,
) -> pd.DataFrame:
    """
    Buduje spójną ramkę Out-Of-Fold gotową do zapisu w formacie `.parquet`:
    - `image_id` (str),
    - `fold` (int),
    - `y_true` (int),
    - `pred_class` (int),
    - `prob_<klasa>` (float32, sumujące się do 1.0),
    - `feat_0` .. `feat_{D-1}` (float32, cechy z backbone'u wybranej architektury).
    """
    n_samples = len(image_ids)
    probs = np.asarray(y_prob, dtype=np.float32)
    feats = np.asarray(embeddings, dtype=np.float32)

    if probs.ndim != 2 or probs.shape[0] != n_samples:
        raise ValueError(
            f"Niezgodny kształt macierzy prawdopodobieństw {probs.shape} dla {n_samples} próbek."
        )
    if probs.shape[1] != len(class_names):
        raise ValueError(
            f"Liczba kolumn prawdopodobieństw ({probs.shape[1]}) != liczba klas ({len(class_names)})."
        )
    if feats.ndim != 2 or feats.shape[0] != n_samples or feats.shape[1] == 0:
        raise ValueError(
            f"Oczekiwano niepustej macierzy cech o {n_samples} wierszach, otrzymano {feats.shape}."
        )
    if np.isnan(probs).any() or np.isnan(feats).any():
        raise ValueError("Wykryto wartości NaN w wektorach prawdopodobieństw lub cech!")

    if isinstance(fold_idx, int):
        folds = np.full(n_samples, fold_idx, dtype=np.int32)
    else:
        folds = np.asarray(fold_idx, dtype=np.int32)

    pred_classes = np.argmax(probs, axis=1).astype(np.int32)

    meta_df = pd.DataFrame(
        {
            "image_id": [str(img_id) for img_id in image_ids],
            "fold": folds,
            "y_true": np.asarray(y_true, dtype=np.int32),
            "pred_class": pred_classes,
        }
    )

    prob_cols = [sanitize_class_column_name(name) for name in class_names]
    prob_df = pd.DataFrame(probs, columns=prob_cols)

    feat_cols = [f"feat_{i}" for i in range(feats.shape[1])]
    feat_df = pd.DataFrame(feats, columns=feat_cols)

    return pd.concat([meta_df, prob_df, feat_df], axis=1)


def save_oof_parquet(oof_df: pd.DataFrame, output_path: Union[str, Path]) -> Path:
    """Zapisuje ramkę OOF (cechy + prawdopodobieństwa + `image_id`) do pliku `.parquet` (pyarrow)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(out_path, engine="pyarrow", index=False)
    return out_path


def combine_oof_parquet_folds(
    input_paths: Sequence[Union[str, Path]],
    output_path: Union[str, Path],
) -> Path:
    """Łączy foldowe pliki OOF po sprawdzeniu zgodności schematu i unikalności próbek."""
    paths = [Path(path) for path in input_paths]
    if not paths:
        raise ValueError("Należy podać co najmniej jeden plik OOF.")

    frames = [pd.read_parquet(path) for path in paths]
    required_columns = {"image_id", "fold", "y_true", "pred_class"}
    expected_columns = list(frames[0].columns)
    if not required_columns.issubset(expected_columns):
        raise ValueError(f"Pliki OOF muszą zawierać kolumny {sorted(required_columns)}.")
    if not any(column.startswith("prob_") for column in expected_columns):
        raise ValueError("Pliki OOF muszą zawierać prawdopodobieństwa w kolumnach `prob_*`.")

    for path, frame in zip(paths, frames):
        if list(frame.columns) != expected_columns:
            raise ValueError(f"Niezgodny schemat OOF w pliku: {path}")
        if frame.empty:
            raise ValueError(f"Plik OOF nie może być pusty: {path}")
        if frame["image_id"].isna().any() or frame["image_id"].duplicated().any():
            raise ValueError(f"Identyfikatory image_id muszą być niepuste i unikalne w: {path}")

    combined = pd.concat(frames, ignore_index=True)
    if combined["image_id"].duplicated().any():
        duplicates = combined.loc[combined["image_id"].duplicated(), "image_id"].astype(str).tolist()
        raise ValueError(f"Próbki występują w więcej niż jednym pliku OOF: {duplicates[:5]}")
    return save_oof_parquet(combined, output_path)


def extract_and_save_oof_parquet(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: Union[torch.device, str],
    image_ids: Sequence[str],
    class_names: Sequence[str],
    output_path: Union[str, Path],
    fold_idx: int = 0,
    use_amp: bool = True,
) -> Path:
    """
    Przepuszcza dane z `dataloader` przez wytrenowany model (w jednym przebiegu z ochroną VRAM
    przez `autocast` na CUDA), wydobywa embeddingi i prawdopodobieństwa softmax oraz zapisuje `.parquet`.
    """
    resolved_device = torch.device(device) if isinstance(device, str) else device
    amp_enabled = bool(use_amp and resolved_device.type == "cuda")

    model = model.to(resolved_device)
    model.eval()

    all_labels: List[int] = []
    all_probs: List[np.ndarray] = []
    all_embeddings: List[np.ndarray] = []

    with torch.no_grad():
        for batch in dataloader:
            inputs, labels = _unpack_batch(batch)
            inputs = inputs.to(resolved_device, non_blocking=(resolved_device.type == "cuda"))

            if amp_enabled:
                with torch.amp.autocast(device_type="cuda"):
                    embeddings, logits = extract_embeddings_and_logits(model, inputs)
            else:
                embeddings, logits = extract_embeddings_and_logits(model, inputs)

            probs = torch.softmax(logits.float(), dim=1)

            all_labels.extend(labels.cpu().numpy().tolist())
            all_probs.append(probs.cpu().numpy().astype(np.float32))
            all_embeddings.append(embeddings.float().cpu().numpy().astype(np.float32))

    probs_arr = (
        np.concatenate(all_probs, axis=0)
        if all_probs
        else np.zeros((0, len(class_names)), dtype=np.float32)
    )
    emb_arr = (
        np.concatenate(all_embeddings, axis=0)
        if all_embeddings
        else np.zeros((0, get_embedding_dim(model)), dtype=np.float32)
    )

    oof_df = build_oof_dataframe(
        image_ids=list(image_ids)[: len(all_labels)],
        y_true=all_labels,
        y_prob=probs_arr,
        embeddings=emb_arr,
        class_names=class_names,
        fold_idx=fold_idx,
    )
    return save_oof_parquet(oof_df, output_path)


def generate_mock_oof_parquet(
    output_path: Union[str, Path] = PROJECT_ROOT / "models" / "oof_densenet121_mock.parquet",
    num_samples: int = 120,
    class_names: Sequence[str] = DEFAULT_ISIC2024_CLASSES,
    n_folds: int = 5,
    seed: int = 42,
) -> Path:
    """
    Generuje realistyczny plik mock `.parquet` z identyfikatorem obrazu (`image_id`),
    prawdopodobieństwami klas (`prob_*` sumującymi się do 1.0) oraz 1024 cechami (`feat_0..feat_1023`),
    odblokowując równoległą pracę nad Late Fusion i XAI przed zakończeniem pełnego treningu na GPU.
    """
    rng = np.random.default_rng(seed)
    num_classes = len(class_names)

    image_ids = [f"ISIC_MOCK_{i:06d}" for i in range(num_samples)]
    folds = np.array([i % n_folds for i in range(num_samples)], dtype=np.int32)
    y_true = np.array([i % num_classes for i in range(num_samples)], dtype=np.int32)

    # Generujemy delikatnie skorelowane z etykietą prawdopodobieństwa (sensowne dla testów Late Fusion)
    logits = rng.normal(loc=0.0, scale=0.8, size=(num_samples, num_classes)).astype(np.float32)
    for i, lbl in enumerate(y_true):
        logits[i, lbl] += 1.5
    exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
    y_prob = (exp_logits / exp_logits.sum(axis=1, keepdims=True)).astype(np.float32)

    embeddings = rng.normal(loc=0.0, scale=1.0, size=(num_samples, EMBEDDING_DIM)).astype(np.float32)

    oof_df = build_oof_dataframe(
        image_ids=image_ids,
        y_true=y_true,
        y_prob=y_prob,
        embeddings=embeddings,
        class_names=class_names,
        fold_idx=folds,
    )
    return save_oof_parquet(oof_df, output_path)


def _infer_class_names(
    df: pd.DataFrame,
    class_weights_path: Optional[Union[str, Path]] = None,
) -> List[str]:
    if class_weights_path and Path(class_weights_path).is_file():
        with open(class_weights_path, mode="r", encoding="utf-8") as f:
            payload = json.load(f)
        if "class_to_idx" in payload and payload["class_to_idx"]:
            ordered = sorted(payload["class_to_idx"].items(), key=lambda kv: int(kv[1]))
            return [str(name) for name, _ in ordered]

    for col in ("iddx_1", "iddx_2", "iddx_3", "diagnosis"):
        if col in df.columns and "target" in df.columns:
            pairs = df[[col, "target"]].dropna().drop_duplicates()
            if len(pairs) == df["target"].nunique():
                ordered = sorted(pairs.itertuples(index=False), key=lambda r: int(r[1]))
                return [str(r[0]) for r in ordered]

    n_classes = int(df["target"].nunique()) if "target" in df.columns else len(DEFAULT_ISIC2024_CLASSES)
    return [f"class_{i}" for i in range(n_classes)]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ekstrakcja embeddingów CNN i prawdopodobieństw OOF do pliku .parquet."
    )
    parser.add_argument(
        "--architecture",
        type=str,
        default="densenet121",
        choices=["densenet121", "efficientnet_b4"],
        help="Architektura modelu timm do ekstrakcji cech (domyślnie: densenet121).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Generuje plik mock .parquet z prawdopodobieństwami i embeddingami (bez uruchamiania modelu).",
    )
    parser.add_argument(
        "--mock-samples",
        type=int,
        default=120,
        help="Liczba próbek w pliku mock .parquet (domyślnie: 120).",
    )
    parser.add_argument(
        "--class-names",
        type=str,
        nargs="+",
        default=None,
        help="Lista nazw klas (np. Benign Indeterminate Malignant).",
    )
    parser.add_argument(
        "--weights-path",
        type=str,
        default=None,
        help="Ścieżka do wytrenowanych wag modelu (.pth). Domyślnie models/<architecture>.pth.",
    )
    parser.add_argument(
        "--metadata-path",
        type=str,
        default=str(PROJECT_ROOT / "data" / "processed" / "splits_metadata.csv"),
        help="Ścieżka do pliku splits_metadata.csv.",
    )
    parser.add_argument(
        "--class-weights-path",
        type=str,
        default=str(PROJECT_ROOT / "data" / "processed" / "class_weights.json"),
        help="Opcjonalna ścieżka do class_weights.json (do odczytu nazw klas).",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "raw" / "ISIC_2024_Training_Input"),
        help="Katalog z obrazami wejściowymi.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Indeks foldu walidacyjnego do ekstrakcji OOF (domyślnie: 0).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Wielkość batcha podczas ekstrakcji.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="Liczba workerów DataLoadera.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=UNET_IMG_SIZE,
        help=f"Rozmiar docelowy boku obrazu (domyślnie: {UNET_IMG_SIZE}).",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Ścieżka docelowa pliku .parquet.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Urządzenie obliczeniowe ('cuda', 'mps', 'cpu'). Domyślnie auto.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Ziarno losowości dla trybu --mock.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    if args.mock:
        class_names = tuple(args.class_names) if args.class_names else DEFAULT_ISIC2024_CLASSES
        out_path = (
            Path(args.output_path)
            if args.output_path
            else PROJECT_ROOT / "models" / f"oof_{args.architecture}_mock.parquet"
        )
        saved = generate_mock_oof_parquet(
            output_path=out_path,
            num_samples=args.mock_samples,
            class_names=class_names,
            seed=args.seed,
        )
        print(f"[SUCCESS] Wygenerowano plik mock OOF Parquet: {saved}")
        return

    device = torch.device(args.device) if args.device else get_device()
    df = pd.read_csv(args.metadata_path, low_memory=False)
    if "split" in df.columns and "fold" in df.columns:
        val_df = df[(df["split"] == "train_val") & (df["fold"] == args.fold)].reset_index(drop=True)
    elif "typ_puli" in df.columns and "nr_podzbioru" in df.columns:
        val_df = df[(df["typ_puli"] == "trening") & (df["nr_podzbioru"] == args.fold)].reset_index(drop=True)
    else:
        val_df = df.reset_index(drop=True)

    class_names = (
        list(args.class_names)
        if args.class_names
        else _infer_class_names(df, class_weights_path=args.class_weights_path)
    )
    num_classes = len(class_names)
    weights_path = (
        Path(args.weights_path)
        if args.weights_path
        else PROJECT_ROOT / "models" / f"{args.architecture}.pth"
    )

    model = get_model(
        num_classes=num_classes,
        device=device,
        pretrained=False,
        model_name=args.architecture,
    )
    state_dict = _load_state_dict_safe(weights_path, map_location=device)
    model.load_state_dict(state_dict)

    transform = get_pad_to_16_transforms(max_size=args.img_size, pad_to_square=True)
    dataset = ISICDataset(dataframe=val_df, root_dir=args.images_dir, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    out_path = (
        Path(args.output_path)
        if args.output_path
        else PROJECT_ROOT / "models" / f"oof_{args.architecture}_fold_{args.fold}.parquet"
    )
    saved = extract_and_save_oof_parquet(
        model=model,
        dataloader=loader,
        device=device,
        image_ids=extract_image_ids(val_df),
        class_names=class_names,
        output_path=out_path,
        fold_idx=args.fold,
        use_amp=(device.type == "cuda"),
    )
    emb_dim = get_embedding_dim(model)
    print(f"[SUCCESS] Zapisano cechy {emb_dim}-d ({args.architecture}) i prawdopodobieństwa OOF do: {saved}")


if __name__ == "__main__":
    main()
