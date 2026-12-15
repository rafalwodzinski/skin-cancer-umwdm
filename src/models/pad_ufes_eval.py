#!/usr/bin/env python3
"""
Ewaluacja zero-shot na zewnętrznym zbiorze zdjęć klinicznych ze smartfonów **PAD-UFES-20**
(analiza Covariate / Domain Shift do sekcji „Ograniczenia Modelu”).

Moduł ocenia wytrenowane na ISIC 2024 (3D-TBP) modele wizyjne (`DenseNet-121` oraz opcjonalnie
`EfficientNet-B4` jako 5-fold ensemble bez żadnego douczania na PAD-UFES-20) na 2 298 obrazach
smartfonowych:
1. Binarna detekcja nowotworów złośliwych (`BCC`, `SCC`, `MEL` vs `ACK`, `NEV`, `SEK`):
   `ROC-AUC`, `pAUC@80%TPR` (oficjalna metryka Kaggle ISIC 2024), `PR-AUC`, `Best MCC`.
2. Detekcja czerniaka (`MEL` vs pozostałe klasy PAD-UFES-20):
   `MEL ROC-AUC`, `MEL PR-AUC`, `MEL pAUC@80%TPR`.
3. Ewaluacja 5-klasowa na wspólnych podtypach (`SEK`, `NEV`, `BCC`, `SCC`, `MEL`, N=1 568;
   bez `ACK`, który nie występuje w 7-klasowym schemacie ISIC 2024 `--min-samples 50`).
4. Ilościowe porównanie **In-Domain (ISIC 2024 OOF)** vs **Zero-Shot Out-Of-Domain (PAD-UFES-20)**
   w raporcie `reports/pad_ufes_20_domain_shift.md` oraz na wykresie
   `figures/pad_ufes_20_domain_shift.png`.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score, roc_curve
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import get_pad_to_16_transforms
from src.models.gradcam_analysis import infer_class_names, load_model, resolve_fold_weights_path
from src.utils.device_check import get_device
from src.utils.metrics import (
    compute_isic2024_pauc,
    compute_medical_metrics,
    compute_malignant_binary_metrics,
)

DEFAULT_PAD_DIR = PROJECT_ROOT / "data" / "raw" / "pad_ufes_20"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "splits_metadata.csv"
DEFAULT_DENSENET_DIR = PROJECT_ROOT / "models"
DEFAULT_EFFNET_DIR = PROJECT_ROOT / "models" / "efficientnet_b4"
DEFAULT_DENSENET_OOF = PROJECT_ROOT / "data" / "processed" / "oof_densenet121_all_folds.parquet"
DEFAULT_EFFNET_OOF = PROJECT_ROOT / "models" / "efficientnet_b4" / "oof_efficientnet_b4.parquet"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "pad_ufes_20_domain_shift.md"
DEFAULT_FIGURE_PATH = PROJECT_ROOT / "figures" / "pad_ufes_20_domain_shift.png"
DEFAULT_CSV_PATH = PROJECT_ROOT / "reports" / "pad_ufes_20_metrics.csv"

PAD_MALIGNANT_DIAGNOSTICS = frozenset({"BCC", "SCC", "MEL"})
PAD_BENIGN_OR_PREMALIGNANT = frozenset({"ACK", "NEV", "SEK"})
PAD_ORDER = ("NEV", "SEK", "ACK", "BCC", "SCC", "MEL")
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})


def index_pad_ufes_images(dataset_dir: Path) -> Dict[str, Path]:
    """Rekurencyjnie indeksuje obrazy PAD-UFES-20 (obsługuje zagnieżdżone `imgs_part_X/imgs_part_X/`)."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Nie znaleziono katalogu PAD-UFES-20: {dataset_dir}. "
            "Pobierz dane komendą: python src/data/download_data.py --preset pad_ufes_20"
        )
    index: Dict[str, Path] = {}
    for path in sorted(dataset_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            index.setdefault(path.name, path)
            index.setdefault(path.stem, path)
    if not index:
        raise FileNotFoundError(f"Brak plików obrazów (.png/.jpg) w katalogu: {dataset_dir}")
    return index


def load_pad_ufes_metadata(dataset_dir: Path) -> pd.DataFrame:
    """Wczytuje `metadata.csv` z PAD-UFES-20, dopasowuje ścieżki obrazów i dodaje etykiety binarne."""
    meta_path = dataset_dir / "metadata.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Brak pliku metadanych PAD-UFES-20: {meta_path}")

    df = pd.read_csv(meta_path)
    required = {"img_id", "diagnostic"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Brakuje wymaganych kolumn w PAD-UFES-20 metadata.csv: {sorted(missing)}")

    img_index = index_pad_ufes_images(dataset_dir)
    resolved_paths: List[str] = []
    missing_imgs: List[str] = []
    for raw_id in df["img_id"].astype(str):
        found = img_index.get(raw_id) or img_index.get(Path(raw_id).stem)
        if found is None:
            missing_imgs.append(raw_id)
            resolved_paths.append("")
        else:
            resolved_paths.append(str(found))

    if missing_imgs:
        raise FileNotFoundError(
            f"Nie znaleziono {len(missing_imgs)} obrazów PAD-UFES-20 (np. {missing_imgs[:3]})."
        )

    out = df.copy()
    out["image_path"] = resolved_paths
    out["diagnostic"] = out["diagnostic"].astype(str).str.strip().str.upper()
    out["is_malignant"] = out["diagnostic"].isin(PAD_MALIGNANT_DIAGNOSTICS).astype(int)
    out["is_melanoma"] = (out["diagnostic"] == "MEL").astype(int)
    return out.reset_index(drop=True)


def map_pad_to_isic2024_indices(class_names: Sequence[str]) -> Dict[str, int]:
    """
    Mapuje 5 wspólnych klas PAD-UFES-20 (`SEK`, `NEV`, `BCC`, `SCC`, `MEL`)
    na indeksy kanonicznej taksonomii 7 klas ISIC 2024 (`iddx_2`).
    """
    norm = [str(name).strip().lower() for name in class_names]
    mapping: Dict[str, int] = {}
    for idx, name in enumerate(norm):
        if "benign epidermal" in name or name == "bkl":
            mapping["SEK"] = idx
        elif "benign melanocytic" in name or name == "nv":
            mapping["NEV"] = idx
        elif "adnexal" in name and "follicular" in name or "basal cell" in name or name == "bcc":
            mapping["BCC"] = idx
        elif "malignant epidermal" in name or "squamous" in name or name == "scc":
            mapping["SCC"] = idx
        elif "melanoma" in name or name == "mel":
            mapping["MEL"] = idx
    return mapping


def get_malignant_class_indices(class_names: Sequence[str]) -> List[int]:
    """Zwraca indeksy wszystkich klas złośliwych w modelu ISIC 2024."""
    return [
        i
        for i, name in enumerate(class_names)
        if any(
            tok in str(name).lower()
            for tok in ("malignant", "melanoma", "basal cell", "squamous")
        )
        or str(name).strip().upper() in {"MEL", "BCC", "SCC"}
    ]


class PADUFESImageDataset(Dataset):
    """Dataset PyTorch ładujący zdjęcia smartfonowe PAD-UFES-20 z identycznym preprocessingiem jak walidacja ISIC 2024."""

    def __init__(self, image_paths: Sequence[str], img_size: int = 160):
        self.image_paths = list(image_paths)
        self.transform = get_pad_to_16_transforms(max_size=img_size, pad_to_square=True)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = np.asarray(Image.open(self.image_paths[idx]).convert("RGB"))
        return self.transform(image=img)["image"]


def predict_single_checkpoint(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Wykonuje deterministyczną inferencję softmax na zbiorze PAD-UFES-20."""
    model.eval()
    chunks: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            chunks.append(probs)
    return np.concatenate(chunks, axis=0).astype(np.float64)


def predict_pad_ufes_ensemble(
    df: pd.DataFrame,
    weights_paths: Sequence[Path],
    architecture: str,
    num_classes: int,
    img_size: int = 160,
    batch_size: int = 64,
    num_workers: int = 4,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Uruchamia zero-shot inferencję wszystkich checkpointów foldowych w JEDNYM przebiegu `DataLoader`a
    (unikając wielokrotnego dekodowania dużych obrazów PNG ze smartfonów) i zwraca `(ensemble_probs, per_fold_probs)`.
    """
    if not weights_paths:
        raise FileNotFoundError(f"Brak checkpointów dla architektury '{architecture}'.")
    resolved_device = device or get_device()
    dataset = PADUFESImageDataset(df["image_path"].tolist(), img_size=img_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(resolved_device.type == "cuda"),
    )

    models = [
        load_model(ckpt, architecture=architecture, num_classes=num_classes, device=resolved_device)
        for ckpt in weights_paths
    ]
    for model in models:
        model.eval()

    per_fold_chunks: List[List[np.ndarray]] = [[] for _ in models]
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(resolved_device)
            for idx, model in enumerate(models):
                probs = torch.softmax(model(batch), dim=1).cpu().numpy()
                per_fold_chunks[idx].append(probs)

    per_fold_probs = [
        np.concatenate(chunks, axis=0).astype(np.float64) for chunks in per_fold_chunks
    ]
    ensemble_probs = np.mean(np.stack(per_fold_probs, axis=0), axis=0)
    return ensemble_probs, per_fold_probs


def compute_pad_ufes_metrics(
    df: pd.DataFrame,
    probs: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """
    Oblicza komplet metryk zero-shot na PAD-UFES-20:
    - binarne `Malignant vs Non-Malignant` (`ROC-AUC`, `pAUC@80%TPR`, `PR-AUC`, `Best MCC`, `MCC@0.5`),
    - binarne `Melanoma (MEL vs rest)` (`ROC-AUC`, `PR-AUC`, `pAUC@80%TPR`),
    - podzbiór potwierdzony biopsją (`biopsed == True`),
    - 5 wspólnych klas podtypów (`SEK`, `NEV`, `BCC`, `SCC`, `MEL`),
    - średnie/mediany `p_malignant` i `p_MEL` per diagnoza PAD-UFES-20.
    """
    y_mal = df["is_malignant"].to_numpy(dtype=int)
    y_mel = df["is_melanoma"].to_numpy(dtype=int)
    mal_indices = get_malignant_class_indices(class_names)
    shared_map = map_pad_to_isic2024_indices(class_names)
    mel_idx = shared_map.get("MEL", mal_indices[-1] if mal_indices else 0)

    p_mal = np.clip(probs[:, mal_indices].sum(axis=1), 0.0, 1.0)
    p_mel = np.clip(probs[:, mel_idx], 0.0, 1.0)

    mal_roc_auc = float(roc_auc_score(y_mal, p_mal)) if len(np.unique(y_mal)) > 1 else 0.0
    mal_pr_auc = float(average_precision_score(y_mal, p_mal)) if len(np.unique(y_mal)) > 1 else 0.0
    mal_pauc_80 = compute_isic2024_pauc(y_mal, p_mal, min_tpr=0.80)

    # Best MCC + MCC przy progu 0.5 oraz czułość przy 80% specyficzności
    best_mcc = -1.0
    best_th = 0.5
    thresholds = np.unique(
        np.concatenate([np.linspace(0.005, 0.95, 60), np.quantile(p_mal, np.linspace(0.05, 0.95, 30))])
    )
    for th in thresholds:
        score = float(matthews_corrcoef(y_mal, (p_mal >= th).astype(int)))
        if score > best_mcc:
            best_mcc = score
            best_th = float(th)
    mcc_at_05 = float(matthews_corrcoef(y_mal, (p_mal >= 0.5).astype(int)))

    mel_roc_auc = float(roc_auc_score(y_mel, p_mel)) if len(np.unique(y_mel)) > 1 else 0.0
    mel_pr_auc = float(average_precision_score(y_mel, p_mel)) if len(np.unique(y_mel)) > 1 else 0.0
    mel_pauc_80 = compute_isic2024_pauc(y_mel, p_mel, min_tpr=0.80)

    # Ewaluacja na 5 wspólnych klasach (SEK, NEV, BCC, SCC, MEL)
    shared5_metrics: Optional[Dict[str, float]] = None
    shared_keys = [k for k in ("SEK", "NEV", "BCC", "SCC", "MEL") if k in shared_map]
    if len(shared_keys) == 5:
        mask_5 = df["diagnostic"].isin(shared_keys).to_numpy()
        if int(mask_5.sum()) >= 5:
            col_indices = [shared_map[k] for k in shared_keys]
            label_to_sub = {k: i for i, k in enumerate(shared_keys)}
            y_sub = np.array([label_to_sub[d] for d in df.loc[mask_5, "diagnostic"]], dtype=int)
            p_sub = probs[mask_5][:, col_indices]
            p_sub = p_sub / np.clip(p_sub.sum(axis=1, keepdims=True), 1e-12, None)
            shared5_metrics = dict(compute_medical_metrics(y_sub, p_sub, class_names=shared_keys))
            shared5_metrics["n_samples"] = float(mask_5.sum())

    # Podzbiór wyłącznie zmian z biopsją histopatologiczną (`biopsed == True`)
    biopsed_roc_auc = None
    biopsed_pauc_80 = None
    if "biopsed" in df.columns:
        bio_mask = df["biopsed"].astype(bool).to_numpy()
        if int(bio_mask.sum()) > 10 and len(np.unique(y_mal[bio_mask])) > 1:
            biopsed_roc_auc = float(roc_auc_score(y_mal[bio_mask], p_mal[bio_mask]))
            biopsed_pauc_80 = compute_isic2024_pauc(y_mal[bio_mask], p_mal[bio_mask], min_tpr=0.80)

    per_diag: Dict[str, Dict[str, float]] = {}
    for diag in PAD_ORDER:
        sub_mask = (df["diagnostic"] == diag).to_numpy()
        if int(sub_mask.sum()) == 0:
            continue
        per_diag[diag] = {
            "count": float(sub_mask.sum()),
            "p_mal_mean": float(np.mean(p_mal[sub_mask])),
            "p_mal_median": float(np.median(p_mal[sub_mask])),
            "p_mel_mean": float(np.mean(p_mel[sub_mask])),
            "p_mel_median": float(np.median(p_mel[sub_mask])),
            "pred_malignant_rate_05": float(np.mean(p_mal[sub_mask] >= 0.5)),
            "pred_malignant_rate_best": float(np.mean(p_mal[sub_mask] >= best_th)),
        }

    return {
        "n_samples": len(df),
        "n_malignant": int(y_mal.sum()),
        "n_melanoma": int(y_mel.sum()),
        "malignant_roc_auc": mal_roc_auc,
        "malignant_pr_auc": mal_pr_auc,
        "malignant_pauc_80_tpr": mal_pauc_80,
        "malignant_best_mcc": best_mcc,
        "malignant_best_threshold": best_th,
        "malignant_mcc_at_05": mcc_at_05,
        "mel_roc_auc": mel_roc_auc,
        "mel_pr_auc": mel_pr_auc,
        "mel_pauc_80_tpr": mel_pauc_80,
        "biopsed_malignant_roc_auc": biopsed_roc_auc,
        "biopsed_malignant_pauc_80_tpr": biopsed_pauc_80,
        "shared5": shared5_metrics,
        "per_diagnostic": per_diag,
        "p_malignant": p_mal,
        "p_melanoma": p_mel,
    }


def compute_isic2024_reference_metrics(
    oof_path: Path,
    class_names: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Wczytuje referencyjne metryki in-domain (ISIC 2024 5-fold OOF) do bezpośredniego porównania Domain Shift."""
    if not oof_path.is_file():
        return None
    from src.models.feature_fusion import detect_oof_feature_columns

    oof = pd.read_parquet(oof_path)
    _, prob_cols = detect_oof_feature_columns(oof)
    y = oof["y_true"].to_numpy(dtype=int)
    probs = oof[prob_cols].to_numpy(dtype=np.float64)

    mal = compute_malignant_binary_metrics(y, probs, class_names=class_names)
    mal_indices = get_malignant_class_indices(class_names)
    shared_map = map_pad_to_isic2024_indices(class_names)
    mel_idx = shared_map.get("MEL", mal_indices[-1] if mal_indices else 0)

    y_mal = np.isin(y, mal_indices).astype(int)
    p_mal = np.clip(probs[:, mal_indices].sum(axis=1), 0.0, 1.0)
    y_mel = (y == mel_idx).astype(int)
    p_mel = np.clip(probs[:, mel_idx], 0.0, 1.0)

    mel_roc = float(roc_auc_score(y_mel, p_mel)) if len(np.unique(y_mel)) > 1 else 0.0
    mel_pr = float(average_precision_score(y_mel, p_mel)) if len(np.unique(y_mel)) > 1 else 0.0
    mel_pauc = compute_isic2024_pauc(y_mel, p_mel, min_tpr=0.80)

    # 5 wspólnych klas na ISIC 2024 (analog podzbioru po biopsji bez Indeterminate)
    shared_keys = [k for k in ("SEK", "NEV", "BCC", "SCC", "MEL") if k in shared_map]
    shared5_ref = None
    if len(shared_keys) == 5:
        col_indices = [shared_map[k] for k in shared_keys]
        mask_5 = np.isin(y, col_indices)
        if int(mask_5.sum()) >= 5:
            remap = {old_i: new_i for new_i, old_i in enumerate(col_indices)}
            y_sub = np.array([remap[int(lbl)] for lbl in y[mask_5]], dtype=int)
            p_sub = probs[mask_5][:, col_indices]
            p_sub = p_sub / np.clip(p_sub.sum(axis=1, keepdims=True), 1e-12, None)
            shared5_ref = dict(compute_medical_metrics(y_sub, p_sub, class_names=shared_keys))
            shared5_ref["n_samples"] = float(mask_5.sum())

    return {
        "n_samples": len(oof),
        "n_malignant": int(y_mal.sum()),
        "n_melanoma": int(y_mel.sum()),
        "malignant_roc_auc": mal["malignant_roc_auc"],
        "malignant_pr_auc": mal["malignant_pr_auc"],
        "malignant_pauc_80_tpr": mal["malignant_pauc_80_tpr"],
        "malignant_best_mcc": mal["malignant_best_mcc"],
        "mel_roc_auc": mel_roc,
        "mel_pr_auc": mel_pr,
        "mel_pauc_80_tpr": mel_pauc,
        "shared5": shared5_ref,
        "y_mal": y_mal,
        "p_mal": p_mal,
    }


def plot_domain_shift_summary(
    pad_df: pd.DataFrame,
    pad_results: Dict[str, Dict[str, Any]],
    isic_refs: Dict[str, Optional[Dict[str, Any]]],
    output_path: Path,
) -> Path:
    """Generuje dwupanelowy wykres (300 DPI): krzywe ROC (In-Domain vs Smartfon) + rozkład p_malignant wg diagnoz PAD-UFES-20."""
    from matplotlib.patches import Patch

    fig, (ax_roc, ax_box) = plt.subplots(1, 2, figsize=(14.6, 5.8))

    palette = {
        "DenseNet-121": "#1F77B4",
        "EfficientNet-B4": "#D62728",
    }

    # Panel A: Krzywe ROC z zaznaczonym obszarem pAUC@80%TPR
    ax_roc.axhspan(0.80, 1.00, color="#E8F4FA", alpha=0.65, label="Obszar pAUC@80%TPR")
    ax_roc.axhline(0.80, color="#5A9BD4", linestyle=":", linewidth=1.0)
    ax_roc.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1.0, label="Klasyfikator losowy")

    y_mal_pad = pad_df["is_malignant"].to_numpy(dtype=int)
    for arch_label, res in pad_results.items():
        color = palette.get(arch_label, "#2CA02C")
        ref = isic_refs.get(arch_label)
        if ref is not None:
            fpr_ref, tpr_ref, _ = roc_curve(ref["y_mal"], ref["p_mal"])
            ax_roc.plot(
                fpr_ref,
                tpr_ref,
                color=color,
                linestyle="--",
                linewidth=1.8,
                alpha=0.8,
                label=(
                    f"{arch_label} ISIC 2024 OOF "
                    f"(AUC={ref['malignant_roc_auc']:.3f}, pAUC={ref['malignant_pauc_80_tpr']:.3f})"
                ),
            )
        fpr_pad, tpr_pad, _ = roc_curve(y_mal_pad, res["p_malignant"])
        ax_roc.plot(
            fpr_pad,
            tpr_pad,
            color=color,
            linestyle="-",
            linewidth=2.2,
            label=(
                f"{arch_label} PAD-UFES-20 Zero-Shot "
                f"(AUC={res['malignant_roc_auc']:.3f}, pAUC={res['malignant_pauc_80_tpr']:.3f})"
            ),
        )

    ax_roc.set_title("A. Domain Shift: detekcja złośliwości (ROC + pAUC@80%TPR)", fontsize=10.8, fontweight="bold", pad=10)
    ax_roc.set_xlabel("False Positive Rate (1 − Specyficzność)")
    ax_roc.set_ylabel("True Positive Rate (Czułość)")
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.grid(True, linestyle=":", alpha=0.45)
    ax_roc.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel B: Rozkład p_malignant dla najlepszego modelu wizyjnego (DenseNet-121) wg 6 klas PAD-UFES-20
    primary_name = "DenseNet-121" if "DenseNet-121" in pad_results else next(iter(pad_results))
    primary_p = pad_results[primary_name]["p_malignant"]
    present_diags = [d for d in PAD_ORDER if (pad_df["diagnostic"] == d).any()]
    box_data = [primary_p[(pad_df["diagnostic"] == d).to_numpy()] for d in present_diags]
    box_labels = [f"{d}\n(n={len(arr)})" for d, arr in zip(present_diags, box_data)]
    box_colors = [
        "#E74C3C" if d in PAD_MALIGNANT_DIAGNOSTICS else ("#F39C12" if d == "ACK" else "#3498DB")
        for d in present_diags
    ]

    bp = ax_box.boxplot(
        box_data,
        tick_labels=box_labels,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.8},
    )
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.68)

    ax_box.set_title(
        f"B. Rozkład p_malignant ({primary_name} 5-fold) wg diagnozy PAD-UFES-20",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_box.set_ylabel("Prawdopodobieństwo złośliwości\n(p_BCC + p_SCC + p_MEL)")
    ax_box.set_ylim(-0.02, 1.05)
    ax_box.grid(True, axis="y", linestyle=":", alpha=0.45)
    legend_handles = [
        Patch(facecolor="#3498DB", alpha=0.68, edgecolor="#333333", label="Łagodne (NEV, SEK)"),
        Patch(facecolor="#F39C12", alpha=0.68, edgecolor="#333333", label="Przednowotworowe (ACK)"),
        Patch(facecolor="#E74C3C", alpha=0.68, edgecolor="#333333", label="Złośliwe (BCC, SCC, MEL)"),
    ]
    ax_box.legend(handles=legend_handles, loc="upper left", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Ewaluacja Zero-Shot na zdjęciach ze smartfonów (PAD-UFES-20, N=2 298) — analiza Covariate / Domain Shift",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.12, top=0.86, wspace=0.22)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def format_pad_ufes_markdown_report(
    pad_df: pd.DataFrame,
    pad_results: Dict[str, Dict[str, Any]],
    per_fold_summaries: Dict[str, Dict[str, Tuple[float, float]]],
    isic_refs: Dict[str, Optional[Dict[str, Any]]],
    figure_rel_path: str = "../figures/pad_ufes_20_domain_shift.png",
) -> str:
    """Generuje gotowy raport Markdown z liczbami do sekcji „Ograniczenia Modelu” raportu końcowego."""
    n_total = len(pad_df)
    n_mal = int(pad_df["is_malignant"].sum())
    n_mel = int(pad_df["is_melanoma"].sum())
    diag_counts = pad_df["diagnostic"].value_counts().to_dict()

    lines: List[str] = [
        "# Ewaluacja Zero-Shot na zbiorze zdjęć ze smartfonów (PAD-UFES-20) — Analiza Covariate / Domain Shift",
        "",
        "## Charakterystyka zbioru zewnętrznego i źródła przesunięcia domenowego",
        "",
        f"- **Zbiór testowy (zero-shot, bez żadnego douczania):** `PAD-UFES-20` (**N = {n_total:,}** zdjęć klinicznych wykonanych aparatami różnych smartfonów).",
        f"- **Rozkład diagnoz:** "
        + ", ".join(f"`{k}`: {diag_counts.get(k, 0)}" for k in PAD_ORDER if diag_counts.get(k, 0) > 0)
        + f" (łącznie nowotwory złośliwe `BCC+SCC+MEL`: **{n_mal:,}** / **{100.0 * n_mal / n_total:.1f}%**, w tym czerniak `MEL`: **{n_mel}**).",
        "- **Przesunięcie kowariantów (*Covariate Shift*):** modele trenowano wyłącznie na zestandaryzowanych, niskorozdzielczych wycinkach 3D Total Body Photography (**ISIC 2024**, stałe oświetlenie bez refleksów, mediana `133×133 px`), natomiast `PAD-UFES-20` to niekontrolowane fotografie makro ze smartfonów (zmienny balans bieli, cienie, głębia ostrości, tło, odległość od skóry).",
        "- **Przesunięcie rozkładu klas (*Prior / Label Shift*):** w ISIC 2024 nowotwory złośliwe stanowią `0.12%` puli (1:800), podczas gdy w klinicznej kohortcie PAD-UFES-20 aż **`47.4%`**. Co więcej, w PAD-UFES-20 dominują raki skóry (`BCC` 845, `SCC` 192) oraz nieobecne w 7-klasowym schemacie ISIC 2024 rogowacenie słoneczne (`ACK` 730).",
        "- **Ograniczenie multimodalne:** nasz najsilniejszy meta-klasyfikator **Late Fusion (`HistGradientBoosting`, `ROC-AUC = 0.9475`)** wykorzystuje 32 cechy morfometrii 3D-TBP (`tbp_lv_*`), które nie są dostępne na zwykłych zdjęciach ze smartfona — dlatego w scenariuszu mobilnym system musi opierać się wyłącznie na modelach wizyjnych CNN (lub osobnym, lekkim meta-klasyfikatorze na podstawowych cechach demograficznych).",
        "",
        f"![Analiza Domain Shift PAD-UFES-20]({figure_rel_path})",
        "",
        "## Porównanie ilościowe: In-Domain (ISIC 2024 5-fold OOF) vs Zero-Shot Smartfony (PAD-UFES-20)",
        "",
        "| Architektura | Domena / Zbiór | N próbek | Malignant ROC-AUC | pAUC@80%TPR (max 0.20) | Malignant PR-AUC* | Malignant Best MCC | MEL ROC-AUC | MEL pAUC@80%TPR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for arch_label, res in pad_results.items():
        ref = isic_refs.get(arch_label)
        if ref is not None:
            lines.append(
                f"| **{arch_label}** | ISIC 2024 (In-Domain OOF) | {ref['n_samples']:,} | "
                f"{ref['malignant_roc_auc']:.4f} | {ref['malignant_pauc_80_tpr']:.4f} | "
                f"{ref['malignant_pr_auc']:.4f} | {ref['malignant_best_mcc']:.4f} | "
                f"{ref['mel_roc_auc']:.4f} | {ref['mel_pauc_80_tpr']:.4f} |"
            )
        lines.append(
            f"| **{arch_label}** | **PAD-UFES-20 (Zero-Shot 5-fold ens.)** | **{res['n_samples']:,}** | "
            f"**{res['malignant_roc_auc']:.4f}** | **{res['malignant_pauc_80_tpr']:.4f}** | "
            f"**{res['malignant_pr_auc']:.4f}** | **{res['malignant_best_mcc']:.4f}** | "
            f"**{res['mel_roc_auc']:.4f}** | **{res['mel_pauc_80_tpr']:.4f}** |"
        )
        if ref is not None:
            d_roc = res["malignant_roc_auc"] - ref["malignant_roc_auc"]
            d_pauc = res["malignant_pauc_80_tpr"] - ref["malignant_pauc_80_tpr"]
            d_mel_roc = res["mel_roc_auc"] - ref["mel_roc_auc"]
            d_mel_pauc = res["mel_pauc_80_tpr"] - ref["mel_pauc_80_tpr"]
            lines.append(
                f"| *{arch_label} (Δ Domain Shift)* | *PAD-UFES-20 − ISIC 2024* | — | "
                f"*{d_roc:+.4f}* | *{d_pauc:+.4f}* | —* | —* | "
                f"*{d_mel_roc:+.4f}* | *{d_mel_pauc:+.4f}* |"
            )

    lines.extend(
        [
            "",
            "*\\*Uwaga: `PR-AUC` i `MCC` silnie zależą od częstości bazowej klasy pozytywnej (prevalencja złośliwych rośnie z `0.12%` w ISIC 2024 do `47.4%` w PAD-UFES-20), dlatego rzetelną, niezależną od proporcji klas miarą spadku jakości przy zmianie kamery są **`ROC-AUC`** oraz **`pAUC@80%TPR`**.*",
            "",
            "## Stabilność po pojedynczych foldach (średnia ± std z 5 modeli foldowych na PAD-UFES-20)",
            "",
            "| Architektura | Malignant ROC-AUC (mean ± std) | pAUC@80%TPR (mean ± std) | MEL ROC-AUC (mean ± std) | Podzbiór z biopsją (`biopsed=True`) ROC-AUC |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for arch_label, res in pad_results.items():
        stats = per_fold_summaries.get(arch_label, {})
        roc_m, roc_s = stats.get("malignant_roc_auc", (res["malignant_roc_auc"], 0.0))
        pauc_m, pauc_s = stats.get("malignant_pauc_80_tpr", (res["malignant_pauc_80_tpr"], 0.0))
        mel_m, mel_s = stats.get("mel_roc_auc", (res["mel_roc_auc"], 0.0))
        bio_roc = (
            f"{res['biopsed_malignant_roc_auc']:.4f}"
            if res.get("biopsed_malignant_roc_auc") is not None
            else "—"
        )
        lines.append(
            f"| **{arch_label}** | {roc_m:.4f} ± {roc_s:.4f} | {pauc_m:.4f} ± {pauc_s:.4f} | "
            f"{mel_m:.4f} ± {mel_s:.4f} | {bio_roc} |"
        )

    # Tabela 5 wspólnych klas (SEK, NEV, BCC, SCC, MEL)
    if any(res.get("shared5") is not None for res in pad_results.values()):
        lines.extend(
            [
                "",
                "## Ewaluacja wieloklasowa na 5 wspólnych podtypach (`SEK`, `NEV`, `BCC`, `SCC`, `MEL`, bez `ACK`)",
                "",
                "| Architektura | Domena | N | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Czułość MEL |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arch_label, res in pad_results.items():
            ref = isic_refs.get(arch_label)
            if ref is not None and ref.get("shared5") is not None:
                s5r = ref["shared5"]
                lines.append(
                    f"| {arch_label} | ISIC 2024 (5 wspólnych klas) | {int(s5r['n_samples']):,} | "
                    f"{s5r['roc_auc_ovr']:.4f} | {s5r['pr_auc_macro']:.4f} | {s5r['mcc']:.4f} | "
                    f"{s5r['f1_macro']:.4f} | {s5r['sensitivity_MEL']:.4f} |"
                )
            if res.get("shared5") is not None:
                s5 = res["shared5"]
                lines.append(
                    f"| **{arch_label}** | **PAD-UFES-20 Zero-Shot (5 klas)** | **{int(s5['n_samples']):,}** | "
                    f"**{s5['roc_auc_ovr']:.4f}** | **{s5['pr_auc_macro']:.4f}** | **{s5['mcc']:.4f}** | "
                    f"**{s5['f1_macro']:.4f}** | **{s5['sensitivity_MEL']:.4f}** |"
                )

    # Tabela per diagnoza PAD-UFES-20 dla głównego modelu (DenseNet-121)
    primary_name = "DenseNet-121" if "DenseNet-121" in pad_results else next(iter(pad_results))
    primary_res = pad_results[primary_name]
    lines.extend(
        [
            "",
            f"## Rozkład predykcji `{primary_name}` (5-fold ensemble) per diagnoza PAD-UFES-20",
            "",
            "| Diagnoza PAD-UFES-20 | Kategoria | N | Średnie `p_malignant` | Mediana `p_malignant` | Średnie `p_MEL` | Odsetek alarmów (`p_mal ≥ 0.5`) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for diag in PAD_ORDER:
        dstat = primary_res["per_diagnostic"].get(diag)
        if not dstat:
            continue
        cat = "Złośliwa" if diag in PAD_MALIGNANT_DIAGNOSTICS else ("Przednowotworowa" if diag == "ACK" else "Łagodna")
        lines.append(
            f"| `{diag}` | {cat} | {int(dstat['count'])} | {dstat['p_mal_mean']:.4f} | "
            f"{dstat['p_mal_median']:.4f} | {dstat['p_mel_mean']:.4f} | "
            f"{100.0 * dstat['pred_malignant_rate_05']:.1f}% |"
        )

    # Gotowy akapit podsumowujący do sekcji „Ograniczenia Modelu”
    dn_res = pad_results.get("DenseNet-121", primary_res)
    dn_ref = isic_refs.get("DenseNet-121")
    drop_str = ""
    if dn_ref is not None:
        drop_roc = dn_res["malignant_roc_auc"] - dn_ref["malignant_roc_auc"]
        drop_pauc = dn_res["malignant_pauc_80_tpr"] - dn_ref["malignant_pauc_80_tpr"]
        drop_str = (
            f" W porównaniu z ewaluacją wewnątrzdomenową ISIC 2024 OOF (`ROC-AUC = {dn_ref['malignant_roc_auc']:.4f}`, "
            f"`pAUC@80%TPR = {dn_ref['malignant_pauc_80_tpr']:.4f}`) oznacza to wyraźny spadek jakości "
            f"(**`Δ ROC-AUC = {drop_roc:+.4f}`**, **`Δ pAUC@80%TPR = {drop_pauc:+.4f}`**)."
        )

    lines.extend(
        [
            "",
            "## Wnioski do sekcji „Ograniczenia Modelu”",
            "",
            f"1. **Wyraźny efekt *Covariate / Domain Shift* przy przejściu z 3D-TBP na smartfon:** "
            f"w ewaluacji zero-shot na {n_total:,} zdjęciach ze smartfonów (`PAD-UFES-20`) 5-foldowy zespół "
            f"`{primary_name}` osiągnął binarne `Malignant ROC-AUC = {dn_res['malignant_roc_auc']:.4f}`, "
            f"`pAUC@80%TPR = {dn_res['malignant_pauc_80_tpr']:.4f}` (z 0.20) oraz `MEL ROC-AUC = {dn_res['mel_roc_auc']:.4f}`."
            f"{drop_str}",
            "2. **Konieczność adaptacji domenowej przed wdrożeniem mobilnym:** zmiana optyki, oświetlenia, odległości fotografowania oraz nieobecność wystandaryzowanych cech 3D-TBP (`tbp_lv_*`) sprawiają, że model wytrenowany wyłącznie na ISIC 2024 nie powinien być używany bezpośrednio do diagnostyki ze zwykłego telefonu bez etapu dostrajania (*fine-tuning* na danych smartfonowych) i rekalibracji progu decyzyjnego.",
            "3. **Przewaga rozróżniania czerniaka nad zmianami niebarwnikowymi:** w obrazach mobilnych model najlepiej odróżnia silnie wybarwione czerniaki (`MEL`) od łagodnych znamion, natomiast największe nakładanie się rozkładów ryzyka dotyczy rogowacenia słonecznego (`ACK`) i niebarwnikowych raków skóry (`BCC`/`SCC`), które na smartfonie bez dermatoskopu mają bardzo zbliżoną teksturę.",
            "",
        ]
    )

    return "\n".join(lines).rstrip() + "\n"


def _discover_fold_checkpoints(
    architecture: str,
    weights_dir: Path,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
) -> List[Path]:
    found: List[Path] = []
    for f in folds:
        ckpt = resolve_fold_weights_path(fold=f, architecture=architecture, weights_dir=weights_dir)
        if ckpt is not None and ckpt not in found:
            found.append(ckpt)
    return found


def run_pad_ufes_evaluation(
    pad_dir: Path = DEFAULT_PAD_DIR,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    densenet_dir: Path = DEFAULT_DENSENET_DIR,
    efficientnet_dir: Optional[Path] = DEFAULT_EFFNET_DIR,
    densenet_oof_path: Optional[Path] = DEFAULT_DENSENET_OOF,
    efficientnet_oof_path: Optional[Path] = DEFAULT_EFFNET_OOF,
    output_report: Path = DEFAULT_REPORT_PATH,
    output_figure: Path = DEFAULT_FIGURE_PATH,
    output_csv: Path = DEFAULT_CSV_PATH,
    img_size: int = 160,
    batch_size: int = 64,
    num_workers: int = 4,
    device: Optional[torch.device] = None,
) -> Dict[str, Path]:
    """Uruchamia pełną ewaluację zero-shot PAD-UFES-20 i zapisuje raport MD, CSV oraz wykres PNG."""
    t0 = time.perf_counter()
    pad_df = load_pad_ufes_metadata(pad_dir)
    class_names = infer_class_names(metadata_path)
    resolved_device = device or get_device()

    print(
        f"Wczytano PAD-UFES-20: {len(pad_df):,} zdjęć ({pad_df['is_malignant'].sum():,} złośliwych, "
        f"{pad_df['is_melanoma'].sum()} MEL) | urządzenie: {resolved_device}"
    )

    arch_configs: List[Tuple[str, str, Path, Optional[Path]]] = [
        ("DenseNet-121", "densenet121", densenet_dir, densenet_oof_path),
    ]
    if efficientnet_dir is not None and efficientnet_dir.is_dir():
        arch_configs.append(
            ("EfficientNet-B4", "efficientnet_b4", efficientnet_dir, efficientnet_oof_path)
        )

    pad_results: Dict[str, Dict[str, Any]] = {}
    per_fold_summaries: Dict[str, Dict[str, Tuple[float, float]]] = {}
    isic_refs: Dict[str, Optional[Dict[str, Any]]] = {}
    csv_rows: List[Dict[str, Any]] = []

    for arch_label, arch_key, w_dir, oof_p in arch_configs:
        ckpts = _discover_fold_checkpoints(arch_key, w_dir)
        if not ckpts:
            print(f"[WARN] Pominięto {arch_label}: brak checkpointów w {w_dir}.")
            continue

        print(f"\n===== Zero-Shot PAD-UFES-20: {arch_label} ({len(ckpts)} foldów) =====")
        ens_probs, fold_probs_list = predict_pad_ufes_ensemble(
            df=pad_df,
            weights_paths=ckpts,
            architecture=arch_key,
            num_classes=len(class_names),
            img_size=img_size,
            batch_size=batch_size,
            num_workers=num_workers,
            device=resolved_device,
        )
        ens_metrics = compute_pad_ufes_metrics(pad_df, ens_probs, class_names)
        pad_results[arch_label] = ens_metrics

        fold_metrics_list = [
            compute_pad_ufes_metrics(pad_df, fp, class_names) for fp in fold_probs_list
        ]
        per_fold_summaries[arch_label] = {
            metric_key: (
                float(np.mean([fm[metric_key] for fm in fold_metrics_list])),
                float(np.std([fm[metric_key] for fm in fold_metrics_list], ddof=0)),
            )
            for metric_key in ("malignant_roc_auc", "malignant_pauc_80_tpr", "mel_roc_auc")
        }

        ref_metrics = (
            compute_isic2024_reference_metrics(oof_p, class_names)
            if (oof_p is not None and oof_p.is_file())
            else None
        )
        isic_refs[arch_label] = ref_metrics

        print(
            f"  [Ensemble {arch_label}] Malignant ROC-AUC={ens_metrics['malignant_roc_auc']:.4f} | "
            f"pAUC@80%TPR={ens_metrics['malignant_pauc_80_tpr']:.4f} | "
            f"PR-AUC={ens_metrics['malignant_pr_auc']:.4f} | "
            f"Best MCC={ens_metrics['malignant_best_mcc']:.4f} | "
            f"MEL ROC-AUC={ens_metrics['mel_roc_auc']:.4f}"
        )

        csv_rows.append(
            {
                "architecture": arch_label,
                "domain": "PAD-UFES-20_zero_shot_ensemble",
                "n_samples": ens_metrics["n_samples"],
                "malignant_roc_auc": ens_metrics["malignant_roc_auc"],
                "malignant_pauc_80_tpr": ens_metrics["malignant_pauc_80_tpr"],
                "malignant_pr_auc": ens_metrics["malignant_pr_auc"],
                "malignant_best_mcc": ens_metrics["malignant_best_mcc"],
                "mel_roc_auc": ens_metrics["mel_roc_auc"],
                "mel_pr_auc": ens_metrics["mel_pr_auc"],
                "mel_pauc_80_tpr": ens_metrics["mel_pauc_80_tpr"],
                "biopsed_malignant_roc_auc": ens_metrics["biopsed_malignant_roc_auc"],
                "shared5_roc_auc_ovr": (
                    ens_metrics["shared5"]["roc_auc_ovr"] if ens_metrics["shared5"] else None
                ),
                "shared5_mcc": (
                    ens_metrics["shared5"]["mcc"] if ens_metrics["shared5"] else None
                ),
            }
        )
        if ref_metrics is not None:
            csv_rows.append(
                {
                    "architecture": arch_label,
                    "domain": "ISIC_2024_in_domain_OOF",
                    "n_samples": ref_metrics["n_samples"],
                    "malignant_roc_auc": ref_metrics["malignant_roc_auc"],
                    "malignant_pauc_80_tpr": ref_metrics["malignant_pauc_80_tpr"],
                    "malignant_pr_auc": ref_metrics["malignant_pr_auc"],
                    "malignant_best_mcc": ref_metrics["malignant_best_mcc"],
                    "mel_roc_auc": ref_metrics["mel_roc_auc"],
                    "mel_pr_auc": ref_metrics["mel_pr_auc"],
                    "mel_pauc_80_tpr": ref_metrics["mel_pauc_80_tpr"],
                    "biopsed_malignant_roc_auc": None,
                    "shared5_roc_auc_ovr": (
                        ref_metrics["shared5"]["roc_auc_ovr"] if ref_metrics["shared5"] else None
                    ),
                    "shared5_mcc": (
                        ref_metrics["shared5"]["mcc"] if ref_metrics["shared5"] else None
                    ),
                }
            )

    if not pad_results:
        raise RuntimeError("Nie udało się zewaluować żadnego modelu na PAD-UFES-20.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(csv_rows).to_csv(output_csv, index=False)

    saved_fig = plot_domain_shift_summary(
        pad_df=pad_df,
        pad_results=pad_results,
        isic_refs=isic_refs,
        output_path=output_figure,
    )

    try:
        fig_rel = str(Path("..") / saved_fig.resolve().relative_to(PROJECT_ROOT.resolve()))
    except (ValueError, OSError):
        fig_rel = str(saved_fig)

    md_text = format_pad_ufes_markdown_report(
        pad_df=pad_df,
        pad_results=pad_results,
        per_fold_summaries=per_fold_summaries,
        isic_refs=isic_refs,
        figure_rel_path=fig_rel,
    )
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(md_text, encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"\n[SUCCESS] Ewaluacja PAD-UFES-20 zakończona w {elapsed:.1f}s.")
    print(f"[SUCCESS] Raport: {output_report}")
    print(f"[SUCCESS] Tabela CSV: {output_csv}")
    print(f"[SUCCESS] Wykres: {saved_fig}")
    return {"report": output_report, "csv": output_csv, "figure": saved_fig}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ewaluacja zero-shot (Covariate / Domain Shift) wytrenowanych modeli ISIC 2024 na zbiorze PAD-UFES-20."
    )
    parser.add_argument("--pad-dir", type=Path, default=DEFAULT_PAD_DIR)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--densenet-dir", type=Path, default=DEFAULT_DENSENET_DIR)
    parser.add_argument("--efficientnet-dir", type=Path, default=DEFAULT_EFFNET_DIR)
    parser.add_argument("--skip-efficientnet", action="store_true")
    parser.add_argument("--densenet-oof", type=Path, default=DEFAULT_DENSENET_OOF)
    parser.add_argument("--efficientnet-oof", type=Path, default=DEFAULT_EFFNET_OOF)
    parser.add_argument("--output-report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--output-figure", type=Path, default=DEFAULT_FIGURE_PATH)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device) if args.device else None
    run_pad_ufes_evaluation(
        pad_dir=args.pad_dir,
        metadata_path=args.metadata_path,
        densenet_dir=args.densenet_dir,
        efficientnet_dir=None if args.skip_efficientnet else args.efficientnet_dir,
        densenet_oof_path=args.densenet_oof,
        efficientnet_oof_path=None if args.skip_efficientnet else args.efficientnet_oof,
        output_report=args.output_report,
        output_figure=args.output_figure,
        output_csv=args.output_csv,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
