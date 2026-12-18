#!/usr/bin/env python3
"""
Jednorazowa, rygorystyczna ewaluacja końcowa na odłożonym zbiorze testowym ISIC 2024
(`split == 'test'`, N = 80 199 obrazów, 207 całkowicie niewidzianych pacjentów).

Protokół zero-leakage:
1. Weryfikuje rozłączność `patient_id` między `train_val` a `test` (0 wspólnych pacjentów).
2. Wykonuje deterministyczną inferencję 5-foldowego zespołu `DenseNet-121` oraz `EfficientNet-B4`
   w jednym przebiegu DataLoadera na akceleratorze MPS/CUDA/CPU.
3. Wyznacza wewnątrzpacjenckie cechy `Ugly Duckling` ściśle wewnątrz pacjentów zbioru testowego.
4. Ewaluuje zamrożony finalny meta-klasyfikator `models/meta_classifier_best.joblib` (wytrenowany
   wyłącznie na `train_val`) z zamrożonym mnożnikiem kalibracji z 5-fold CV
   (`reports/optuna_best_params.json`, bez jakiegokolwiek strojenia na zbiorze testowym).
5. Zapisuje:
   - `reports/test_set_evaluation.md`
   - `reports/test_set_metrics.csv`
   - `reports/test_set_predictions_summary.json`
   - `figures/test_set_evaluation.png` oraz wektorowy `figures/report_pdf/test_set_evaluation.pdf`
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_curve
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import get_pad_to_16_transforms
from src.models.feature_fusion import (
    DEFAULT_CATEGORICAL_CLINICAL_COLS,
    DEFAULT_NUMERIC_CLINICAL_COLS,
    _sanitize_dataframe_dtypes,
    add_ugly_duckling_features,
    detect_tbp_numeric_columns,
)
from src.models.gradcam_analysis import infer_class_names, load_model, resolve_fold_weights_path
from src.models.late_fusion import build_clinical_only_pipeline
from src.models.shap_analysis import _align_pipeline_input
from src.utils.device_check import get_device
from src.utils.metrics import (
    apply_majority_prior_scale,
    compute_biopsied_subset_metrics,
    compute_malignant_binary_metrics,
    compute_medical_metrics,
)

DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "splits_metadata.csv"
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "ISIC_2024_Training_Input"
DEFAULT_DENSENET_DIR = PROJECT_ROOT / "models"
DEFAULT_EFFNET_DIR = PROJECT_ROOT / "models" / "efficientnet_b4"
DEFAULT_META_MODEL_PATH = PROJECT_ROOT / "models" / "meta_classifier_best.joblib"
DEFAULT_OPTUNA_PARAMS_PATH = PROJECT_ROOT / "reports" / "optuna_best_params.json"
DEFAULT_REPORT_MD = PROJECT_ROOT / "reports" / "test_set_evaluation.md"
DEFAULT_REPORT_CSV = PROJECT_ROOT / "reports" / "test_set_metrics.csv"
DEFAULT_SUMMARY_JSON = PROJECT_ROOT / "reports" / "test_set_predictions_summary.json"
DEFAULT_FIG_PNG = PROJECT_ROOT / "figures" / "test_set_evaluation.png"
DEFAULT_FIG_PDF = PROJECT_ROOT / "figures" / "report_pdf" / "test_set_evaluation.pdf"


class ISICTestImageDataset(Dataset):
    """Lekki Dataset do szybkiej inferencji na zbiorze testowym ISIC 2024."""

    def __init__(self, image_paths: Sequence[str], img_size: int = 160) -> None:
        self.image_paths = list(image_paths)
        self.transform = get_pad_to_16_transforms(max_size=img_size, pad_to_square=True)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.image_paths[idx]) as im:
            img = np.asarray(im.convert("RGB"))
        return self.transform(image=img)["image"]


def predict_ensemble_single_pass(
    image_paths: Sequence[str],
    weights_paths: Sequence[Path],
    architecture: str,
    num_classes: int,
    img_size: int = 160,
    batch_size: int = 128,
    num_workers: int = 4,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Inferencja 5-foldowego zespołu CNN w jednym przebiegu DataLoadera."""
    resolved_device = device or get_device()
    dataset = ISICTestImageDataset(image_paths=image_paths, img_size=img_size)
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
    for m in models:
        m.eval()

    per_fold_chunks: List[List[np.ndarray]] = [[] for _ in models]
    n_batches = len(loader)
    t0 = time.perf_counter()
    with torch.no_grad():
        for b_idx, batch in enumerate(loader, 1):
            batch = batch.to(resolved_device)
            for m_idx, model in enumerate(models):
                probs = torch.softmax(model(batch), dim=1).cpu().numpy()
                per_fold_chunks[m_idx].append(probs)
            if b_idx % 100 == 0 or b_idx == n_batches:
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{architecture}] batch {b_idx}/{n_batches} "
                    f"({100.0 * b_idx / n_batches:.1f}%) — {elapsed:.1f}s",
                    flush=True,
                )

    per_fold_probs = [
        np.concatenate(chunks, axis=0).astype(np.float64) for chunks in per_fold_chunks
    ]
    ensemble_probs = np.mean(np.stack(per_fold_probs, axis=0), axis=0)
    return ensemble_probs, per_fold_probs


def prepare_clinical_frame(
    df: pd.DataFrame,
    prob_cols: Sequence[str],
    cnn_probs: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Przygotowuje ramkę cech dokładnie zgodną ze schematem `meta_classifier_best.joblib`."""
    out = df.copy().reset_index(drop=True)
    if "age_approx" in out.columns:
        out["age_is_missing"] = out["age_approx"].isna().astype(np.float64)
    if "sex" in out.columns:
        sex_s = out["sex"].astype("object")
        sex_missing = sex_s.isna() | (sex_s.astype(str).str.strip().str.lower().isin({"", "nan", "unknown", "none"}))
        out["sex_is_missing"] = sex_missing.astype(np.float64)

    if cnn_probs is not None:
        for idx, col in enumerate(prob_cols):
            out[col] = cnn_probs[:, idx]

    out, ud_cols = add_ugly_duckling_features(
        out,
        prob_cols=list(prob_cols) if cnn_probs is not None else [],
        group_col="patient_id",
    )

    tbp_cols = detect_tbp_numeric_columns(out)
    num_cols = list(
        dict.fromkeys(
            c
            for c in list(DEFAULT_NUMERIC_CLINICAL_COLS) + list(tbp_cols) + list(ud_cols)
            if c in out.columns
        )
    )
    cat_cols = [c for c in DEFAULT_CATEGORICAL_CLINICAL_COLS if c in out.columns]
    out = _sanitize_dataframe_dtypes(out, num_cols=num_cols, cat_cols=cat_cols)
    return out, num_cols, cat_cols


def plot_test_evaluation(
    y_test: np.ndarray,
    class_names: Sequence[str],
    curves_data: Sequence[Tuple[str, np.ndarray, str, str, float]],
    final_cal_probs: np.ndarray,
    prior_scale: float,
    out_png: Path,
    out_pdf: Path,
) -> None:
    """Generuje 2-panelowy wykres wyników końcowych na zbiorze testowym (PNG + wektorowy PDF)."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
    })

    y_mal = np.isin(y_test, [4, 5, 6]).astype(np.int64)
    y_pred = final_cal_probs.argmax(axis=1)
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm / np.maximum(1, cm.sum(axis=1, keepdims=True))

    short_names = [
        "Benign\n(unspec.)",
        "Benign\nepiderm.",
        "Benign\nmelanoc.",
        "Indeterm.\nmelanoc.",
        "Malignant\n(BCC)",
        "Malignant\n(SCC)",
        "Melanoma\n(MEL)",
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.7), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    ax1.axhspan(0.80, 1.00, color="#1f4e79", alpha=0.07, label="Obszar kliniczny TPR ≥ 0,80 (pAUC)")
    ax1.axhline(0.80, color="#1f4e79", linestyle="--", linewidth=1.0, alpha=0.6)

    for label, probs_full, color, ls, lw in curves_data:
        mal_score = probs_full[:, [4, 5, 6]].sum(axis=1)
        fpr, tpr, _ = roc_curve(y_mal, mal_score)
        bm = compute_malignant_binary_metrics(y_test, probs_full, class_names)
        auc_v = bm["malignant_roc_auc"]
        pauc_v = bm["malignant_pauc_80_tpr"]
        ax1.plot(
            fpr,
            tpr,
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{label}\n(AUC = {auc_v:.4f} | pAUC = {pauc_v:.4f})",
        )
        if label.startswith("Late Fusion"):
            mask = tpr >= 0.80
            ax1.fill_between(fpr[mask], 0.80, tpr[mask], color="#1f4e79", alpha=0.22)

    ax1.plot([0, 1], [0, 1], color="#999999", linestyle=":", linewidth=1.0)
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(-0.01, 1.02)
    ax1.set_xlabel("Odsetek wyników fałszywie dodatnich (FPR = 1 − Specyficzność)")
    ax1.set_ylabel("Czułość detekcji złośliwości (TPR = Sensitivity)")
    ax1.set_title(f"(A) Krzywe ROC i pAUC@80%TPR — Zbiór Testowy (N = {len(y_test):,})".replace(",", " "))
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    im = ax2.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.044, pad=0.03)
    cbar.set_label("Czułość wierszowa (Recall)", fontsize=9.5)

    ax2.set_xticks(range(len(short_names)))
    ax2.set_yticks(range(len(short_names)))
    ax2.set_xticklabels(short_names, fontsize=8.3, rotation=28, ha="right")
    ax2.set_yticklabels(short_names, fontsize=8.5)
    ax2.set_xlabel(f"Klasa przewidziana (Late Fusion GBDT+Optuna, zamrożony s = {prior_scale:.3f})".replace(".", ","))
    ax2.set_ylabel("Klasa rzeczywista (iddx_2)")
    ax2.set_title(f"(B) Macierz pomyłek 7 klas — Zbiór Testowy (N = {len(y_test):,})".replace(",", " "))

    for i in range(len(short_names)):
        for j in range(len(short_names)):
            val = cm_norm[i, j]
            cnt = cm[i, j]
            txt_color = "white" if val > 0.50 else "#1a1a1a"
            cnt_str = f"{cnt:,}".replace(",", " ")
            ax2.text(
                j,
                i,
                f"{val * 100:.1f}%\n({cnt_str})",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=7.5,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout(w_pad=2.2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ewaluacja końcowa na odłożonym zbiorze testowym ISIC 2024.")
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--densenet-dir", type=Path, default=DEFAULT_DENSENET_DIR)
    parser.add_argument("--effnet-dir", type=Path, default=DEFAULT_EFFNET_DIR)
    parser.add_argument("--meta-model-path", type=Path, default=DEFAULT_META_MODEL_PATH)
    parser.add_argument("--optuna-params-path", type=Path, default=DEFAULT_OPTUNA_PARAMS_PATH)
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "test_eval_cache",
    )
    args = parser.parse_args()

    t_global = time.perf_counter()
    device = torch.device(args.device) if args.device else get_device()
    print(f"Urządzenie obliczeniowe: {device}", flush=True)

    meta_df = pd.read_csv(args.metadata_path, low_memory=False)
    train_df = meta_df[meta_df["split"] != "test"].copy().reset_index(drop=True)
    test_df = meta_df[meta_df["split"] == "test"].copy().reset_index(drop=True)

    # Zero-leakage assertion
    overlap_patients = set(train_df["patient_id"].astype(str)).intersection(
        set(test_df["patient_id"].astype(str))
    )
    if overlap_patients:
        raise RuntimeError(f"WYKRYTO PRZECIEK PACJENTÓW między train_val i test: {len(overlap_patients)}")

    class_names = infer_class_names(args.metadata_path)
    num_classes = len(class_names)
    y_train = train_df["target"].to_numpy(dtype=np.int64)
    y_test = test_df["target"].to_numpy(dtype=np.int64)
    n_test_patients = test_df["patient_id"].nunique()
    print(
        f"Zbiór testowy: N = {len(test_df):,} obrazów | {n_test_patients} pacjentów | "
        f"0 wspólnych pacjentów z train_val | {num_classes} klas.",
        flush=True,
    )

    image_paths = [str(args.images_dir / f"{iid}.jpg") for iid in test_df["isic_id"].astype(str)]
    if not Path(image_paths[0]).is_file():
        raise FileNotFoundError(f"Brak pliku obrazu testowego: {image_paths[0]}")

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    dn_cache = args.cache_dir / "densenet121_test_probs.npz"
    eff_cache = args.cache_dir / "efficientnet_b4_test_probs.npz"

    # 1. DenseNet-121 5-fold ensemble inference (z cache)
    if dn_cache.is_file():
        print(f"Wczytano zapisane predykcje DenseNet-121 z cache: {dn_cache}", flush=True)
        npz = np.load(dn_cache)
        dn_ens_probs = npz["ensemble_probs"]
        dn_fold_probs = [npz["per_fold_probs"][i] for i in range(npz["per_fold_probs"].shape[0])]
    else:
        dn_ckpts = [args.densenet_dir / f"DenseNet-121_fold{f}.pth" for f in range(5)]
        print(f"Inferencja DenseNet-121 (5 foldów) na {len(test_df):,} obrazach...", flush=True)
        dn_ens_probs, dn_fold_probs = predict_ensemble_single_pass(
            image_paths=image_paths,
            weights_paths=dn_ckpts,
            architecture="densenet121",
            num_classes=num_classes,
            img_size=args.img_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
        np.savez_compressed(
            dn_cache,
            ensemble_probs=dn_ens_probs,
            per_fold_probs=np.stack(dn_fold_probs, axis=0),
        )
        print(f"Zapisano cache DenseNet-121: {dn_cache}", flush=True)

    # 2. EfficientNet-B4 5-fold ensemble inference (z cache)
    if eff_cache.is_file():
        print(f"Wczytano zapisane predykcje EfficientNet-B4 z cache: {eff_cache}", flush=True)
        npz = np.load(eff_cache)
        eff_ens_probs = npz["ensemble_probs"]
        eff_fold_probs = [npz["per_fold_probs"][i] for i in range(npz["per_fold_probs"].shape[0])]
    else:
        eff_ckpts = [
            args.effnet_dir / f"fold_{f}" / f"EfficientNet-B4_fold{f}.pth" for f in range(5)
        ]
        print(f"Inferencja EfficientNet-B4 (5 foldów) na {len(test_df):,} obrazach...", flush=True)
        eff_ens_probs, eff_fold_probs = predict_ensemble_single_pass(
            image_paths=image_paths,
            weights_paths=eff_ckpts,
            architecture="efficientnet_b4",
            num_classes=num_classes,
            img_size=args.img_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
        np.savez_compressed(
            eff_cache,
            ensemble_probs=eff_ens_probs,
            per_fold_probs=np.stack(eff_fold_probs, axis=0),
        )
        print(f"Zapisano cache EfficientNet-B4: {eff_cache}", flush=True)

    # 3. Load frozen meta_classifier_best.joblib & Optuna frozen calibration multiplier
    meta_pipe = joblib.load(args.meta_model_path)
    with open(args.optuna_params_path, "r", encoding="utf-8") as f:
        optuna_info = json.load(f)
    frozen_prior_scale = float(optuna_info["majority_prior_scale_median"])
    maj_cls_idx = int(optuna_info.get("majority_class_idx", 0))
    frozen_mal_thresh = float(optuna_info["best_malignant_metrics"].get("malignant_best_threshold", 0.03))

    prep = meta_pipe.named_steps["preprocessor"]
    prob_cols = list(prep.transformers_[0][2])
    meta_required_features = (
        list(prep.transformers_[0][2])
        + list(prep.transformers_[1][2])
        + list(prep.transformers_[2][2])
    )
    meta_expected_cols = list(getattr(prep, "feature_names_in_", meta_required_features))

    # 4. Clinical-only GBDT fit on 100% train_val -> evaluate on test
    print("Trening referencyjnego modelu 'Tylko klinika (GBDT)' na 100% train_val -> ewaluacja na test...", flush=True)
    train_clin_df, clin_num_cols, clin_cat_cols = prepare_clinical_frame(train_df, prob_cols, cnn_probs=None)
    test_clin_df, _, _ = prepare_clinical_frame(test_df, prob_cols, cnn_probs=None)
    clin_clf = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=4,
        min_samples_leaf=50,
        l2_regularization=10.0,
        learning_rate=0.05,
        random_state=42,
    )
    clin_pipe = build_clinical_only_pipeline(clin_clf, clin_num_cols, clin_cat_cols)
    clin_pipe.fit(train_clin_df, y_train)
    clin_raw_probs = clin_pipe.predict_proba(test_clin_df).astype(np.float64)
    clin_cal_probs = apply_majority_prior_scale(clin_raw_probs, scale=frozen_prior_scale, majority_class=maj_cls_idx)

    # 5. Frozen Late Fusion GBDT+Optuna evaluation on test (using 5-fold DenseNet-121 ensemble probs)
    print("Inferencja zamrożonego meta-klasyfikatora Late Fusion (GBDT + Optuna) na zbiorze testowym...", flush=True)
    test_fusion_df, _, _ = prepare_clinical_frame(test_df, prob_cols, cnn_probs=dn_ens_probs)
    X_test_fusion = _align_pipeline_input(test_fusion_df, meta_expected_cols, meta_required_features)
    lf_raw_probs = meta_pipe.predict_proba(X_test_fusion).astype(np.float64)
    lf_cal_probs = apply_majority_prior_scale(lf_raw_probs, scale=frozen_prior_scale, majority_class=maj_cls_idx)

    # Also evaluate Late Fusion with individual fold CNN probs (for stability mean ± std)
    lf_fold_metrics = []
    for f_idx in range(5):
        f_df, _, _ = prepare_clinical_frame(test_df, prob_cols, cnn_probs=dn_fold_probs[f_idx])
        X_f = _align_pipeline_input(f_df, meta_expected_cols, meta_required_features)
        f_raw = meta_pipe.predict_proba(X_f).astype(np.float64)
        f_cal = apply_majority_prior_scale(f_raw, scale=frozen_prior_scale, majority_class=maj_cls_idx)
        m_f = compute_medical_metrics(y_test, f_cal, class_names)
        b_f = compute_malignant_binary_metrics(y_test, f_raw, class_names)
        lf_fold_metrics.append({**m_f, **b_f})

    # Compute comprehensive metrics for all models
    rows: List[Dict[str, Any]] = []
    eval_specs = [
        ("Tylko obraz (EfficientNet-B4, 5-fold ens.)", eff_ens_probs, eff_ens_probs),
        ("Tylko obraz (DenseNet-121, 5-fold ens.)", dn_ens_probs, dn_ens_probs),
        ("Tylko klinika (GBDT 3D-TBP)", clin_raw_probs, clin_cal_probs),
        ("Late Fusion (GBDT + Optuna, zamrożony)", lf_raw_probs, lf_cal_probs),
    ]

    summary_dict: Dict[str, Any] = {
        "n_test_samples": int(len(test_df)),
        "n_test_patients": int(n_test_patients),
        "n_test_malignant": int(np.isin(y_test, [4, 5, 6]).sum()),
        "n_test_melanoma": int((y_test == 6).sum()),
        "n_test_biopsied": int((y_test != 0).sum()),
        "frozen_prior_scale": frozen_prior_scale,
        "frozen_mal_threshold": frozen_mal_thresh,
        "models": {},
    }

    for label, raw_p, cal_p in eval_specs:
        mc = compute_medical_metrics(y_test, cal_p, class_names)
        mb = compute_malignant_binary_metrics(y_test, raw_p, class_names)
        mbio = compute_biopsied_subset_metrics(y_test, raw_p, class_names)

        # Sensitivity & Specificity at frozen CV malignant threshold (0.03)
        mal_score = raw_p[:, [4, 5, 6]].sum(axis=1)
        y_mal = np.isin(y_test, [4, 5, 6]).astype(np.int64)
        mal_alarm = (mal_score >= frozen_mal_thresh).astype(np.int64)
        tp_m = int(((mal_alarm == 1) & (y_mal == 1)).sum())
        fn_m = int(((mal_alarm == 0) & (y_mal == 1)).sum())
        tn_m = int(((mal_alarm == 0) & (y_mal == 0)).sum())
        fp_m = int(((mal_alarm == 1) & (y_mal == 0)).sum())
        sens_at_frozen = tp_m / max(1, tp_m + fn_m)
        spec_at_frozen = tn_m / max(1, tn_m + fp_m)

        row = {
            "model": label,
            "roc_auc_ovr": mc["roc_auc_ovr"],
            "pr_auc_macro": mc["pr_auc_macro"],
            "mcc": mc["mcc"],
            "f1_macro": mc["f1_macro"],
            "sensitivity_macro": mc["sensitivity_macro"],
            "sensitivity_MEL": mc["sensitivity_MEL"],
            "specificity_macro": mc["specificity_macro"],
            "accuracy": mc["accuracy"],
            "pauc_80_tpr": mb["malignant_pauc_80_tpr"],
            "malignant_roc_auc": mb["malignant_roc_auc"],
            "malignant_pr_auc": mb["malignant_pr_auc"],
            "malignant_best_mcc": mb["malignant_best_mcc"],
            "malignant_sens_at_003": sens_at_frozen,
            "malignant_spec_at_003": spec_at_frozen,
            "biopsied_roc_auc": mbio["roc_auc_ovr"],
            "biopsied_mcc": mbio["mcc"],
            "biopsied_f1_macro": mbio["f1_macro"],
            "biopsied_sens_MEL": mbio["sensitivity_MEL"],
        }
        rows.append(row)
        summary_dict["models"][label] = row

    # Per-fold stability on test for DenseNet-121 & EfficientNet-B4
    dn_fold_aucs = [compute_medical_metrics(y_test, p, class_names)["roc_auc_ovr"] for p in dn_fold_probs]
    dn_fold_mccs = [compute_medical_metrics(y_test, p, class_names)["mcc"] for p in dn_fold_probs]
    eff_fold_aucs = [compute_medical_metrics(y_test, p, class_names)["roc_auc_ovr"] for p in eff_fold_probs]
    eff_fold_mccs = [compute_medical_metrics(y_test, p, class_names)["mcc"] for p in eff_fold_probs]
    summary_dict["per_fold_test_stability"] = {
        "densenet121_roc_auc_mean": float(np.mean(dn_fold_aucs)),
        "densenet121_roc_auc_std": float(np.std(dn_fold_aucs)),
        "densenet121_mcc_mean": float(np.mean(dn_fold_mccs)),
        "densenet121_mcc_std": float(np.std(dn_fold_mccs)),
        "efficientnet_b4_roc_auc_mean": float(np.mean(eff_fold_aucs)),
        "efficientnet_b4_roc_auc_std": float(np.std(eff_fold_aucs)),
        "efficientnet_b4_mcc_mean": float(np.mean(eff_fold_mccs)),
        "efficientnet_b4_mcc_std": float(np.std(eff_fold_mccs)),
        "late_fusion_single_fold_cnn_roc_auc_mean": float(np.mean([m["roc_auc_ovr"] for m in lf_fold_metrics])),
        "late_fusion_single_fold_cnn_mcc_mean": float(np.mean([m["mcc"] for m in lf_fold_metrics])),
    }

    # Per-class confusion matrix & metrics for final Late Fusion
    y_pred_final = lf_cal_probs.argmax(axis=1)
    cm_final = confusion_matrix(y_test, y_pred_final, labels=list(range(num_classes)))
    per_class = []
    for i, cname in enumerate(class_names):
        tp = int(cm_final[i, i])
        fn = int(cm_final[i].sum() - tp)
        fp = int(cm_final[:, i].sum() - tp)
        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        f1 = 2 * prec * rec / max(1e-12, prec + rec)
        per_class.append({
            "class_id": i,
            "class_name": cname,
            "support": int(cm_final[i].sum()),
            "tp": tp,
            "recall": rec,
            "precision": prec,
            "f1": f1,
        })
    summary_dict["final_per_class"] = per_class
    summary_dict["final_confusion_matrix"] = cm_final.tolist()

    # Save CSV + JSON
    res_df = pd.DataFrame(rows)
    DEFAULT_REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(DEFAULT_REPORT_CSV, index=False)
    with open(DEFAULT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2, ensure_ascii=False)

    # Save Markdown report
    md_lines = [
        "# Ewaluacja końcowa na odłożonym zbiorze testowym ISIC 2024 (`split == 'test'`)",
        "",
        "## Protokół ewaluacji końcowej (zero-leakage)",
        f"- **Rozmiar zbioru testowego:** **{len(test_df):,}** obrazów od **{n_test_patients}** całkowicie niewidzianych pacjentów (`0` wspólnych `patient_id` z `train_val`).",
        f"- **Rozkład złośliwych w teście:** **{summary_dict['n_test_malignant']}** nowotworów złośliwych (BCC: `{(y_test==4).sum()}`, SCC: `{(y_test==5).sum()}`, MEL: `{(y_test==6).sum()}`), łącznie **{summary_dict['n_test_biopsied']}** zmian szczegółowych po biopsji.",
        f"- **Zamrożone parametry z 5-fold CV:** meta-klasyfikator `models/meta_classifier_best.joblib` (wytrenowany na 100% `train_val`), mnożnik kalibracji progu klasy dominującej `s = {frozen_prior_scale:.4f}` oraz próg binarny `p_mal >= {frozen_mal_thresh:.2f}` (bez żadnego strojenia na zbiorze testowym).",
        "",
        "## Wyniki wieloklasowe i binarne na zbiorze testowym (N = 80 199)",
        "",
        "| Model | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Sens. MEL | pAUC@80%TPR | Mal. ROC-AUC | Mal. PR-AUC | Biopsied MCC (N=202) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| **{r['model']}** | {r['roc_auc_ovr']:.4f} | {r['pr_auc_macro']:.4f} | {r['mcc']:.4f} | "
            f"{r['f1_macro']:.4f} | {r['sensitivity_MEL']:.4f} | {r['pauc_80_tpr']:.4f} | "
            f"{r['malignant_roc_auc']:.4f} | {r['malignant_pr_auc']:.4f} | {r['biopsied_mcc']:.4f} |"
        )
    md_lines += [
        "",
        "## Wyniki per klasa (Late Fusion GBDT + Optuna, zamrożony s = 0.0239)",
        "",
        "| ID | Klasa | Liczba (N) | TP | Recall | Precision | F1 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for pc in per_class:
        md_lines.append(
            f"| {pc['class_id']} | {pc['class_name']} | {pc['support']} | {pc['tp']} | "
            f"{pc['recall']:.4f} | {pc['precision']:.4f} | {pc['f1']:.4f} |"
        )
    DEFAULT_REPORT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Plot PNG + Vector PDF
    curves = [
        ("Late Fusion (GBDT + Optuna)", lf_raw_probs, "#1f4e79", "-", 2.6),
        ("Tylko klinika (GBDT 3D-TBP)", clin_raw_probs, "#2e7d32", "--", 2.0),
        ("Tylko obraz (DenseNet-121 ens.)", dn_ens_probs, "#e67e22", "-.", 2.0),
        ("Tylko obraz (EfficientNet-B4 ens.)", eff_ens_probs, "#c0392b", ":", 2.0),
    ]
    plot_test_evaluation(
        y_test=y_test,
        class_names=class_names,
        curves_data=curves,
        final_cal_probs=lf_cal_probs,
        prior_scale=frozen_prior_scale,
        out_png=DEFAULT_FIG_PNG,
        out_pdf=DEFAULT_FIG_PDF,
    )

    elapsed_total = time.perf_counter() - t_global
    print(f"\n=== ZAKOŃCZONO EWALUACJĘ KOŃCOWĄ W {elapsed_total:.1f}s ===", flush=True)
    for r in rows:
        print(
            f"{r['model']:44s} | ROC-AUC={r['roc_auc_ovr']:.4f} | MCC={r['mcc']:.4f} | "
            f"pAUC@80={r['pauc_80_tpr']:.4f} | MalAUC={r['malignant_roc_auc']:.4f} | "
            f"MalPR={r['malignant_pr_auc']:.4f} | BioMCC={r['biopsied_mcc']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
