#!/usr/bin/env python3
"""
Trening lekkiego meta-klasyfikatora Late Fusion dla trybu uproszczonego GUI (`app.py`):
wyłącznie na 7 prawdopodobieństwach CNN (OOF) oraz 5 podstawowych cechach klinicznych
z formularza lekarza (wiek, średnica, płeć, lokalizacja anatomiczna, liczba zmian pacjenta)
— bez 32 cech morfometrycznych skanera 3D-TBP (`tbp_lv_*`) ani 15 cech `*_pat_z`.

Dzięki temu:
- w trybie pojedynczego zdjęcia (`app.py` bez pliku 3D-TBP) model nie jest zniekształcany
  przez imputację 47 brakujących cech ze skanera 3D-TBP medianą klasy łagodnej,
- w trybie pełnym 3D-TBP (po wgraniu pliku JSON/CSV z metadanymi skanera) `app.py`
  automatycznie używa pełnego 61-cechowego `meta_classifier_best.joblib`.

Uruchomienie:
    python -m src.models.train_gui_meta --architecture both
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.feature_fusion import (
    _sanitize_dataframe_dtypes,
    build_late_fusion_pipeline,
    infer_class_names,
)
from src.utils.metrics import (
    apply_majority_prior_scale,
    compute_biopsied_subset_metrics,
    compute_malignant_binary_metrics,
    compute_medical_metrics,
    tune_majority_prior_scale,
)

GUI_NUMERIC_COLS: Tuple[str, ...] = (
    "age_approx",
    "clin_size_long_diam_mm",
    "age_is_missing",
    "sex_is_missing",
    "patient_lesion_count",
)
GUI_CATEGORICAL_COLS: Tuple[str, ...] = ("sex", "anatom_site_general")

DEFAULT_HGB_PARAMS: Dict[str, Any] = {
    "max_iter": 200,
    "max_depth": 3,
    "min_samples_leaf": 61,
    "l2_regularization": 6.5,
    "learning_rate": 0.042,
}


def _load_oof_dataframe(oof_paths: Sequence[Path]) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in oof_paths if p.is_file()]
    if not frames:
        joined = ", ".join(str(p) for p in oof_paths)
        raise FileNotFoundError(f"Nie znaleziono plików OOF .parquet ({joined}).")
    return pd.concat(frames, ignore_index=True)


def _load_optuna_hgb_params(optuna_params_path: Optional[Path]) -> Dict[str, Any]:
    if optuna_params_path is not None and optuna_params_path.is_file():
        try:
            payload = json.loads(optuna_params_path.read_text(encoding="utf-8"))
            best = payload.get("best_params")
            if isinstance(best, dict) and best:
                allowed = {
                    "max_iter",
                    "max_depth",
                    "min_samples_leaf",
                    "l2_regularization",
                    "learning_rate",
                    "max_leaf_nodes",
                }
                filtered = {k: v for k, v in best.items() if k in allowed}
                if filtered:
                    return filtered
        except (OSError, ValueError, TypeError):
            pass
    return dict(DEFAULT_HGB_PARAMS)


def train_gui_meta_classifier(
    oof_paths: Sequence[Union[str, Path]],
    metadata_path: Union[str, Path],
    output_model_path: Union[str, Path],
    output_params_path: Union[str, Path],
    class_weights_path: Optional[Union[str, Path]] = None,
    optuna_params_path: Optional[Union[str, Path]] = None,
    architecture: str = "densenet121",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Trenuje i waliduje (5-fold zero-leakage CV) uproszczony meta-klasyfikator GUI
    korzystający wyłącznie z 7 prawdopodobieństw CNN oraz 5 podstawowych cech klinicznych,
    a następnie dopasowuje model finalny na 100% próbek `train_val`.
    """
    t0 = time.perf_counter()
    resolved_oof = [Path(p) for p in oof_paths]
    oof_df = _load_oof_dataframe(resolved_oof)
    meta_df = pd.read_csv(metadata_path, low_memory=False)

    id_col = "image_id" if "image_id" in oof_df.columns else "isic_id"
    meta_id_col = "isic_id" if "isic_id" in meta_df.columns else "image_id"
    merged = oof_df.merge(meta_df, left_on=id_col, right_on=meta_id_col, suffixes=("", "_meta"))
    if merged.empty:
        raise ValueError("Połączenie OOF z metadanymi zwróciło pustą ramkę.")

    prob_cols = [c for c in oof_df.columns if c.startswith("prob_")]
    if not prob_cols:
        raise ValueError("Brak kolumn prawdopodobieństw `prob_*` w pliku OOF.")

    class_names = infer_class_names(prob_cols, class_weights_path=class_weights_path)

    # Spójna z feature_fusion.py transformacja log1p(liczba_zmian_pacjenta)
    if "patient_id" in merged.columns:
        lesion_counts = (
            merged.groupby("patient_id")["patient_id"].transform("count").to_numpy(dtype=np.float64)
        )
    else:
        lesion_counts = np.ones(len(merged), dtype=np.float64)
    merged["patient_lesion_count"] = np.log1p(lesion_counts)

    if "age_is_missing" not in merged.columns:
        merged["age_is_missing"] = merged["age_approx"].isna().astype(np.float64)
    if "sex_is_missing" not in merged.columns:
        merged["sex_is_missing"] = merged["sex"].isna().astype(np.float64)

    num_cols = list(GUI_NUMERIC_COLS)
    cat_cols = list(GUI_CATEGORICAL_COLS)
    feature_cols = prob_cols + num_cols + cat_cols
    clean_df = _sanitize_dataframe_dtypes(merged[feature_cols], prob_cols + num_cols, cat_cols)

    y = merged["y_true"].to_numpy(dtype=int)
    folds = merged["fold"].to_numpy(dtype=int)
    unique_folds = sorted(int(f) for f in np.unique(folds))

    hgb_params = _load_optuna_hgb_params(Path(optuna_params_path) if optuna_params_path else None)

    oof_probs = np.zeros((len(merged), len(class_names)), dtype=np.float64)
    fold_scales: List[float] = []
    maj_class_idx = 0

    for fold_id in unique_folds:
        val_mask = folds == fold_id
        train_mask = ~val_mask
        if not np.any(train_mask) or not np.any(val_mask):
            continue

        pipe = build_late_fusion_pipeline(
            classifier=HistGradientBoostingClassifier(random_state=seed, **hgb_params),
            prob_cols=prob_cols,
            num_meta_cols=num_cols,
            cat_meta_cols=cat_cols,
        )
        pipe.fit(clean_df.iloc[train_mask], y[train_mask])
        raw_val = pipe.predict_proba(clean_df.iloc[val_mask])
        aligned = np.zeros((int(val_mask.sum()), len(class_names)), dtype=np.float64)
        for col_i, cls_id in enumerate(pipe.classes_):
            aligned[:, int(cls_id)] = raw_val[:, col_i]
        oof_probs[val_mask] = aligned

    # Zero-leakage strojenie skali klasy dominującej na każdym foldzie (out-of-fold)
    cal_oof_probs = np.zeros_like(oof_probs)
    for fold_id in unique_folds:
        val_mask = folds == fold_id
        train_mask = ~val_mask
        if not np.any(train_mask) or not np.any(val_mask):
            continue
        scale_f, maj_class_idx = tune_majority_prior_scale(
            y[train_mask], oof_probs[train_mask], metric="mcc"
        )
        fold_scales.append(float(scale_f))
        cal_oof_probs[val_mask] = apply_majority_prior_scale(
            oof_probs[val_mask], scale=scale_f, majority_class=maj_class_idx
        )

    median_scale = float(np.median(fold_scales)) if fold_scales else 1.0
    raw_cv_metrics = dict(compute_medical_metrics(y, oof_probs, class_names=class_names))
    cal_cv_metrics = dict(compute_medical_metrics(y, cal_oof_probs, class_names=class_names))
    cal_cv_metrics["roc_auc_ovr"] = raw_cv_metrics["roc_auc_ovr"]
    cal_cv_metrics["pr_auc_macro"] = raw_cv_metrics["pr_auc_macro"]
    mal_metrics = dict(compute_malignant_binary_metrics(y, oof_probs, class_names=class_names))
    best_thr = float(mal_metrics.get("malignant_best_threshold", 0.03))
    mal_metrics["malignant_screening_threshold"] = float(np.clip(min(best_thr, 0.02), 0.01, 0.03))
    mal_metrics["malignant_high_threshold"] = float(max(0.08, best_thr))
    bio_metrics = compute_biopsied_subset_metrics(y, oof_probs, class_names=class_names)

    # Finalny model dopasowany na 100% próbek train_val (bez danych testowych)
    final_pipe = build_late_fusion_pipeline(
        classifier=HistGradientBoostingClassifier(random_state=seed, **hgb_params),
        prob_cols=prob_cols,
        num_meta_cols=num_cols,
        cat_meta_cols=cat_cols,
    )
    final_pipe.fit(clean_df, y)

    out_model = Path(output_model_path)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, out_model)

    elapsed_s = time.perf_counter() - t0
    summary_payload: Dict[str, Any] = {
        "architecture": architecture,
        "mode": "simplified_clinical",
        "classifier": "HistGradientBoosting",
        "feature_columns": feature_cols,
        "n_input_features": len(feature_cols),
        "hgb_params": hgb_params,
        "fit_samples_final_model": int(len(clean_df)),
        "n_folds": len(unique_folds),
        "training_time_s": round(elapsed_s, 2),
        "majority_prior_scale_median": median_scale,
        "majority_class_idx": int(maj_class_idx),
        "best_cv_metrics": {k: float(v) for k, v in raw_cv_metrics.items()},
        "prior_calibrated_cv_metrics": {k: float(v) for k, v in cal_cv_metrics.items()},
        "best_malignant_metrics": {k: float(v) for k, v in mal_metrics.items()},
        "best_biopsied_metrics": (
            {k: float(v) for k, v in bio_metrics.items()} if bio_metrics is not None else None
        ),
    }

    out_params = Path(output_params_path)
    out_params.parent.mkdir(parents=True, exist_ok=True)
    out_params.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return summary_payload


def _default_specs(models_dir: Path) -> Dict[str, Dict[str, Any]]:
    return {
        "densenet121": {
            "oof_paths": [models_dir / f"oof_densenet121_fold_{i}.parquet" for i in range(5)],
            "output_model_path": models_dir / "meta_classifier_gui.joblib",
            "output_params_path": models_dir / "gui_meta_params.json",
            "optuna_params_path": PROJECT_ROOT / "reports" / "optuna_best_params.json",
        },
        "efficientnet_b4": {
            "oof_paths": [models_dir / "efficientnet_b4" / "oof_efficientnet_b4.parquet"],
            "output_model_path": models_dir / "efficientnet_b4" / "late_fusion" / "meta_classifier_gui.joblib",
            "output_params_path": models_dir / "efficientnet_b4" / "late_fusion" / "gui_meta_params.json",
            "optuna_params_path": models_dir / "efficientnet_b4" / "late_fusion" / "optuna_best_params.json",
        },
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trenuje uproszczony 14-cechowy meta-klasyfikator Late Fusion pod formularz GUI."
    )
    parser.add_argument(
        "--architecture",
        choices=["densenet121", "efficientnet_b4", "both"],
        default="both",
        help="Architektura CNN do wytrenowania meta-klasyfikatora GUI (domyślnie: both).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=PROJECT_ROOT / "models",
        help="Katalog artefaktów modeli (domyślnie: models).",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "splits_metadata.csv",
        help="Ścieżka do pliku splits_metadata.csv.",
    )
    parser.add_argument(
        "--class-weights-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "class_weights.json",
        help="Ścieżka do pliku class_weights.json.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    specs = _default_specs(args.models_dir)
    targets = ["densenet121", "efficientnet_b4"] if args.architecture == "both" else [args.architecture]

    for arch in targets:
        spec = specs[arch]
        print(f"\n=== Trening meta-klasyfikatora GUI ({arch}) ===")
        res = train_gui_meta_classifier(
            oof_paths=spec["oof_paths"],
            metadata_path=args.metadata_path,
            output_model_path=spec["output_model_path"],
            output_params_path=spec["output_params_path"],
            class_weights_path=args.class_weights_path,
            optuna_params_path=spec["optuna_params_path"],
            architecture=arch,
            seed=args.seed,
        )
        mal = res["best_malignant_metrics"]
        cal = res["prior_calibrated_cv_metrics"]
        print(
            f"[OK] {arch} ({res['training_time_s']:.1f}s) | D={res['n_input_features']} | "
            f"ROC-AUC={cal['roc_auc_ovr']:.4f} | Mal ROC-AUC={mal['malignant_roc_auc']:.4f} | "
            f"pAUC@80={mal['malignant_pauc_80_tpr']:.4f} | MCC={cal['mcc']:.4f} | "
            f"thr={mal['malignant_best_threshold']:.4f} | scale={res['majority_prior_scale_median']:.4f}"
        )
        print(f"     Zapisano: {spec['output_model_path']} oraz {spec['output_params_path']}")


if __name__ == "__main__":
    main()
