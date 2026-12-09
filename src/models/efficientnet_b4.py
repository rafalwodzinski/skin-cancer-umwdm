#!/usr/bin/env python3
"""Trenuje EfficientNet-B4 w CV, eksportuje OOF i uruchamia porównanie z DenseNet."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, TypedDict, Union

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.extract_features import combine_oof_parquet_folds
from src.models.late_fusion import main as run_late_fusion
from src.utils.device_check import get_device
from src.utils.metrics import compute_medical_metrics

METRICS = (
    "accuracy",
    "f1_macro",
    "mcc",
    "roc_auc_ovr",
    "pr_auc_macro",
    "sensitivity_MEL",
)


class PredictionBundle(TypedDict):
    class_names: List[str]
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray


def _read_predictions(path: Union[str, Path]) -> PredictionBundle:
    with Path(path).open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Plik predykcji {path} musi zawierać obiekt JSON.")
    required = {"class_names", "y_true", "y_pred", "y_prob"}
    if not required.issubset(payload):
        raise ValueError(f"Plik predykcji {path} nie zawiera pól {sorted(required)}.")

    y_true = np.asarray(payload["y_true"], dtype=int)
    y_pred = np.asarray(payload["y_pred"], dtype=int)
    y_prob = np.asarray(payload["y_prob"], dtype=float)
    class_names = [str(name) for name in payload["class_names"]]
    if (
        y_true.ndim != 1
        or not class_names
        or y_pred.shape != y_true.shape
        or y_prob.shape != (len(y_true), len(class_names))
        or not np.isfinite(y_prob).all()
        or (len(y_true) > 0 and (y_true.min() < 0 or y_true.max() >= len(class_names)))
        or (len(y_pred) > 0 and (y_pred.min() < 0 or y_pred.max() >= len(class_names)))
        or (len(y_prob) > 0 and not np.allclose(y_prob.sum(axis=1), 1.0, atol=1e-4))
        or not np.array_equal(y_pred, np.argmax(y_prob, axis=1))
    ):
        raise ValueError(f"Niepoprawne wymiary lub wartości predykcji w pliku {path}.")
    return {
        "class_names": class_names,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def build_architecture_comparison(
    densenet_paths: Dict[int, Union[str, Path]],
    efficientnet_paths: Dict[int, Union[str, Path]],
    output_dir: Union[str, Path],
) -> Tuple[Path, Path]:
    """Tworzy CSV i raport Markdown z porównaniem predykcji OOF per fold."""
    if set(densenet_paths) != set(efficientnet_paths) or not densenet_paths:
        raise ValueError("DenseNet i EfficientNet muszą zawierać te same foldy.")

    rows: List[Dict[str, object]] = []
    expected_class_names: Optional[List[str]] = None
    for fold in sorted(densenet_paths):
        predictions: Dict[str, PredictionBundle] = {
            "DenseNet-121": _read_predictions(densenet_paths[fold]),
            "EfficientNet-B4": _read_predictions(efficientnet_paths[fold]),
        }
        dense = predictions["DenseNet-121"]
        efficient = predictions["EfficientNet-B4"]
        if dense["class_names"] != efficient["class_names"]:
            raise ValueError(f"Niezgodna kolejność klas w foldzie {fold}.")
        if expected_class_names is not None and dense["class_names"] != expected_class_names:
            raise ValueError(f"Kolejność klas różni się między foldami (fold {fold}).")
        expected_class_names = dense["class_names"]
        if not np.array_equal(dense["y_true"], efficient["y_true"]):
            raise ValueError(
                f"Modele nie mają tych samych etykiet lub kolejności próbek w foldzie {fold}."
            )

        for architecture, prediction in predictions.items():
            metrics = compute_medical_metrics(
                y_true=prediction["y_true"],
                y_prob=prediction["y_prob"],
                class_names=prediction["class_names"],
            )
            rows.append(
                {
                    "fold": fold,
                    "architecture": architecture,
                    "n_samples": len(prediction["y_true"]),
                    **{metric: float(metrics[metric]) for metric in METRICS},
                }
            )

    frame = pd.DataFrame(rows)
    summary_rows: List[Dict[str, object]] = []
    for architecture, group in frame.groupby("architecture", sort=False):
        for statistic, values in (
            ("mean", group[list(METRICS)].mean()),
            ("std", group[list(METRICS)].std(ddof=1).fillna(0.0)),
        ):
            summary_rows.append(
                {
                    "fold": statistic,
                    "architecture": architecture,
                    "n_samples": int(group["n_samples"].sum()),
                    **{metric: float(values[metric]) for metric in METRICS},
                }
            )
    result = pd.concat([frame, pd.DataFrame(summary_rows)], ignore_index=True)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "architecture_comparison.csv"
    markdown_path = out_dir / "architecture_comparison.md"
    result.to_csv(csv_path, index=False)

    markdown_rows = [
        "| fold | architecture | n_samples | " + " | ".join(METRICS) + " |",
        "| --- | --- | ---: | " + " | ".join("---:" for _ in METRICS) + " |",
    ]
    for row in result.to_dict(orient="records"):
        values = [f"{float(row[metric]):.4f}" for metric in METRICS]
        markdown_rows.append(
            f"| {row['fold']} | {row['architecture']} | {row['n_samples']} | "
            + " | ".join(values)
            + " |"
        )
    table = "\n".join(markdown_rows)
    markdown_path.write_text(
        "# Porównanie DenseNet-121 i EfficientNet-B4\n\n"
        "Metryki obliczono z predykcji OOF na tych samych próbkach i foldach. "
        "Wiersze `mean` i `std` podsumowują wyniki foldów.\n\n"
        f"{table}\n",
        encoding="utf-8",
    )
    return csv_path, markdown_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trening EfficientNet-B4 w foldach, eksport do Late Fusion i porównanie z DenseNet-121."
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=PROJECT_ROOT / "data/processed/splits_metadata.csv",
    )
    parser.add_argument("--class-weights-path", type=Path, default=None)
    parser.add_argument("--images-dir", type=Path, default=PROJECT_ROOT / "data/raw/ISIC_2024_Training_Input")
    parser.add_argument("--densenet-output-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models/efficientnet_b4")
    parser.add_argument("--comparison-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Rozmiar mikropartii (domyślnie auto: 64 na MPS, 8 na CUDA/CPU).",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=None,
        help="Kroki akumulacji gradientów (domyślnie auto: 1 na MPS przy bs=64, 8 na CUDA przy bs=8).",
    )
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--val-max-majority", type=int, default=10000)
    parser.add_argument("--normalize-illumination", action="store_true")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=12)
    parser.add_argument("--warmup-patience", type=int, default=2)
    parser.add_argument("--finetune-patience", type=int, default=4)
    parser.add_argument("--warmup-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument(
        "--weight-strategy",
        type=str,
        default="auto",
        choices=["auto", "json", "json_sqrt", "sqrt", "balanced", "none"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--max-majority-ratio",
        type=float,
        default=15.0,
        help="Limit stosunku klasy dominującej w BalancedEpochSampler (<=0 wyłącza; domyślnie 15.0 jak w baseline DenseNet).",
    )
    parser.add_argument(
        "--minority-repeat",
        type=int,
        default=2,
        help="Krotność powtórzenia klas mniejszościowych przy BalancedEpochSampler (domyślnie 2 jak w baseline DenseNet).",
    )
    parser.add_argument("--late-fusion-trials", type=int, default=50)
    parser.add_argument("--late-fusion-splits", type=int, default=5)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--skip-late-fusion", action="store_true")
    args = parser.parse_args(argv)
    if not args.folds or len(set(args.folds)) != len(args.folds) or min(args.folds) < 0:
        parser.error("--folds musi zawierać unikalne, nieujemne indeksy.")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size musi być dodatnie.")
    if args.gradient_accumulation_steps is not None and args.gradient_accumulation_steps < 1:
        parser.error("--gradient-accumulation-steps musi być dodatnie.")
    if args.minority_repeat < 1:
        parser.error("--minority-repeat musi wynosić co najmniej 1.")
    if args.late_fusion_trials < 1 or args.late_fusion_splits < 2:
        parser.error("Optuna wymaga co najmniej jednego triala, a CV co najmniej dwóch foldów.")
    return args


def _late_fusion_args(args: argparse.Namespace, oof_path: Path) -> List[str]:
    late_dir = args.output_dir / "late_fusion"
    command = [
        "--oof-path", str(oof_path),
        "--metadata-path", str(args.metadata_path),
        "--n-trials", str(args.late_fusion_trials),
        "--n-splits", str(args.late_fusion_splits),
        "--output-model", str(late_dir / "meta_classifier_best.joblib"),
        "--optuna-history", str(late_dir / "optuna_history.csv"),
        "--optuna-best-params", str(late_dir / "optuna_best_params.json"),
        "--output-report", str(late_dir / "fusion_comparison.md"),
        "--seed", str(args.seed),
    ]
    class_weights_path = args.class_weights_path
    if class_weights_path is None:
        sibling_weights = args.metadata_path.parent / "class_weights.json"
        if sibling_weights.is_file():
            class_weights_path = sibling_weights
    if class_weights_path is not None:
        command.extend(["--class-weights-path", str(class_weights_path)])
    return command


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    for path, label in (
        (args.metadata_path, "metadanych"),
        (args.images_dir, "katalogu obrazów"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Nie znaleziono {label}: {path}")

    densenet_predictions = {
        fold: args.densenet_output_dir / f"DenseNet-121_predykcje_fold_{fold}.json"
        for fold in args.folds
    }
    missing = [path for path in densenet_predictions.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Do porównania wymagane są predykcje DenseNet dla wszystkich wskazanych foldów. "
            f"Brakuje: {', '.join(map(str, missing))}. Uruchom najpierw baseline DenseNet dla tych foldów."
        )
    for path in densenet_predictions.values():
        _read_predictions(path)

    resolved_device = args.device or str(get_device())
    if args.batch_size is None:
        effective_batch_size = 64 if resolved_device.startswith("mps") else 8
    else:
        effective_batch_size = args.batch_size
    if args.gradient_accumulation_steps is None:
        effective_grad_accum = 1 if effective_batch_size >= 64 else max(1, 64 // effective_batch_size)
    else:
        effective_grad_accum = args.gradient_accumulation_steps

    efficientnet_oof_paths: Dict[int, Path] = {}
    efficientnet_prediction_paths: Dict[int, Path] = {}
    for fold in args.folds:
        fold_dir = args.output_dir / f"fold_{fold}"
        command = [
            sys.executable,
            str(PROJECT_ROOT / "train.py"),
            "--architecture", "efficientnet_b4",
            "--fold", str(fold),
            "--metadata-path", str(args.metadata_path),
            "--images-dir", str(args.images_dir),
            "--output-dir", str(fold_dir),
            "--batch-size", str(effective_batch_size),
            "--gradient-accumulation-steps", str(effective_grad_accum),
            "--num-workers", str(args.num_workers),
            "--img-size", str(args.img_size),
            "--val-max-majority", str(args.val_max_majority),
            "--warmup-epochs", str(args.warmup_epochs),
            "--finetune-epochs", str(args.finetune_epochs),
            "--warmup-patience", str(args.warmup_patience),
            "--finetune-patience", str(args.finetune_patience),
            "--warmup-lr", str(args.warmup_lr),
            "--finetune-lr", str(args.finetune_lr),
            "--weight-decay", str(args.weight_decay),
            "--weight-strategy", str(args.weight_strategy),
            "--seed", str(args.seed),
        ]
        if args.normalize_illumination:
            command.append("--normalize-illumination")
        if args.class_weights_path:
            command.extend(["--class-weights-path", str(args.class_weights_path)])
        if args.device:
            command.extend(["--device", args.device])
        if args.max_majority_ratio is not None and args.max_majority_ratio > 0:
            command.extend(
                [
                    "--max-majority-ratio", str(args.max_majority_ratio),
                    "--minority-repeat", str(args.minority_repeat),
                ]
            )
        if args.no_pretrained:
            command.append("--no-pretrained")

        print(f"\n===== Trening EfficientNet-B4, fold {fold} =====", flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        efficientnet_oof_paths[fold] = fold_dir / f"oof_efficientnet_b4_fold_{fold}.parquet"
        efficientnet_prediction_paths[fold] = (
            fold_dir / f"EfficientNet-B4_predykcje_fold_{fold}.json"
        )

    combined_oof_path = combine_oof_parquet_folds(
        [efficientnet_oof_paths[fold] for fold in sorted(efficientnet_oof_paths)],
        args.output_dir / "oof_efficientnet_b4.parquet",
    )
    csv_path, report_path = build_architecture_comparison(
        densenet_paths=densenet_predictions,
        efficientnet_paths=efficientnet_prediction_paths,
        output_dir=args.comparison_dir,
    )
    print(f"[SUCCESS] Połączone predykcje OOF: {combined_oof_path}")
    print(f"[SUCCESS] Porównanie CSV: {csv_path}")
    print(f"[SUCCESS] Porównanie Markdown: {report_path}")

    if not args.skip_late_fusion:
        late_fusion_dir = args.output_dir / "late_fusion"
        late_fusion_dir.mkdir(parents=True, exist_ok=True)
        print("\n===== Late Fusion na predykcjach EfficientNet-B4 =====", flush=True)
        run_late_fusion(_late_fusion_args(args, combined_oof_path))


if __name__ == "__main__":
    main()
