#!/usr/bin/env python3
"""Grad-CAM analysis for trained DenseNet-121 and EfficientNet-B4 classifiers."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "densenet121.pth"
DEFAULT_METADATA = PROJECT_ROOT / "data" / "processed" / "splits_metadata.csv"
DEFAULT_OOF = PROJECT_ROOT / "models" / "oof_densenet121_fold_0.parquet"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "figures" / "xai"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "error_analysis.md"
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


def denormalize_image(
    tensor: Union[torch.Tensor, np.ndarray],
    mean: Sequence[float] = NORM_MEAN,
    std: Sequence[float] = NORM_STD,
) -> np.ndarray:
    """Odwraca normalizację obrazu do RGB float32 w zakresie [0, 1]."""
    array = tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)
    if array.ndim == 4:
        array = array[0]
    if array.ndim != 3 or array.shape[0] != 3:
        raise ValueError(f"Oczekiwano tensoru RGB CHW, otrzymano kształt {array.shape}.")
    mean_array = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    std_array = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    rgb = array * std_array + mean_array
    rgb = np.transpose(rgb, (1, 2, 0))
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def make_gradcam_overlay(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_category: Optional[int] = None,
    mean: Sequence[float] = NORM_MEAN,
    std: Sequence[float] = NORM_STD,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generuje czytelną nakładkę Grad-CAM i zwraca `(rgb, heatmap)`."""
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError as exc:
        raise RuntimeError(
            "Brak biblioteki pytorch-grad-cam. Zainstaluj zależność: pip install grad-cam"
        ) from exc

    target_layers = resolve_target_layers(model)
    model.eval()
    rgb = denormalize_image(input_tensor, mean=mean, std=std)
    cam = GradCAM(model=model, target_layers=target_layers)
    targets = None if target_category is None else [ClassifierOutputTarget(target_category)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
    overlay = show_cam_on_image(rgb, grayscale_cam, use_rgb=True)
    return np.clip(overlay, 0, 255).astype(np.uint8), grayscale_cam


def resolve_target_layers(model: nn.Module) -> List[nn.Module]:
    """Wybiera ostatnią semantyczną mapę cech dla obsługiwanych architektur."""
    if hasattr(model, "features") and hasattr(model.features, "norm5"):
        return [model.features.norm5]
    if hasattr(model, "bn2"):
        return [model.bn2]
    if hasattr(model, "conv_head"):
        return [model.conv_head]
    if hasattr(model, "blocks") and len(model.blocks) > 0:
        return [model.blocks[-1]]
    raise ValueError(
        "Nie rozpoznano target_layer dla modelu. Obsługiwane są timm DenseNet-121 i EfficientNet-B4."
    )


def resolve_mel_index(class_names: Sequence[str]) -> int:
    """Znajduje klasę MEL przez MEL, Melanoma lub Malignant melanocytic."""
    normalized = [str(name).strip().lower() for name in class_names]
    for index, name in enumerate(normalized):
        if name == "mel" or "melanoma" in name:
            return index
    for index, name in enumerate(normalized):
        if "melanocytic" in name and "malignant" in name:
            return index
    raise ValueError(f"Nie znaleziono klasy MEL/Melanoma w klasach: {list(class_names)}")


def infer_class_names(metadata_path: Path, num_classes: Optional[int] = None) -> List[str]:
    weights_path = metadata_path.parent / "class_weights.json"
    if weights_path.is_file():
        payload = json.loads(weights_path.read_text(encoding="utf-8"))
        mapping = payload.get("class_to_idx")
        if isinstance(mapping, dict) and mapping:
            names = [None] * len(mapping)
            for name, index in mapping.items():
                names[int(index)] = str(name)
            if all(name is not None for name in names):
                return names
    if metadata_path.is_file():
        frame = pd.read_csv(metadata_path, nrows=500)
        for column in ("iddx_1", "iddx_2", "iddx_3", "diagnosis"):
            if column in frame.columns and "target" in frame.columns:
                pairs = frame[[column, "target"]].dropna().drop_duplicates()
                if len(pairs) == frame["target"].nunique():
                    names = [""] * (int(frame["target"].max()) + 1)
                    for row in pairs.itertuples(index=False):
                        names[int(row[1])] = str(row[0])
                    if all(names):
                        return names
    if num_classes is not None:
        return [f"class_{index}" for index in range(num_classes)]
    raise ValueError("Nie udało się odtworzyć nazw klas z class_weights.json lub metadanych.")


def _load_state_dict(weights_path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    try:
        checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(weights_path, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint nie zawiera słownika wag.")
    state_dict = checkpoint
    prefixes = ("model.", "module.")
    if state_dict and all(
        isinstance(key, str) and key.startswith(prefixes)
        for key in state_dict
    ):
        prefix = next(prefix for prefix in prefixes if all(str(key).startswith(prefix) for key in state_dict))
        state_dict = {str(key)[len(prefix):]: value for key, value in state_dict.items()}
    return state_dict


def load_model(weights_path: Path, architecture: str, num_classes: int, device: torch.device) -> nn.Module:
    from src.models.densenet import get_model

    model_name = "densenet121" if architecture == "densenet121" else "efficientnet_b4"
    model = get_model(
        num_classes=num_classes,
        device=device,
        pretrained=False,
        model_name=model_name,
    )
    model.load_state_dict(_load_state_dict(weights_path, device), strict=True)
    model.eval()
    return model


def _resolve_image_path(row: pd.Series, images_dir: Path) -> Path:
    if "isic_id" in row.index and pd.notna(row["isic_id"]):
        image_id = str(row["isic_id"])
    elif "nazwa_pliku" in row.index and pd.notna(row["nazwa_pliku"]):
        image_id = str(row["nazwa_pliku"])
    else:
        raise KeyError("Metadane nie zawierają isic_id ani nazwa_pliku.")
    direct = images_dir / image_id
    if direct.is_file():
        return direct
    for suffix in (".jpg", ".png", ".jpeg"):
        candidate = images_dir / f"{Path(image_id).stem}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Nie znaleziono obrazu dla {image_id} w {images_dir}.")


def _probability_columns(frame: pd.DataFrame, class_names: Sequence[str]) -> List[str]:
    from src.models.extract_features import sanitize_class_column_name

    result: List[str] = []
    for name in class_names:
        exact = sanitize_class_column_name(str(name))
        if exact in frame.columns:
            result.append(exact)
            continue
        raise KeyError(f"Brak kolumny prawdopodobieństwa {exact} dla klasy {name}.")
    return result


def _draw_grid(
    entries: Sequence[Tuple[Path, str, str]],
    output_path: Path,
    title: str,
    columns: int = 5,
) -> None:
    if not entries:
        raise ValueError("Brak przypadków do narysowania.")
    rows = int(np.ceil(len(entries) / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(4 * columns, 4 * rows),
        squeeze=False,
    )
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (image_path, panel_title, panel_footer) in zip(axes.ravel(), entries):
        ax.imshow(np.asarray(Image.open(image_path).convert("RGB")))
        ax.set_title(panel_title, fontsize=9)
        ax.text(
            0.5,
            -0.10,
            panel_footer,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
        )
    fig.suptitle(title, fontsize=14)
    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        bottom=0.02,
        top=0.90,
        hspace=0.45,
        wspace=0.12,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_analysis(
    weights_path: Path,
    metadata_path: Path,
    oof_path: Path,
    images_dir: Path,
    output_dir: Path,
    report_path: Path,
    architecture: str = "densenet121",
    img_size: int = 160,
    device: Optional[torch.device] = None,
    errors_limit: int = 20,
    selected_cases: Optional[Path] = None,
) -> Tuple[Path, Path]:
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Brak wytrenowanych wag: {weights_path}. Pobierz artefakty przez artifact_sync.py --download."
        )
    if not oof_path.is_file():
        raise FileNotFoundError(f"Brak pliku OOF/predykcji: {oof_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Brak metadanych: {metadata_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Brak katalogu obrazów: {images_dir}")

    oof = pd.read_parquet(oof_path)
    required = {"image_id", "y_true", "pred_class"}
    missing = required.difference(oof.columns)
    if missing:
        raise ValueError(f"Brakuje kolumn OOF: {sorted(missing)}")

    class_names = infer_class_names(metadata_path, num_classes=int(oof["y_true"].max()) + 1)
    prob_columns = _probability_columns(oof, class_names)
    probabilities = oof[prob_columns].to_numpy(dtype=np.float32)
    oof["_oof_index"] = np.arange(len(oof), dtype=np.int64)

    metadata = pd.read_csv(metadata_path, low_memory=False)
    join_key = "isic_id" if "isic_id" in metadata.columns else "nazwa_pliku"
    metadata[join_key] = metadata[join_key].astype(str)
    oof["image_id"] = oof["image_id"].astype(str)
    joined = oof.merge(metadata, left_on="image_id", right_on=join_key, how="left", validate="many_to_one")
    if joined[join_key].isna().all():
        raise ValueError("Nie udało się połączyć OOF z metadanym przez isic_id/nazwa_pliku.")
    if selected_cases is not None:
        if not selected_cases.is_file():
            raise FileNotFoundError(f"Brak pliku listy przypadków: {selected_cases}")
        selected = pd.read_csv(selected_cases)
        required_selected = {"kind", "image_id"}
        missing_selected = required_selected.difference(selected.columns)
        if missing_selected:
            raise ValueError(f"Brakuje kolumn w liście przypadków: {sorted(missing_selected)}")
        selected_ids = set(selected["image_id"].astype(str))
        joined = joined[joined["image_id"].isin(selected_ids)].copy()
        if joined.empty:
            raise RuntimeError("Lista selected_cases nie pokrywa się z OOF.")

    resolved_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(weights_path, architecture, len(class_names), resolved_device)
    from src.data.dataset import get_pad_to_16_transforms
    transform = get_pad_to_16_transforms(max_size=img_size, pad_to_square=True)

    correct_entries: List[Tuple[Path, str, str]] = []
    correct_dir = output_dir / "gradcam_correct"
    correct_dir.mkdir(parents=True, exist_ok=True)
    correct_counts: Dict[str, int] = {}
    for class_index, class_name in enumerate(class_names):
        candidates = joined[(joined["y_true"] == class_index) & (joined["pred_class"] == class_index)]
        candidates = candidates.copy()
        candidates["_confidence"] = [
            float(probabilities[int(oof_index), class_index])
            for oof_index in candidates["_oof_index"]
        ]
        candidates = candidates.sort_values("_confidence", ascending=False).head(5)
        candidates_found = 0
        for rank, (_, row) in enumerate(candidates.iterrows(), start=1):
            try:
                image_path = _resolve_image_path(row, images_dir)
                pil_image = Image.open(image_path).convert("RGB")
                transformed = transform(image=np.asarray(pil_image))
                input_tensor = transformed["image"].unsqueeze(0).to(resolved_device)
                pred_index = int(row["pred_class"])
                confidence = float(probabilities[int(row["_oof_index"]), pred_index])
                overlay, _ = make_gradcam_overlay(
                    model=model,
                    input_tensor=input_tensor,
                    target_category=pred_index,
                )
                panel_path = correct_dir / f"{class_name}_{rank}_{row['image_id']}.png"
                Image.fromarray(overlay).save(panel_path)
                correct_entries.append((
                    panel_path,
                    f"{row['image_id']} | true: {class_name}",
                    f"pred: {class_names[pred_index]} | confidence: {confidence:.3f}",
                ))
                candidates_found += 1
            except (FileNotFoundError, KeyError, RuntimeError) as exc:
                print(f"[WARN] Pominięto poprawny przypadek {row.get('image_id', '?')}: {exc}")
        correct_counts[class_name] = candidates_found

    incomplete_classes = [name for name, count in correct_counts.items() if count != 5]
    if incomplete_classes:
        print(
            "[WARN] Model nie ma 5 dostępnych poprawnych przypadków dla klas: "
            f"{', '.join(incomplete_classes)}."
        )

    correct_grid = output_dir / "gradcam_correct.png"
    if not correct_entries:
        raise RuntimeError("Nie znaleziono poprawnych przypadków z dostępnymi obrazami.")
    _draw_grid(correct_entries, correct_grid, "Grad-CAM - poprawne diagnozy (5 na klasę)")

    mel_index = resolve_mel_index(class_names)
    errors = joined[joined["y_true"] != joined["pred_class"]].copy()
    errors["_confidence"] = [
        float(np.max(probabilities[int(oof_index)]))
        for oof_index, pred in zip(errors["_oof_index"], errors["pred_class"])
    ]
    errors["_mel_fn"] = (
        (errors["y_true"] == mel_index) & (errors["pred_class"] != mel_index)
    ).astype(int)
    error_rows = errors.sort_values(
        ["_mel_fn", "_confidence"],
        ascending=[False, False],
    ).head(errors_limit)

    error_entries: List[Tuple[Path, str, str]] = []
    error_dir = output_dir / "gradcam_errors"
    error_dir.mkdir(parents=True, exist_ok=True)
    observation_rows: List[Dict[str, object]] = []
    for _, row in error_rows.iterrows():
        try:
            image_path = _resolve_image_path(row, images_dir)
            pil_image = Image.open(image_path).convert("RGB")
            transformed = transform(image=np.asarray(pil_image))
            input_tensor = transformed["image"].unsqueeze(0).to(resolved_device)
            true_index = int(row["y_true"])
            pred_index = int(row["pred_class"])
            confidence = float(probabilities[int(row["_oof_index"]), pred_index])
            overlay, _ = make_gradcam_overlay(
                model=model,
                input_tensor=input_tensor,
                target_category=pred_index,
            )
            is_mel_fn = bool(true_index == mel_index and pred_index != mel_index)
            panel_prefix = "FN_MEL" if is_mel_fn else "ERR"
            panel_path = error_dir / f"{panel_prefix}_{row['image_id']}.png"
            Image.fromarray(overlay).save(panel_path)
            error_entries.append((
                panel_path,
                f"{panel_prefix} | {row['image_id']}",
                f"true: {class_names[true_index]} | pred: {class_names[pred_index]} | confidence: {confidence:.3f}",
            ))
            observation_rows.append({
                "id": str(row["image_id"]),
                "type": "FN_MEL" if is_mel_fn else "ERROR",
                "true": class_names[true_index],
                "pred": class_names[pred_index],
                "confidence": confidence,
                "observations": "",
            })
        except (FileNotFoundError, KeyError, RuntimeError) as exc:
            print(f"[WARN] Pominięto błąd {row.get('image_id', '?')}: {exc}")

    error_grid = output_dir / "gradcam_errors.png"
    if not error_entries:
        raise RuntimeError("Nie znaleziono błędnych przypadków z dostępnymi obrazami.")
    if len(error_entries) != errors_limit:
        raise RuntimeError(
            f"Wygenerowano tylko {len(error_entries)} z wymaganych {errors_limit} "
            "paneli błędów; sprawdź obrazy lub liczbę błędnych próbek."
        )
    _draw_grid(error_entries, error_grid, "Grad-CAM - błędne diagnozy (priorytet FN MEL)", columns=4)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    mel_fn_count = sum(row["type"] == "FN_MEL" for row in observation_rows)
    report_lines = [
        "# Analiza błędów - Grad-CAM",
        "",
        "## Podsumowanie",
        f"- Analizowane błędy: {len(observation_rows)}",
        f"- False Negatives dla MEL: {mel_fn_count}",
        f"- Architektura: `{architecture}`",
        f"- Siatka błędów: [`gradcam_errors.png`](../figures/xai/gradcam_errors.png)",
        f"- Siatka poprawnych diagnoz: [`gradcam_correct.png`](../figures/xai/gradcam_correct.png)",
        "",
        "## Hipotezy przyczyn błędów",
        "- Artefakty obrazu, włosy i liniowe markery.",
        "- Słaby kontrast lub graniczne cechy zmiany.",
        "- Nierównomierność liczności klas i podobieństwo wizualne klas.",
        "- Niewłaściwa lokalizacja przez sieć (np. skóra, narzędzie, tło).",
        "- Niedostateczna rejestracja nieregularności, wielobarwności i asymetrii.",
        "",
        "## Przypadki do ręcznej analizy",
        "",
        "| # | image_id | typ | true | pred | confidence | obserwacje kliniczno-wizualne |",
        "| ---: | --- | --- | --- | --- | ---: | --- |",
    ]
    for index, row in enumerate(observation_rows, start=1):
        report_lines.append(
            f"| {index} | `{row['id']}` | {row['type']} | {row['true']} | {row['pred']} "
            f"| {float(row['confidence']):.3f} | TODO: uzupełnić po obejrzeniu mapy |"
        )
    report_lines.extend([
        "",
        "## Wnioski końcowe",
        "",
        "TODO: Podsumować wspólne wzorce uwidocznione na mapach Grad-CAM.",
        "",
        "## Zalecane kroki",
        "",
        "- TODO: poprawić augmentacje dla dominujących artefaktów.",
        "- TODO: wskazać klasy wymagające większej liczby lub lepszego jakościowo zbioru treningowego.",
        "- TODO: ustalić kliniczne kryterium priorytetu dla False Negatives MEL.",
    ])
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return correct_grid, error_grid


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generuje mapy Grad-CAM dla poprawnych i błędnych diagnoz.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--oof", type=Path, default=DEFAULT_OOF)
    parser.add_argument("--images-dir", type=Path, default=PROJECT_ROOT / "data" / "raw" / "ISIC_2024_Training_Input")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--architecture", choices=("densenet121", "efficientnet_b4"), default="densenet121")
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--errors-limit", type=int, default=20)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--selected-cases", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.img_size < 16 or args.errors_limit < 1:
        parser.error("--img-size musi być >=16, a --errors-limit >=1.")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        device = torch.device(args.device) if args.device else None
        correct, errors = run_analysis(
            weights_path=args.weights,
            metadata_path=args.metadata,
            oof_path=args.oof,
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            report_path=args.report,
            architecture=args.architecture,
            img_size=args.img_size,
            device=device,
            errors_limit=args.errors_limit,
            selected_cases=args.selected_cases,
        )
    except (FileNotFoundError, RuntimeError, ValueError, KeyError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    print(f"[SUCCESS] Poprawne diagnozy: {correct}")
    print(f"[SUCCESS] Błędy: {errors}")
    print(f"[SUCCESS] Raport: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
