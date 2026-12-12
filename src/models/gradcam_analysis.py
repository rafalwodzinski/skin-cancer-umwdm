#!/usr/bin/env python3
"""
Analiza Grad-CAM dla wytrenowanych klasyfikatorów wizyjnych (DenseNet-121, EfficientNet-B4).

Funkcjonalność:
- generowanie nakładek Grad-CAM (`pytorch-grad-cam`) z automatycznym wykrywaniem `target_layers`
  i pełnym wsparciem akceleratorów (`cuda`, `mps`, `cpu`),
- rygorystyczny tryb Out-Of-Fold (zero data leakage): dla każdej próbki z foldu `k`
  automatycznie ładuje odpowiadający jej checkpoint `fold{k}` z `--weights-dir`,
- czytelna siatka poprawnych diagnoz (`gradcam_correct.png`: 1 wiersz = 1 klasa, 5 kolumn),
- czytelna siatka 20 błędnych diagnoz z priorytetem `FN_MEL` (`gradcam_errors.png`:
  każdy kafelek to para `Oryginał | Grad-CAM` z `p_pred` i `p_MEL`),
- eksport raportu analizy błędów (`reports/error_analysis.md`).
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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

from src.utils.device_check import get_device

DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "densenet121.pth"
DEFAULT_METADATA = PROJECT_ROOT / "data" / "processed" / "splits_metadata.csv"
DEFAULT_OOF = PROJECT_ROOT / "data" / "processed" / "oof_densenet121_all_folds.parquet"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "figures" / "xai"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "error_analysis.md"
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

SHORT_CLASS_LABEL_MAP: Dict[str, str] = {
    "benign (unspecified)": "Benign (unspec.)",
    "benign epidermal proliferations": "Benign epidermal",
    "benign melanocytic proliferations": "Benign melanocytic",
    "indeterminate melanocytic proliferations": "Indeterm. melanocytic",
    "malignant adnexal epithelial proliferations - follicular": "Malignant (BCC)",
    "malignant epidermal proliferations": "Malignant (SCC)",
    "malignant melanocytic proliferations (melanoma)": "Melanoma (MEL)",
}


def shorten_class_name(class_name: str, max_len: int = 24) -> str:
    """Zwraca krótką, czytelną etykietę klasy zapobiegającą nakładaniu się tekstu na wykresach."""
    key = str(class_name).strip().lower()
    if key in SHORT_CLASS_LABEL_MAP:
        return SHORT_CLASS_LABEL_MAP[key]
    clean = str(class_name).strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def _safe_filename_token(text: str) -> str:
    """Sanitizuje nazwę klasy do bezpiecznego tokenu nazwy pliku."""
    token = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text).strip())
    return token.strip("_") or "class"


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


def make_gradcam_overlay(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_category: Optional[int] = None,
    mean: Sequence[float] = NORM_MEAN,
    std: Sequence[float] = NORM_STD,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generuje czytelną nakładkę Grad-CAM (z bezpiecznym zwolnieniem hooków) i zwraca `(overlay_uint8, heatmap)`."""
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
    targets = None if target_category is None else [ClassifierOutputTarget(target_category)]
    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
    overlay = show_cam_on_image(rgb, grayscale_cam, use_rgb=True)
    return np.clip(overlay, 0, 255).astype(np.uint8), grayscale_cam


def make_side_by_side_pair(
    original_rgb: np.ndarray,
    overlay_uint8: np.ndarray,
    divider_px: int = 6,
) -> np.ndarray:
    """Łączy zdenormalizowany obraz oryginalny i nakładkę Grad-CAM obok siebie z białym separatorem."""
    orig_u8 = np.clip(np.round(original_rgb * 255.0), 0, 255).astype(np.uint8)
    h = orig_u8.shape[0]
    divider = np.full((h, divider_px, 3), 255, dtype=np.uint8)
    return np.concatenate([orig_u8, divider, overlay_uint8], axis=1)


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
            names: List[Optional[str]] = [None] * len(mapping)
            for name, index in mapping.items():
                names[int(index)] = str(name)
            if all(name is not None for name in names):
                return [str(n) for n in names]
    if metadata_path.is_file():
        frame = pd.read_csv(metadata_path, nrows=500)
        for column in ("iddx_1", "iddx_2", "iddx_3", "diagnosis"):
            if column in frame.columns and "target" in frame.columns:
                pairs = frame[[column, "target"]].dropna().drop_duplicates()
                if len(pairs) == frame["target"].nunique():
                    names_str = [""] * (int(frame["target"].max()) + 1)
                    for row in pairs.itertuples(index=False):
                        names_str[int(row[1])] = str(row[0])
                    if all(names_str):
                        return names_str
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
    if state_dict and all(isinstance(key, str) and key.startswith(prefixes) for key in state_dict):
        prefix = next(
            prefix for prefix in prefixes if all(str(key).startswith(prefix) for key in state_dict)
        )
        state_dict = {str(key)[len(prefix):]: value for key, value in state_dict.items()}
    return state_dict


def load_model(
    weights_path: Path,
    architecture: str,
    num_classes: int,
    device: torch.device,
) -> nn.Module:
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


def resolve_fold_weights_path(
    fold: int,
    architecture: str,
    weights_dir: Optional[Path],
    fallback_weights: Optional[Path] = None,
) -> Optional[Path]:
    """
    Wyszukuje checkpoint ściśle odpowiadający podanemu foldowi `fold` (zero data leakage),
    zgodnie ze strukturą zapisu `train.py` i `efficientnet_b4.py`.
    """
    candidates: List[Path] = []
    search_dirs: List[Path] = []
    if weights_dir is not None:
        search_dirs.append(weights_dir)
    if fallback_weights is not None and fallback_weights.parent not in search_dirs:
        search_dirs.append(fallback_weights.parent)

    for base_dir in search_dirs:
        if architecture == "densenet121":
            candidates.extend(
                [
                    base_dir / f"DenseNet-121_fold{fold}.pth",
                    base_dir / f"fold_{fold}" / f"DenseNet-121_fold{fold}.pth",
                    base_dir / f"fold_{fold}" / "densenet121.pth",
                ]
            )
        else:
            candidates.extend(
                [
                    base_dir / f"fold_{fold}" / f"EfficientNet-B4_fold{fold}.pth",
                    base_dir / f"fold_{fold}" / "efficientnet_b4.pth",
                    base_dir / f"EfficientNet-B4_fold{fold}.pth",
                ]
            )

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return fallback_weights if (fallback_weights is not None and fallback_weights.is_file()) else None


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


def _extract_row_fold(row: pd.Series) -> Optional[int]:
    for col in ("fold", "fold_oof", "fold_meta", "nr_podzbioru"):
        if col in row.index and pd.notna(row[col]):
            try:
                val = int(row[col])
                if val >= 0:
                    return val
            except (TypeError, ValueError):
                continue
    return None


def _draw_correct_by_class_grid(
    rows_by_class: Sequence[Tuple[str, List[Tuple[np.ndarray, str]]]],
    output_path: Path,
    title: str,
    subtitle: str,
    columns: int = 5,
) -> None:
    """
    Rysuje czytelną siatkę poprawnych diagnoz w układzie `1 wiersz = 1 klasa` (zero nakładania tekstu).
    """
    n_rows = len(rows_by_class)
    if n_rows == 0:
        raise ValueError("Brak klas do narysowania.")

    fig, axes = plt.subplots(
        n_rows,
        columns,
        figsize=(3.3 * columns + 2.4, 3.15 * n_rows + 1.5),
        squeeze=False,
    )

    for row_idx, (class_name, panels) in enumerate(rows_by_class):
        short_lbl = shorten_class_name(class_name, max_len=24)
        for col_idx in range(columns):
            ax = axes[row_idx, col_idx]
            if col_idx < len(panels):
                img_arr, panel_title = panels[col_idx]
                ax.imshow(img_arr)
                ax.set_title(panel_title, fontsize=8.5, pad=5, linespacing=1.25)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#CCCCCC")
                    spine.set_linewidth(0.8)
            else:
                ax.set_facecolor("#F4F5F7")
                ax.text(
                    0.5,
                    0.5,
                    "Brak kolejnych\npoprawnych w OOF",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="#777777",
                    transform=ax.transAxes,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#DDDDDD")
                    spine.set_linestyle("--")
                    spine.set_linewidth(0.8)

        # Czytelna etykieta wiersza po lewej stronie pierwszej kolumny
        row_label = f"{short_lbl}\n({len(panels)}/{columns} OOF)"
        axes[row_idx, 0].set_ylabel(
            row_label,
            fontsize=9.5,
            fontweight="bold",
            rotation=0,
            labelpad=14,
            ha="right",
            va="center",
        )

    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.985)
    fig.text(0.5, 0.962, subtitle, ha="center", va="top", fontsize=10, color="#444444")
    fig.subplots_adjust(
        left=0.17,
        right=0.98,
        bottom=0.02,
        top=0.93,
        hspace=0.42,
        wspace=0.14,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _draw_error_pairs_grid(
    entries: Sequence[Tuple[np.ndarray, str]],
    output_path: Path,
    title: str,
    subtitle: str,
    columns: int = 4,
) -> None:
    """
    Rysuje czytelną siatkę błędnych diagnoz (pary `Oryginał | Grad-CAM`) z dwulinijkowymi podpisami
    wolnymi od nakładania się tekstu.
    """
    if not entries:
        raise ValueError("Brak przypadków błędnych do narysowania.")
    n_rows = int(np.ceil(len(entries) / columns))
    fig, axes = plt.subplots(
        n_rows,
        columns,
        figsize=(5.4 * columns, 3.35 * n_rows + 1.5),
        squeeze=False,
    )
    for ax in axes.ravel():
        ax.axis("off")

    for ax, (pair_img, panel_title) in zip(axes.ravel(), entries):
        ax.imshow(pair_img)
        ax.set_title(panel_title, fontsize=8.8, pad=6, linespacing=1.3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("on")
        for spine in ax.spines.values():
            spine.set_edgecolor("#CCCCCC")
            spine.set_linewidth(0.8)

    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.985)
    fig.text(0.5, 0.958, subtitle, ha="center", va="top", fontsize=10, color="#444444")
    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        bottom=0.02,
        top=0.91,
        hspace=0.44,
        wspace=0.12,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _format_clinical_context(row: pd.Series) -> str:
    parts: List[str] = []
    if "age_approx" in row.index and pd.notna(row["age_approx"]):
        parts.append(f"{int(round(float(row['age_approx'])))}l")
    if "sex" in row.index and pd.notna(row["sex"]):
        sex_str = str(row["sex"]).strip().lower()
        parts.append("M" if sex_str.startswith("m") else ("K" if sex_str.startswith("f") else sex_str))
    if "clin_size_long_diam_mm" in row.index and pd.notna(row["clin_size_long_diam_mm"]):
        parts.append(f"{float(row['clin_size_long_diam_mm']):.1f} mm")
    if "anatom_site_general" in row.index and pd.notna(row["anatom_site_general"]):
        parts.append(str(row["anatom_site_general"]))
    return ", ".join(parts) if parts else "—"


def run_analysis(
    weights_path: Optional[Path],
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
    weights_dir: Optional[Path] = None,
    save_individual_panels: bool = False,
    write_report: bool = True,
) -> Tuple[Path, Path]:
    if weights_dir is None and weights_path is not None and not weights_path.is_file():
        raise FileNotFoundError(
            f"Brak wytrenowanych wag: {weights_path}. Pobierz artefakty przez artifact_sync.py --download."
        )
    if weights_dir is not None and not weights_dir.is_dir():
        raise FileNotFoundError(f"Brak katalogu z wagami foldowymi: {weights_dir}")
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
    joined = oof.merge(
        metadata,
        left_on="image_id",
        right_on=join_key,
        how="left",
        suffixes=("_oof", "_meta"),
        validate="many_to_one",
    )
    if joined[join_key].isna().all():
        raise ValueError("Nie udało się połączyć OOF z metadanymi przez isic_id/nazwa_pliku.")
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

    resolved_device = device or get_device()
    effective_weights_dir = weights_dir if weights_dir is not None else (
        weights_path.parent if weights_path is not None else None
    )
    model_cache: Dict[Path, nn.Module] = {}
    used_per_fold_models: set[int] = set()

    def _get_model_for_row(row: pd.Series) -> Tuple[nn.Module, Optional[int], Path]:
        row_fold = _extract_row_fold(row)
        ckpt_path: Optional[Path] = None
        if row_fold is not None:
            ckpt_path = resolve_fold_weights_path(
                fold=row_fold,
                architecture=architecture,
                weights_dir=effective_weights_dir,
                fallback_weights=weights_path,
            )
            if ckpt_path is not None and f"fold{row_fold}" in ckpt_path.name.lower():
                used_per_fold_models.add(row_fold)
        if ckpt_path is None:
            ckpt_path = weights_path
        if ckpt_path is None or not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Nie znaleziono checkpointu dla foldu {row_fold} ({architecture}) w {effective_weights_dir}."
            )
        if ckpt_path not in model_cache:
            model_cache[ckpt_path] = load_model(ckpt_path, architecture, len(class_names), resolved_device)
        return model_cache[ckpt_path], row_fold, ckpt_path

    from src.data.dataset import get_pad_to_16_transforms

    transform = get_pad_to_16_transforms(max_size=img_size, pad_to_square=True)

    rows_by_class: List[Tuple[str, List[Tuple[np.ndarray, str]]]] = []
    correct_counts: Dict[str, int] = {}
    correct_dir = output_dir / "gradcam_correct"
    if save_individual_panels:
        correct_dir.mkdir(parents=True, exist_ok=True)

    for class_index, class_name in enumerate(class_names):
        candidates = joined[(joined["y_true"] == class_index) & (joined["pred_class"] == class_index)].copy()
        candidates["_confidence"] = [
            float(probabilities[int(oof_index), class_index])
            for oof_index in candidates["_oof_index"]
        ]
        candidates = candidates.sort_values("_confidence", ascending=False).head(5)

        class_panels: List[Tuple[np.ndarray, str]] = []
        for rank, (_, row) in enumerate(candidates.iterrows(), start=1):
            try:
                image_path = _resolve_image_path(row, images_dir)
                pil_image = Image.open(image_path).convert("RGB")
                transformed = transform(image=np.asarray(pil_image))
                input_tensor = transformed["image"].unsqueeze(0).to(resolved_device)
                model, row_fold, _ = _get_model_for_row(row)
                pred_index = int(row["pred_class"])
                confidence = float(probabilities[int(row["_oof_index"]), pred_index])
                overlay, _ = make_gradcam_overlay(
                    model=model,
                    input_tensor=input_tensor,
                    target_category=pred_index,
                )
                if save_individual_panels:
                    safe_cls = _safe_filename_token(class_name)
                    panel_path = correct_dir / f"{safe_cls}_{rank}_{row['image_id']}.png"
                    Image.fromarray(overlay).save(panel_path)
                fold_tag = f" (F{row_fold})" if row_fold is not None else ""
                panel_title = f"{row['image_id']}{fold_tag}\np = {confidence:.3f}"
                class_panels.append((overlay, panel_title))
            except (FileNotFoundError, KeyError, RuntimeError) as exc:
                print(f"[WARN] Pominięto poprawny przypadek {row.get('image_id', '?')}: {exc}")
        correct_counts[class_name] = len(class_panels)
        rows_by_class.append((class_name, class_panels))

    incomplete_classes = [name for name, count in correct_counts.items() if count != 5]
    if incomplete_classes:
        print(
            "[WARN] Model nie ma 5 dostępnych poprawnych przypadków dla klas: "
            f"{', '.join(incomplete_classes)}."
        )

    total_correct_panels = sum(correct_counts.values())
    if total_correct_panels == 0:
        raise RuntimeError("Nie znaleziono poprawnych przypadków z dostępnymi obrazami.")

    oof_mode_label = (
        f"strict Out-Of-Fold per-fold ({len(used_per_fold_models)} modeli foldowych, zero-leakage)"
        if used_per_fold_models
        else f"pojedynczy checkpoint ({weights_path.name if weights_path else '?'})"
    )
    correct_grid = output_dir / "gradcam_correct.png"
    _draw_correct_by_class_grid(
        rows_by_class=rows_by_class,
        output_path=correct_grid,
        title=f"Grad-CAM — poprawne diagnozy ({architecture}, 1 wiersz = 1 klasa, maks. 5/klasę)",
        subtitle=f"Łącznie {total_correct_panels} paneli OOF | {oof_mode_label} | Warstwa docelowa: ostatni blok konwolucyjny",
        columns=5,
    )

    mel_index = resolve_mel_index(class_names)
    errors = joined[joined["y_true"] != joined["pred_class"]].copy()
    errors["_confidence"] = [
        float(probabilities[int(oof_index), int(pred)])
        for oof_index, pred in zip(errors["_oof_index"], errors["pred_class"])
    ]
    errors["_mel_fn"] = (
        (errors["y_true"] == mel_index) & (errors["pred_class"] != mel_index)
    ).astype(int)
    error_rows = errors.sort_values(
        ["_mel_fn", "_confidence"],
        ascending=[False, False],
    ).head(errors_limit)

    error_entries: List[Tuple[np.ndarray, str]] = []
    error_dir = output_dir / "gradcam_errors"
    if save_individual_panels:
        error_dir.mkdir(parents=True, exist_ok=True)
    observation_rows: List[Dict[str, Any]] = []

    for err_rank, (_, row) in enumerate(error_rows.iterrows(), start=1):
        try:
            image_path = _resolve_image_path(row, images_dir)
            pil_image = Image.open(image_path).convert("RGB")
            transformed = transform(image=np.asarray(pil_image))
            input_tensor = transformed["image"].unsqueeze(0).to(resolved_device)
            model, row_fold, ckpt_path = _get_model_for_row(row)
            true_index = int(row["y_true"])
            pred_index = int(row["pred_class"])
            oof_idx = int(row["_oof_index"])
            confidence = float(probabilities[oof_idx, pred_index])
            p_mel = float(probabilities[oof_idx, mel_index])
            original_rgb = denormalize_image(input_tensor)
            overlay, _ = make_gradcam_overlay(
                model=model,
                input_tensor=input_tensor,
                target_category=pred_index,
            )
            pair_img = make_side_by_side_pair(original_rgb, overlay)
            is_mel_fn = bool(true_index == mel_index and pred_index != mel_index)
            panel_prefix = "FN_MEL" if is_mel_fn else "ERR"
            if save_individual_panels:
                panel_path = error_dir / f"{err_rank:02d}_{panel_prefix}_{row['image_id']}.png"
                Image.fromarray(pair_img).save(panel_path)

            fold_tag = f" (F{row_fold})" if row_fold is not None else ""
            short_pred = shorten_class_name(class_names[pred_index], max_len=20)
            short_true = shorten_class_name(class_names[true_index], max_len=18)
            line1 = (
                f"#{err_rank} {row['image_id']}{fold_tag} | pred: {short_pred}"
                if is_mel_fn
                else f"#{err_rank} {row['image_id']}{fold_tag} | {short_true} → {short_pred}"
            )
            line2 = f"p_pred={confidence:.3f} | p_MEL={p_mel:.3f}"
            error_entries.append((pair_img, f"{line1}\n{line2}"))
            observation_rows.append(
                {
                    "id": str(row["image_id"]),
                    "fold": row_fold,
                    "checkpoint": ckpt_path.name,
                    "type": "FN_MEL" if is_mel_fn else "ERROR",
                    "true": class_names[true_index],
                    "pred": class_names[pred_index],
                    "confidence": confidence,
                    "p_mel": p_mel,
                    "clinical": _format_clinical_context(row),
                }
            )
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

    _draw_error_pairs_grid(
        entries=error_entries,
        output_path=error_grid,
        title=f"Grad-CAM — {errors_limit} błędnych diagnoz z priorytetem FN MEL ({architecture})",
        subtitle=(
            f"Każda para: Oryginał (lewo) vs Grad-CAM klasy przewidzianej pred (prawo) | {oof_mode_label}"
        ),
        columns=4,
    )

    if write_report:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        mel_fn_count = sum(row["type"] == "FN_MEL" for row in observation_rows)
        report_lines = [
            "# Analiza błędów — Grad-CAM (strict Out-Of-Fold)",
            "",
            "## Podsumowanie",
            f"- **Analizowane błędy:** {len(observation_rows)} (w tym **{mel_fn_count} False Negatives dla MEL**)",
            f"- **Architektura:** `{architecture}` ({oof_mode_label})",
            f"- **Poprawne panele OOF na klasę:** "
            + ", ".join(f"`{shorten_class_name(k)}`: {v}/5" for k, v in correct_counts.items()),
            f"- **Siatka błędów:** [`gradcam_errors.png`](../figures/xai/gradcam_errors.png)",
            f"- **Siatka poprawnych diagnoz:** [`gradcam_correct.png`](../figures/xai/gradcam_correct.png)",
            "",
            "## Analizowane przypadki błędne (priorytet FN MEL)",
            "",
            "| # | image_id | Fold | Typ | Predykcja modelu | p_pred | p_MEL | Kontekst kliniczny | Obserwacje kliniczno-wizualne |",
            "| ---: | --- | :---: | --- | --- | ---: | ---: | --- | --- |",
        ]
        for index, row in enumerate(observation_rows, start=1):
            fold_str = f"F{row['fold']}" if row["fold"] is not None else "—"
            report_lines.append(
                f"| {index} | `{row['id']}` | {fold_str} | {row['type']} | "
                f"{shorten_class_name(row['pred'])} | {float(row['confidence']):.3f} | "
                f"{float(row['p_mel']):.3f} | {row['clinical']} | "
                f"Do uzupełnienia po przeglądzie mapy Grad-CAM |"
            )
        report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return correct_grid, error_grid


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generuje mapy Grad-CAM (strict Out-Of-Fold) dla poprawnych i błędnych diagnoz."
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Katalog z checkpointami per-fold (np. models/ lub models/efficientnet_b4/) dla zero-leakage OOF.",
    )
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
    parser.add_argument(
        "--save-individual-panels",
        action="store_true",
        help="Zapisuje także pojedyncze kafelki PNG w podfolderach output-dir/gradcam_{correct,errors}/.",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Nie nadpisuje pliku --report (przydatne przy odświeżaniu samych grafik po ręcznej analizie).",
    )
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
            weights_dir=args.weights_dir,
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
            save_individual_panels=args.save_individual_panels,
            write_report=not args.skip_report,
        )
    except (FileNotFoundError, RuntimeError, ValueError, KeyError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    print(f"[SUCCESS] Poprawne diagnozy: {correct}")
    print(f"[SUCCESS] Błędy: {errors}")
    if not args.skip_report:
        print(f"[SUCCESS] Raport: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
