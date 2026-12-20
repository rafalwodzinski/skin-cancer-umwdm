#!/usr/bin/env python3
"""
Moduł wnioskowania pojedynczej próbki (Single-Sample Inference) dla panelu
diagnostycznego Gradio.

Łączy w jeden deterministyczny, bezpieczny wielowątkowo potok:
1. Walidację i preprocessing obrazu zgodny z treningiem ISIC 2024 (`PadIfNeeded` do wielokrotności 16),
2. Ekstrakcję prawdopodobieństw z sieci CNN (`DenseNet-121` lub `EfficientNet-B4`),
3. Predykcję multimodalną Late Fusion dopasowaną do wybranej architektury CNN
   (`meta_classifier_best.joblib` dla DenseNet-121 lub dedykowany artefakt dla EfficientNet-B4),
   łączącą prawdopodobieństwa CNN z metadanymi klinicznymi pacjenta (wiek, płeć, średnica zmiany,
   lokalizacja anatomiczna, liczba zmian pacjenta),
4. Generowanie mapy cieplnej Grad-CAM (`pytorch-grad-cam`) pod blokadą wątku (`threading.Lock`).

Gdy lokalne checkpointy `.pth` / `.joblib` nie zostały jeszcze pobrane z Kaggle / HF Hub,
moduł uruchamia się bezpiecznie w trybie demonstracyjnym (`is_demo_mode=True`), jawnie
informując użytkownika o braku wytrenowanych artefaktów.
"""

from __future__ import annotations

import html
import json
import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import NORM_MEAN, NORM_STD, get_pad_to_16_transforms
from src.models.densenet import get_model
from src.models.extract_features import sanitize_class_column_name
from src.models.gradcam_analysis import (
    _load_state_dict,
    denormalize_image,
    make_gradcam_overlay,
    make_side_by_side_pair,
    shorten_class_name,
)
from src.utils.device_check import get_device
from src.utils.metrics import apply_majority_prior_scale

logger = logging.getLogger(__name__)

DEFAULT_IMG_SIZE: int = 160
MIN_IMAGE_DIM: int = 16
DEFAULT_OPTUNA_PARAMS_PATH: Path = PROJECT_ROOT / "reports" / "optuna_best_params.json"
DEFAULT_MALIGNANT_THRESHOLD: float = 0.03
SUPPORTED_ARCHITECTURES: Tuple[str, ...] = ("densenet121", "efficientnet_b4")

DEFAULT_ISIC2024_IDDX2_CLASSES: Tuple[str, ...] = (
    "Benign (unspecified)",
    "Benign epidermal proliferations",
    "Benign melanocytic proliferations",
    "Indeterminate melanocytic proliferations",
    "Malignant adnexal epithelial proliferations - Follicular",
    "Malignant epidermal proliferations",
    "Malignant melanocytic proliferations (Melanoma)",
)

ANATOM_SITE_OPTIONS: Tuple[str, ...] = (
    "anterior torso",
    "posterior torso",
    "lower extremity",
    "upper extremity",
    "head/neck",
    "palms/soles",
    "oral/genital",
    "unknown",
)

SEX_OPTIONS: Tuple[str, ...] = ("female", "male", "unknown")

MALIGNANT_KEYWORDS: Tuple[str, ...] = (
    "malignant",
    "melanoma",
    "basal cell",
    "squamous",
)

CLINICAL_DISPLAY_LABELS: Dict[str, str] = {
    "Benign (unspecified)": "Zmiana łagodna (nieokreślona)",
    "Benign epidermal proliferations": "Łagodny rozrost naskórkowy",
    "Benign melanocytic proliferations": "Znamię barwnikowe łagodne (NV)",
    "Indeterminate melanocytic proliferations": "Zmiana melanocytowa nieokreślona",
    "Malignant adnexal epithelial proliferations - Follicular": "Rak podstawnokomórkowy (BCC)",
    "Malignant epidermal proliferations": "Rak kolczystokomórkowy (SCC)",
    "Malignant melanocytic proliferations (Melanoma)": "Czerniak złośliwy (MEL)",
}

SEX_DISPLAY_PL: Dict[str, str] = {
    "female": "kobieta",
    "male": "mężczyzna",
}

SITE_DISPLAY_PL: Dict[str, str] = {
    "anterior torso": "klatka piersiowa / brzuch",
    "posterior torso": "plecy",
    "lower extremity": "kończyna dolna",
    "upper extremity": "kończyna górna",
    "head/neck": "głowa / szyja",
    "palms/soles": "dłonie / podeszwy stóp",
    "oral/genital": "okolica ust / narządów płciowych",
}


@dataclass
class ClinicalMetadata:
    """Przedbiopsyjne metadane kliniczne pacjenta przekazywane z formularza GUI."""

    age_approx: Optional[float] = 55.0
    clin_size_long_diam_mm: float = 5.0
    sex: str = "female"
    anatom_site_general: str = "posterior torso"
    patient_lesion_count: int = 1
    age_is_missing: bool = False
    sex_is_missing: bool = False
    extra_tbp_features: Dict[str, Any] = field(default_factory=dict)

    def has_tbp_context(self) -> bool:
        """Zwraca True, gdy przekazano co najmniej jedną cechę skanera 3D-TBP lub `*_pat_z`."""
        for key, val in self.extra_tbp_features.items():
            if not (str(key).startswith("tbp_") or str(key).endswith("_pat_z")):
                continue
            try:
                if val is not None and np.isfinite(float(val)):
                    return True
            except (TypeError, ValueError):
                continue
        return False

    def normalized_sex(self) -> Optional[str]:
        cleaned = str(self.sex or "").strip().lower()
        if self.sex_is_missing or cleaned in {"", "unknown", "nieznana", "brak", "none"}:
            return None
        return cleaned

    def normalized_site(self) -> Optional[str]:
        cleaned = str(self.anatom_site_general or "").strip().lower()
        if cleaned in {"", "unknown", "nieznana", "brak", "none"}:
            return None
        return cleaned

    def normalized_age(self) -> Optional[float]:
        if self.age_is_missing or self.age_approx is None:
            return None
        return float(np.clip(float(self.age_approx), 0.0, 110.0))

    def normalized_diameter(self) -> float:
        return float(np.clip(float(self.clin_size_long_diam_mm), 0.1, 100.0))


@dataclass
class CalibrationConfig:
    """Parametry kalibracji progu klasy dominującej i ryzyka złośliwości z Optuny."""

    majority_prior_scale: float = 1.0
    majority_class_idx: int = 0
    malignant_threshold: float = DEFAULT_MALIGNANT_THRESHOLD
    malignant_high_threshold: Optional[float] = None


@dataclass
class PredictionResult:
    """Kompletny wynik wnioskowania dla pojedynczego obrazu i metadanych pacjenta."""

    class_names: List[str]
    display_labels: List[str]
    cnn_probabilities: Dict[str, float]
    fusion_probabilities: Dict[str, float]
    top_class_name: str
    top_display_label: str
    top_probability: float
    malignant_probability: float
    malignant_raw_probability: float
    malignant_cnn_probability: float
    malignant_threshold: float
    risk_level: str
    gradcam_overlay: np.ndarray
    gradcam_side_by_side: np.ndarray
    gradcam_target_label: str
    architecture: str
    used_meta_classifier: bool
    prior_calibration_applied: bool
    is_demo_mode: bool
    prior_adjusted_probabilities: Dict[str, float] = field(default_factory=dict)
    calibrated_top_class_name: str = ""
    calibrated_top_display_label: str = ""
    calibrated_top_score: float = 0.0
    prior_scale_used: float = 1.0
    cnn_is_demo: bool = False
    meta_is_demo: bool = False
    imputed_tbp_count: int = 0
    neutral_pat_z_count: int = 0
    provided_tbp_count: int = 0
    provided_pat_z_count: int = 0
    fusion_mode_used: str = "full_3d_tbp"
    malignant_high_threshold: Optional[float] = None
    warnings: List[str] = field(default_factory=list)


def is_malignant_class(class_name: str) -> bool:
    """Sprawdza, czy nazwa klasy odpowiada zmianie złośliwej (MEL / BCC / SCC)."""
    lowered = str(class_name).strip().lower()
    if any(token in lowered for token in MALIGNANT_KEYWORDS):
        return True
    return str(class_name).strip().upper() in {"MEL", "BCC", "SCC"}


def format_display_label(class_name: str) -> str:
    """Zwraca czytelną etykietę kliniczną PL/EN do wyświetlenia w komponencie `gr.Label`."""
    if class_name in CLINICAL_DISPLAY_LABELS:
        return CLINICAL_DISPLAY_LABELS[class_name]
    return shorten_class_name(class_name, max_len=42)


def discover_optuna_params_path(
    architecture: str = "densenet121",
    models_dir: Union[str, Path] = PROJECT_ROOT / "models",
    explicit_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """
    Wyszukuje plik parametrów kalibracji Optuny (`optuna_best_params.json`) właściwy dla
    wybranej architektury CNN, unikając mieszania kalibracji DenseNet-121 z EfficientNet-B4.
    """
    if explicit_path is not None:
        return Path(explicit_path)

    base = Path(models_dir)
    if architecture == "efficientnet_b4":
        candidates = [
            base / "efficientnet_b4" / "late_fusion" / "optuna_best_params.json",
            base / "efficientnet_b4" / "optuna_best_params.json",
            base / "optuna_best_params_efficientnet_b4.json",
            PROJECT_ROOT / "reports" / "efficientnet_b4_optuna_best_params.json",
        ]
    else:
        candidates = [
            base / "optuna_best_params.json",
            DEFAULT_OPTUNA_PARAMS_PATH,
        ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def discover_gui_params_path(
    architecture: str = "densenet121",
    models_dir: Union[str, Path] = PROJECT_ROOT / "models",
    explicit_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Wyszukuje plik kalibracji `gui_meta_params.json` dla uproszczonego meta-klasyfikatora GUI."""
    if explicit_path is not None:
        return Path(explicit_path)

    base = Path(models_dir)
    if architecture == "efficientnet_b4":
        candidates = [
            base / "efficientnet_b4" / "late_fusion" / "gui_meta_params.json",
            base / "efficientnet_b4" / "gui_meta_params.json",
            base / "gui_meta_params_efficientnet_b4.json",
        ]
    else:
        candidates = [
            base / "gui_meta_params.json",
            PROJECT_ROOT / "reports" / "gui_meta_params.json",
        ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def parse_tbp_metadata_file(
    file_path: Union[str, Path],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Wczytuje opcjonalny rekord metadanych skanera 3D-TBP (`.json` lub 1-wierszowy `.csv`).

    Zwraca krotkę `(form_overrides, extra_tbp_features)`:
    - `form_overrides`: podstawowe pola kliniczne (`age_approx`, `clin_size_long_diam_mm`,
      `sex`, `anatom_site_general`, `patient_lesion_count`), jeśli obecne w pliku,
    - `extra_tbp_features`: wszystkie liczbowe cechy `tbp_*` oraz `*_pat_z`.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku metadanych 3D-TBP: {path}")

    suffix = path.suffix.lower()
    record: Dict[str, Any]
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            if not payload or not isinstance(payload[0], dict):
                raise ValueError(
                    "Plik JSON z metadanymi 3D-TBP musi zawierać obiekt lub niepustą listę obiektów."
                )
            record = payload[0]
        elif isinstance(payload, dict):
            record = payload
        else:
            raise ValueError("Nieprawidłowy format JSON — oczekiwano słownika cech.")
    elif suffix == ".csv":
        df = pd.read_csv(path, nrows=1)
        if df.empty:
            raise ValueError("Plik CSV z metadanymi 3D-TBP nie zawiera żadnego wiersza.")
        record = df.iloc[0].to_dict()
    else:
        raise ValueError(
            f"Nieobsługiwane rozszerzenie pliku metadanych '{suffix}' (dozwolone: .json, .csv)."
        )

    form_overrides: Dict[str, Any] = {}
    extra_tbp: Dict[str, Any] = {}

    for key, val in record.items():
        k = str(key).strip()
        if val is None or (isinstance(val, float) and not np.isfinite(val)):
            continue
        if isinstance(val, str) and val.strip() == "":
            continue

        if k in {"age_approx", "clin_size_long_diam_mm"}:
            try:
                fval = float(val)
                if np.isfinite(fval):
                    form_overrides[k] = fval
            except (TypeError, ValueError):
                pass
        elif k in {"sex", "anatom_site_general"}:
            form_overrides[k] = str(val).strip().lower()
        elif k == "patient_lesion_count_raw":
            try:
                form_overrides["patient_lesion_count"] = max(1, int(round(float(val))))
            except (TypeError, ValueError):
                pass
        elif k == "patient_lesion_count" and "patient_lesion_count" not in form_overrides:
            try:
                fval = float(val)
                if np.isfinite(fval) and fval >= 1.0:
                    form_overrides["patient_lesion_count"] = max(1, int(round(fval)))
            except (TypeError, ValueError):
                pass
        elif k.startswith("tbp_") or k.endswith("_pat_z"):
            try:
                fval = float(val)
                if np.isfinite(fval):
                    extra_tbp[k] = fval
            except (TypeError, ValueError):
                continue

    return form_overrides, extra_tbp


def load_calibration_config(
    optuna_params_path: Optional[Union[str, Path]] = DEFAULT_OPTUNA_PARAMS_PATH,
) -> CalibrationConfig:
    """Wczytuje skalę kalibracji klasy dominującej oraz próg `malignant_best_threshold` z raportu Optuny."""
    if optuna_params_path is None:
        return CalibrationConfig()
    path = Path(optuna_params_path)
    if not path.is_file():
        return CalibrationConfig()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        scale = float(payload.get("majority_prior_scale_median", 1.0))
        maj_idx = int(payload.get("majority_class_idx", 0))
        mal_metrics = payload.get("best_malignant_metrics") or {}
        threshold = float(
            mal_metrics.get(
                "malignant_screening_threshold",
                mal_metrics.get("malignant_best_threshold", DEFAULT_MALIGNANT_THRESHOLD),
            )
        )
        high_thr_raw = mal_metrics.get("malignant_high_threshold")
        high_thr = float(high_thr_raw) if high_thr_raw is not None else None
        return CalibrationConfig(
            majority_prior_scale=scale,
            majority_class_idx=maj_idx,
            malignant_threshold=threshold,
            malignant_high_threshold=high_thr,
        )
    except (OSError, ValueError, TypeError):
        return CalibrationConfig()


def resolve_hf_hub_artifact(
    filename: str,
    repo_id: Optional[str] = None,
    token: Optional[str] = None,
    revision: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """
    Opcjonalnie pobiera plik wag modelu z Hugging Face Hub, gdy ustawiono zmienną
    środowiskową `HF_MODEL_REPO_ID` (ułatwia lekki deploy na Hugging Face Spaces
    bez trzymania dużych plików `.pth`/`.joblib` bezpośrednio w repozytorium Git).
    """
    resolved_repo = (repo_id or os.getenv("HF_MODEL_REPO_ID", "")).strip()
    if not resolved_repo:
        return None
    resolved_token = (token or os.getenv("HF_TOKEN", "")).strip() or None
    resolved_revision = (revision or os.getenv("HF_MODEL_REVISION", "")).strip() or None
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=resolved_repo,
            filename=filename,
            token=resolved_token,
            revision=resolved_revision,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
        path = Path(downloaded)
        return path if path.is_file() else None
    except Exception as exc:
        # Logujemy wyłącznie klasę wyjątku i nazwę pliku/repozytorium (nigdy wartość HF_TOKEN).
        logger.warning(
            "Nie udało się pobrać artefaktu '%s' z Hugging Face Hub (%s): %s",
            filename,
            resolved_repo,
            type(exc).__name__,
        )
        return None


def classify_risk_level(
    malignant_prob: float,
    threshold: float = DEFAULT_MALIGNANT_THRESHOLD,
    high_threshold: Optional[float] = None,
) -> Tuple[str, str]:
    """Mapuje prawdopodobieństwo złośliwości na trójstopniowy komunikat triage klinicznego."""
    prob = float(malignant_prob)
    low_cut = max(float(threshold), 0.01)
    if high_threshold is not None:
        high_cut = max(float(high_threshold), low_cut * 2.0)
    else:
        high_cut = max(0.25, low_cut * 5.0)
    if prob >= high_cut:
        return "WYSOKIE RYZYKO", "Pilna ocena dermatoskopowa / rozważenie biopsji"
    if prob >= low_cut:
        return "PODWYŻSZONE RYZYKO", "Zalecana pogłębiona weryfikacja dermatoskopowa"
    return "NISKIE RYZYKO", "Obraz sugeruje zmianę łagodną — standardowa obserwacja"


def format_clinical_summary_markdown(
    result: PredictionResult,
    metadata: ClinicalMetadata,
) -> str:
    """Buduje czytelną, zwartą kartę kliniczną HTML/Markdown z kluczowymi wskaźnikami (KPI)."""
    level, recommendation = classify_risk_level(
        result.malignant_raw_probability,
        threshold=result.malignant_threshold,
        high_threshold=result.malignant_high_threshold,
    )
    palette = {
        "WYSOKIE RYZYKO": ("#b91c1c", "rgba(185, 28, 28, 0.10)"),
        "PODWYŻSZONE RYZYKO": ("#b45309", "rgba(180, 83, 9, 0.10)"),
        "NISKIE RYZYKO": ("#15803d", "rgba(21, 128, 61, 0.10)"),
    }
    accent_color, pill_bg = palette.get(level, ("#4b5563", "rgba(75, 85, 99, 0.10)"))

    age_str = (
        "wiek nieznany"
        if metadata.normalized_age() is None
        else f"{metadata.normalized_age():.0f} lat"
    )
    norm_sex = metadata.normalized_sex()
    sex_str = SEX_DISPLAY_PL.get(norm_sex, norm_sex) if norm_sex else "płeć nieznana"
    norm_site = metadata.normalized_site()
    site_str = SITE_DISPLAY_PL.get(norm_site, norm_site) if norm_site else "lokalizacja nieznana"
    diam_str = f"{metadata.normalized_diameter():.1f} mm"
    lesion_cnt = max(1, int(metadata.patient_lesion_count))

    if result.used_meta_classifier:
        if result.fusion_mode_used == "simplified_clinical":
            fusion_source = "Late Fusion — tryb uproszczony (obraz + 5 cech klinicznych, .joblib)"
        elif result.provided_tbp_count > 0 or result.provided_pat_z_count > 0:
            fusion_source = (
                f"Late Fusion — pełny 3D-TBP ({result.provided_tbp_count} cech TBP + "
                f"{result.provided_pat_z_count} cech Ugly Duckling, .joblib)"
            )
        else:
            fusion_source = "Late Fusion (.joblib)"
    else:
        fusion_source = "fuzja heurystyczna (brak .joblib)"

    esc_level = html.escape(level)
    esc_rec = html.escape(recommendation)
    esc_top = html.escape(result.top_display_label)
    esc_cam = html.escape(result.gradcam_target_label)
    esc_arch = html.escape(result.architecture)
    esc_fusion_src = html.escape(fusion_source)
    esc_patient = html.escape(
        f"{age_str}, {sex_str} · zmiana {diam_str} ({site_str}, liczba zmian: {lesion_cnt})"
    )

    prior_snippet = ""
    if result.prior_calibration_applied and result.calibrated_top_display_label:
        esc_cal_label = html.escape(result.calibrated_top_display_label)
        prior_snippet = (
            f" · Wskazanie MCC po korekcie priora (scale={result.prior_scale_used:.4f}): "
            f"<strong>{esc_cal_label}</strong> ({result.calibrated_top_score * 100:.1f}%)"
        )

    demo_strip = ""
    if result.is_demo_mode:
        mode_title = (
            "Tryb częściowy (brak części artefaktów)"
            if (result.cnn_is_demo != result.meta_is_demo)
            else "Tryb demonstracyjny"
        )
        demo_strip = (
            '<div style="margin-top:10px;padding:7px 10px;border-radius:6px;'
            'background:rgba(180,83,9,0.09);border:1px solid rgba(180,83,9,0.28);'
            'font-size:0.82rem;line-height:1.4;">'
            f"<strong>{html.escape(mode_title)}:</strong> brak pełnego zestawu wag ISIC 2024 — "
            "prezentowane wartości mają wyłącznie charakter poglądowy."
            "</div>"
        )

    details_block = ""
    if result.warnings:
        items_html = "".join(
            f"<li style='margin:2px 0;'>{html.escape(note)}</li>" for note in result.warnings
        )
        details_block = (
            '<details style="margin-top:8px;font-size:0.80rem;opacity:0.88;">'
            "<summary style='cursor:pointer;user-select:none;font-weight:500;'>"
            "Szczegóły techniczne potoku i wektora cech"
            "</summary>"
            f"<ul style='margin:6px 0 2px 18px;padding:0;'>{items_html}</ul>"
            "</details>"
        )

    return (
        f'<div style="border:1px solid var(--border-color-primary, #e5e7eb);'
        f"border-left:4px solid {accent_color};border-radius:8px;padding:14px 16px;"
        'background:var(--background-fill-primary, #ffffff);">'
        '<div style="display:flex;justify-content:space-between;align-items:center;'
        'flex-wrap:wrap;gap:8px;">'
        "<div>"
        '<div style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.04em;'
        'opacity:0.68;">Poziom ryzyka onkologicznego</div>'
        f'<div style="font-size:1.12rem;font-weight:700;color:{accent_color};margin-top:1px;">'
        f"{esc_level}</div>"
        "</div>"
        f'<div style="padding:5px 10px;border-radius:6px;background:{pill_bg};'
        f'color:{accent_color};font-size:0.84rem;font-weight:600;">{esc_rec}</div>'
        "</div>"
        '<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));'
        'gap:10px;margin-top:12px;">'
        '<div style="padding:9px 11px;border-radius:6px;'
        'background:var(--background-fill-secondary, #f9fafb);'
        'border:1px solid var(--border-color-primary, #e5e7eb);">'
        '<div style="font-size:0.75rem;opacity:0.72;">Rozpoznanie wiodące (Late Fusion)</div>'
        f'<div style="font-size:0.95rem;font-weight:600;margin-top:2px;">{esc_top}</div>'
        f'<div style="font-size:0.82rem;opacity:0.80;margin-top:1px;">'
        f"Prawdopodobieństwo: <strong>{result.top_probability * 100:.1f}%</strong></div>"
        "</div>"
        '<div style="padding:9px 11px;border-radius:6px;'
        'background:var(--background-fill-secondary, #f9fafb);'
        'border:1px solid var(--border-color-primary, #e5e7eb);">'
        '<div style="font-size:0.75rem;opacity:0.72;">Ryzyko złośliwości (MEL + BCC + SCC)</div>'
        f'<div style="font-size:1.10rem;font-weight:700;margin-top:2px;">'
        f"{result.malignant_raw_probability * 100:.2f}%</div>"
        f'<div style="font-size:0.78rem;opacity:0.75;margin-top:1px;">'
        f"Próg przesiewowy: {result.malignant_threshold * 100:.1f}%</div>"
        "</div>"
        '<div style="padding:9px 11px;border-radius:6px;'
        'background:var(--background-fill-secondary, #f9fafb);'
        'border:1px solid var(--border-color-primary, #e5e7eb);">'
        '<div style="font-size:0.75rem;opacity:0.72;">Samo CNN (tylko obraz)</div>'
        f'<div style="font-size:1.10rem;font-weight:700;margin-top:2px;">'
        f"{result.malignant_cnn_probability * 100:.2f}%</div>"
        '<div style="font-size:0.78rem;opacity:0.75;margin-top:1px;">'
        "Suma klas złośliwych bez kliniki</div>"
        "</div>"
        "</div>"
        '<div style="margin-top:10px;padding-top:8px;'
        'border-top:1px solid var(--border-color-primary, #e5e7eb);'
        'font-size:0.81rem;opacity:0.82;line-height:1.45;">'
        f"Pacjent: {esc_patient} · Mapa Grad-CAM: <strong>{esc_cam}</strong> · "
        f"Model: {esc_arch} + {esc_fusion_src}{prior_snippet}"
        "</div>"
        f"{demo_strip}"
        f"{details_block}"
        "</div>"
    )


def load_canonical_class_names(
    class_weights_path: Optional[Union[str, Path]] = None,
) -> List[str]:
    """Odczytuje kanoniczną kolejność klas z `class_weights.json` lub zwraca domyślne 7 klas ISIC 2024."""
    candidates: List[Path] = []
    if class_weights_path is not None:
        candidates.append(Path(class_weights_path))
    candidates.extend(
        [
            PROJECT_ROOT / "data" / "processed" / "class_weights.json",
            PROJECT_ROOT / "models" / "class_weights.json",
        ]
    )
    for path in candidates:
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                class_to_idx = payload.get("class_to_idx")
                if isinstance(class_to_idx, dict) and class_to_idx:
                    ordered = sorted(class_to_idx.items(), key=lambda kv: int(kv[1]))
                    return [str(name) for name, _ in ordered]
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return list(DEFAULT_ISIC2024_IDDX2_CLASSES)


def discover_cnn_weights(
    architecture: str = "densenet121",
    models_dir: Union[str, Path] = PROJECT_ROOT / "models",
    explicit_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Wyszukuje lokalny checkpoint wag CNN dla wskazanej architektury."""
    if explicit_path is not None:
        path = Path(explicit_path)
        if path.is_file():
            return path

    base = Path(models_dir)
    if architecture == "efficientnet_b4":
        candidates = [
            base / "efficientnet_b4" / "fold_0" / "EfficientNet-B4_fold0.pth",
            base / "efficientnet_b4" / "fold_0" / "efficientnet_b4.pth",
            base / "EfficientNet-B4_fold0.pth",
            base / "efficientnet_b4.pth",
        ]
    else:
        candidates = [
            base / "DenseNet-121_fold0.pth",
            base / "densenet121.pth",
            base / "fold_0" / "DenseNet-121_fold0.pth",
            base / "fold_0" / "densenet121.pth",
        ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def discover_meta_classifier(
    architecture: str = "densenet121",
    models_dir: Union[str, Path] = PROJECT_ROOT / "models",
    explicit_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """
    Wyszukuje zapisany meta-klasyfikator Late Fusion (`.joblib`) dopasowany do
    konkretnej architektury CNN (bez cichego podstawiania stackera DenseNet-121
    pod predykcje EfficientNet-B4).
    """
    if explicit_path is not None:
        path = Path(explicit_path)
        if path.is_file():
            return path

    base = Path(models_dir)
    if architecture == "efficientnet_b4":
        candidates = (
            base / "efficientnet_b4" / "late_fusion" / "meta_classifier_best.joblib",
            base / "efficientnet_b4" / "meta_classifier_best.joblib",
            base / "meta_classifier_efficientnet_b4.joblib",
        )
    else:
        candidates = (
            base / "meta_classifier_best.joblib",
            base / "late_fusion_best.joblib",
        )

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def discover_gui_meta_classifier(
    architecture: str = "densenet121",
    models_dir: Union[str, Path] = PROJECT_ROOT / "models",
    explicit_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """
    Wyszukuje uproszczony meta-klasyfikator GUI (`.joblib`) trenowany wyłącznie na
    prawdopodobieństwach CNN i 5 cechach formularza klinicznego (bez 3D-TBP i `*_pat_z`).
    """
    if explicit_path is not None:
        path = Path(explicit_path)
        if path.is_file():
            return path

    base = Path(models_dir)
    if architecture == "efficientnet_b4":
        candidates = (
            base / "efficientnet_b4" / "late_fusion" / "meta_classifier_gui.joblib",
            base / "efficientnet_b4" / "meta_classifier_gui.joblib",
            base / "meta_classifier_gui_efficientnet_b4.joblib",
        )
    else:
        candidates = (
            base / "meta_classifier_gui.joblib",
            base / "late_fusion_gui.joblib",
        )

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _validate_rgb_dimensions(height: int, width: int) -> None:
    if height < MIN_IMAGE_DIM or width < MIN_IMAGE_DIM:
        raise ValueError(
            f"Obraz jest zbyt mały ({width}x{height} px) — minimalny wymagany rozmiar to "
            f"{MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} px."
        )


def prepare_rgb_image(image: Union[Image.Image, np.ndarray, str, Path]) -> np.ndarray:
    """Konwertuje i waliduje wejście obrazu (PIL, numpy lub ścieżka) do tablicy RGB `uint8` `(H, W, 3)`."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as pil_img:
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
            _validate_rgb_dimensions(rgb.shape[0], rgb.shape[1])
            return rgb
    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        _validate_rgb_dimensions(rgb.shape[0], rgb.shape[1])
        return rgb

    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError("Przekazano pustą tablicę obrazu (0 pikseli).")
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Oczekiwano obrazu RGB (H, W, 3), otrzymano kształt {arr.shape}.")

    _validate_rgb_dimensions(arr.shape[0], arr.shape[1])

    if np.issubdtype(arr.dtype, np.floating):
        finite_mask = np.isfinite(arr)
        if not finite_mask.any():
            raise ValueError("Obraz zawiera wyłącznie wartości nieliczbowe (NaN / Inf).")
        if float(finite_mask.mean()) < 0.5:
            raise ValueError("Obraz jest uszkodzony (ponad 50% pikseli ma wartość NaN / Inf).")
        clean = np.where(finite_mask, arr, 0.0)
        if float(np.max(clean)) <= 1.0 and float(np.min(clean)) >= 0.0:
            clean = clean * 255.0
        arr = np.clip(clean, 0.0, 255.0).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _extract_expected_pipeline_columns(pipeline: Any) -> Tuple[List[str], List[str], List[str]]:
    """
    Odczytuje listę kolumn wejściowych oczekiwanych przez zapisany `Pipeline` Late Fusion,
    wraz z rozbiciem na kolumny kategoryczne i kolumny prawdopodobieństw `prob_*`.
    """
    all_cols: List[str] = []
    cat_cols: List[str] = []
    prob_cols: List[str] = []

    if hasattr(pipeline, "feature_names_in_"):
        all_cols = [str(c) for c in pipeline.feature_names_in_]

    preprocessor = None
    if hasattr(pipeline, "named_steps") and "preprocessor" in pipeline.named_steps:
        preprocessor = pipeline.named_steps["preprocessor"]

    if preprocessor is not None and hasattr(preprocessor, "transformers_"):
        for name, _transformer, cols in preprocessor.transformers_:
            if cols == "drop" or cols is None:
                continue
            col_list = (
                [str(c) for c in cols]
                if isinstance(cols, (list, tuple, np.ndarray, pd.Index))
                else [str(cols)]
            )
            for c in col_list:
                if c not in all_cols:
                    all_cols.append(c)
            if "cat" in str(name).lower():
                cat_cols.extend(col_list)
            elif "prob" in str(name).lower():
                prob_cols.extend(col_list)

    if not prob_cols:
        prob_cols = [c for c in all_cols if c.startswith("prob_") and not c.endswith("_pat_z")]

    return all_cols, cat_cols, prob_cols


def _build_meta_feature_frame_with_stats(
    cnn_probs: np.ndarray,
    class_names: Sequence[str],
    metadata: ClinicalMetadata,
    pipeline: Any,
) -> Tuple[pd.DataFrame, int, int, int, int]:
    """
    Konstruuje 1-wierszową ramkę `pd.DataFrame` zgodną ze schematem `Pipeline` Late Fusion
    oraz zwraca liczniki kolumn:
    `(imputed_tbp_count, neutral_pat_z_count, provided_tbp_count, provided_pat_z_count)`.
    """
    expected_cols, cat_cols, prob_cols = _extract_expected_pipeline_columns(pipeline)
    cat_set = set(cat_cols)
    prob_set = set(prob_cols)

    prob_map: Dict[str, float] = {}
    for idx, cls_name in enumerate(class_names):
        val = float(cnn_probs[idx]) if idx < len(cnn_probs) else 0.0
        prob_map[sanitize_class_column_name(cls_name)] = val

    for expected_prob_col in prob_set:
        if expected_prob_col not in prob_map:
            logger.warning(
                "Potok Late Fusion oczekuje nieznanej kolumny prawdopodobieństwa '%s' — ustawiono 0.0.",
                expected_prob_col,
            )
            prob_map[expected_prob_col] = 0.0

    age_val = metadata.normalized_age()
    sex_val = metadata.normalized_sex()
    site_val = metadata.normalized_site()
    diam_val = metadata.normalized_diameter()
    lesion_count_log = float(np.log1p(max(1, int(metadata.patient_lesion_count))))

    known_values: Dict[str, Any] = {
        **prob_map,
        "age_approx": np.nan if age_val is None else float(age_val),
        "clin_size_long_diam_mm": float(diam_val),
        "age_is_missing": 1.0 if age_val is None else 0.0,
        "sex_is_missing": 1.0 if sex_val is None else 0.0,
        "sex": np.nan if sex_val is None else sex_val,
        "anatom_site_general": np.nan if site_val is None else site_val,
        "patient_lesion_count": lesion_count_log,
    }

    extra_tbp = metadata.extra_tbp_features or {}

    if not expected_cols:
        expected_cols = list(known_values.keys())

    row: Dict[str, Any] = {}
    imputed_tbp_count = 0
    neutral_pat_z_count = 0
    provided_tbp_count = 0
    provided_pat_z_count = 0

    for col in expected_cols:
        if col in known_values:
            row[col] = known_values[col]
        elif col in extra_tbp and extra_tbp[col] is not None:
            try:
                fval = float(extra_tbp[col])
                if np.isfinite(fval):
                    row[col] = fval
                    if col.endswith("_pat_z"):
                        provided_pat_z_count += 1
                    elif col.startswith("tbp_"):
                        provided_tbp_count += 1
                    continue
            except (TypeError, ValueError):
                pass
            row[col] = 0.0 if col.endswith("_pat_z") else np.nan
            if col.endswith("_pat_z"):
                neutral_pat_z_count += 1
            elif col.startswith("tbp_"):
                imputed_tbp_count += 1
        elif col.endswith("_pat_z"):
            # Dla pojedynczej badanej zmiany neutralny z-score wewnątrz pacjenta wynosi 0.0
            row[col] = 0.0
            neutral_pat_z_count += 1
        elif col in cat_set:
            row[col] = np.nan
        else:
            # Nieobserwowane cechy 3D-TBP uzupełni wbudowany SimpleImputer(strategy="median")
            row[col] = np.nan
            if col.startswith("tbp_"):
                imputed_tbp_count += 1

    df = pd.DataFrame([row], columns=expected_cols)
    for col in expected_cols:
        if col in cat_set:
            df[col] = df[col].astype(object)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    return df, imputed_tbp_count, neutral_pat_z_count, provided_tbp_count, provided_pat_z_count


def build_meta_feature_frame(
    cnn_probs: np.ndarray,
    class_names: Sequence[str],
    metadata: ClinicalMetadata,
    pipeline: Any,
) -> pd.DataFrame:
    """
    Konstruuje 1-wierszową ramkę `pd.DataFrame` w pełni zgodną ze schematem kolumn
    wytrenowanego potoku `meta_classifier_best.joblib` (w tym opcjonalnych kolumn
    3D-TBP oraz wewnątrzpacjenckich cech *Ugly Duckling*).
    """
    df, _, _, _, _ = _build_meta_feature_frame_with_stats(
        cnn_probs=cnn_probs,
        class_names=class_names,
        metadata=metadata,
        pipeline=pipeline,
    )
    return df


def _heuristic_demo_fusion(
    cnn_probs: np.ndarray,
    class_names: Sequence[str],
    metadata: ClinicalMetadata,
) -> np.ndarray:
    """
    Delikatna, deterministyczna modulacja prawdopodobieństw dla trybu demonstracyjnego
    (gdy brak pliku `.joblib`), odzwierciedlająca główne kierunki z analizy EDA i SHAP
    (wiek, średnica zmiany, lokalizacja w obszarze głowy/szyi).
    """
    logits = np.log(np.clip(np.asarray(cnn_probs, dtype=np.float64), 1e-6, 1.0))

    age = metadata.normalized_age()
    diam = metadata.normalized_diameter()
    site = metadata.normalized_site()

    risk_shift = 0.0
    if age is not None:
        risk_shift += float(np.clip((age - 55.0) / 40.0, -0.5, 0.7)) * 0.45
    risk_shift += float(np.clip((diam - 5.0) / 10.0, -0.4, 1.0)) * 0.55
    if site == "head/neck":
        risk_shift += 0.20

    adjusted = logits.copy()
    for idx, cls_name in enumerate(class_names):
        if is_malignant_class(cls_name):
            adjusted[idx] += risk_shift
        elif "benign (unspecified)" in cls_name.lower():
            adjusted[idx] -= 0.5 * risk_shift

    adjusted -= float(np.max(adjusted))
    exp_vals = np.exp(adjusted)
    return exp_vals / float(np.sum(exp_vals))


class DiagnosticInferenceEngine:
    """
    Główny silnik wnioskowania obsługujący pojedyncze przypadki kliniczne
    dla aplikacji Gradio (`app.py`), z synchronizacją wątków dla hooków Grad-CAM.
    """

    def __init__(
        self,
        architecture: str = "densenet121",
        weights_path: Optional[Union[str, Path]] = None,
        meta_model_path: Optional[Union[str, Path]] = None,
        gui_meta_model_path: Optional[Union[str, Path]] = None,
        class_weights_path: Optional[Union[str, Path]] = None,
        models_dir: Union[str, Path] = PROJECT_ROOT / "models",
        optuna_params_path: Optional[Union[str, Path]] = None,
        gui_params_path: Optional[Union[str, Path]] = None,
        hf_repo_id: Optional[str] = None,
        img_size: int = DEFAULT_IMG_SIZE,
        device: Optional[Union[torch.device, str]] = None,
        allow_demo_fallback: bool = True,
    ) -> None:
        if architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Nieobsługiwana architektura '{architecture}'. "
                f"Dozwolone: {', '.join(SUPPORTED_ARCHITECTURES)}."
            )

        self.architecture = architecture
        self.models_dir = Path(models_dir)
        self.hf_repo_id = hf_repo_id
        self.img_size = int(img_size)
        self.device = torch.device(device) if device is not None else get_device()
        self._infer_lock = threading.Lock()

        self.class_names = load_canonical_class_names(class_weights_path)
        self.display_labels = [format_display_label(name) for name in self.class_names]

        resolved_optuna_path = discover_optuna_params_path(
            architecture=self.architecture,
            models_dir=self.models_dir,
            explicit_path=optuna_params_path,
        )
        self.calibration = load_calibration_config(resolved_optuna_path)

        resolved_gui_params_path = discover_gui_params_path(
            architecture=self.architecture,
            models_dir=self.models_dir,
            explicit_path=gui_params_path,
        )
        self.gui_calibration = (
            load_calibration_config(resolved_gui_params_path)
            if resolved_gui_params_path is not None
            else self.calibration
        )
        self.transform = get_pad_to_16_transforms(
            max_size=self.img_size,
            pad_divisor=16,
            pad_to_square=True,
            normalize=True,
            to_tensor=True,
        )

        self.cnn_weights_path: Optional[Path] = discover_cnn_weights(
            architecture=self.architecture,
            models_dir=self.models_dir,
            explicit_path=weights_path,
        )
        if self.cnn_weights_path is None:
            hub_filename = (
                "DenseNet-121_fold0.pth"
                if self.architecture == "densenet121"
                else "EfficientNet-B4_fold0.pth"
            )
            self.cnn_weights_path = resolve_hf_hub_artifact(
                filename=hub_filename,
                repo_id=self.hf_repo_id,
            )

        self.meta_model_path: Optional[Path] = discover_meta_classifier(
            architecture=self.architecture,
            models_dir=self.models_dir,
            explicit_path=meta_model_path,
        )
        if self.meta_model_path is None:
            hub_meta_candidates = (
                ("meta_classifier_best.joblib",)
                if self.architecture == "densenet121"
                else (
                    "efficientnet_b4/late_fusion/meta_classifier_best.joblib",
                    "meta_classifier_efficientnet_b4.joblib",
                )
            )
            for hub_meta_name in hub_meta_candidates:
                candidate_path = resolve_hf_hub_artifact(
                    filename=hub_meta_name,
                    repo_id=self.hf_repo_id,
                )
                if candidate_path is not None:
                    self.meta_model_path = candidate_path
                    break

        self.gui_meta_model_path: Optional[Path] = (
            discover_gui_meta_classifier(
                architecture=self.architecture,
                models_dir=self.models_dir,
                explicit_path=gui_meta_model_path,
            )
            if (meta_model_path is None or gui_meta_model_path is not None)
            else None
        )
        if self.gui_meta_model_path is None and meta_model_path is None:
            hub_gui_candidates = (
                ("meta_classifier_gui.joblib",)
                if self.architecture == "densenet121"
                else (
                    "efficientnet_b4/late_fusion/meta_classifier_gui.joblib",
                    "meta_classifier_gui_efficientnet_b4.joblib",
                )
            )
            for hub_gui_name in hub_gui_candidates:
                candidate_path = resolve_hf_hub_artifact(
                    filename=hub_gui_name,
                    repo_id=self.hf_repo_id,
                )
                if candidate_path is not None:
                    self.gui_meta_model_path = candidate_path
                    break

        self.warnings: List[str] = []
        self.cnn_is_demo: bool = False
        self.meta_is_demo: bool = False
        self.model: nn.Module = self._load_cnn_model(allow_demo_fallback=allow_demo_fallback)
        self.gui_meta_pipeline: Optional[Any] = self._load_optional_pipeline(self.gui_meta_model_path)
        self.meta_pipeline: Optional[Any] = self._load_meta_pipeline(
            allow_demo_fallback=allow_demo_fallback or (self.gui_meta_pipeline is not None)
        )
        if self.meta_pipeline is None and self.gui_meta_pipeline is not None:
            self.meta_is_demo = False
        self.is_demo_mode: bool = self.cnn_is_demo or self.meta_is_demo

    def _load_optional_pipeline(self, path: Optional[Path]) -> Optional[Any]:
        if path is not None and path.is_file():
            try:
                return joblib.load(path)
            except Exception as exc:
                logger.warning("Nie udało się wczytać uproszczonego meta-klasyfikatora '%s': %s", path, exc)
        return None

    def _load_cnn_model(self, allow_demo_fallback: bool) -> nn.Module:
        if self.cnn_weights_path is not None and self.cnn_weights_path.is_file():
            try:
                model = get_model(
                    num_classes=len(self.class_names),
                    device=self.device,
                    pretrained=False,
                    model_name=self.architecture,
                )
                state_dict = _load_state_dict(self.cnn_weights_path, self.device)
                model.load_state_dict(state_dict, strict=True)
                model.eval()
                return model
            except Exception as exc:
                if not allow_demo_fallback:
                    raise
                logger.warning(
                    "Nie udało się wczytać wag CNN '%s': %s — przełączono na tryb demonstracyjny.",
                    self.cnn_weights_path,
                    exc,
                )
                self.cnn_weights_path = None

        if not allow_demo_fallback:
            raise FileNotFoundError(
                f"Nie znaleziono pliku wag CNN dla '{self.architecture}' w katalogu {self.models_dir}."
            )

        # Deterministyczna inicjalizacja w trybie demonstracyjnym bez mutowania globalnego RNG PyTorcha
        with torch.random.fork_rng():
            torch.manual_seed(42)
            model = get_model(
                num_classes=len(self.class_names),
                device=self.device,
                pretrained=False,
                model_name=self.architecture,
            )
        model.eval()
        self.cnn_is_demo = True
        self.warnings.append(
            f"Brak lokalnego checkpointu CNN ({self.architecture}) — "
            "aktywowano inicjalizację demonstracyjną (pobieranie wag: "
            "python src/utils/artifact_sync.py --download)."
        )
        return model

    def _load_meta_pipeline(self, allow_demo_fallback: bool) -> Optional[Any]:
        if self.meta_model_path is not None and self.meta_model_path.is_file():
            try:
                return joblib.load(self.meta_model_path)
            except Exception as exc:
                if not allow_demo_fallback:
                    raise
                logger.warning(
                    "Nie udało się wczytać meta-klasyfikatora '%s': %s — przełączono na fuzję demo.",
                    self.meta_model_path,
                    exc,
                )
                self.meta_model_path = None

        if not allow_demo_fallback:
            raise FileNotFoundError(
                f"Nie znaleziono meta-klasyfikatora Late Fusion (.joblib) dla '{self.architecture}' "
                f"w katalogu {self.models_dir}."
            )

        self.meta_is_demo = True
        expected_hint = (
            "meta_classifier_best.joblib"
            if self.architecture == "densenet121"
            else "efficientnet_b4/late_fusion/meta_classifier_best.joblib"
        )
        self.warnings.append(
            f"Brak meta-klasyfikatora ({expected_hint}) dla {self.architecture} — "
            "używana jest demonstracyjna fuzja heurystyczna."
        )
        return None

    def preprocess_image(
        self,
        image: Union[Image.Image, np.ndarray, str, Path],
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """Zwraca tensor `(1, 3, H, W)` na aktywnym urządzeniu oraz zdenormalizowany obraz RGB `[0, 1]`."""
        rgb_uint8 = prepare_rgb_image(image)
        transformed = self.transform(image=rgb_uint8)["image"]
        input_tensor = transformed.unsqueeze(0).to(self.device)
        original_rgb = denormalize_image(input_tensor, mean=NORM_MEAN, std=NORM_STD)
        return input_tensor, original_rgb

    def _predict_cnn(self, input_tensor: torch.Tensor) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        return np.asarray(probs, dtype=np.float64)

    def _select_fusion_pipeline(
        self,
        metadata: ClinicalMetadata,
        fusion_mode: str = "auto",
    ) -> Tuple[Optional[Any], CalibrationConfig, str]:
        """Wybiera właściwy meta-klasyfikator i kalibrację (uproszczony 5-cechowy vs pełny 3D-TBP)."""
        mode = str(fusion_mode or "auto").strip().lower()
        if mode == "full_3d_tbp":
            if self.meta_pipeline is not None:
                return self.meta_pipeline, self.calibration, "full_3d_tbp"
            if self.gui_meta_pipeline is not None:
                return self.gui_meta_pipeline, self.gui_calibration, "simplified_clinical"
            return None, self.calibration, "demo_heuristic"

        if mode == "simplified":
            if self.gui_meta_pipeline is not None:
                return self.gui_meta_pipeline, self.gui_calibration, "simplified_clinical"
            if self.meta_pipeline is not None:
                return self.meta_pipeline, self.calibration, "full_3d_tbp"
            return None, self.calibration, "demo_heuristic"

        # Tryb automatyczny: pełny 3D-TBP gdy przekazano cechy tbp_*/pat_z, w przeciwnym razie uproszczony GUI
        if metadata.has_tbp_context() and self.meta_pipeline is not None:
            return self.meta_pipeline, self.calibration, "full_3d_tbp"
        if self.gui_meta_pipeline is not None:
            return self.gui_meta_pipeline, self.gui_calibration, "simplified_clinical"
        if self.meta_pipeline is not None:
            return self.meta_pipeline, self.calibration, "full_3d_tbp"
        return None, self.calibration, "demo_heuristic"

    def _predict_fusion(
        self,
        cnn_probs: np.ndarray,
        metadata: ClinicalMetadata,
        fusion_mode: str = "auto",
    ) -> Tuple[np.ndarray, bool, int, int, int, int, CalibrationConfig, str]:
        active_pipeline, active_cal, mode_used = self._select_fusion_pipeline(metadata, fusion_mode)
        if active_pipeline is None:
            return (
                _heuristic_demo_fusion(cnn_probs, self.class_names, metadata),
                False,
                0,
                0,
                0,
                0,
                active_cal,
                "demo_heuristic",
            )

        (
            feature_df,
            imputed_tbp,
            neutral_pat_z,
            provided_tbp,
            provided_pat_z,
        ) = _build_meta_feature_frame_with_stats(
            cnn_probs=cnn_probs,
            class_names=self.class_names,
            metadata=metadata,
            pipeline=active_pipeline,
        )
        raw_probs = np.asarray(active_pipeline.predict_proba(feature_df), dtype=np.float64)[0]

        # Dopasowanie kolejności klas z estymatora sklearn (`classes_`) do kanonicznej listy klas
        aligned = np.zeros(len(self.class_names), dtype=np.float64)
        estimator_classes = getattr(active_pipeline, "classes_", None)
        if estimator_classes is not None and len(estimator_classes) == len(raw_probs):
            for col_i, cls_id in enumerate(estimator_classes):
                idx = int(cls_id)
                if 0 <= idx < len(aligned):
                    aligned[idx] = float(raw_probs[col_i])
        else:
            limit = min(len(aligned), len(raw_probs))
            aligned[:limit] = raw_probs[:limit]

        total = float(aligned.sum())
        if total > 0.0:
            aligned /= total
        return (
            aligned,
            True,
            imputed_tbp,
            neutral_pat_z,
            provided_tbp,
            provided_pat_z,
            active_cal,
            mode_used,
        )

    def _resolve_gradcam_target_index(
        self,
        decision_probs: np.ndarray,
        target_class: Optional[Union[int, str]] = None,
    ) -> int:
        if target_class is None:
            return int(np.argmax(decision_probs))
        if isinstance(target_class, int):
            return int(np.clip(target_class, 0, len(self.class_names) - 1))

        cleaned = str(target_class).strip().lower()
        if cleaned in {"", "auto", "top", "automatyczna (top predykcja)"}:
            return int(np.argmax(decision_probs))

        for idx, (raw_name, disp_name) in enumerate(zip(self.class_names, self.display_labels)):
            if cleaned in {raw_name.lower(), disp_name.lower()}:
                return idx
        for idx, (raw_name, disp_name) in enumerate(zip(self.class_names, self.display_labels)):
            if cleaned in raw_name.lower() or cleaned in disp_name.lower():
                return idx
        return int(np.argmax(decision_probs))

    def predict(
        self,
        image: Union[Image.Image, np.ndarray, str, Path],
        metadata: Optional[ClinicalMetadata] = None,
        gradcam_target: Optional[Union[int, str]] = None,
        apply_prior_calibration: bool = True,
        fusion_mode: str = "auto",
    ) -> PredictionResult:
        """
        Uruchamia pełny potok: preprocessing -> CNN -> Late Fusion -> Grad-CAM
        dla pojedynczego obrazu i metadanych pacjenta.
        """
        meta = metadata if metadata is not None else ClinicalMetadata()
        input_tensor, original_rgb = self.preprocess_image(image)

        with self._infer_lock:
            cnn_probs = self._predict_cnn(input_tensor)
            (
                raw_fusion_probs,
                used_meta,
                imputed_tbp,
                neutral_pat_z,
                provided_tbp,
                provided_pat_z,
                active_cal,
                mode_used,
            ) = self._predict_fusion(cnn_probs, meta, fusion_mode=fusion_mode)

            prior_applied = False
            prior_adjusted_probs = raw_fusion_probs.copy()
            if (
                apply_prior_calibration
                and used_meta
                and active_cal.majority_prior_scale != 1.0
            ):
                prior_adjusted_probs = apply_majority_prior_scale(
                    raw_fusion_probs.reshape(1, -1),
                    scale=active_cal.majority_prior_scale,
                    majority_class=active_cal.majority_class_idx,
                )[0]
                prior_applied = True

            decision_probs = prior_adjusted_probs if prior_applied else raw_fusion_probs
            target_idx = self._resolve_gradcam_target_index(decision_probs, gradcam_target)
            overlay_uint8, _heatmap = make_gradcam_overlay(
                model=self.model,
                input_tensor=input_tensor,
                target_category=target_idx,
                mean=NORM_MEAN,
                std=NORM_STD,
            )

        side_by_side = make_side_by_side_pair(original_rgb, overlay_uint8)

        # Spójność kliniczna: wykres prawdopodobieństw i klasa dominująca a posteriori
        # bazują na rzeczywistych prawdopodobieństwach `raw_fusion_probs`, a nie na przeskalowanym
        # indeksie MCC (gdzie `scale ~ 0.024` sztucznie zawyżałby małe prawdopodobieństwa do >40%).
        top_idx = int(np.argmax(raw_fusion_probs))
        cal_top_idx = int(np.argmax(prior_adjusted_probs))
        mal_indices = [i for i, name in enumerate(self.class_names) if is_malignant_class(name)]
        malignant_raw_prob = float(np.clip(sum(raw_fusion_probs[i] for i in mal_indices), 0.0, 1.0))
        malignant_cnn_prob = float(np.clip(sum(cnn_probs[i] for i in mal_indices), 0.0, 1.0))
        risk_level, _ = classify_risk_level(
            malignant_raw_prob,
            threshold=active_cal.malignant_threshold,
            high_threshold=active_cal.malignant_high_threshold,
        )

        cnn_prob_dict = {
            self.display_labels[i]: float(cnn_probs[i]) for i in range(len(self.class_names))
        }
        fusion_prob_dict = {
            self.display_labels[i]: float(raw_fusion_probs[i]) for i in range(len(self.class_names))
        }
        prior_adj_dict = {
            self.display_labels[i]: float(prior_adjusted_probs[i])
            for i in range(len(self.class_names))
        }

        call_warnings = list(self.warnings)
        if mode_used == "simplified_clinical":
            call_warnings.append(
                "Aktywny tryb uproszczony (obraz CNN + 5 cech wywiadu klinicznego — bez nieobserwowanych cech skanera 3D-TBP). "
                "Aby uruchomić pełny model 61-cechowy, wgraj plik JSON/CSV z metadanymi 3D-TBP w ustawieniach zaawansowanych."
            )
        elif provided_tbp > 0 or provided_pat_z > 0:
            call_warnings.append(
                f"Aktywny tryb pełny 3D-TBP: wczytano {provided_tbp} cech morfometrycznych TBP oraz "
                f"{provided_pat_z} cech wewnątrzpacjenckich *_pat_z"
                + (
                    f" (pozostałe brakujące uzupełniono: 3D-TBP={imputed_tbp}, *_pat_z={neutral_pat_z})."
                    if (imputed_tbp > 0 or neutral_pat_z > 0)
                    else "."
                )
            )
        elif imputed_tbp > 0 or neutral_pat_z > 0:
            call_warnings.append(
                f"Formularz obejmuje 5 cech klinicznych — nieobserwowane cechy morfometryczne "
                f"3D-TBP ({imputed_tbp}) uzupełniono medianą populacyjną potoku, a cechy "
                f"wewnątrzpacjenckie *_pat_z ({neutral_pat_z}) przyjęto jako neutralne 0.0."
            )

        return PredictionResult(
            class_names=list(self.class_names),
            display_labels=list(self.display_labels),
            cnn_probabilities=cnn_prob_dict,
            fusion_probabilities=fusion_prob_dict,
            top_class_name=self.class_names[top_idx],
            top_display_label=self.display_labels[top_idx],
            top_probability=float(raw_fusion_probs[top_idx]),
            malignant_probability=malignant_raw_prob,
            malignant_raw_probability=malignant_raw_prob,
            malignant_cnn_probability=malignant_cnn_prob,
            malignant_threshold=active_cal.malignant_threshold,
            risk_level=risk_level,
            gradcam_overlay=overlay_uint8,
            gradcam_side_by_side=side_by_side,
            gradcam_target_label=self.display_labels[target_idx],
            architecture=self.architecture,
            used_meta_classifier=used_meta,
            prior_calibration_applied=prior_applied,
            is_demo_mode=self.is_demo_mode,
            prior_adjusted_probabilities=prior_adj_dict,
            calibrated_top_class_name=self.class_names[cal_top_idx],
            calibrated_top_display_label=self.display_labels[cal_top_idx],
            calibrated_top_score=float(prior_adjusted_probs[cal_top_idx]),
            prior_scale_used=float(active_cal.majority_prior_scale if prior_applied else 1.0),
            cnn_is_demo=self.cnn_is_demo,
            meta_is_demo=self.meta_is_demo,
            imputed_tbp_count=imputed_tbp,
            neutral_pat_z_count=neutral_pat_z,
            provided_tbp_count=provided_tbp,
            provided_pat_z_count=provided_pat_z,
            fusion_mode_used=mode_used,
            malignant_high_threshold=active_cal.malignant_high_threshold,
            warnings=call_warnings,
        )
