#!/usr/bin/env python3
"""
Interaktywny panel diagnostyczny wspomagający ocenę zmian skórnych w Gradio
(wdrożenie lokalne oraz Hugging Face Spaces).

Funkcjonalność:
- formularz kliniczny dla lekarza (obraz dermatoskopowy + wiek, średnica, płeć,
  lokalizacja anatomiczna, liczba zmian pacjenta),
- multimodalna klasyfikacja Late Fusion (`DenseNet-121` / `EfficientNet-B4` +
  dedykowany meta-klasyfikator `.joblib`) wraz z porównaniem do samej sieci CNN,
- wizualizacja wyjaśnialności XAI (mapa cieplna Grad-CAM dla wybranej klasy),
- sekcja `gr.Examples()` z przykładowymi przypadkami klinicznymi (miniatury zmian + jedna kolumna wieku).

Uruchomienie lokalne:
    python app.py
"""

from __future__ import annotations

import argparse
import html
import inspect
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple, Union

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import gradio as gr
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.inference import (
    ANATOM_SITE_OPTIONS,
    CLINICAL_DISPLAY_LABELS,
    DEFAULT_IMG_SIZE,
    DEFAULT_ISIC2024_IDDX2_CLASSES,
    SEX_OPTIONS,
    SUPPORTED_ARCHITECTURES,
    ClinicalMetadata,
    DiagnosticInferenceEngine,
    format_clinical_summary_markdown,
    parse_tbp_metadata_file,
)
from src.utils.demo_examples import DEFAULT_EXAMPLES_DIR, load_gradio_examples

logger = logging.getLogger(__name__)

AUTO_GRADCAM_OPTION = "Automatyczna (top predykcja)"
DEFAULT_GRADCAM_VIEW = "Porównanie (Oryginał | Grad-CAM)"
DEFAULT_SUMMARY_PLACEHOLDER = (
    '<div style="border:1px dashed var(--border-color-primary, #d1d5db);'
    'border-radius:8px;padding:14px 18px;font-size:0.88rem;opacity:0.78;">'
    "Wgraj obraz dermatoskopowy oraz uzupełnij wymagane pola wywiadu powyżej "
    "(lub wybierz gotowy wiersz z sekcji <strong>Przykłady pacjentów</strong> na dole strony), "
    "aby odblokować przycisk <strong>Analizuj przypadek</strong>."
    "</div>"
)

RESULTS_HEADER_HTML = (
    '<div style="font-size:0.95rem;font-weight:600;margin:4px 0 8px 0;">'
    "Wynik analizy"
    "</div>"
)

LOADING_SPINNER_HTML = RESULTS_HEADER_HTML + (
    "<style>@keyframes sc-spin { to { transform: rotate(360deg); } }</style>"
    '<div style="display:flex;align-items:center;gap:12px;'
    "border:1px solid var(--border-color-primary, #e5e7eb);"
    "border-radius:8px;padding:16px 18px;"
    'background:var(--background-fill-secondary, #f9fafb);font-size:0.88rem;">'
    '<span style="width:18px;height:18px;border:2.5px solid rgba(107,114,128,0.28);'
    "border-top-color:var(--color-accent, #ea580c);border-radius:50%;"
    'display:inline-block;flex-shrink:0;animation:sc-spin 0.75s linear infinite;"></span>'
    "<div>"
    '<div style="font-weight:600;">Trwa analiza przypadku…</div>'
    '<div style="font-size:0.80rem;opacity:0.75;margin-top:1px;">'
    "Ekstrakcja cech CNN, fuzja z wywiadem klinicznym i generowanie mapy Grad-CAM"
    "</div>"
    "</div>"
    "</div>"
)

_HTML_SUPPORTS_PADDING = "padding" in inspect.signature(gr.HTML.__init__).parameters


def _html_component(value: str) -> gr.HTML:
    """Tworzy komponent `gr.HTML` bez ostrzeżeń deprecation w Gradio 4.x/5.x/6.x."""
    if _HTML_SUPPORTS_PADDING:
        return gr.HTML(value=value, padding=False)
    return gr.HTML(value=value)


GRADCAM_TARGET_CHOICES = [
    AUTO_GRADCAM_OPTION,
    *[CLINICAL_DISPLAY_LABELS[c] for c in DEFAULT_ISIC2024_IDDX2_CLASSES],
]

ARCHITECTURE_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("DenseNet-121 (domyślny)", "densenet121"),
    ("EfficientNet-B4 (challenger)", "efficientnet_b4"),
)

FUSION_MODE_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("Automatyczny (uproszczony / pełny po wgraniu 3D-TBP)", "auto"),
    ("Uproszczony (obraz + 5 cech wywiadu)", "simplified"),
    ("Pełny 3D-TBP (61 cech — z pliku JSON/CSV)", "full_3d_tbp"),
)

CLINICAL_FORM_CSS = """
<style>
/* Pole liczbowe jako główne wejście formularza, suwak poniżej jako dyskretna pomoc */
.sc-clinical-slider .head {
    flex-direction: column !important;
    align-items: stretch !important;
    gap: 6px !important;
    margin-bottom: 7px !important;
}
.sc-clinical-slider .head > .tab-like-container {
    margin-left: 0 !important;
    width: 100% !important;
    height: 38px !important;
    border-radius: 6px !important;
    border: 1px solid var(--input-border-color, #d1d5db) !important;
    background: var(--input-background-fill, #ffffff) !important;
}
.sc-clinical-slider .head input[type="number"] {
    width: 100% !important;
    height: 100% !important;
    text-align: left !important;
    padding: 6px 11px !important;
    font-size: 0.94rem !important;
    font-weight: 500 !important;
}
.sc-clinical-slider .reset-button {
    display: none !important;
}
.sc-clinical-slider .slider_input_container {
    opacity: 0.72;
    gap: 6px !important;
    --slider-color: #64748b !important;
}
.sc-clinical-slider .slider_input_container:hover {
    opacity: 0.95;
}
.sc-clinical-slider input[type="range"]::-webkit-slider-runnable-track {
    height: 4px !important;
}
.sc-clinical-slider input[type="range"]::-webkit-slider-thumb {
    height: 13px !important;
    width: 13px !important;
    margin-top: -4.5px !important;
    border: 1.5px solid #475569 !important;
}
.sc-clinical-slider input[type="range"]::-moz-range-track,
.sc-clinical-slider input[type="range"]::-moz-range-progress {
    height: 4px !important;
}
.sc-clinical-slider input[type="range"]::-moz-range-thumb {
    height: 13px !important;
    width: 13px !important;
    border: 1.5px solid #475569 !important;
}
.sc-clinical-slider .min_value,
.sc-clinical-slider .max_value {
    font-size: 0.72rem !important;
}
/* Stan wy\u0142\u0105czony (wiek nieznany): wyra\u017anie wyszarzone pole, warto\u015b\u0107 i suwak */
.sc-clinical-slider:has(input[disabled]) {
    filter: grayscale(1) !important;
}
.sc-clinical-slider:has(input[disabled]) .head > label {
    opacity: 0.45 !important;
}
.sc-clinical-slider:has(input[disabled]) .tab-like-container {
    background: #e5e7eb !important;
    border-color: #cbd5e1 !important;
    cursor: not-allowed !important;
}
.sc-clinical-slider:has(input[disabled]) input[type=\"number\"] {
    background: transparent !important;
    color: #9ca3af !important;
    -webkit-text-fill-color: #9ca3af !important;
    cursor: not-allowed !important;
}
.sc-clinical-slider:has(input[disabled]) .slider_input_container {
    opacity: 0.3 !important;
    pointer-events: none !important;
}
/* Zintegrowany przełącznik 'Wiek nieznany' bezpośrednio w nagłówku pola wieku */
.sc-age-box {
    position: relative !important;
    gap: 0 !important;
}
.sc-age-box .sc-clinical-slider .head > label {
    padding-right: 145px !important;
}
.sc-age-missing {
    position: absolute !important;
    top: 8px !important;
    right: 12px !important;
    z-index: 5 !important;
    width: auto !important;
    min-width: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}
.sc-age-missing label {
    display: inline-flex !important;
    align-items: center !important;
    gap: 6px !important;
    padding: 3px 10px !important;
    border-radius: 6px !important;
    border: 1px solid #94a3b8 !important;
    background: var(--background-fill-secondary, #f1f5f9) !important;
    font-size: 0.80rem !important;
    font-weight: 600 !important;
    color: var(--body-text-color, #1e293b) !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
}
.sc-age-missing label:hover {
    border-color: var(--color-accent, #ea580c) !important;
}
.sc-age-missing label:has(input:checked) {
    background: rgba(234, 88, 12, 0.12) !important;
    border-color: var(--color-accent, #ea580c) !important;
    color: var(--color-accent, #c2410c) !important;
}
/* Równa wysokość pola obrazu i karty kwestionariusza (bez przycisków akcji) */
.sc-intake-row {
    align-items: stretch !important;
}
.sc-intake-row > .column {
    display: flex !important;
    flex-direction: column !important;
}
.sc-image-input {
    flex: 1 1 0% !important;
    height: 100% !important;
    min-height: 260px !important;
    display: flex !important;
    flex-direction: column !important;
}
.sc-image-input .image-container {
    flex: 1 1 auto !important;
    height: 100% !important;
}
/* Czysty, neutralnie szary stan nieaktywnego przycisku Analizuj przypadek (bez brązowego odcienia) */
button.sc-analyze-btn[disabled],
button.sc-analyze-btn[disabled]:hover {
    background: var(--background-fill-secondary, #f1f5f9) !important;
    background-image: none !important;
    color: var(--body-text-color-subdued, #94a3b8) !important;
    border: 1px solid var(--border-color-primary, #cbd5e1) !important;
    box-shadow: none !important;
    opacity: 1 !important;
    filter: none !important;
    cursor: not-allowed !important;
}
</style>
"""


SEX_LABEL_TO_VALUE = {
    "Kobieta": "female",
    "Mężczyzna": "male",
    "Brak danych": "unknown",
    "Kobieta (female)": "female",
    "Mężczyzna (male)": "male",
    "Nieznana (unknown)": "unknown",
    "female": "female",
    "male": "male",
    "unknown": "unknown",
}

SEX_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("Kobieta", "female"),
    ("Mężczyzna", "male"),
    ("Brak danych", "unknown"),
)

SITE_LABELS: Dict[str, str] = {
    "anterior torso": "Klatka piersiowa / brzuch",
    "posterior torso": "Plecy (tylna część tułowia)",
    "lower extremity": "Kończyna dolna",
    "upper extremity": "Kończyna górna",
    "head/neck": "Głowa / szyja",
    "palms/soles": "Dłonie / podeszwy stóp",
    "oral/genital": "Okolica ust / narządów płciowych",
    "unknown": "Brak danych",
}

SITE_CHOICES: Tuple[Tuple[str, str], ...] = tuple(
    (label, key) for key, label in SITE_LABELS.items()
)

def format_example_table_rows(rows: Sequence[Sequence[Any]]) -> list:
    """
    Przekształca wiersze przykładów do formatu `gr.Examples` z miniaturą obrazu
    oraz jedną kolumną `Wiek` (liczba lat albo `nieznany`).
    """
    table: list = []
    for img, age, age_missing, diameter, sex, site, lesion_count in rows:
        age_text = "nieznany" if (age_missing or age is None) else f"{float(age):.0f}"
        table.append(
            [
                img,
                age_text,
                float(diameter),
                str(sex),
                str(site),
                int(lesion_count),
            ]
        )
    return table


def parse_example_age_value(age_text: Optional[str]) -> Tuple[Any, Any, Any]:
    """
     Synchronizuje ukryte pole `Wiek` z `gr.Examples` z suwakiem `age_slider`
    i przełącznikiem `age_missing_cb`, po czym czyści bufor tekstowy (aby ponowne
    kliknięcie tego samego wiersza również wywołało aktualizację).
    """
    cleaned = str(age_text or "").strip().lower()
    if not cleaned:
        return gr.update(), gr.update(), gr.update()
    if cleaned in {"nieznany", "brak", "unknown", "none"}:
        return gr.update(interactive=False), True, ""
    try:
        numeric_age = float(cleaned.split()[0])
    except ValueError:
        return gr.update(interactive=False), True, ""
    return gr.update(value=numeric_age, interactive=True), False, ""


class EngineRegistry:
    """Leniwy, bezpieczny wielowątkowo rejestr instancji `DiagnosticInferenceEngine`."""

    def __init__(
        self,
        models_dir: Union[str, Path] = PROJECT_ROOT / "models",
        default_architecture: str = "densenet121",
        default_weights_path: Optional[Union[str, Path]] = None,
        meta_model_path: Optional[Union[str, Path]] = None,
        hf_repo_id: Optional[str] = None,
        img_size: int = DEFAULT_IMG_SIZE,
        device: Optional[str] = None,
        allow_demo_fallback: bool = True,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.default_architecture = (
            default_architecture if default_architecture in SUPPORTED_ARCHITECTURES else "densenet121"
        )
        self.default_weights_path = default_weights_path
        self.meta_model_path = meta_model_path
        self.hf_repo_id = hf_repo_id
        self.img_size = int(img_size)
        self.device = device
        self.allow_demo_fallback = allow_demo_fallback
        self._lock = threading.Lock()
        self._engines: Dict[str, DiagnosticInferenceEngine] = {}

    def get(self, architecture: Optional[str] = None) -> DiagnosticInferenceEngine:
        arch = (
            architecture
            if architecture in SUPPORTED_ARCHITECTURES
            else self.default_architecture
        )
        with self._lock:
            if arch not in self._engines:
                is_default_arch = arch == self.default_architecture
                explicit_w = self.default_weights_path if is_default_arch else None
                explicit_meta = self.meta_model_path if is_default_arch else None
                self._engines[arch] = DiagnosticInferenceEngine(
                    architecture=arch,
                    weights_path=explicit_w,
                    meta_model_path=explicit_meta,
                    models_dir=self.models_dir,
                    hf_repo_id=self.hf_repo_id,
                    img_size=self.img_size,
                    device=self.device,
                    allow_demo_fallback=self.allow_demo_fallback,
                )
            return self._engines[arch]


def is_case_ready_for_analysis(
    image: Any,
    age_approx: Optional[float],
    age_is_missing: bool,
    clin_size_long_diam_mm: Optional[float],
    sex: Optional[str],
    anatom_site_general: Optional[str],
    patient_lesion_count: Optional[Union[int, float]],
) -> bool:
    """Sprawdza, czy wszystkie wymagane pola przypadku (obraz + wywiad) są uzupełnione."""
    if image is None:
        return False
    if not bool(age_is_missing):
        if age_approx is None:
            return False
        try:
            age_val = float(age_approx)
        except (TypeError, ValueError):
            return False
        if not (0.0 <= age_val <= 110.0):
            return False
    try:
        if clin_size_long_diam_mm is None or float(clin_size_long_diam_mm) <= 0.0:
            return False
        if patient_lesion_count is None or int(patient_lesion_count) < 1:
            return False
    except (TypeError, ValueError):
        return False
    if not str(sex or "").strip():
        return False
    if not str(anatom_site_general or "").strip():
        return False
    return True


def _normalize_site_input(site_value: str) -> str:
    raw = str(site_value or "unknown").strip()
    if raw in ANATOM_SITE_OPTIONS:
        return raw
    raw_lower = raw.lower()
    for key, label in SITE_LABELS.items():
        if raw_lower == label.lower() or raw_lower.startswith(key):
            return key
    return "unknown"


def _normalize_sex_input(sex_value: str) -> str:
    raw = str(sex_value or "unknown").strip()
    return SEX_LABEL_TO_VALUE.get(raw, raw.lower() if raw.lower() in SEX_OPTIONS else "unknown")


ARCH_DISPLAY_NAME: Dict[str, str] = {
    "densenet121": "DenseNet-121",
    "efficientnet_b4": "EfficientNet-B4",
}


def format_status_banner(engine: DiagnosticInferenceEngine) -> str:
    """Zwraca dyskretną, jednolinijkową adnotację tekstową wyłącznie w trybie demo / częściowym."""
    if not engine.is_demo_mode:
        return ""

    arch_label = html.escape(ARCH_DISPLAY_NAME.get(engine.architecture, engine.architecture))
    if engine.cnn_is_demo != engine.meta_is_demo:
        msg = f"Tryb częściowy — wczytano tylko część wag dla modelu {arch_label}."
    else:
        msg = f"Tryb demonstracyjny — brak lokalnych wag ISIC 2024 (aktywny model: {arch_label})."

    return (
        '<div style="font-size:0.81rem;color:#92400e;margin:0 0 2px 0;">'
        f"{msg}</div>"
    )


def run_diagnosis(
    image: Optional[Union[Image.Image, np.ndarray, str]],
    age_approx: float,
    age_is_missing: bool,
    clin_size_long_diam_mm: float,
    sex: str,
    anatom_site_general: str,
    patient_lesion_count: int,
    architecture: str,
    gradcam_target: str,
    apply_prior_calibration: bool,
    gradcam_view_mode: str,
    registry: EngineRegistry,
    fusion_mode: str = "auto",
    tbp_metadata_file: Optional[Union[str, Path]] = None,
) -> Tuple[str, Dict[str, float], Dict[str, float], Optional[np.ndarray], str]:
    """
    Główna funkcja zwrotna panelu Gradio: przyjmuje obraz i metadane kliniczne
    (oraz opcjonalnie plik JSON/CSV z pełnymi cechami skanera 3D-TBP),
    zwraca kartę podsumowania ryzyka, rozkłady prawdopodobieństw (Fuzja oraz CNN),
    wizualizację Grad-CAM oraz aktualny pasek statusu.
    """
    try:
        engine = registry.get(architecture)
        status_md = format_status_banner(engine)
    except Exception as exc:
        logger.warning("Błąd inicjalizacji silnika wnioskowania (%s): %s", architecture, exc)
        return (
            '<div style="border:1px solid rgba(185,28,28,0.35);border-left:4px solid #b91c1c;'
            'border-radius:8px;padding:12px 14px;font-size:0.86rem;">'
            f"<strong>Błąd inicjalizacji modelu:</strong> nie udało się załadować potoku "
            f"<code>{html.escape(str(architecture))}</code> ({html.escape(str(exc))}).</div>",
            {},
            {},
            None,
            "Błąd ładowania modelu",
        )

    if image is None:
        return (
            DEFAULT_SUMMARY_PLACEHOLDER,
            {},
            {},
            None,
            status_md,
        )

    extra_tbp_features: Dict[str, Any] = {}
    if tbp_metadata_file:
        try:
            _, extra_tbp_features = parse_tbp_metadata_file(tbp_metadata_file)
        except Exception as exc:
            logger.warning("Błąd wczytywania pliku metadanych 3D-TBP: %s", exc)
            return (
                '<div style="border:1px solid rgba(185,28,28,0.35);border-left:4px solid #b91c1c;'
                'border-radius:8px;padding:12px 14px;font-size:0.86rem;">'
                "<strong>Błąd pliku metadanych 3D-TBP:</strong> nie udało się wczytać pliku JSON/CSV "
                f"({html.escape(str(exc))}).</div>",
                {},
                {},
                None,
                status_md,
            )

    norm_sex = _normalize_sex_input(sex)
    metadata = ClinicalMetadata(
        age_approx=None if age_is_missing else float(age_approx),
        clin_size_long_diam_mm=float(clin_size_long_diam_mm),
        sex=norm_sex,
        anatom_site_general=_normalize_site_input(anatom_site_general),
        patient_lesion_count=int(patient_lesion_count),
        age_is_missing=bool(age_is_missing),
        sex_is_missing=norm_sex == "unknown",
        extra_tbp_features=extra_tbp_features,
    )

    target_arg = None if gradcam_target == AUTO_GRADCAM_OPTION else gradcam_target
    try:
        result = engine.predict(
            image=image,
            metadata=metadata,
            gradcam_target=target_arg,
            apply_prior_calibration=bool(apply_prior_calibration),
            fusion_mode=fusion_mode,
        )
    except Exception as exc:
        logger.warning("Błąd walidacji lub wnioskowania dla obrazu: %s", exc)
        return (
            '<div style="border:1px solid rgba(185,28,28,0.35);border-left:4px solid #b91c1c;'
            'border-radius:8px;padding:12px 14px;font-size:0.86rem;">'
            "<strong>Błąd walidacji obrazu:</strong> nie udało się przetworzyć przekazanego pliku "
            f"({html.escape(str(exc))}).</div>",
            {},
            {},
            None,
            status_md,
        )

    summary_md = format_clinical_summary_markdown(result, metadata)
    cam_image = (
        result.gradcam_side_by_side
        if str(gradcam_view_mode).startswith("Porównanie")
        else result.gradcam_overlay
    )

    return (
        summary_md,
        result.fusion_probabilities,
        result.cnn_probabilities,
        cam_image,
        status_md,
    )


def stream_diagnosis(
    image: Optional[Union[Image.Image, np.ndarray, str]],
    age_approx: float,
    age_is_missing: bool,
    clin_size_long_diam_mm: float,
    sex: str,
    anatom_site_general: str,
    patient_lesion_count: int,
    architecture: str,
    gradcam_target: str,
    apply_prior_calibration: bool,
    gradcam_view_mode: str,
    registry: EngineRegistry,
    fusion_mode: str = "auto",
    tbp_metadata_file: Optional[Union[str, Path]] = None,
) -> Iterator[Tuple[str, Dict[str, float], Dict[str, float], Optional[np.ndarray], str, Any, Any]]:
    """
    Generator dla zdarzenia kliknięcia w Gradio:
    1. Podczas oczekiwania ukrywa puste panele wyników i pokazuje animowany spinner ładowania,
    2. Po zakończeniu wnioskowania odsłania sekcję z mapą Grad-CAM oraz wykresami Late Fusion i CNN
       (lub pozostawia ją ukrytą, jeśli nie wgrano obrazu albo wystąpił błąd walidacji).
    """
    if image is not None:
        yield (
            LOADING_SPINNER_HTML,
            {},
            {},
            None,
            gr.update(),
            gr.update(visible=False),
            gr.update(interactive=False, value="Analizowanie…"),
        )

    summary_md, fusion_probs, cnn_probs, cam_image, status_md = run_diagnosis(
        image=image,
        age_approx=age_approx,
        age_is_missing=age_is_missing,
        clin_size_long_diam_mm=clin_size_long_diam_mm,
        sex=sex,
        anatom_site_general=anatom_site_general,
        patient_lesion_count=patient_lesion_count,
        architecture=architecture,
        gradcam_target=gradcam_target,
        apply_prior_calibration=apply_prior_calibration,
        gradcam_view_mode=gradcam_view_mode,
        registry=registry,
        fusion_mode=fusion_mode,
        tbp_metadata_file=tbp_metadata_file,
    )
    has_results = cam_image is not None and bool(fusion_probs)
    rendered_summary = "" if image is None else (RESULTS_HEADER_HTML + summary_md)
    ready_after = is_case_ready_for_analysis(
        image=image,
        age_approx=age_approx,
        age_is_missing=age_is_missing,
        clin_size_long_diam_mm=clin_size_long_diam_mm,
        sex=sex,
        anatom_site_general=anatom_site_general,
        patient_lesion_count=patient_lesion_count,
    )
    yield (
        rendered_summary,
        fusion_probs,
        cnn_probs,
        cam_image,
        status_md,
        gr.update(visible=has_results),
        gr.update(interactive=ready_after, value="Analizuj przypadek"),
    )


CLINICAL_FOOTER_HTML = (
    '<div style="margin-top:6px;padding-top:8px;'
    'border-top:1px solid var(--border-color-primary, #e5e7eb);'
    'font-size:0.78rem;opacity:0.68;line-height:1.45;">'
    "Zakres stosowania: modele wytrenowano na obrazach dermatoskopowych ISIC 2024 (walidacja 5-fold CV bez przecieku pacjenta). "
    "Zdjęcia wykonywane smartfonem bez dermatoskopu podlegają przesunięciu domenowemu (spadek ROC-AUC na zbiorze PAD-UFES-20) — "
    "narzędzie ma charakter badawczy i nie zastępuje konsultacji dermatologicznej ani badania histopatologicznego."
    "</div>"
)


def build_demo(
    registry: Optional[EngineRegistry] = None,
    examples_dir: Union[str, Path] = DEFAULT_EXAMPLES_DIR,
    default_architecture: str = "densenet121",
) -> gr.Blocks:
    """Buduje kompletny interfejs `gr.Blocks()` gotowy do uruchomienia lokalnego lub na HF Spaces."""
    resolved_default_arch = (
        default_architecture if default_architecture in SUPPORTED_ARCHITECTURES else "densenet121"
    )
    active_registry = (
        registry
        if registry is not None
        else EngineRegistry(default_architecture=resolved_default_arch)
    )
    initial_engine = active_registry.get(resolved_default_arch)
    example_rows = load_gradio_examples(examples_dir)

    with gr.Blocks(
        title="Ocena zmian skórnych — Late Fusion i Grad-CAM",
    ) as demo:
        _html_component(
            CLINICAL_FORM_CSS
            + '<div style="display:flex;justify-content:space-between;align-items:baseline;'
            'flex-wrap:wrap;gap:8px;padding-bottom:2px;">'
            "<div>"
            '<div style="font-size:1.28rem;font-weight:700;letter-spacing:-0.01em;">'
            "Ocena zmian skórnych — Late Fusion i Grad-CAM"
            "</div>"
            '<div style="font-size:0.83rem;opacity:0.72;margin-top:2px;">'
            "Multimodalne wspomaganie oceny dermatoskopowej (obraz CNN + wywiad kliniczny)"
            "</div>"
            "</div>"
            "</div>"
        )

        status_banner = _html_component(format_status_banner(initial_engine))

        # 1. GÓRA: Pole obrazu równej wysokości co karta kwestionariusza; przyciski akcji poniżej
        with gr.Row(equal_height=True, elem_classes=["sc-intake-row"]):
            with gr.Column(scale=4):
                image_input = gr.Image(
                    label="Obraz dermatoskopowy zmiany",
                    type="pil",
                    sources=["upload"],
                    elem_classes=["sc-image-input"],
                )
            with gr.Column(scale=6):
                with gr.Group():
                    with gr.Column(elem_classes=["sc-age-box"]):
                        age_slider = gr.Slider(
                            minimum=0,
                            maximum=110,
                            value=55,
                            step=1,
                            label="Wiek pacjenta [lata]",
                            elem_classes=["sc-clinical-slider"],
                        )
                        age_missing_cb = gr.Checkbox(
                            value=False,
                            label="Wiek nieznany",
                            container=False,
                            elem_classes=["sc-age-missing"],
                        )
                    with gr.Row():
                        diameter_slider = gr.Slider(
                            minimum=0.5,
                            maximum=30.0,
                            value=5.0,
                            step=0.1,
                            label="Najdłuższa średnica zmiany [mm]",
                            elem_classes=["sc-clinical-slider"],
                        )
                        lesion_count_slider = gr.Slider(
                            minimum=1,
                            maximum=2000,
                            value=1,
                            step=1,
                            label="Liczba zmian u pacjenta",
                            elem_classes=["sc-clinical-slider"],
                        )
                    with gr.Row():
                        sex_input = gr.Dropdown(
                            choices=list(SEX_CHOICES),
                            value=None,
                            label="Płeć pacjenta",
                        )
                        site_input = gr.Dropdown(
                            choices=list(SITE_CHOICES),
                            value=None,
                            label="Lokalizacja anatomiczna",
                        )

        with gr.Row():
            analyze_btn = gr.Button(
                "Analizuj przypadek",
                variant="primary",
                scale=4,
                interactive=False,
                elem_classes=["sc-analyze-btn"],
            )
            clear_btn = gr.Button("Wyczyść", variant="secondary", scale=1)

        with gr.Accordion("Ustawienia modelu i wyjaśnialności (zaawansowane)", open=False):
            with gr.Row():
                architecture_dropdown = gr.Dropdown(
                    choices=list(ARCHITECTURE_CHOICES),
                    value=resolved_default_arch,
                    label="Model bazowy CNN",
                )
                gradcam_target_dropdown = gr.Dropdown(
                    choices=GRADCAM_TARGET_CHOICES,
                    value=AUTO_GRADCAM_OPTION,
                    label="Klasa docelowa mapy Grad-CAM",
                )
            with gr.Row():
                fusion_mode_dropdown = gr.Dropdown(
                    choices=list(FUSION_MODE_CHOICES),
                    value="auto",
                    label="Tryb fuzji Late Fusion",
                )
                tbp_metadata_input = gr.File(
                    label="Opcjonalne metadane skanera 3D-TBP (JSON / CSV — pełny model 61 cech)",
                    file_types=[".json", ".csv"],
                    type="filepath",
                )

        # 2. ŚRODEK: Raport z analizy na pełną szerokość (całkowicie ukryty dopóki brak analizy)
        summary_output = _html_component("")

        with gr.Row(visible=False) as results_row:
            with gr.Column(scale=5):
                gradcam_output = gr.Image(
                    label="Wizualizacja obszarów decyzyjnych (Grad-CAM)",
                    type="numpy",
                    height=310,
                )
            with gr.Column(scale=5):
                fusion_label = gr.Label(
                    num_top_classes=5,
                    label="Late Fusion (obraz + wywiad kliniczny)",
                )
                cnn_label = gr.Label(
                    num_top_classes=5,
                    label="Sieć CNN (tylko obraz)",
                )

        # 3. DÓŁ (pod całością): Przykłady pacjentów z miniaturami zmian i jedną kolumną 'Wiek'
        age_example_proxy = gr.Textbox(visible=False, label="Wiek")
        with gr.Accordion("Przykłady pacjentów", open=True):
            gr.Examples(
                examples=format_example_table_rows(example_rows),
                inputs=[
                    image_input,
                    age_example_proxy,
                    diameter_slider,
                    sex_input,
                    site_input,
                    lesion_count_slider,
                ],
                label="Kliknij wiersz, aby wczytać obraz i dane wywiadu do formularza powyżej",
            )

        _html_component(CLINICAL_FOOTER_HTML)

        def _predict_callback(
            img: Optional[Image.Image],
            age: float,
            age_miss: bool,
            diam: float,
            sex_val: str,
            site_val: str,
            lesion_cnt: int,
            arch: str,
            cam_target: str,
            f_mode: str,
            tbp_file: Optional[str],
        ) -> Iterator[Tuple[str, Dict[str, float], Dict[str, float], Optional[np.ndarray], str, Any, Any]]:
            yield from stream_diagnosis(
                image=img,
                age_approx=age,
                age_is_missing=age_miss,
                clin_size_long_diam_mm=diam,
                sex=sex_val,
                anatom_site_general=site_val,
                patient_lesion_count=lesion_cnt,
                architecture=arch,
                gradcam_target=cam_target,
                apply_prior_calibration=True,
                gradcam_view_mode=DEFAULT_GRADCAM_VIEW,
                registry=active_registry,
                fusion_mode=f_mode,
                tbp_metadata_file=tbp_file,
            )

        def _sync_form_from_tbp_file(tbp_file: Optional[str]) -> Tuple[Any, ...]:
            if not tbp_file:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            try:
                overrides, _ = parse_tbp_metadata_file(tbp_file)
            except Exception:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )

            age_upd = (
                gr.update(value=float(overrides["age_approx"]), interactive=True)
                if "age_approx" in overrides
                else gr.update()
            )
            age_miss_upd = False if "age_approx" in overrides else gr.update()
            diam_upd = (
                gr.update(value=float(np.clip(overrides["clin_size_long_diam_mm"], 0.5, 30.0)))
                if "clin_size_long_diam_mm" in overrides
                else gr.update()
            )
            sex_upd = (
                gr.update(value=_normalize_sex_input(overrides["sex"]))
                if "sex" in overrides
                else gr.update()
            )
            site_upd = (
                gr.update(value=_normalize_site_input(overrides["anatom_site_general"]))
                if "anatom_site_general" in overrides
                else gr.update()
            )
            cnt_upd = (
                gr.update(value=int(np.clip(overrides["patient_lesion_count"], 1, 2000)))
                if "patient_lesion_count" in overrides
                else gr.update()
            )
            return age_upd, age_miss_upd, diam_upd, sex_upd, site_upd, cnt_upd

        def _clear_callback() -> Tuple[Any, ...]:
            default_status = format_status_banner(active_registry.get(resolved_default_arch))
            return (
                None,
                gr.update(value=55, interactive=True),
                False,
                5.0,
                None,
                None,
                1,
                resolved_default_arch,
                AUTO_GRADCAM_OPTION,
                "auto",
                None,
                "",
                {},
                {},
                None,
                default_status,
                gr.update(visible=False),
                gr.update(interactive=False, value="Analizuj przypadek"),
            )

        required_inputs = [
            image_input,
            age_slider,
            age_missing_cb,
            diameter_slider,
            sex_input,
            site_input,
            lesion_count_slider,
        ]

        def _update_analyze_button_state(
            img: Any,
            age: Optional[float],
            age_miss: bool,
            diam: Optional[float],
            sex_val: Optional[str],
            site_val: Optional[str],
            lesion_cnt: Optional[Union[int, float]],
        ) -> Any:
            ready = is_case_ready_for_analysis(
                image=img,
                age_approx=age,
                age_is_missing=age_miss,
                clin_size_long_diam_mm=diam,
                sex=sex_val,
                anatom_site_general=site_val,
                patient_lesion_count=lesion_cnt,
            )
            return gr.update(interactive=ready)

        for req_comp in required_inputs:
            req_comp.change(
                fn=_update_analyze_button_state,
                inputs=required_inputs,
                outputs=[analyze_btn],
                show_progress="hidden",
            )

        age_example_proxy.change(
            fn=parse_example_age_value,
            inputs=[age_example_proxy],
            outputs=[age_slider, age_missing_cb, age_example_proxy],
            show_progress="hidden",
        )

        age_missing_cb.change(
            fn=lambda is_missing: gr.update(interactive=not bool(is_missing)),
            inputs=[age_missing_cb],
            outputs=[age_slider],
        )

        architecture_dropdown.change(
            fn=lambda arch: format_status_banner(active_registry.get(arch)),
            inputs=[architecture_dropdown],
            outputs=[status_banner],
        )

        tbp_metadata_input.change(
            fn=_sync_form_from_tbp_file,
            inputs=[tbp_metadata_input],
            outputs=[
                age_slider,
                age_missing_cb,
                diameter_slider,
                sex_input,
                site_input,
                lesion_count_slider,
            ],
            show_progress="hidden",
        )

        analyze_btn.click(
            fn=_predict_callback,
            inputs=[
                image_input,
                age_slider,
                age_missing_cb,
                diameter_slider,
                sex_input,
                site_input,
                lesion_count_slider,
                architecture_dropdown,
                gradcam_target_dropdown,
                fusion_mode_dropdown,
                tbp_metadata_input,
            ],
            outputs=[
                summary_output,
                fusion_label,
                cnn_label,
                gradcam_output,
                status_banner,
                results_row,
                analyze_btn,
            ],
            show_progress="minimal",
            concurrency_limit=1,
        )

        clear_btn.click(
            fn=_clear_callback,
            inputs=[],
            outputs=[
                image_input,
                age_slider,
                age_missing_cb,
                diameter_slider,
                sex_input,
                site_input,
                lesion_count_slider,
                architecture_dropdown,
                gradcam_target_dropdown,
                fusion_mode_dropdown,
                tbp_metadata_input,
                summary_output,
                fusion_label,
                cnn_label,
                gradcam_output,
                status_banner,
                results_row,
                analyze_btn,
            ],
        )

    return demo


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Uruchamia interaktywny panel diagnostyczny Gradio (Late Fusion + Grad-CAM)."
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        help="Adres nasłuchiwania serwera (domyślnie: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        help="Port serwera HTTP Gradio (domyślnie: 7860).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Udostępnia tymczasowy link publiczny Gradio Share.",
    )
    parser.add_argument(
        "--architecture",
        type=str,
        choices=list(SUPPORTED_ARCHITECTURES),
        default="densenet121",
        help="Domyślna architektura CNN (domyślnie: densenet121).",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=str(PROJECT_ROOT / "models"),
        help="Katalog z lokalnymi wagami modeli (.pth, .joblib).",
    )
    parser.add_argument(
        "--weights-path",
        type=str,
        default=None,
        help="Opcjonalna jawna ścieżka do pliku wag CNN (.pth).",
    )
    parser.add_argument(
        "--meta-model-path",
        type=str,
        default=None,
        help="Opcjonalna jawna ścieżka do meta-klasyfikatora (.joblib).",
    )
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default=os.getenv("HF_MODEL_REPO_ID") or None,
        help="Opcjonalny identyfikator repozytorium wag na Hugging Face Hub.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Wymuszone urządzenie obliczeniowe (cpu, mps, cuda).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    registry = EngineRegistry(
        models_dir=args.models_dir,
        default_architecture=args.architecture,
        default_weights_path=args.weights_path,
        meta_model_path=args.meta_model_path,
        hf_repo_id=args.hf_repo_id,
        device=args.device,
        allow_demo_fallback=True,
    )
    demo = build_demo(registry=registry, default_architecture=args.architecture)
    launch_kwargs: Dict[str, Any] = {
        "server_name": args.host,
        "server_port": args.port,
        "share": args.share,
    }
    if "show_api" in inspect.signature(demo.launch).parameters:
        launch_kwargs["show_api"] = False
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
