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
- sekcja `gr.Examples()` z przykładowymi przypadkami klinicznymi.

Uruchomienie lokalne:
    python app.py
"""

from __future__ import annotations

import argparse
import html
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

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
)
from src.utils.demo_examples import DEFAULT_EXAMPLES_DIR, load_gradio_examples

logger = logging.getLogger(__name__)

AUTO_GRADCAM_OPTION = "Automatyczna (top predykcja)"
DEFAULT_GRADCAM_VIEW = "Porównanie (Oryginał | Grad-CAM)"
DEFAULT_SUMMARY_PLACEHOLDER = (
    '<div style="border:1px dashed var(--border-color-primary, #d1d5db);'
    'border-radius:8px;padding:16px 18px;font-size:0.88rem;opacity:0.78;">'
    "Wgraj obraz dermatoskopowy po lewej stronie lub wybierz gotowy wiersz z tabeli "
    "<strong>Przykłady pacjentów</strong> poniżej, a następnie kliknij "
    "<strong>Analizuj przypadek</strong>."
    "</div>"
)

GRADCAM_TARGET_CHOICES = [
    AUTO_GRADCAM_OPTION,
    *[CLINICAL_DISPLAY_LABELS[c] for c in DEFAULT_ISIC2024_IDDX2_CLASSES],
]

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


def format_status_banner(engine: DiagnosticInferenceEngine) -> str:
    """Formatuje zwięzły, nieprzeładowany pasek stanu aktywnego potoku i urządzenia."""
    if not engine.is_demo_mode:
        badge_text = "Wagi ISIC 2024 aktywne"
        badge_style = "background:rgba(21,128,61,0.12);color:#15803d;border:1px solid rgba(21,128,61,0.28);"
    elif engine.cnn_is_demo != engine.meta_is_demo:
        badge_text = "Tryb częściowy"
        badge_style = "background:rgba(180,83,9,0.12);color:#b45309;border:1px solid rgba(180,83,9,0.28);"
    else:
        badge_text = "Tryb demonstracyjny"
        badge_style = "background:rgba(180,83,9,0.10);color:#b45309;border:1px solid rgba(180,83,9,0.25);"

    cnn_label = (
        engine.cnn_weights_path.name
        if engine.cnn_weights_path is not None and not engine.cnn_is_demo
        else f"{engine.architecture} (demo)"
    )
    fusion_label = (
        engine.meta_model_path.name
        if engine.meta_model_path is not None and not engine.meta_is_demo
        else "fuzja heurystyczna"
    )
    pill_common = (
        "display:inline-block;padding:2px 9px;border-radius:999px;font-size:0.77rem;font-weight:500;"
    )
    neutral_pill = (
        pill_common
        + "background:var(--background-fill-secondary, #f3f4f6);"
        "border:1px solid var(--border-color-primary, #e5e7eb);"
    )
    return (
        '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:2px 0 4px 0;">'
        f'<span style="{pill_common}{badge_style}">{html.escape(badge_text)}</span>'
        f'<span style="{neutral_pill}">Architektura: {html.escape(engine.architecture)}</span>'
        f'<span style="{neutral_pill}">CNN: {html.escape(cnn_label)}</span>'
        f'<span style="{neutral_pill}">Stacker: {html.escape(fusion_label)}</span>'
        f'<span style="{neutral_pill}">Urządzenie: {html.escape(str(engine.device))}</span>'
        "</div>"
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
) -> Tuple[str, Dict[str, float], Dict[str, float], Optional[np.ndarray], str]:
    """
    Główna funkcja zwrotna panelu Gradio: przyjmuje obraz i metadane kliniczne,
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

    norm_sex = _normalize_sex_input(sex)
    metadata = ClinicalMetadata(
        age_approx=None if age_is_missing else float(age_approx),
        clin_size_long_diam_mm=float(clin_size_long_diam_mm),
        sex=norm_sex,
        anatom_site_general=_normalize_site_input(anatom_site_general),
        patient_lesion_count=int(patient_lesion_count),
        age_is_missing=bool(age_is_missing),
        sex_is_missing=norm_sex == "unknown",
    )

    target_arg = None if gradcam_target == AUTO_GRADCAM_OPTION else gradcam_target
    try:
        result = engine.predict(
            image=image,
            metadata=metadata,
            gradcam_target=target_arg,
            apply_prior_calibration=bool(apply_prior_calibration),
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


MODEL_CARD_MARKDOWN = """
## Wyniki ewaluacji i ograniczenia kliniczne

### 1. Walidacja krzyżowa 5-fold CV (ISIC 2024, N = 320 786 OOF, bez przecieku pacjenta)
| Modalność | Model | ROC-AUC (OvR) | Malignant ROC-AUC | pAUC@80%TPR (max 0.20) | MCC (skalibrowany) |
|---|---|---:|---:|---:|---:|
| **Tylko obraz** | DenseNet-121 Softmax | 0.8814 | 0.9104 | 0.1368 | 0.0903 |
| **Tylko klinika** | HistGradientBoosting | 0.9400 | 0.9423 | 0.1520 | 0.1184 |
| **Late Fusion (Optuna)** | HistGradientBoosting | **0.9475** | **0.9508** | **0.1587** | **0.1433** |

> **Uwaga dotycząca cech formularza pojedynczej zmiany:** pełny wynik `HistGradientBoosting` (`ROC-AUC = 0.9475`) uzyskano na 66 cechach obejmujących 32 cechy morfometryczne skanera 3D-TBP VECTRA WB360 (`tbp_lv_*`) oraz wewnątrzpacjenckie z-score'y *Ugly Duckling* (`*_pat_z`). W interaktywnym formularzu pojedynczego zdjęcia podawanych jest 5 podstawowych cech klinicznych, natomiast brakujące kolumny `tbp_lv_*` są imputowane medianą populacyjną potoku (`SimpleImputer`), a `*_pat_z` przyjmują wartość neutralną `0.0`.

### 2. Ograniczenie kliniczne: Covariate / Domain Shift (zdjęcia ze smartfonów PAD-UFES-20, N = 2 298)
- Przeniesienie *zero-shot* z dermatoskopii 3D-TBP (ISIC 2024) na zdjęcia ze smartfonów powoduje wyraźny spadek jakości:
  - **DenseNet-121:** Malignant ROC-AUC spada z `0.9104` → `0.6546` (`Δ -0.2557`), `pAUC@80%TPR` z `0.1368` → `0.0376`.
  - **EfficientNet-B4:** Malignant ROC-AUC spada z `0.8229` → `0.5655` (`Δ -0.2575`).
- **Wniosek dla lekarza:** model należy traktować jako pomocniczy system przesiewowy zoptymalizowany pod obrazy dermatoskopowe zbliżone do ISIC 2024 — nie zastępuje oceny specjalisty ani badania histopatologicznego.

### 3. Ładowanie pełnych wag modeli (lokalnie i na Hugging Face Spaces)
- **Lokalnie:** uruchom `python src/utils/artifact_sync.py --download` (pobiera `DenseNet-121_fold0.pth` oraz `meta_classifier_best.joblib` do katalogu `models/`; dla `EfficientNet-B4` oczekiwany jest dedykowany stacker w `models/efficientnet_b4/late_fusion/meta_classifier_best.joblib`).
- **Hugging Face Spaces:** ustaw zmienną środowiskową `HF_MODEL_REPO_ID` (oraz opcjonalnie `HF_MODEL_REVISION` i sekret `HF_TOKEN` dla prywatnego repozytorium wag) wskazującą repozytorium modelu na HF Hub.
"""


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
        gr.Markdown(
            '<div style="display:flex;justify-content:space-between;align-items:baseline;'
            'flex-wrap:wrap;gap:8px;padding-bottom:2px;">'
            "<div>"
            '<div style="font-size:1.30rem;font-weight:700;letter-spacing:-0.01em;">'
            "Ocena zmian skórnych — Late Fusion i Grad-CAM"
            "</div>"
            '<div style="font-size:0.84rem;opacity:0.74;margin-top:2px;">'
            "System badawczy wspomagania decyzji dermatoskopowej (ISIC 2024). "
            "Narzędzie nie stanowi wyrobu medycznego i nie zastępuje oceny klinicznej."
            "</div>"
            "</div>"
            "</div>"
        )

        status_banner = gr.Markdown(format_status_banner(initial_engine))

        with gr.Tabs():
            with gr.Tab("Panel diagnostyczny"):
                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Group():
                            image_input = gr.Image(
                                label="Obraz dermatoskopowy",
                                type="pil",
                                height=250,
                            )
                            with gr.Row():
                                age_slider = gr.Slider(
                                    minimum=15,
                                    maximum=95,
                                    value=55,
                                    step=1,
                                    label="Wiek pacjenta [lata]",
                                )
                                diameter_slider = gr.Slider(
                                    minimum=0.5,
                                    maximum=30.0,
                                    value=5.0,
                                    step=0.1,
                                    label="Najdłuższa średnica zmiany [mm]",
                                )
                            with gr.Row():
                                sex_input = gr.Dropdown(
                                    choices=list(SEX_CHOICES),
                                    value="female",
                                    label="Płeć pacjenta",
                                )
                                site_input = gr.Dropdown(
                                    choices=list(SITE_CHOICES),
                                    value="posterior torso",
                                    label="Lokalizacja anatomiczna",
                                )
                            age_missing_cb = gr.Checkbox(
                                value=False,
                                label="Wiek nieznany (brak danych w wywiadzie)",
                            )

                        with gr.Accordion(
                            "Parametry zaawansowane (kontekst pacjenta, architektura i Grad-CAM)",
                            open=False,
                        ):
                            lesion_count_slider = gr.Slider(
                                minimum=1,
                                maximum=50,
                                value=1,
                                step=1,
                                label="Liczba ocenianych zmian u pacjenta",
                            )
                            with gr.Row():
                                architecture_dropdown = gr.Dropdown(
                                    choices=list(SUPPORTED_ARCHITECTURES),
                                    value=resolved_default_arch,
                                    label="Architektura CNN",
                                )
                                gradcam_target_dropdown = gr.Dropdown(
                                    choices=GRADCAM_TARGET_CHOICES,
                                    value=AUTO_GRADCAM_OPTION,
                                    label="Klasa docelowa Grad-CAM",
                                )
                            gradcam_view_radio = gr.Radio(
                                choices=[
                                    DEFAULT_GRADCAM_VIEW,
                                    "Sama nakładka Grad-CAM",
                                ],
                                value=DEFAULT_GRADCAM_VIEW,
                                label="Tryb podglądu mapy aktywacji",
                            )
                            prior_calibration_cb = gr.Checkbox(
                                value=True,
                                label="Korekta priora MCC dla klas mniejszościowych i auto-Grad-CAM",
                            )

                        with gr.Row():
                            analyze_btn = gr.Button(
                                "Analizuj przypadek",
                                variant="primary",
                                scale=3,
                            )
                            clear_btn = gr.Button("Wyczyść", variant="secondary", scale=1)

                    with gr.Column(scale=7):
                        summary_output = gr.Markdown(DEFAULT_SUMMARY_PLACEHOLDER)
                        gradcam_output = gr.Image(
                            label="Wizualizacja obszarów decyzyjnych (Grad-CAM)",
                            type="numpy",
                            height=255,
                        )
                        with gr.Row():
                            fusion_label = gr.Label(
                                num_top_classes=5,
                                label="Late Fusion (obraz + wywiad kliniczny)",
                            )
                            cnn_label = gr.Label(
                                num_top_classes=5,
                                label="Sieć CNN (tylko obraz)",
                            )

                gr.Examples(
                    examples=example_rows,
                    inputs=[
                        image_input,
                        age_slider,
                        age_missing_cb,
                        diameter_slider,
                        sex_input,
                        site_input,
                        lesion_count_slider,
                    ],
                    label="Przykłady pacjentów — kliknij wiersz, aby wczytać dane do formularza",
                )

            with gr.Tab("Metryki i ograniczenia modelu"):
                gr.Markdown(MODEL_CARD_MARKDOWN)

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
            prior_cal: bool,
            cam_view: str,
        ) -> Tuple[str, Dict[str, float], Dict[str, float], Optional[np.ndarray], str]:
            return run_diagnosis(
                image=img,
                age_approx=age,
                age_is_missing=age_miss,
                clin_size_long_diam_mm=diam,
                sex=sex_val,
                anatom_site_general=site_val,
                patient_lesion_count=lesion_cnt,
                architecture=arch,
                gradcam_target=cam_target,
                apply_prior_calibration=prior_cal,
                gradcam_view_mode=cam_view,
                registry=active_registry,
            )

        def _clear_callback() -> Tuple[Any, ...]:
            default_status = format_status_banner(active_registry.get(resolved_default_arch))
            return (
                None,
                55,
                False,
                5.0,
                "female",
                "posterior torso",
                1,
                resolved_default_arch,
                AUTO_GRADCAM_OPTION,
                DEFAULT_GRADCAM_VIEW,
                True,
                DEFAULT_SUMMARY_PLACEHOLDER,
                {},
                {},
                None,
                default_status,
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
                prior_calibration_cb,
                gradcam_view_radio,
            ],
            outputs=[
                summary_output,
                fusion_label,
                cnn_label,
                gradcam_output,
                status_banner,
            ],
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
                gradcam_view_radio,
                prior_calibration_cb,
                summary_output,
                fusion_label,
                cnn_label,
                gradcam_output,
                status_banner,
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
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
