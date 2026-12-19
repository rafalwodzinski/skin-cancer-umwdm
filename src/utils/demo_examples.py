#!/usr/bin/env python3
"""
Generator i loader przykładowych przypadków pacjentów dla sekcji `gr.Examples()`
w panelu diagnostycznym Gradio (`app.py`).

Obrazy generowane są deterministycznie (syntetyczne przykłady dermatoskopowe),
dzięki czemu repozytorium pozostaje lekkie i nie wymaga przechowywania surowych
zdjęć z prywatnego zbioru ISIC 2024 w Git / Hugging Face Spaces.
"""

from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
from PIL import Image, ImageFilter

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXAMPLES_DIR = PROJECT_ROOT / "examples"
MANIFEST_FILENAME = "examples_manifest.json"


@dataclass(frozen=True)
class PatientExample:
    """Pojedynczy przypadek demonstracyjny (obraz + metadane kliniczne pacjenta)."""

    case_id: str
    title: str
    filename: str
    age_approx: float
    clin_size_long_diam_mm: float
    sex: str
    anatom_site_general: str
    patient_lesion_count: int
    clinical_note: str


DEFAULT_PATIENT_EXAMPLES: Tuple[PatientExample, ...] = (
    PatientExample(
        case_id="case_01_high_risk_mel",
        title="Przypadek 1 — Asymetryczna zmiana barwnikowa (wysokie ryzyko ABCDE)",
        filename="patient_01_asymmetric_pigmented.png",
        age_approx=68.0,
        clin_size_long_diam_mm=11.5,
        sex="male",
        anatom_site_general="posterior torso",
        patient_lesion_count=6,
        clinical_note="Asymetria, nieregularne brzegi i wielobarwność — profil typowy dla podejrzenia czerniaka (MEL).",
    ),
    PatientExample(
        case_id="case_02_head_neck_bcc",
        title="Przypadek 2 — Zmiana guzkowa głowy/szyi (podejrzenie BCC)",
        filename="patient_02_nodular_head_neck.png",
        age_approx=74.0,
        clin_size_long_diam_mm=7.2,
        sex="male",
        anatom_site_general="head/neck",
        patient_lesion_count=3,
        clinical_note="Pacjent w starszym wieku, lokalizacja eksponowana na UV (head/neck) — istotny czynnik ryzyka BCC wg SHAP.",
    ),
    PatientExample(
        case_id="case_03_benign_nevus",
        title="Przypadek 3 — Symetryczne znamię łagodne (niskie ryzyko)",
        filename="patient_03_symmetric_nevus.png",
        age_approx=32.0,
        clin_size_long_diam_mm=3.4,
        sex="female",
        anatom_site_general="lower extremity",
        patient_lesion_count=2,
        clinical_note="Niewielkie, regularne i jednorodne kolorystycznie znamię u młodszej pacjentki.",
    ),
    PatientExample(
        case_id="case_04_keratosis_like",
        title="Przypadek 4 — Zmiana naskórkowa tułowia (diagnostyka różnicowa)",
        filename="patient_04_epidermal_plaque.png",
        age_approx=61.0,
        clin_size_long_diam_mm=6.0,
        sex="female",
        anatom_site_general="anterior torso",
        patient_lesion_count=4,
        clinical_note="Zmiana o cechach rogowacenia — diagnostyka różnicowa pomiędzy zmianą łagodną a rakiem kolczystokomórkowym (SCC).",
    ),
)


def _render_synthetic_lesion(
    seed: int,
    size: int,
    skin_rgb: np.ndarray,
    lesion_rgb: np.ndarray,
    accent_rgb: np.ndarray,
    radius_x: float,
    radius_y: float,
    irregularity: float,
    variegation: float,
) -> Image.Image:
    """Generuje deterministyczny, realistyczny syntetyczny kadr dermatoskopowy (RGB)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy = size * (0.5 + rng.uniform(-0.04, 0.04))
    cx = size * (0.5 + rng.uniform(-0.04, 0.04))

    dx = (xx - cx) / (size * radius_x)
    dy = (yy - cy) / (size * radius_y)
    theta = np.arctan2(dy, dx)
    r = np.sqrt(dx * dx + dy * dy)

    # Modulacja brzegów zmiany (symetryczna dla znamienia, pofalowana dla zmiany podejrzanej)
    wobble = (
        1.0
        + irregularity * 0.22 * np.sin(3.0 * theta + 0.6)
        + irregularity * 0.14 * np.cos(5.0 * theta - 1.1)
        + irregularity * 0.08 * np.sin(7.0 * theta + 2.0)
    )
    eff_r = r / np.clip(wobble, 0.55, 1.45)

    # Miękka maska przejścia skóry w zmianę
    mask = 1.0 / (1.0 + np.exp((eff_r - 1.0) * 9.0))
    core_mask = 1.0 / (1.0 + np.exp((eff_r - 0.55) * 8.0))

    # Subtelna winieta dermatoskopu i tekstura skóry
    vignette_r = np.sqrt(
        ((xx - size / 2.0) / (size * 0.55)) ** 2 + ((yy - size / 2.0) / (size * 0.55)) ** 2
    )
    vignette = np.clip(1.0 - 0.22 * (vignette_r ** 2), 0.72, 1.0)

    noise = rng.normal(0.0, 5.5, size=(size, size, 3)).astype(np.float32)
    patch_wave = (
        0.5
        + 0.5
        * np.sin(xx / (size * 0.11) + 0.7)
        * np.cos(yy / (size * 0.13) - 0.4)
    ).astype(np.float32)

    img = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        lesion_channel = (
            lesion_rgb[c] * (1.0 - variegation * patch_wave)
            + accent_rgb[c] * (variegation * patch_wave)
        )
        blended = (
            skin_rgb[c] * (1.0 - mask)
            + lesion_channel * mask * (1.0 - 0.35 * core_mask)
            + accent_rgb[c] * mask * (0.35 * core_mask)
        )
        img[:, :, c] = blended * vignette

    img = np.clip(img + noise, 0.0, 255.0).astype(np.uint8)
    pil_img = Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=0.8))
    return pil_img


def generate_example_assets(
    examples_dir: Union[str, Path] = DEFAULT_EXAMPLES_DIR,
    size: int = 224,
    overwrite: bool = False,
) -> Path:
    """Generuje komplet 4 przykładowych obrazów PNG oraz plik `examples_manifest.json`."""
    out_dir = Path(examples_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    render_specs = {
        "patient_01_asymmetric_pigmented.png": dict(
            seed=101,
            skin_rgb=np.array([216, 178, 152], dtype=np.float32),
            lesion_rgb=np.array([62, 34, 24], dtype=np.float32),
            accent_rgb=np.array([28, 22, 32], dtype=np.float32),
            radius_x=0.29,
            radius_y=0.22,
            irregularity=1.0,
            variegation=0.65,
        ),
        "patient_02_nodular_head_neck.png": dict(
            seed=202,
            skin_rgb=np.array([224, 184, 162], dtype=np.float32),
            lesion_rgb=np.array([186, 114, 108], dtype=np.float32),
            accent_rgb=np.array([148, 72, 78], dtype=np.float32),
            radius_x=0.21,
            radius_y=0.19,
            irregularity=0.45,
            variegation=0.40,
        ),
        "patient_03_symmetric_nevus.png": dict(
            seed=303,
            skin_rgb=np.array([226, 190, 166], dtype=np.float32),
            lesion_rgb=np.array([124, 78, 52], dtype=np.float32),
            accent_rgb=np.array([108, 66, 44], dtype=np.float32),
            radius_x=0.16,
            radius_y=0.16,
            irregularity=0.08,
            variegation=0.12,
        ),
        "patient_04_epidermal_plaque.png": dict(
            seed=404,
            skin_rgb=np.array([218, 182, 158], dtype=np.float32),
            lesion_rgb=np.array([152, 112, 84], dtype=np.float32),
            accent_rgb=np.array([178, 146, 118], dtype=np.float32),
            radius_x=0.25,
            radius_y=0.20,
            irregularity=0.60,
            variegation=0.50,
        ),
    }

    for example in DEFAULT_PATIENT_EXAMPLES:
        target_path = out_dir / example.filename
        if overwrite or not target_path.is_file():
            img = _render_synthetic_lesion(size=size, **render_specs[example.filename])
            img.save(target_path, format="PNG")

    manifest_path = out_dir / MANIFEST_FILENAME
    if overwrite or not manifest_path.is_file():
        manifest_payload = [asdict(ex) for ex in DEFAULT_PATIENT_EXAMPLES]
        manifest_path.write_text(
            json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return manifest_path


def _ensure_readable_examples_dir(base_dir: Path) -> Tuple[Path, List[Dict[str, Any]]]:
    """
    Gwarantuje dostępność manifestu i obrazów PNG; w przypadku systemu plików
    tylko do odczytu (`OSError` / `PermissionError`) bezpiecznie korzysta z katalogu tymczasowego.
    """
    manifest_path = base_dir / MANIFEST_FILENAME
    records: List[Dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            records = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            records = []

    needs_generation = not records or any(
        not (base_dir / str(rec.get("filename", ""))).is_file() for rec in records
    )
    if not needs_generation:
        return base_dir, records

    try:
        generate_example_assets(base_dir, overwrite=False)
        records = json.loads((base_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        return base_dir, records
    except OSError as exc:
        fallback_dir = Path(tempfile.gettempdir()) / "skin_cancer_umwdm_examples"
        logger.warning(
            "Katalog przykładów '%s' jest niezapisywalny (%s) — używam katalogu tymczasowego '%s'.",
            base_dir,
            exc,
            fallback_dir,
        )
        generate_example_assets(fallback_dir, overwrite=False)
        records = json.loads((fallback_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        return fallback_dir, records


def load_gradio_examples(
    examples_dir: Union[str, Path] = DEFAULT_EXAMPLES_DIR,
) -> List[List[object]]:
    """
    Zwraca listę wierszy gotową do przekazania do `gr.Examples(...)` w kolejności wejść
    panelu `app.py`:
    `[image_path, age_approx, age_is_missing, clin_size_long_diam_mm, sex, anatom_site_general, patient_lesion_count]`.
    """
    active_dir, records = _ensure_readable_examples_dir(Path(examples_dir))
    rows: List[List[object]] = []
    for rec in records:
        img_path = active_dir / str(rec["filename"])
        if not img_path.is_file():
            continue
        age_value = rec.get("age_approx")
        age_known = age_value is not None
        rows.append(
            [
                str(img_path),
                float(age_value) if age_known else None,
                not age_known,
                float(rec["clin_size_long_diam_mm"]),
                str(rec["sex"]),
                str(rec["anatom_site_general"]),
                int(rec["patient_lesion_count"]),
            ]
        )
    return rows


if __name__ == "__main__":
    manifest = generate_example_assets(overwrite=True)
    print(f"[OK] Wygenerowano przykładowe przypadki pacjentów: {manifest}")
