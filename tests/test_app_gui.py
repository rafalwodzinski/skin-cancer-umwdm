"""Testy jednostkowe dla panelu diagnostycznego Gradio (`app.py`), silnika
wnioskowania (`src/models/inference.py`) oraz przykładów (`src/utils/demo_examples.py`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace

import gradio as gr
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
import torch

import app
from src.models.densenet import get_model
from src.models.extract_features import sanitize_class_column_name
from src.models.feature_fusion import build_late_fusion_pipeline
from src.models.inference import (
    DEFAULT_ISIC2024_IDDX2_CLASSES,
    CalibrationConfig,
    ClinicalMetadata,
    DiagnosticInferenceEngine,
    build_meta_feature_frame,
    classify_risk_level,
    discover_gui_meta_classifier,
    discover_meta_classifier,
    discover_optuna_params_path,
    format_clinical_summary_markdown,
    load_calibration_config,
    parse_tbp_metadata_file,
    prepare_rgb_image,
    resolve_hf_hub_artifact,
)
from src.utils.demo_examples import (
    MANIFEST_FILENAME,
    generate_example_assets,
    load_gradio_examples,
)


def _build_real_schema_meta_pipeline(class_names, include_tbp: bool = True) -> Pipeline:
    """Tworzy i trenuje deterministyczny potok `build_late_fusion_pipeline` (GBDT + `_clip_and_log_probs`)."""
    prob_cols = [sanitize_class_column_name(c) for c in class_names]
    num_cols = [
        "age_approx",
        "clin_size_long_diam_mm",
        "age_is_missing",
        "sex_is_missing",
        "patient_lesion_count",
        f"{prob_cols[0]}_pat_z",
    ]
    if include_tbp:
        num_cols.extend(["tbp_lv_deltaLBnorm", "tbp_lv_areaMM2"])
    cat_cols = ["sex", "anatom_site_general"]

    rng = np.random.default_rng(7)
    n_samples = len(class_names) * 8
    rows = []
    y = []
    for idx in range(n_samples):
        cls_id = idx % len(class_names)
        probs = rng.dirichlet(np.ones(len(class_names)))
        probs[cls_id] += 2.5
        probs /= probs.sum()
        row = {col: float(probs[i]) for i, col in enumerate(prob_cols)}
        row["age_approx"] = float(30 + cls_id * 8)
        row["clin_size_long_diam_mm"] = float(3.0 + cls_id * 1.2)
        row["age_is_missing"] = 0.0
        row["sex_is_missing"] = 0.0
        row["patient_lesion_count"] = float(np.log1p(1 + (idx % 5)))
        row[f"{prob_cols[0]}_pat_z"] = float(rng.normal(0.0, 0.5))
        if include_tbp:
            row["tbp_lv_deltaLBnorm"] = float(rng.uniform(2.0, 12.0))
            row["tbp_lv_areaMM2"] = float(rng.uniform(4.0, 45.0))
        row["sex"] = "male" if idx % 2 == 0 else "female"
        row["anatom_site_general"] = "head/neck" if cls_id >= 4 else "posterior torso"
        rows.append(row)
        y.append(cls_id)

    df = pd.DataFrame(rows)
    pipe = build_late_fusion_pipeline(
        classifier=HistGradientBoostingClassifier(max_iter=15, random_state=42),
        prob_cols=prob_cols,
        num_meta_cols=num_cols,
        cat_meta_cols=cat_cols,
    )
    pipe.fit(df, np.asarray(y, dtype=int))
    return pipe


def test_prepare_rgb_image_accepts_multiple_input_types_and_rejects_corrupt(tmp_path: Path):
    gray = np.full((32, 40), 128, dtype=np.uint8)
    rgb_from_gray = prepare_rgb_image(gray)
    assert rgb_from_gray.shape == (32, 40, 3)
    assert rgb_from_gray.dtype == np.uint8

    rgba = np.full((24, 24, 4), 200, dtype=np.uint8)
    rgb_from_rgba = prepare_rgb_image(rgba)
    assert rgb_from_rgba.shape == (24, 24, 3)

    float_img = np.full((20, 20, 3), 0.5, dtype=np.float32)
    rgb_from_float = prepare_rgb_image(float_img)
    assert rgb_from_float.dtype == np.uint8
    assert 126 <= int(rgb_from_float[0, 0, 0]) <= 128

    img_path = tmp_path / "sample.png"
    Image.fromarray(rgb_from_gray).save(img_path)
    rgb_from_path = prepare_rgb_image(img_path)
    assert rgb_from_path.shape == (32, 40, 3)

    # Uszkodzone lub zbyt małe wejścia muszą być odrzucone (brak cichej konwersji NaN -> czarny obraz)
    with pytest.raises(ValueError, match="NaN"):
        prepare_rgb_image(np.full((32, 32, 3), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="zbyt mały|pustą"):
        prepare_rgb_image(np.zeros((0, 0, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="zbyt mały"):
        prepare_rgb_image(np.zeros((8, 8, 3), dtype=np.uint8))


def test_clinical_metadata_normalizes_missing_and_bounds():
    meta = ClinicalMetadata(
        age_approx=150.0,
        clin_size_long_diam_mm=-2.0,
        sex="unknown",
        anatom_site_general="unknown",
        age_is_missing=True,
    )
    assert meta.normalized_age() is None
    assert meta.normalized_sex() is None
    assert meta.normalized_site() is None
    assert meta.normalized_diameter() == pytest.approx(0.1)


def test_default_device_none_startup_and_cli_args(tmp_path: Path):
    """Weryfikuje domyślną ścieżkę `device=None` (wywoływaną przez `python app.py` bez `--device`)."""
    parsed = app.parse_args([])
    assert parsed.device is None
    assert parsed.architecture == "densenet121"

    engine = DiagnosticInferenceEngine(
        architecture="densenet121",
        models_dir=tmp_path,
        img_size=64,
        device=None,
        allow_demo_fallback=True,
    )
    assert engine.device.type in {"cpu", "mps", "cuda"}
    assert engine.is_demo_mode is True


def test_inference_engine_demo_mode_densenet_and_efficientnet(tmp_path: Path):
    image = np.full((96, 128, 3), 130, dtype=np.uint8)
    meta = ClinicalMetadata(
        age_approx=64,
        clin_size_long_diam_mm=8.5,
        sex="male",
        anatom_site_general="head/neck",
    )

    for arch in ("densenet121", "efficientnet_b4"):
        engine = DiagnosticInferenceEngine(
            architecture=arch,
            models_dir=tmp_path,
            img_size=64,
            device="cpu",
            allow_demo_fallback=True,
        )
        assert engine.is_demo_mode is True
        result = engine.predict(image, metadata=meta, gradcam_target="Melanoma")
        assert len(result.fusion_probabilities) == len(DEFAULT_ISIC2024_IDDX2_CLASSES)
        assert sum(result.fusion_probabilities.values()) == pytest.approx(1.0, abs=1e-5)
        assert sum(result.cnn_probabilities.values()) == pytest.approx(1.0, abs=1e-5)
        assert result.gradcam_overlay.shape == (64, 64, 3)
        assert result.gradcam_side_by_side.shape == (64, 64 * 2 + 6, 3)
        assert "MEL" in result.gradcam_target_label


def test_architecture_isolation_prevents_densenet_stacker_leak_into_efficientnet(tmp_path: Path):
    """Meta-klasyfikator DenseNet-121 nie może być po cichu podkładany pod EfficientNet-B4."""
    class_names = list(DEFAULT_ISIC2024_IDDX2_CLASSES)
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    # W katalogu głównym leży tylko meta_classifier_best.joblib (wytrenowany pod DenseNet-121)
    densenet_meta = models_dir / "meta_classifier_best.joblib"
    joblib.dump(_build_real_schema_meta_pipeline(class_names, include_tbp=False), densenet_meta)

    eff_ckpt = tmp_path / "custom_effnet.pth"
    eff_model = get_model(
        num_classes=len(class_names),
        device="cpu",
        pretrained=False,
        model_name="efficientnet_b4",
    )
    torch.save(eff_model.state_dict(), eff_ckpt)

    assert discover_meta_classifier("densenet121", models_dir=models_dir) == densenet_meta
    assert discover_meta_classifier("efficientnet_b4", models_dir=models_dir) is None
    assert discover_optuna_params_path("efficientnet_b4", models_dir=models_dir) is None

    # EngineRegistry z default_architecture="efficientnet_b4" musi honorować --weights-path
    registry = app.EngineRegistry(
        models_dir=models_dir,
        default_architecture="efficientnet_b4",
        default_weights_path=eff_ckpt,
        img_size=64,
        device="cpu",
        allow_demo_fallback=True,
    )
    eff_engine = registry.get("efficientnet_b4")
    assert eff_engine.cnn_weights_path == eff_ckpt
    assert eff_engine.cnn_is_demo is False
    assert eff_engine.meta_is_demo is True
    assert eff_engine.is_demo_mode is True
    assert "Tryb częściowy" in app.format_status_banner(eff_engine)


def test_inference_engine_with_real_checkpoints_and_prior_consistency(tmp_path: Path):
    class_names = list(DEFAULT_ISIC2024_IDDX2_CLASSES)
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    # 1. Zapis prawdziwego checkpointu DenseNet-121
    model = get_model(
        num_classes=len(class_names),
        device="cpu",
        pretrained=False,
        model_name="densenet121",
    )
    ckpt_path = models_dir / "DenseNet-121_fold0.pth"
    torch.save(model.state_dict(), ckpt_path)

    # 2. Zapis rzeczywistego potoku Late Fusion (HistGradientBoosting + _clip_and_log_probs + TBP)
    pipe = _build_real_schema_meta_pipeline(class_names, include_tbp=True)
    meta_path = models_dir / "meta_classifier_best.joblib"
    joblib.dump(pipe, meta_path)

    # 3. Silna kalibracja priora (scale=0.02389 jak w ISIC 2024 Optuna)
    optuna_path = tmp_path / "optuna_best_params.json"
    optuna_path.write_text(
        json.dumps(
            {
                "majority_prior_scale_median": 0.02389,
                "majority_class_idx": 0,
                "best_malignant_metrics": {"malignant_best_threshold": 0.03},
            }
        ),
        encoding="utf-8",
    )

    engine = DiagnosticInferenceEngine(
        architecture="densenet121",
        models_dir=models_dir,
        optuna_params_path=optuna_path,
        img_size=64,
        device="cpu",
        allow_demo_fallback=False,
    )
    assert engine.is_demo_mode is False
    assert engine.cnn_weights_path == ckpt_path
    assert engine.meta_model_path == meta_path

    meta = ClinicalMetadata(
        age_approx=70,
        clin_size_long_diam_mm=9.0,
        sex="male",
        anatom_site_general="head/neck",
        patient_lesion_count=4,
    )
    feature_df = build_meta_feature_frame(
        cnn_probs=np.full(len(class_names), 1.0 / len(class_names)),
        class_names=class_names,
        metadata=meta,
        pipeline=pipe,
    )
    assert "tbp_lv_deltaLBnorm" in feature_df.columns
    assert np.isnan(feature_df["tbp_lv_deltaLBnorm"].iloc[0])
    assert feature_df["age_approx"].iloc[0] == pytest.approx(70.0)

    img = np.full((64, 64, 3), 100, dtype=np.uint8)
    res_cal = engine.predict(img, metadata=meta, apply_prior_calibration=True)
    res_raw = engine.predict(img, metadata=meta, apply_prior_calibration=False)

    assert res_cal.used_meta_classifier is True
    assert res_cal.prior_calibration_applied is True
    assert res_raw.prior_calibration_applied is False
    assert res_cal.imputed_tbp_count == 2
    assert res_cal.neutral_pat_z_count == 1

    # Spójność a posteriori: wykres gr.Label (`fusion_probabilities`) zawsze prezentuje
    # prawdziwe prawdopodobieństwa a posteriori (identyczne z `res_raw`), bez sztucznego zawyżania
    assert res_cal.fusion_probabilities == pytest.approx(res_raw.fusion_probabilities)
    assert sum(res_cal.prior_adjusted_probabilities.values()) == pytest.approx(1.0, abs=1e-5)

    summary_md = format_clinical_summary_markdown(res_cal, meta)
    assert "Late Fusion (.joblib)" in summary_md
    assert "3D-TBP (2)" in summary_md
    assert "Tryb demonstracyjny" not in summary_md


def test_thread_safe_concurrent_gradcam_predictions(tmp_path: Path):
    """Weryfikuje brak wyścigu wątków na hookach Grad-CAM przy równoległym `engine.predict()`."""
    engine = DiagnosticInferenceEngine(
        architecture="densenet121",
        models_dir=tmp_path,
        img_size=64,
        device="cpu",
        allow_demo_fallback=True,
    )
    rng = np.random.default_rng(123)
    images = [rng.integers(20, 235, size=(64, 64, 3), dtype=np.uint8) for _ in range(6)]

    def _worker(idx: int):
        meta = ClinicalMetadata(age_approx=35 + idx * 7, clin_size_long_diam_mm=4.0 + idx)
        return engine.predict(images[idx], metadata=meta, gradcam_target=idx % 7)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(len(images))))

    assert len(results) == 6
    for res in results:
        assert res.gradcam_overlay.shape == (64, 64, 3)
        assert sum(res.fusion_probabilities.values()) == pytest.approx(1.0, abs=1e-5)


def test_resolve_hf_hub_artifact_handles_success_and_auth_error_without_token_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    dummy_file = tmp_path / "downloaded.pth"
    dummy_file.write_bytes(b"ok")

    def _fake_ok(**kwargs):
        assert kwargs["repo_id"] == "user/repo"
        assert kwargs["revision"] == "v1.0"
        return str(dummy_file)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=_fake_ok))
    resolved = resolve_hf_hub_artifact(
        "DenseNet-121_fold0.pth",
        repo_id="user/repo",
        token="hf_super_secret_token_value",
        revision="v1.0",
    )
    assert resolved == dummy_file

    def _fake_fail(**_kwargs):
        raise RuntimeError("401 Unauthorized for hf_super_secret_token_value")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=_fake_fail))
    with caplog.at_level(logging.WARNING):
        failed = resolve_hf_hub_artifact(
            "DenseNet-121_fold0.pth",
            repo_id="user/repo",
            token="hf_super_secret_token_value",
        )
    assert failed is None
    assert "RuntimeError" in caplog.text
    assert "hf_super_secret_token_value" not in caplog.text


def test_risk_level_and_calibration_config(tmp_path: Path):
    assert classify_risk_level(0.01)[0] == "NISKIE RYZYKO"
    assert classify_risk_level(0.08)[0] == "PODWYŻSZONE RYZYKO"
    assert classify_risk_level(0.40)[0] == "WYSOKIE RYZYKO"

    missing_cfg = load_calibration_config(tmp_path / "nonexistent.json")
    assert missing_cfg == CalibrationConfig()


def test_demo_examples_generation_and_no_unnecessary_manifest_rewrite(tmp_path: Path):
    manifest = generate_example_assets(examples_dir=tmp_path, size=96, overwrite=True)
    assert manifest.is_file()
    sentinel_mtime = 1_700_000_000
    import os

    os.utime(manifest, (sentinel_mtime, sentinel_mtime))
    rows = load_gradio_examples(examples_dir=tmp_path)
    assert len(rows) == 4
    # Gdy komplet plików istnieje, loader nie powinien nadpisywać manifestu na dysku
    assert int((tmp_path / MANIFEST_FILENAME).stat().st_mtime) == sentinel_mtime
    for row in rows:
        assert len(row) == 7
        assert Path(row[0]).is_file()
        assert isinstance(row[1], float)
        assert isinstance(row[3], float)


def test_gradio_blocks_build_and_diagnosis_callback(tmp_path: Path):
    examples_dir = tmp_path / "examples"
    generate_example_assets(examples_dir=examples_dir, size=64, overwrite=True)

    registry = app.EngineRegistry(
        models_dir=tmp_path / "empty_models",
        img_size=64,
        device="cpu",
        allow_demo_fallback=True,
    )
    demo = app.build_demo(registry=registry, examples_dir=examples_dir)
    assert isinstance(demo, gr.Blocks)

    # Brak obrazu -> bezpieczny komunikat bez błędu
    empty_summary, empty_fusion, empty_cnn, empty_cam, status = app.run_diagnosis(
        image=None,
        age_approx=55,
        age_is_missing=False,
        clin_size_long_diam_mm=5.0,
        sex="female",
        anatom_site_general="posterior torso",
        patient_lesion_count=1,
        architecture="densenet121",
        gradcam_target=app.AUTO_GRADCAM_OPTION,
        apply_prior_calibration=True,
        gradcam_view_mode="Porównanie (Oryginał | Grad-CAM)",
        registry=registry,
    )
    assert "Wgraj obraz" in empty_summary
    assert empty_fusion == {}
    assert empty_cnn == {}
    assert empty_cam is None
    assert "DenseNet-121" in status

    # Uszkodzony obraz NaN -> czytelny komunikat błędu bez wywracania callbacku Gradio
    err_summary, err_fusion, err_cnn, err_cam, _ = app.run_diagnosis(
        image=np.full((32, 32, 3), np.nan, dtype=np.float32),
        age_approx=55,
        age_is_missing=False,
        clin_size_long_diam_mm=5.0,
        sex="Kobieta",
        anatom_site_general="Plecy (tylna część tułowia)",
        patient_lesion_count=1,
        architecture="densenet121",
        gradcam_target=app.AUTO_GRADCAM_OPTION,
        apply_prior_calibration=True,
        gradcam_view_mode="Porównanie (Oryginał | Grad-CAM)",
        registry=registry,
    )
    assert "Błąd walidacji" in err_summary
    assert err_fusion == {}
    assert err_cnn == {}
    assert err_cam is None

    # Pełne wywołanie na przykładowym pacjencie
    sample = load_gradio_examples(examples_dir)[0]
    summary, fusion_probs, cnn_probs, cam, _ = app.run_diagnosis(
        image=sample[0],
        age_approx=sample[1],
        age_is_missing=sample[2],
        clin_size_long_diam_mm=sample[3],
        sex=sample[4],
        anatom_site_general=sample[5],
        patient_lesion_count=sample[6],
        architecture="densenet121",
        gradcam_target=app.AUTO_GRADCAM_OPTION,
        apply_prior_calibration=True,
        gradcam_view_mode="Sama nakładka Grad-CAM",
        registry=registry,
    )
    assert "Poziom ryzyka onkologicznego" in summary
    assert len(fusion_probs) == len(DEFAULT_ISIC2024_IDDX2_CLASSES)
    assert len(cnn_probs) == len(DEFAULT_ISIC2024_IDDX2_CLASSES)
    assert cam is not None and cam.shape == (64, 64, 3)

    # Strumieniowanie stanu UI: najpierw spinner + ukryte puste wykresy, potem odsłonięcie wyników
    steps = list(
        app.stream_diagnosis(
            image=sample[0],
            age_approx=sample[1],
            age_is_missing=sample[2],
            clin_size_long_diam_mm=sample[3],
            sex=sample[4],
            anatom_site_general=sample[5],
            patient_lesion_count=sample[6],
            architecture="densenet121",
            gradcam_target=app.AUTO_GRADCAM_OPTION,
            apply_prior_calibration=True,
            gradcam_view_mode="Porównanie (Oryginał | Grad-CAM)",
            registry=registry,
        )
    )
    assert len(steps) == 2
    assert "Trwa analiza przypadku" in steps[0][0]
    assert steps[0][5]["visible"] is False
    assert steps[1][5]["visible"] is True
    assert "Poziom ryzyka onkologicznego" in steps[1][0]

    # Brak obrazu -> brak spinnera i sekcja wykresów pozostaje ukryta
    empty_steps = list(
        app.stream_diagnosis(
            image=None,
            age_approx=55,
            age_is_missing=False,
            clin_size_long_diam_mm=5.0,
            sex="female",
            anatom_site_general="posterior torso",
            patient_lesion_count=1,
            architecture="densenet121",
            gradcam_target=app.AUTO_GRADCAM_OPTION,
            apply_prior_calibration=True,
            gradcam_view_mode="Porównanie (Oryginał | Grad-CAM)",
            registry=registry,
        )
    )
    assert len(empty_steps) == 1
    assert empty_steps[0][5]["visible"] is False


def test_example_table_has_single_age_column_with_images_and_number_or_unknown(tmp_path: Path):
    rows = [
        ["a.png", 68.0, False, 11.5, "male", "posterior torso", 6],
        ["b.png", None, True, 3.4, "female", "head/neck", 2],
    ]
    table = app.format_example_table_rows(rows)
    assert len(table[0]) == 6
    assert table[0][0] == "a.png"
    assert table[0][1] == "68"
    assert table[1][1] == "nieznany"

    known_slider, known_missing, known_reset = app.parse_example_age_value("68")
    assert known_slider["value"] == 68.0 and known_slider["interactive"] is True
    assert known_missing is False
    assert known_reset == ""

    unk_slider, unk_missing, unk_reset = app.parse_example_age_value("nieznany")
    assert unk_slider["interactive"] is False
    assert unk_missing is True
    assert unk_reset == ""

    # Upewniamy się, że frontend Gradio rejestruje zarówno 'image', jak i 'textbox' dla gr.Examples
    examples_dir = tmp_path / "examples"
    generate_example_assets(examples_dir=examples_dir, size=64, overwrite=True)
    demo = app.build_demo(
        registry=app.EngineRegistry(models_dir=tmp_path / "m", img_size=64, device="cpu"),
        examples_dir=examples_dir,
    )
    registered_types = {comp["type"] for comp in demo.config["components"]}
    assert {"dataset", "image", "textbox", "dropdown", "slider"}.issubset(registered_types)


def test_analyze_button_requires_complete_case_inputs():
    dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
    # Brak zdjęcia / brak płci / brak lokalizacji -> nieaktywny
    assert not app.is_case_ready_for_analysis(None, 55, False, 5.0, "female", "head/neck", 1)
    assert not app.is_case_ready_for_analysis(dummy_img, 55, False, 5.0, None, "head/neck", 1)
    assert not app.is_case_ready_for_analysis(dummy_img, 55, False, 5.0, "female", None, 1)
    assert not app.is_case_ready_for_analysis(dummy_img, None, False, 5.0, "female", "head/neck", 1)
    assert not app.is_case_ready_for_analysis(dummy_img, 55, False, 0.0, "female", "head/neck", 1)

    # Komplet pól (z wiekiem lub z zaznaczonym 'Wiek nieznany') -> aktywny
    assert app.is_case_ready_for_analysis(dummy_img, 55, False, 5.0, "female", "head/neck", 1)
    assert app.is_case_ready_for_analysis(dummy_img, None, True, 5.0, "unknown", "unknown", 1)


def test_parse_tbp_metadata_file_json_and_csv(tmp_path: Path):
    json_path = tmp_path / "case_tbp.json"
    json_path.write_text(
        json.dumps(
            {
                "age_approx": 72,
                "clin_size_long_diam_mm": 11.4,
                "sex": "male",
                "anatom_site_general": "head/neck",
                "patient_lesion_count_raw": 14,
                "tbp_lv_deltaLBnorm": 9.8,
                "tbp_lv_areaMM2": 42.1,
                "prob_Malignant_melanocytic_proliferations_Melanoma_pat_z": 6.2,
            }
        ),
        encoding="utf-8",
    )
    overrides, extra = parse_tbp_metadata_file(json_path)
    assert overrides["age_approx"] == pytest.approx(72.0)
    assert overrides["clin_size_long_diam_mm"] == pytest.approx(11.4)
    assert overrides["sex"] == "male"
    assert overrides["anatom_site_general"] == "head/neck"
    assert overrides["patient_lesion_count"] == 14
    assert extra["tbp_lv_deltaLBnorm"] == pytest.approx(9.8)
    assert extra["prob_Malignant_melanocytic_proliferations_Melanoma_pat_z"] == pytest.approx(6.2)

    csv_path = tmp_path / "case_tbp.csv"
    pd.DataFrame(
        [{"age_approx": 58, "sex": "female", "tbp_lv_areaMM2": 18.5, "clin_size_long_diam_mm_pat_z": 2.4}]
    ).to_csv(csv_path, index=False)
    csv_overrides, csv_extra = parse_tbp_metadata_file(csv_path)
    assert csv_overrides["age_approx"] == pytest.approx(58.0)
    assert csv_extra["tbp_lv_areaMM2"] == pytest.approx(18.5)
    assert csv_extra["clin_size_long_diam_mm_pat_z"] == pytest.approx(2.4)

    bad_path = tmp_path / "case.txt"
    bad_path.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Nieobsługiwane rozszerzenie"):
        parse_tbp_metadata_file(bad_path)


def test_dual_mode_fusion_switches_between_simplified_gui_and_full_3d_tbp(tmp_path: Path):
    class_names = list(DEFAULT_ISIC2024_IDDX2_CLASSES)
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    # 1. Checkpoint DenseNet-121
    model = get_model(
        num_classes=len(class_names),
        device="cpu",
        pretrained=False,
        model_name="densenet121",
    )
    torch.save(model.state_dict(), models_dir / "DenseNet-121_fold0.pth")

    # 2. Pełny meta-klasyfikator 3D-TBP oraz uproszczony meta-klasyfikator GUI (bez TBP)
    full_pipe = _build_real_schema_meta_pipeline(class_names, include_tbp=True)
    gui_pipe = _build_real_schema_meta_pipeline(class_names, include_tbp=False)
    joblib.dump(full_pipe, models_dir / "meta_classifier_best.joblib")
    joblib.dump(gui_pipe, models_dir / "meta_classifier_gui.joblib")
    (models_dir / "gui_meta_params.json").write_text(
        json.dumps(
            {
                "majority_prior_scale_median": 0.0239,
                "majority_class_idx": 0,
                "best_malignant_metrics": {
                    "malignant_best_threshold": 0.09,
                    "malignant_screening_threshold": 0.02,
                    "malignant_high_threshold": 0.09,
                },
            }
        ),
        encoding="utf-8",
    )

    assert discover_gui_meta_classifier("densenet121", models_dir=models_dir) == (
        models_dir / "meta_classifier_gui.joblib"
    )
    assert discover_gui_meta_classifier("efficientnet_b4", models_dir=models_dir) is None

    engine = DiagnosticInferenceEngine(
        architecture="densenet121",
        models_dir=models_dir,
        img_size=64,
        device="cpu",
        allow_demo_fallback=False,
    )
    assert engine.is_demo_mode is False
    assert engine.gui_meta_pipeline is not None
    assert engine.meta_pipeline is not None

    img = np.full((64, 64, 3), 110, dtype=np.uint8)

    # A. Brak cech 3D-TBP -> automatycznie tryb uproszczony GUI (zero imputowanych cech TBP)
    simple_meta = ClinicalMetadata(age_approx=65, clin_size_long_diam_mm=8.0, sex="male", anatom_site_general="head/neck")
    res_simple = engine.predict(img, metadata=simple_meta, fusion_mode="auto")
    assert res_simple.fusion_mode_used == "simplified_clinical"
    assert res_simple.imputed_tbp_count == 0
    assert res_simple.malignant_threshold == pytest.approx(0.02)
    assert res_simple.malignant_high_threshold == pytest.approx(0.09)
    summary_simple = format_clinical_summary_markdown(res_simple, simple_meta)
    assert "tryb uproszczony" in summary_simple

    # B. Z cechami 3D-TBP z pliku JSON -> automatycznie tryb pełny 3D-TBP
    tbp_json = tmp_path / "patient_tbp.json"
    tbp_json.write_text(
        json.dumps(
            {
                "tbp_lv_deltaLBnorm": 10.5,
                "tbp_lv_areaMM2": 36.0,
                "prob_Benign_unspecified_pat_z": -2.5,
            }
        ),
        encoding="utf-8",
    )
    registry = app.EngineRegistry(
        models_dir=models_dir,
        img_size=64,
        device="cpu",
        allow_demo_fallback=False,
    )
    summary_full, fusion_probs, _, cam, _ = app.run_diagnosis(
        image=img,
        age_approx=65,
        age_is_missing=False,
        clin_size_long_diam_mm=8.0,
        sex="male",
        anatom_site_general="head/neck",
        patient_lesion_count=5,
        architecture="densenet121",
        gradcam_target=app.AUTO_GRADCAM_OPTION,
        apply_prior_calibration=True,
        gradcam_view_mode="Sama nakładka Grad-CAM",
        registry=registry,
        fusion_mode="auto",
        tbp_metadata_file=tbp_json,
    )
    assert "pełny 3D-TBP" in summary_full
    assert "2 cech TBP" in summary_full
    assert len(fusion_probs) == len(class_names)
    assert cam is not None

    # C. Sprawdzenie classify_risk_level z progiem high_threshold
    assert classify_risk_level(0.01, threshold=0.02, high_threshold=0.09)[0] == "NISKIE RYZYKO"
    assert classify_risk_level(0.05, threshold=0.02, high_threshold=0.09)[0] == "PODWYŻSZONE RYZYKO"
    assert classify_risk_level(0.11, threshold=0.02, high_threshold=0.09)[0] == "WYSOKIE RYZYKO"
