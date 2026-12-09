"""
Testy jednostkowe dla modułu Late Fusion (Stacking + Optuna) w `src/models/late_fusion.py`.
"""

import json
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models.extract_features import EMBEDDING_DIM, generate_mock_oof_parquet
from src.models.feature_fusion import (
    DEFAULT_CATEGORICAL_CLINICAL_COLS,
    DEFAULT_NUMERIC_CLINICAL_COLS,
    build_cv_splits,
)
from src.models.late_fusion import (
    build_clinical_only_pipeline,
    build_image_only_pipeline,
    evaluate_modalities_benchmark,
    export_optuna_history,
    get_late_fusion_classifiers,
    main as late_fusion_main,
    optimize_late_fusion_with_optuna,
    save_best_meta_classifier,
    select_best_fusion_classifier,
)


def _make_synthetic_multimodal_df(
    n_samples: int = 120,
    n_classes: int = 5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, list, list, list, list]:
    """Tworzy syntetyczny zbiór 5-klasowy z sygnałem obrazowym (`prob_*`) i klinicznym."""
    rng = np.random.default_rng(seed)
    class_names = ["AK", "BCC", "BKL", "MEL", "NV"][:n_classes]

    y_true = np.array([i % n_classes for i in range(n_samples)], dtype=int)
    patient_ids = [f"PAT_{i % 30:03d}" for i in range(n_samples)]
    image_ids = [f"ISIC_LF_{i:06d}" for i in range(n_samples)]

    # 5 prawdopodobieństw CNN skorelowanych z klasą
    logits = rng.normal(0.0, 0.7, size=(n_samples, n_classes))
    for i, lbl in enumerate(y_true):
        logits[i, lbl] += 1.6
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = (exp_l / exp_l.sum(axis=1, keepdims=True)).astype(np.float32)

    age = rng.normal(45.0 + 7.0 * y_true, 9.0).astype(np.float64)
    age[::12] = np.nan
    diam = np.clip(rng.normal(3.5 + 1.5 * y_true, 1.0), 1.0, 20.0).astype(np.float64)
    sex = pd.Series(rng.choice(["male", "female"], size=n_samples), dtype="object")
    sex.iloc[::18] = np.nan
    site = pd.Series(
        rng.choice(["anterior torso", "head/neck", "lower extremity"], size=n_samples),
        dtype="object",
    )

    meta_df = pd.DataFrame(
        {
            "image_id": image_ids,
            "patient_id": patient_ids,
            "y_true": y_true,
            "age_approx": age,
            "clin_size_long_diam_mm": diam,
            "age_is_missing": np.isnan(age).astype(int),
            "sex_is_missing": sex.isna().astype(int),
            "sex": sex,
            "anatom_site_general": site,
        }
    )

    prob_cols = [f"prob_{c}" for c in class_names]
    prob_df = pd.DataFrame(probs, columns=prob_cols)

    df = pd.concat([meta_df, prob_df], axis=1)
    return (
        df,
        prob_cols,
        list(DEFAULT_NUMERIC_CLINICAL_COLS),
        list(DEFAULT_CATEGORICAL_CLINICAL_COLS),
        class_names,
    )


def test_modality_pipelines_feature_dimensions():
    """Sprawdza poprawne wymiary dla potoków Tylko obraz (5) oraz Tylko klinika (K)."""
    df, prob_cols, num_cols, cat_cols, _ = _make_synthetic_multimodal_df(n_samples=90, n_classes=5)
    y = df["y_true"].to_numpy()

    img_pipe = build_image_only_pipeline(
        classifier=LogisticRegression(max_iter=200),
        prob_cols=prob_cols,
    )
    clin_pipe = build_clinical_only_pipeline(
        classifier=LogisticRegression(max_iter=200),
        num_meta_cols=num_cols,
        cat_meta_cols=cat_cols,
    )

    assert isinstance(img_pipe.named_steps["preprocessor"], ColumnTransformer)
    assert isinstance(clin_pipe.named_steps["preprocessor"], ColumnTransformer)

    X_img = img_pipe.named_steps["preprocessor"].fit_transform(df, y)
    X_clin = clin_pipe.named_steps["preprocessor"].fit_transform(df, y)

    assert X_img.shape == (len(df), 5)
    assert X_clin.shape == (len(df), 4 + 2 + 3)  # 4 num + 2 sex + 3 sites
    assert not np.isnan(X_img).any()
    assert not np.isnan(X_clin).any()


def test_evaluate_modalities_trains_lr_svc_rf_and_selects_best():
    """Weryfikuje ewaluację Tylko obraz / Tylko klinika / Fuzja dla LR, SVC i RF."""
    df, prob_cols, num_cols, cat_cols, class_names = _make_synthetic_multimodal_df(
        n_samples=120, n_classes=5
    )
    splits = build_cv_splits(
        y=df["y_true"].to_numpy(),
        groups=df["patient_id"].to_numpy(),
        n_splits=3,
        seed=42,
    )
    classifiers = get_late_fusion_classifiers(seed=42, rf_estimators=20, n_jobs=1)

    results = evaluate_modalities_benchmark(
        df=df,
        prob_cols=prob_cols,
        num_meta_cols=num_cols,
        cat_meta_cols=cat_cols,
        class_names=class_names,
        splits=splits,
        classifiers=classifiers,
        max_majority_ratio=None,
        seed=42,
        verbose=False,
    )

    # 1 CNN Softmax baseline + 3 modalności * 3 klasyfikatory = 10 wyników
    assert len(results) == 10
    modalities = {r.modality_key for r in results}
    assert modalities == {"image_only", "clinical_only", "late_fusion"}

    fusion_clfs = {r.classifier_name for r in results if r.modality_key == "late_fusion"}
    assert fusion_clfs == {"Logistic Regression", "SVC", "Random Forest"}

    best_mcc = select_best_fusion_classifier(results, metric="mcc")
    best_f1 = select_best_fusion_classifier(results, metric="f1_macro")
    assert best_mcc.modality_key == "late_fusion"
    assert best_f1.modality_key == "late_fusion"


def test_optuna_optimization_joblib_persistence_and_history_export(tmp_path: Path):
    """Weryfikuje działanie Optuny (objective + study.optimize), eksport CSV i ładowanie .joblib."""
    df, prob_cols, num_cols, cat_cols, class_names = _make_synthetic_multimodal_df(
        n_samples=120, n_classes=5
    )
    splits = build_cv_splits(
        y=df["y_true"].to_numpy(),
        groups=df["patient_id"].to_numpy(),
        n_splits=3,
        seed=42,
    )

    study, tuned_res, fitted_pipe, summary = optimize_late_fusion_with_optuna(
        df=df,
        prob_cols=prob_cols,
        num_meta_cols=num_cols,
        cat_meta_cols=cat_cols,
        class_names=class_names,
        splits=splits,
        model_name="Logistic Regression",
        metric="f1_macro",
        n_trials=3,
        max_majority_ratio=None,
        tune_majority_ratio=False,
        seed=42,
        n_jobs=1,
        verbose=False,
    )

    assert isinstance(study, optuna.Study)
    assert len(study.trials) == 3
    assert tuned_res.is_tuned is True
    assert 0.0 <= tuned_res.metrics["f1_macro"] <= 1.0
    assert summary["target_metric"] == "f1_macro"

    # Zapis i odczyt .joblib (weryfikacja pełnej serializacji Pipeline z FunctionTransformer)
    model_path = save_best_meta_classifier(fitted_pipe, tmp_path / "meta_classifier_best.joblib")
    assert model_path.is_file()
    loaded_pipe = joblib.load(model_path)
    assert isinstance(loaded_pipe, Pipeline)
    probs = loaded_pipe.predict_proba(df.iloc[:10])
    assert probs.shape == (10, 5)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    # Eksport historii Optuny
    hist_csv, params_json = export_optuna_history(
        study=study,
        history_csv_path=tmp_path / "optuna_history.csv",
        best_params_json_path=tmp_path / "optuna_best_params.json",
        summary_meta=summary,
    )
    assert hist_csv.is_file()
    assert params_json is not None and params_json.is_file()

    hist_df = pd.read_csv(hist_csv)
    assert len(hist_df) == 3
    assert "value" in hist_df.columns
    assert "user_attrs_mcc" in hist_df.columns

    params_payload = json.loads(params_json.read_text(encoding="utf-8"))
    assert params_payload["optimized_model"] == "Logistic Regression"


def test_late_fusion_cli_end_to_end_dod_on_mock_parquet(tmp_path: Path):
    """Test end-to-end CLI weryfikujący wszystkie artefakty DoD na pliku mock .parquet."""
    mock_oof = tmp_path / "oof_densenet121_mock.parquet"
    generate_mock_oof_parquet(
        output_path=mock_oof,
        num_samples=100,
        class_names=("AK", "BCC", "BKL", "MEL", "NV"),
        seed=42,
    )
    assert pd.read_parquet(mock_oof).shape[1] == 4 + 5 + EMBEDDING_DIM

    out_model = tmp_path / "models" / "meta_classifier_best.joblib"
    out_history = tmp_path / "reports" / "optuna_history.csv"
    out_params = tmp_path / "reports" / "optuna_best_params.json"
    out_report = tmp_path / "reports" / "fusion_comparison.md"

    artifacts = late_fusion_main(
        [
            "--oof-path",
            str(mock_oof),
            "--metadata-path",
            str(tmp_path / "missing_metadata.csv"),
            "--metric",
            "mcc",
            "--n-trials",
            "3",
            "--n-splits",
            "3",
            "--max-majority-ratio",
            "0",
            "--rf-estimators",
            "15",
            "--output-model",
            str(out_model),
            "--optuna-history",
            str(out_history),
            "--optuna-best-params",
            str(out_params),
            "--output-report",
            str(out_report),
        ]
    )

    assert artifacts["model"] == out_model and out_model.is_file()
    assert artifacts["optuna_history"] == out_history and out_history.is_file()
    assert artifacts["report"] == out_report and out_report.is_file()
    assert out_params.is_file()

    report_text = out_report.read_text(encoding="utf-8")
    assert "Tylko obraz" in report_text
    assert "Tylko klinika" in report_text
    assert "Fuzja" in report_text
    assert "Logistic Regression" in report_text
    assert "SVC" in report_text
    assert "Random Forest" in report_text
    assert "HistGradientBoosting" in report_text
    assert "pAUC@80%TPR" in report_text
    assert "Optuna" in report_text


def test_ugly_duckling_tbp_detection_and_zero_leakage_clinical_only():
    """
    Weryfikuje:
    1. Wykrywanie numerycznych cech tbp_lv_* z wykluczeniem tbp_lv_dnn_lesion_confidence i kolumn tekstowych.
    2. Generowanie cech wewnątrzpacjenckich Ugly Duckling (*_pat_z, patient_lesion_count).
    3. Ścisłe wykluczenie pochodnych CNN (prob_*_pat_z) z potoku 'Tylko klinika' (zero-leakage ablacji).
    """
    from src.models.feature_fusion import add_ugly_duckling_features, detect_tbp_numeric_columns
    from src.models.late_fusion import build_clinical_only_pipeline, get_late_fusion_classifiers

    df = pd.DataFrame(
        {
            "patient_id": ["P1", "P1", "P2", "P2"],
            "age_approx": [45.0, 45.0, 70.0, 70.0],
            "clin_size_long_diam_mm": [3.0, 9.0, 4.0, 8.0],
            "sex": ["male", "male", "female", "female"],
            "tbp_lv_A": [10.0, 20.0, 12.0, 18.0],
            "tbp_lv_location": pd.Series(["Torso", "Torso", "Head", "Head"], dtype="string"),
            "tbp_lv_dnn_lesion_confidence": [99.0, 98.0, 97.0, 96.0],
            "prob_Benign": [0.9, 0.2, 0.85, 0.3],
            "prob_MEL": [0.1, 0.8, 0.15, 0.7],
        }
    )

    tbp_cols = detect_tbp_numeric_columns(df)
    assert tbp_cols == ["tbp_lv_A"]
    assert "tbp_lv_dnn_lesion_confidence" not in tbp_cols
    assert "tbp_lv_location" not in tbp_cols

    df_ud, ud_cols = add_ugly_duckling_features(df, prob_cols=["prob_Benign", "prob_MEL"])
    assert "patient_lesion_count" in ud_cols
    assert "clin_size_long_diam_mm_pat_z" in ud_cols
    assert "prob_MEL_pat_z" in ud_cols

    num_meta_cols = ["age_approx", "clin_size_long_diam_mm", *tbp_cols, *ud_cols]
    clfs = get_late_fusion_classifiers(seed=42, rf_estimators=10, n_jobs=1, include_gbdt=True)
    assert "HistGradientBoosting" in clfs

    clin_pipe = build_clinical_only_pipeline(
        classifier=clfs["HistGradientBoosting"],
        num_meta_cols=num_meta_cols,
        cat_meta_cols=["sex"],
    )
    preprocessor = clin_pipe.named_steps["preprocessor"]
    clin_num_transformer_cols = [
        cols for name, _, cols in preprocessor.transformers if name == "clinical_num"
    ][0]
    assert "clin_size_long_diam_mm_pat_z" in clin_num_transformer_cols
    assert "tbp_lv_A" in clin_num_transformer_cols
    assert not any(c.startswith("prob_") for c in clin_num_transformer_cols)

