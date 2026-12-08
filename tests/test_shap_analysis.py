"""Focused tests for SHAP class mapping and multiclass output compatibility."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import FunctionTransformer

from src.models.shap_analysis import (
    _class_index,
    _normalize_shap_values,
    run_shap_analysis,
)


def test_normalize_multiclass_shap_layouts():
    expected = np.arange(4 * 3 * 2).reshape(4, 3, 2)

    assert np.array_equal(
        _normalize_shap_values(expected, n_samples=4, n_features=3, n_classes=2),
        expected,
    )
    assert np.array_equal(
        _normalize_shap_values(
            np.moveaxis(expected, -1, 0),
            n_samples=4,
            n_features=3,
            n_classes=2,
        ),
        expected,
    )
    class_list = [expected[:, :, index] for index in range(2)]
    assert np.array_equal(
        _normalize_shap_values(class_list, n_samples=4, n_features=3, n_classes=2),
        expected,
    )


def test_class_index_marks_bcc_proxy_instead_of_claiming_exact_bcc():
    index, display_name, is_proxy = _class_index(
        ["Benign", "Malignant epidermal proliferations", "Melanoma"],
        "BCC",
    )

    assert index == 1
    assert "proxy" in display_name
    assert is_proxy


def test_class_index_prefers_exact_bcc_label():
    index, display_name, is_proxy = _class_index(
        ["Malignant epidermal proliferations", "Basal cell carcinoma", "Melanoma"],
        "BCC",
    )

    assert index == 1
    assert display_name == "Basal cell carcinoma"
    assert not is_proxy


def test_class_index_reports_missing_requested_class():
    with pytest.raises(ValueError, match="Nie znaleziono osobnej klasy BCC"):
        _class_index(["Benign", "Melanoma"], "BCC")


def test_normalize_shap_rejects_ambiguous_shape():
    with pytest.raises(ValueError, match="Nieoczekiwany kształt"):
        _normalize_shap_values(np.zeros((3, 3, 4)), 4, 3, 2)


def test_end_to_end_creates_explanations_for_corrected_test_cases(tmp_path):
    rng = np.random.default_rng(42)
    class_names = ("Benign", "Basal_cell_carcinoma", "Melanoma")
    prob_cols = [f"prob_{name}" for name in class_names]
    num_cols = ["age_approx", "clin_size_long_diam_mm", "age_is_missing", "sex_is_missing"]
    cat_cols = ["sex", "anatom_site_general"]

    training_rows = []
    labels = []
    for label, age_center in enumerate((25.0, 50.0, 75.0)):
        for _ in range(60):
            training_rows.append(
                {
                    "age_approx": age_center + rng.normal(0.0, 1.0),
                    "clin_size_long_diam_mm": 4.0,
                    "age_is_missing": 0,
                    "sex_is_missing": 0,
                    "sex": "female",
                    "anatom_site_general": "torso",
                    **dict(zip(prob_cols, [1.0 / 3.0] * 3)),
                }
            )
            labels.append(label)
    training_df = pd.DataFrame(training_rows)

    probability_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("log_probs", FunctionTransformer(np.log)),
            ("scaler", StandardScaler()),
        ]
    )
    clinical_numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    clinical_categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("cnn_probs", probability_pipeline, prob_cols),
            ("clinical_num", clinical_numeric_pipeline, num_cols),
            ("clinical_cat", clinical_categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(n_estimators=60, max_depth=5, random_state=42),
            ),
        ]
    ).fit(training_df, labels)

    test_rows = []
    for label, age in enumerate((25.0, 50.0, 75.0)):
        for sample in range(4):
            probabilities = np.full(3, 0.02)
            probabilities[label] = 0.96
            if label == 1 and sample < 2:
                probabilities = (
                    np.array([0.96, 0.02, 0.02])
                    if sample == 0
                    else np.array([0.02, 0.02, 0.96])
                )
            test_rows.append(
                {
                    "image_id": f"TEST_{label}_{sample}",
                    "y_true": label,
                    "age_approx": age,
                    "clin_size_long_diam_mm": 4.0,
                    "age_is_missing": 0,
                    "sex_is_missing": 0,
                    "sex": "female",
                    "anatom_site_general": "torso",
                    "feat_0": float(sample),
                    **dict(zip(prob_cols, probabilities)),
                }
            )
    test_path = tmp_path / "test.parquet"
    pd.DataFrame(test_rows).to_parquet(test_path, index=False)
    model_path = tmp_path / "meta_classifier.joblib"
    import joblib

    joblib.dump(pipeline, model_path)

    artifacts = run_shap_analysis(
        model_path=model_path,
        test_path=test_path,
        output_dir=tmp_path / "figures",
        report_path=tmp_path / "reports" / "shap_interpretation.md",
    )

    assert all(path.is_file() for path in artifacts.values())
    for path in artifacts.values():
        if path.suffix == ".png":
            with Image.open(path) as image:
                assert image.info["dpi"][0] >= 300
    report = artifacts["report"].read_text(encoding="utf-8")
    assert "TEST_1_0" in report
    assert "TEST_1_1" in report
    assert "Basal_cell_carcinoma" in report
