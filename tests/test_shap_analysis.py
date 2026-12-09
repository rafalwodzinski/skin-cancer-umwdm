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
    _discover_train_paths,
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


def test_class_index_maps_isic2024_follicular_class_to_bcc_not_scc():
    """W ISIC 2024 iddx_2 klasa Follicular to 100% BCC, a epidermal to 100% SCC."""
    index, display_name, is_iddx2_mapped = _class_index(
        [
            "Benign (unspecified)",
            "Malignant adnexal epithelial proliferations - Follicular",
            "Malignant epidermal proliferations",
            "Malignant melanocytic proliferations (Melanoma)",
        ],
        "BCC",
    )

    assert index == 1
    assert "Follicular" in display_name
    assert "BCC" in display_name
    assert is_iddx2_mapped


def test_class_index_rejects_epidermal_scc_as_bcc():
    with pytest.raises(ValueError, match="Nie znaleziono klasy BCC"):
        _class_index(["Benign", "Malignant epidermal proliferations", "Melanoma"], "BCC")


def test_discover_train_paths_supports_multiple_architectures(tmp_path):
    for fold in (0, 1, 2):
        (tmp_path / f"oof_efficientnet_b4_fold_{fold}.parquet").write_bytes(b"")
    discovered = _discover_train_paths(tmp_path / "oof_efficientnet_b4_fold_0.parquet")
    assert [p.name for p in discovered] == [
        "oof_efficientnet_b4_fold_1.parquet",
        "oof_efficientnet_b4_fold_2.parquet",
    ]


def test_class_index_prefers_exact_bcc_label():
    index, display_name, is_proxy = _class_index(
        ["Malignant adnexal epithelial proliferations - Follicular", "Basal cell carcinoma", "Melanoma"],
        "BCC",
    )

    assert index == 1
    assert display_name == "Basal cell carcinoma"
    assert not is_proxy


def test_class_index_reports_missing_requested_class():
    with pytest.raises(ValueError, match="Nie znaleziono klasy BCC"):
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
