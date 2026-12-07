"""
Testy jednostkowe dla modułu porównawczego Feature Fusion (Raw 1024 vs PCA(16))
oraz Late Fusion (`src/models/feature_fusion.py`).
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.models.extract_features import EMBEDDING_DIM, generate_mock_oof_parquet
from src.models.feature_fusion import (
    DEFAULT_CATEGORICAL_CLINICAL_COLS,
    DEFAULT_NUMERIC_CLINICAL_COLS,
    build_cv_splits,
    build_late_fusion_pipeline,
    build_pca_feature_fusion_pipeline,
    build_raw_feature_fusion_pipeline,
    detect_oof_feature_columns,
    format_comparison_markdown,
    load_and_merge_oof_metadata,
    main as feature_fusion_main,
    run_feature_fusion_comparison,
    subsample_majority_class,
)


def _make_synthetic_fusion_dataset(
    n_samples: int = 120,
    n_classes: int = 3,
    n_feats: int = EMBEDDING_DIM,
    seed: int = 42,
) -> Tuple[pd.DataFrame, list, list, list, list, list]:
    """Tworzy deterministyczną ramkę OOF + metadane kliniczne z realnym sygnałem i brakami."""
    rng = np.random.default_rng(seed)
    class_names = ["Benign", "Indeterminate", "MEL"][:n_classes]

    y_true = np.array([i % n_classes for i in range(n_samples)], dtype=int)
    patient_ids = [f"PAT_{i % 30:03d}" for i in range(n_samples)]
    image_ids = [f"ISIC_TEST_{i:06d}" for i in range(n_samples)]

    # 1024 cechy CNN z sygnałem w pierwszych 8 wymiarach + szum w pozostałych (ilustracja PCA)
    embeddings = rng.normal(0.0, 1.0, size=(n_samples, n_feats)).astype(np.float32)
    for cls_idx in range(n_classes):
        mask = y_true == cls_idx
        embeddings[mask, cls_idx * 2 : cls_idx * 2 + 2] += 2.5

    # Prawdopodobieństwa OOF skorelowane z etykietą
    logits = rng.normal(0.0, 0.6, size=(n_samples, n_classes))
    for i, lbl in enumerate(y_true):
        logits[i, lbl] += 1.8
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = (exp_l / exp_l.sum(axis=1, keepdims=True)).astype(np.float32)

    age = rng.normal(55.0 + 8.0 * y_true, 10.0).astype(np.float64)
    age[::15] = np.nan  # celowy brak do weryfikacji SimpleImputer wewnątrz ColumnTransformer
    diam = np.clip(rng.normal(4.0 + 2.0 * y_true, 1.2), 1.0, 20.0).astype(np.float64)
    sex = pd.Series(rng.choice(["male", "female"], size=n_samples), dtype="object")
    sex.iloc[::20] = np.nan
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

    prob_cols = [f"prob_{name}" for name in class_names]
    prob_df = pd.DataFrame(probs, columns=prob_cols)

    feat_cols = [f"feat_{i}" for i in range(n_feats)]
    feat_df = pd.DataFrame(embeddings, columns=feat_cols)

    df = pd.concat([meta_df, prob_df, feat_df], axis=1)
    num_cols = list(DEFAULT_NUMERIC_CLINICAL_COLS)
    cat_cols = list(DEFAULT_CATEGORICAL_CLINICAL_COLS)
    return df, feat_cols, prob_cols, num_cols, cat_cols, class_names


def test_raw_and_pca_pipelines_use_column_transformer_and_pca_16():
    """Weryfikuje strukturę ColumnTransformer oraz dokładny wymiar po PCA(n_components=16)."""
    df, feat_cols, prob_cols, num_cols, cat_cols, _ = _make_synthetic_fusion_dataset(n_samples=90)
    y = df["y_true"].to_numpy()

    raw_pipe = build_raw_feature_fusion_pipeline(
        classifier=CalibratedClassifierCV(SVC(random_state=42), cv=2, ensemble=False),
        image_feat_cols=feat_cols,
        num_meta_cols=num_cols,
        cat_meta_cols=cat_cols,
    )
    pca_pipe = build_pca_feature_fusion_pipeline(
        classifier=RandomForestClassifier(n_estimators=10, random_state=42),
        image_feat_cols=feat_cols,
        num_meta_cols=num_cols,
        cat_meta_cols=cat_cols,
        n_components=16,
        random_state=42,
    )
    late_pipe = build_late_fusion_pipeline(
        classifier=CalibratedClassifierCV(SVC(random_state=42), cv=2, ensemble=False),
        prob_cols=prob_cols,
        num_meta_cols=num_cols,
        cat_meta_cols=cat_cols,
    )

    # Sprawdzenie obecności ColumnTransformer i PCA(n_components=16)
    assert isinstance(raw_pipe.named_steps["preprocessor"], ColumnTransformer)
    assert isinstance(pca_pipe.named_steps["preprocessor"], ColumnTransformer)
    assert isinstance(late_pipe.named_steps["preprocessor"], ColumnTransformer)

    pca_transformer_map = dict(
        (name, trans) for name, trans, _ in pca_pipe.named_steps["preprocessor"].transformers
    )
    assert "image_pca" in pca_transformer_map
    assert isinstance(pca_transformer_map["image_pca"], Pipeline)
    pca_step = pca_transformer_map["image_pca"].named_steps["pca"]
    assert isinstance(pca_step, PCA)
    assert pca_step.n_components == 16

    # Fit & transform -> weryfikacja redukcji wymiaru (1024 + meta vs 16 + meta vs 3 + meta)
    X_raw = raw_pipe.named_steps["preprocessor"].fit_transform(df, y)
    X_pca = pca_pipe.named_steps["preprocessor"].fit_transform(df, y)
    X_late = late_pipe.named_steps["preprocessor"].fit_transform(df, y)

    # Metadane: 4 num + 2 (sex) + 3 (anatom_site) = 9 cech po OneHotEncoder
    expected_meta_dim = 4 + 2 + 3
    assert X_raw.shape == (len(df), EMBEDDING_DIM + expected_meta_dim)
    assert X_pca.shape == (len(df), 16 + expected_meta_dim)
    assert X_late.shape == (len(df), len(prob_cols) + expected_meta_dim)
    assert not np.isnan(X_raw).any()
    assert not np.isnan(X_pca).any()
    assert not np.isnan(X_late).any()


def test_build_cv_splits_zero_patient_leakage():
    """Gwarantuje brak przecieku tego samego pacjenta między train i val w każdym foldzie."""
    df, *_ = _make_synthetic_fusion_dataset(n_samples=120)
    y = df["y_true"].to_numpy()
    groups = df["patient_id"].to_numpy()

    splits = build_cv_splits(y=y, groups=groups, n_splits=5, seed=42)
    assert len(splits) == 5

    for train_idx, val_idx in splits:
        train_patients = set(groups[train_idx])
        val_patients = set(groups[val_idx])
        assert train_patients.isdisjoint(val_patients)


def test_subsample_majority_class_keeps_all_minorities():
    """Podpróbkowanie klasy dominującej zachowuje 100% próbek mniejszościowych."""
    y = np.array([0] * 1000 + [1] * 10 + [2] * 10)
    indices = np.arange(len(y))

    sub_idx = subsample_majority_class(indices=indices, y=y, max_majority_ratio=5.0, seed=42)
    y_sub = y[sub_idx]

    # 20 próbek mniejszościowych zachowanych w 100%, maksymalnie 5 * 20 = 100 klasy dominującej
    assert int((y_sub == 1).sum()) == 10
    assert int((y_sub == 2).sum()) == 10
    assert int((y_sub == 0).sum()) == 100


def test_run_feature_fusion_comparison_and_markdown_report():
    """Weryfikuje pełny benchmark (Raw 1024, PCA-16, Late Fusion) dla SVC i Random Forest."""
    df, feat_cols, prob_cols, num_cols, cat_cols, class_names = _make_synthetic_fusion_dataset(
        n_samples=120, n_classes=3
    )

    classifiers = {
        "SVC": CalibratedClassifierCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=42),
            method="sigmoid",
            cv=2,
            ensemble=False,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=20, class_weight="balanced_subsample", random_state=42, n_jobs=1
        ),
    }

    results = run_feature_fusion_comparison(
        df=df,
        image_feat_cols=feat_cols,
        prob_cols=prob_cols,
        num_meta_cols=num_cols,
        cat_meta_cols=cat_cols,
        class_names=class_names,
        group_col="patient_id",
        pca_components=16,
        n_splits=3,
        max_majority_ratio=None,
        classifiers=classifiers,
        seed=42,
        verbose=False,
    )

    # 1 CNN baseline + 3 warianty fuzji * 2 klasyfikatory = 7 wierszy
    assert len(results) == 7

    keys = [(r.variant_key, r.classifier_name) for r in results]
    assert ("cnn_only_baseline", "Softmax Head") in keys
    assert ("feature_fusion_raw_1024", "SVC") in keys
    assert ("feature_fusion_raw_1024", "Random Forest") in keys
    assert ("feature_fusion_pca", "SVC") in keys
    assert ("feature_fusion_pca", "Random Forest") in keys
    assert ("late_fusion", "SVC") in keys
    assert ("late_fusion", "Random Forest") in keys

    for res in results:
        assert 0.0 <= res.metrics["roc_auc_ovr"] <= 1.0
        assert 0.0 <= res.metrics["pr_auc_macro"] <= 1.0
        assert -1.0 <= res.metrics["mcc"] <= 1.0
        assert 0.0 <= res.metrics["sensitivity_MEL"] <= 1.0
        if res.variant_key == "feature_fusion_pca":
            assert res.pca_explained_variance_ratio is not None
            assert 0.0 < res.pca_explained_variance_ratio <= 1.0

    md = format_comparison_markdown(
        results=results,
        oof_path="models/oof_mock.parquet",
        metadata_source="synthetic_mock",
        n_samples=len(df),
        n_groups=int(df["patient_id"].nunique()),
        group_col="patient_id",
        class_names=class_names,
        num_meta_cols=num_cols,
        cat_meta_cols=cat_cols,
        pca_components=16,
        n_splits=3,
        max_majority_ratio=None,
    )

    assert "Feature Fusion (Raw 1024 CNN + Metadane)" in md
    assert "Feature Fusion (PCA(16) CNN + Metadane)" in md
    assert "Late Fusion (3 CNN Probs + Metadane)" in md
    assert "| SVC |" in md
    assert "| Random Forest |" in md


def test_load_and_merge_mock_parquet_and_cli_generates_report(tmp_path: Path):
    """Test end-to-end CLI na pliku mock .parquet generującym raport Markdown DoD."""
    mock_oof = tmp_path / "oof_densenet121_mock.parquet"
    generate_mock_oof_parquet(
        output_path=mock_oof,
        num_samples=90,
        class_names=("Benign", "Indeterminate", "Malignant"),
        seed=42,
    )

    merged_df, feat_cols, prob_cols, num_cols, cat_cols, class_names, group_col, source = (
        load_and_merge_oof_metadata(
            oof_path=mock_oof,
            metadata_path=tmp_path / "nonexistent.csv",
            allow_synthetic_metadata=True,
            seed=42,
        )
    )
    assert len(merged_df) == 90
    assert len(feat_cols) == EMBEDDING_DIM
    assert len(prob_cols) == 3
    assert source == "synthetic_mock"
    assert group_col == "patient_id"
    assert set(detect_oof_feature_columns(merged_df)[0]) == set(feat_cols)

    out_md = tmp_path / "reports" / "feature_fusion_vs_late_fusion.md"
    out_json = tmp_path / "reports" / "metrics.json"

    saved_path = feature_fusion_main(
        [
            "--oof-path",
            str(mock_oof),
            "--metadata-path",
            str(tmp_path / "nonexistent.csv"),
            "--output-report",
            str(out_md),
            "--metrics-json",
            str(out_json),
            "--pca-components",
            "16",
            "--n-splits",
            "3",
            "--max-majority-ratio",
            "0",
            "--rf-estimators",
            "15",
        ]
    )

    assert saved_path == out_md
    assert out_md.is_file()
    assert out_json.is_file()
    content = out_md.read_text(encoding="utf-8")
    assert "PCA(16)" in content
    assert "Late Fusion" in content
    assert "SVC" in content
    assert "Random Forest" in content
