import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.prepare_splits import (
    filter_classes_by_min_count,
    create_stratified_group_splits,
    impute_clinical_features,
    get_fold_splits,
    compute_and_save_class_weights,
    run_split_pipeline,
)


def _make_synthetic_metadata(n_patients: int = 30, samples_per_patient: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    idx = 0
    for p in range(n_patients):
        # Rozkład 3 klas przypisanych na poziomie pacjenta/zmiany
        if p < 18:
            cls = "Benign"
        elif p < 24:
            cls = "Malignant"
        else:
            cls = "Indeterminate"

        for s in range(samples_per_patient):
            # 2 zdjęcia na tę samą zmianę (lesion_id), aby przetestować brak wycieku
            lesion_num = s // 2
            rows.append({
                "isic_id": f"ISIC_{idx:06d}",
                "patient_id": f"PAT_{p:03d}",
                "lesion_id": f"LES_{p:03d}_{lesion_num}",
                "iddx_1": cls,
                "malignant": 1 if cls == "Malignant" else 0,
                "age_approx": np.nan if (idx % 7 == 0) else float(rng.integers(25, 85)),
                "sex": np.nan if (idx % 9 == 0) else ("male" if idx % 2 == 0 else "female"),
            })
            idx += 1
    return pd.DataFrame(rows)


def test_filter_classes_by_min_count():
    df = pd.DataFrame({
        "isic_id": [f"ID_{i}" for i in range(15)],
        "iddx_1": ["Benign"] * 10 + ["Malignant"] * 4 + ["RareClass"] * 1,
    })

    filtered = filter_classes_by_min_count(df, target_col="iddx_1", min_samples=4)
    assert set(filtered["iddx_1"].unique()) == {"Benign", "Malignant"}
    assert len(filtered) == 14

    with pytest.raises(ValueError):
        filter_classes_by_min_count(df, target_col="iddx_1", min_samples=100)


def test_filter_classes_fill_missing_benign_keeps_benign_only():
    df = pd.DataFrame({
        "isic_id": [f"ID_{i}" for i in range(10)],
        "iddx_1": ["Benign"] * 6 + ["Malignant"] * 4,
        "iddx_2": [np.nan] * 4 + ["Nevus"] * 2 + ["Melanoma"] * 3 + [np.nan],
    })

    filtered = filter_classes_by_min_count(
        df,
        target_col="iddx_2",
        min_samples=2,
        fill_missing_label="Benign (unspecified)",
    )
    # 4 braki z Benign dostają etykietę 'Benign (unspecified)', a 1 brak z Malignant zostaje odrzucony
    assert len(filtered) == 9
    assert set(filtered["iddx_2"].unique()) == {"Benign (unspecified)", "Nevus", "Melanoma"}
    assert (filtered["iddx_2"] == "Benign (unspecified)").sum() == 4


def test_stratified_group_splits_zero_leakage_dod():
    """
    Weryfikacja DoD dla issue #14:
    - Podział StratifiedGroupKFold przypisuje kolumnę `fold` i chroni `test_set` (`fold == -1`).
    - Asercja `set(train_df['lesion_id']).isdisjoint(set(val_df['lesion_id']))` zwraca True
      dla każdego foldu oraz między train_val a test_set.
    """
    df = _make_synthetic_metadata(n_patients=30, samples_per_patient=4)
    splits = create_stratified_group_splits(
        df,
        target_col="iddx_1",
        n_splits=5,
        test_splits=5,
        random_state=42,
    )

    assert "fold" in splits.columns
    assert "split" in splits.columns
    assert "target" in splits.columns

    test_df = splits[splits["split"] == "test"]
    train_val_df = splits[splits["split"] == "train_val"]

    assert len(test_df) > 0
    assert (test_df["fold"] == -1).all()
    assert set(train_val_df["fold"].unique()) == {0, 1, 2, 3, 4}

    # Brak wycieku między train_val a chronionym test_set
    assert set(train_val_df["lesion_id"]).isdisjoint(set(test_df["lesion_id"])) is True
    assert set(train_val_df["patient_id"]).isdisjoint(set(test_df["patient_id"])) is True

    # Brak wycieku dla każdego foldu walidacji krzyżowej
    for fold_idx in range(5):
        val_df = train_val_df[train_val_df["fold"] == fold_idx]
        train_df = train_val_df[train_val_df["fold"] != fold_idx]
        assert set(train_df["lesion_id"]).isdisjoint(set(val_df["lesion_id"])) is True
        assert set(train_df["patient_id"]).isdisjoint(set(val_df["patient_id"])) is True


def test_stratified_group_splits_lesion_only_without_patient_id():
    df = _make_synthetic_metadata(n_patients=36, samples_per_patient=4).drop(columns=["patient_id"])
    splits = create_stratified_group_splits(df, target_col="iddx_1", n_splits=3, test_splits=4, random_state=42)

    train_val_df = splits[splits["split"] == "train_val"]
    val_df = train_val_df[train_val_df["fold"] == 0]
    train_df = train_val_df[train_val_df["fold"] != 0]
    assert set(train_df["lesion_id"]).isdisjoint(set(val_df["lesion_id"])) is True


def test_get_fold_splits_refits_imputation_per_fold_zero_leakage():
    """
    Weryfikuje, że get_fold_splits odtwarza braki z flag age_is_missing/sex_is_missing
    i dopasowuje medianę/dominantę WYŁĄCZNIE na foldach treningowych (fold != k).
    """
    df = _make_synthetic_metadata(n_patients=30, samples_per_patient=4)
    splits = create_stratified_group_splits(df, target_col="iddx_1", n_splits=5, test_splits=5, random_state=42)

    # Ustawiamy skrajne wartości w foldzie walidacyjnym 0 i sprawdzamy, czy nie wyciekną do imputacji
    val0_mask = (splits["split"] == "train_val") & (splits["fold"] == 0)
    train0_mask = (splits["split"] == "train_val") & (splits["fold"] != 0)
    splits.loc[train0_mask, "age_approx"] = 40.0
    splits.loc[val0_mask, "age_approx"] = 99.0
    # Wstawiamy brak w jednym wierszu val_0 oraz w jednym wierszu test
    val0_first_idx = splits.index[val0_mask][0]
    test_first_idx = splits.index[splits["split"] == "test"][0]
    splits.loc[val0_first_idx, "age_approx"] = np.nan
    splits.loc[test_first_idx, "age_approx"] = np.nan

    # Nawet po wcześniejszej globalnej imputacji train_val, flaga age_is_missing pozwala odtworzyć zero-leakage
    tv_imp, _, te_imp, _ = impute_clinical_features(
        splits[splits["split"] == "train_val"],
        test_df=splits[splits["split"] == "test"],
    )
    saved_like_df = pd.concat([tv_imp, te_imp], axis=0).sort_index().reset_index(drop=True)

    tr_0, val_0, te_0, stats_0 = get_fold_splits(saved_like_df, fold_idx=0)

    assert stats_0["age_median"] == 40.0
    assert val_0.loc[val_0["age_is_missing"] == 1, "age_approx"].iloc[0] == 40.0
    assert te_0.loc[te_0["age_is_missing"] == 1, "age_approx"].iloc[0] == 40.0
    assert set(tr_0["lesion_id"]).isdisjoint(set(val_0["lesion_id"])) is True


def test_impute_clinical_features_zero_leakage():
    """
    Sprawdza, że mediana wieku i dominanta płci są wyliczane wyłącznie na zbiorze
    treningowym i stosowane do walidacyjnego/testowego (zero leakage) wraz z flagą age_is_missing.
    """
    train_df = pd.DataFrame({
        "age_approx": [30.0, 40.0, 50.0, np.nan],
        "sex": ["female", "female", "male", np.nan],
    })
    val_df = pd.DataFrame({
        "age_approx": [90.0, np.nan],
        "sex": ["male", np.nan],
    })
    test_df = pd.DataFrame({
        "age_approx": [85.0, np.nan],
        "sex": ["male", np.nan],
    })

    tr_imp, val_imp, te_imp, stats = impute_clinical_features(train_df, val_df, test_df)

    # Statystyki muszą pochodzić wyłącznie z train_df (mediana=40.0, dominanta='female')
    assert stats["age_median"] == 40.0
    assert stats["sex_mode"] == "female"

    # Brak NaN po imputacji
    assert tr_imp["age_approx"].isna().sum() == 0
    assert val_imp["age_approx"].isna().sum() == 0
    assert te_imp["age_approx"].isna().sum() == 0

    # Val i Test muszą otrzymać wartości z train_df (zero leakage)
    assert val_imp.loc[1, "age_approx"] == 40.0
    assert te_imp.loc[1, "age_approx"] == 40.0
    assert val_imp.loc[1, "sex"] == "female"
    assert te_imp.loc[1, "sex"] == "female"

    # Flagi braków MNAR
    assert tr_imp["age_is_missing"].tolist() == [0, 0, 0, 1]
    assert val_imp["age_is_missing"].tolist() == [0, 1]
    assert te_imp["age_is_missing"].tolist() == [0, 1]
    assert val_imp["sex_is_missing"].tolist() == [0, 1]


def test_compute_and_save_class_weights(tmp_path):
    y_train = ["Benign"] * 90 + ["Malignant"] * 10
    out_json = tmp_path / "class_weights.json"

    payload = compute_and_save_class_weights(
        y_train=y_train,
        output_path=out_json,
        class_to_idx={"Benign": 0, "Malignant": 1},
    )

    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["weights_by_class"]["Malignant"] > loaded["weights_by_class"]["Benign"]
    assert pytest.approx(loaded["weights_by_class"]["Malignant"], rel=1e-5) == 5.0
    assert pytest.approx(loaded["weights_by_class"]["Benign"], rel=1e-5) == 100.0 / 180.0
    assert payload["weights_by_index"]["1"] == loaded["weights_by_class"]["Malignant"]


def test_run_split_pipeline_end_to_end_dod(tmp_path):
    raw_dir = tmp_path / "raw"
    input_dir = raw_dir / "ISIC_2024_Training_Input"
    input_dir.mkdir(parents=True)
    out_dir = tmp_path / "processed"

    df = _make_synthetic_metadata(n_patients=30, samples_per_patient=4)
    df[["isic_id", "patient_id", "age_approx", "sex"]].to_csv(input_dir / "metadata.csv", index=False)
    df[["isic_id", "lesion_id", "iddx_1"]].to_csv(raw_dir / "ISIC_2024_Training_Supplement.csv", index=False)
    df[["isic_id", "malignant"]].to_csv(raw_dir / "ISIC_2024_Training_GroundTruth.csv", index=False)

    splits_path, weights_path = run_split_pipeline(
        raw_dir=raw_dir,
        output_dir=out_dir,
        target_col="iddx_1",
        min_samples=5,
        n_splits=5,
        test_splits=5,
        random_state=42,
    )

    assert Path(splits_path).exists()
    assert Path(weights_path).exists()

    splits_df = pd.read_csv(splits_path)
    assert "fold" in splits_df.columns
    assert "age_is_missing" in splits_df.columns
    assert splits_df["age_approx"].isna().sum() == 0

    train_val = splits_df[splits_df["split"] == "train_val"]
    train_0 = train_val[train_val["fold"] != 0]
    val_0 = train_val[train_val["fold"] == 0]
    assert set(train_0["lesion_id"]).isdisjoint(set(val_0["lesion_id"])) is True

    weights_data = json.loads(Path(weights_path).read_text(encoding="utf-8"))
    assert list(weights_data["class_to_idx"].values()) == sorted(weights_data["class_to_idx"].values())
    assert set(weights_data["weights_per_fold"].keys()) == {f"fold_{i}" for i in range(5)}
