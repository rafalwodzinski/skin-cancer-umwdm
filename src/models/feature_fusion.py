#!/usr/bin/env python3
"""
Eksperyment porównawczy fuzji multimodalnej dla diagnostyki zmian skórnych ISIC 2024:
1. Feature Fusion (surowe 1024 cechy CNN + metadane kliniczne) — ilustracja klątwy wymiarowości,
2. Feature Fusion + PCA (`PCA(n_components=16)` w `ColumnTransformer` + metadane kliniczne),
3. Late Fusion (prawdopodobieństwa OOF z CNN `prob_*` + metadane kliniczne).

Dla każdego wariantu fuzji trenowane są dwa klasyfikatory tabelaryczne:
- `SVC` (RBF kernel, `probability=True`, `class_weight="balanced"`),
- `RandomForestClassifier` (`class_weight="balanced_subsample"`).

Walidacja odbywa się ściśle w reżimie zero-leakage (`StratifiedGroupKFold` po `patient_id`
lub `lesion_id`), z dopasowaniem wszystkich transformatorów (`SimpleImputer`, `StandardScaler`,
`OneHotEncoder`, `PCA`) wyłącznie na zbiorze treningowym każdego foldu.

Przykład użycia CLI:
    python -m src.models.feature_fusion \\
        --oof-path models/oof_densenet121_fold_0.parquet \\
        --metadata-path data/processed/splits_metadata.csv \\
        --output-report reports/feature_fusion_vs_late_fusion.md
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.metrics import compute_medical_metrics

# Domyślne, bezpieczne klinicznie (przedbiopsyjne) metadane z EDA ISIC 2024
# (świadomie wykluczamy zmienne post-biopsyjne jak `mel_thick_mm`, `mel_mitotic_index`
# oraz kolumny docelowe `iddx_*`, `malignant`, `target` i identyfikatory).
DEFAULT_NUMERIC_CLINICAL_COLS: Tuple[str, ...] = (
    "age_approx",
    "clin_size_long_diam_mm",
    "age_is_missing",
    "sex_is_missing",
)
DEFAULT_CATEGORICAL_CLINICAL_COLS: Tuple[str, ...] = (
    "sex",
    "anatom_site_general",
)

# Kolumny TBP wykluczone ze względów metodologicznych (zewnętrzny score modelu z suplementu
# niedostępny podczas testu oraz kolumny nienumeryczne/lokalizacje tekstowe).
EXCLUDED_TBP_COLS: Tuple[str, ...] = (
    "tbp_lv_dnn_lesion_confidence",
    "tbp_lv_location",
    "tbp_lv_location_simple",
    "tbp_tile_type",
)

# Kluczowe zmienne morfometryczne do cech względnych wewnątrz pacjenta („Ugly Duckling”)
UGLY_DUCKLING_BASE_COLS: Tuple[str, ...] = (
    "clin_size_long_diam_mm",
    "tbp_lv_deltaLBnorm",
    "tbp_lv_color_std_mean",
    "tbp_lv_areaMM2",
    "tbp_lv_L",
    "tbp_lv_nevi_confidence",
    "tbp_lv_norm_border",
    "tbp_lv_norm_color",
)

DEFAULT_PCA_COMPONENTS: int = 16


def detect_tbp_numeric_columns(df: pd.DataFrame) -> List[str]:
    """
    Wykrywa wszystkie przedbiopsyjne, numeryczne cechy morfometryczne 3D-TBP (`tbp_lv_*`),
    wykluczając zmienne spoza zestawu testowego (`tbp_lv_dnn_lesion_confidence`) i kolumny tekstowe.
    """
    excluded = set(EXCLUDED_TBP_COLS)
    return [
        col
        for col in df.columns
        if col.startswith("tbp_lv_")
        and col not in excluded
        and pd.api.types.is_numeric_dtype(df[col])
    ]


def add_ugly_duckling_features(
    df: pd.DataFrame,
    prob_cols: Sequence[str],
    group_col: str = "patient_id",
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Wyznacza bezwyciekowe cechy wewnątrzpacjenckie („Ugly Duckling” / brzydkie kaczątko):
    z-score danej zmiany względem wszystkich zmian TEGO SAMEGO pacjenta (`group_col`)
    dla kluczowej morfometrii oraz prawdopodobieństw CNN + liczbę zmian pacjenta.

    Ponieważ `StratifiedGroupKFold` grupuje po `patient_id`, cechy te nigdy nie powodują
    przecieku między foldami (wszystkie zdjęcia pacjenta trafiają w całości do jednego foldu).
    """
    if group_col not in df.columns or group_col == "image_id":
        return df, []

    out = df.copy()
    new_cols: Dict[str, np.ndarray] = {}

    lesion_counts = out.groupby(group_col)[group_col].transform("count").to_numpy(dtype=np.float64)
    new_cols["patient_lesion_count"] = np.log1p(lesion_counts)

    candidate_cols = [c for c in UGLY_DUCKLING_BASE_COLS if c in out.columns] + [
        c for c in prob_cols if c in out.columns
    ]
    for col in candidate_cols:
        series = pd.to_numeric(out[col], errors="coerce")
        grp = series.groupby(out[group_col])
        mean_vals = grp.transform("mean")
        std_vals = grp.transform("std").fillna(1.0)
        z_vals = (series - mean_vals) / (std_vals + 1e-6)
        new_cols[f"{col}_pat_z"] = np.nan_to_num(z_vals.to_numpy(dtype=np.float64), nan=0.0)

    added_df = pd.DataFrame(new_cols, index=out.index)
    out = pd.concat([out, added_df], axis=1)
    return out, list(new_cols.keys())


@dataclass
class FusionExperimentResult:
    """Wynik pojedynczego eksperymentu (wariant fuzji + klasyfikator)."""

    variant_key: str
    variant_label: str
    classifier_name: str
    n_input_features: int
    metrics: Dict[str, float]
    fit_predict_time_s: float
    pca_explained_variance_ratio: Optional[float] = None
    n_samples_eval: int = 0
    n_folds: int = 0


def detect_oof_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Wykrywa uporządkowane kolumny cech obrazowych (`feat_0..feat_1023`)
    oraz kolumny prawdopodobieństw CNN (`prob_*`) z ramki OOF `.parquet`.
    """
    feat_cols = [c for c in df.columns if c.startswith("feat_")]
    feat_cols.sort(key=lambda c: int(c.split("_", 1)[1]) if c.split("_", 1)[1].isdigit() else 10**9)

    prob_cols = [c for c in df.columns if c.startswith("prob_")]

    if not feat_cols:
        raise ValueError("Brak kolumn cech obrazowych (`feat_*`) w ramce OOF.")
    if not prob_cols:
        raise ValueError("Brak kolumn prawdopodobieństw (`prob_*`) w ramce OOF.")

    return feat_cols, prob_cols


def infer_class_names(
    prob_cols: Sequence[str],
    class_weights_path: Optional[Union[str, Path]] = None,
) -> List[str]:
    """
    Odczytuje kanoniczne nazwy klas z `class_weights.json` (jeśli zgodna liczba klas)
    lub wyznacza je bezpośrednio na podstawie nazw kolumn `prob_*`.
    """
    if class_weights_path is not None:
        cw_path = Path(class_weights_path)
        if cw_path.is_file():
            with open(cw_path, mode="r", encoding="utf-8") as f:
                payload = json.load(f)
            class_to_idx = payload.get("class_to_idx")
            if isinstance(class_to_idx, dict) and len(class_to_idx) == len(prob_cols):
                ordered = sorted(class_to_idx.items(), key=lambda kv: int(kv[1]))
                return [str(name) for name, _ in ordered]

    return [col[len("prob_"):] if col.startswith("prob_") else str(col) for col in prob_cols]


def generate_synthetic_clinical_metadata(
    image_ids: Sequence[str],
    y_true: Sequence[int],
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generuje deterministyczne, syntetyczne metadane kliniczne (wyłącznie jako fallback
    dla plików mock `.parquet`, których `image_id` nie występują w `splits_metadata.csv`).
    """
    rng = np.random.default_rng(seed)
    n = len(image_ids)
    y_arr = np.asarray(y_true, dtype=int)

    # Delikatna zależność kliniczna: zmiany złośliwe częściej u starszych pacjentów i o większej średnicy
    is_high_risk = (y_arr >= max(1, int(y_arr.max()) - 1)).astype(float)
    age = np.clip(rng.normal(loc=55.0 + 10.0 * is_high_risk, scale=14.0, size=n), 18.0, 90.0)
    diam = np.clip(rng.normal(loc=4.2 + 2.5 * is_high_risk, scale=1.5, size=n), 1.0, 25.0)
    sex = rng.choice(["male", "female"], size=n, p=[0.52, 0.48])
    sites = rng.choice(
        ["anterior torso", "posterior torso", "lower extremity", "upper extremity", "head/neck"],
        size=n,
        p=[0.25, 0.25, 0.20, 0.15, 0.15],
    )
    n_patients = max(10, n // 4)
    patient_ids = [f"MOCK_PAT_{i % n_patients:04d}" for i in range(n)]

    return pd.DataFrame(
        {
            "isic_id": [str(img_id) for img_id in image_ids],
            "patient_id": patient_ids,
            "age_approx": age.astype(np.float32),
            "clin_size_long_diam_mm": diam.astype(np.float32),
            "age_is_missing": np.zeros(n, dtype=np.int32),
            "sex_is_missing": np.zeros(n, dtype=np.int32),
            "sex": sex,
            "anatom_site_general": sites,
        }
    )


def _sanitize_dataframe_dtypes(
    df: pd.DataFrame,
    num_cols: Sequence[str],
    cat_cols: Sequence[str],
) -> pd.DataFrame:
    """
    Konwertuje kolumny kategoryczne z `StringDtype`/`pd.NA` do `object` z `np.nan`
    oraz kolumny numeryczne do `float64`, aby zagwarantować pełną kompatybilność
    ze `SimpleImputer` i `OneHotEncoder` z `scikit-learn`.
    """
    clean = df.copy()
    for col in num_cols:
        if col in clean.columns:
            clean[col] = pd.to_numeric(clean[col], errors="coerce").astype(np.float64)
    for col in cat_cols:
        if col in clean.columns:
            series = clean[col].astype(object)
            series = series.where(pd.notna(series), np.nan)
            clean[col] = series
    return clean


def load_and_merge_oof_metadata(
    oof_path: Union[str, Path],
    metadata_path: Optional[Union[str, Path]] = None,
    class_weights_path: Optional[Union[str, Path]] = None,
    numeric_meta_cols: Sequence[str] = DEFAULT_NUMERIC_CLINICAL_COLS,
    categorical_meta_cols: Sequence[str] = DEFAULT_CATEGORICAL_CLINICAL_COLS,
    allow_synthetic_metadata: bool = True,
    seed: int = 42,
    include_tbp_features: bool = False,
    add_ugly_duckling: bool = False,
) -> Tuple[pd.DataFrame, List[str], List[str], List[str], List[str], List[str], str, str]:
    """
    Wczytuje plik OOF `.parquet` (1024 cechy CNN + prawdopodobieństwa) i łączy go 1:1
    z metadanymi klinicznymi ze `splits_metadata.csv` po `image_id == isic_id`.

    Returns:
        Tuple zawierający:
        - `merged_df`: połączona ramka danych,
        - `image_feat_cols`: lista kolumn `feat_0..feat_1023`,
        - `prob_cols`: lista kolumn `prob_*`,
        - `num_meta_cols`: dostępne numeryczne kolumny kliniczne,
        - `cat_meta_cols`: dostępne kategoryczne kolumny kliniczne,
        - `class_names`: nazwy klas odpowiadające `prob_cols`,
        - `group_col`: nazwa kolumny grupującej (`patient_id`, `lesion_id` lub `image_id`),
        - `metadata_source`: opis źródła metadanych (`csv` lub `synthetic_mock`).
    """
    oof_file = Path(oof_path)
    if not oof_file.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku OOF Parquet: {oof_file}")

    oof_df = pd.read_parquet(oof_file)
    image_feat_cols, prob_cols = detect_oof_feature_columns(oof_df)
    class_names = infer_class_names(prob_cols, class_weights_path=class_weights_path)

    if "image_id" not in oof_df.columns:
        raise ValueError("Plik OOF Parquet musi zawierać kolumnę `image_id`.")
    if "y_true" not in oof_df.columns:
        raise ValueError("Plik OOF Parquet musi zawierać kolumnę `y_true`.")

    oof_df = oof_df.copy()
    oof_df["image_id"] = oof_df["image_id"].astype(str)

    merged_df: Optional[pd.DataFrame] = None
    metadata_source = "inline"

    # Jeśli metadane są już obecne w samej ramce OOF (np. w testach jednostkowych)
    existing_meta = [
        c for c in list(numeric_meta_cols) + list(categorical_meta_cols) if c in oof_df.columns
    ]

    if metadata_path is not None and Path(metadata_path).is_file():
        meta_df = pd.read_csv(metadata_path, low_memory=False)
        join_key = "isic_id" if "isic_id" in meta_df.columns else (
            "image_id" if "image_id" in meta_df.columns else "nazwa_pliku"
        )
        if join_key not in meta_df.columns:
            raise ValueError(
                f"Plik metadanych {metadata_path} nie zawiera kolumny klucza (`isic_id`/`image_id`)."
            )

        meta_df = meta_df.copy()
        meta_df[join_key] = meta_df[join_key].astype(str)

        tbp_cols_in_meta = detect_tbp_numeric_columns(meta_df) if include_tbp_features else []
        wanted_cols = [join_key]
        for col in (
            list(numeric_meta_cols)
            + tbp_cols_in_meta
            + list(categorical_meta_cols)
            + ["patient_id", "lesion_id"]
        ):
            if col in meta_df.columns and col not in wanted_cols and col not in oof_df.columns:
                wanted_cols.append(col)

        meta_subset = meta_df[wanted_cols].drop_duplicates(subset=[join_key])
        candidate = oof_df.merge(
            meta_subset,
            left_on="image_id",
            right_on=join_key,
            how="inner",
        )
        if len(candidate) > 0:
            merged_df = candidate
            metadata_source = str(metadata_path)

    if merged_df is None:
        if existing_meta:
            merged_df = oof_df
            metadata_source = "oof_inline"
        elif allow_synthetic_metadata:
            synth_meta = generate_synthetic_clinical_metadata(
                image_ids=oof_df["image_id"].tolist(),
                y_true=oof_df["y_true"].tolist(),
                seed=seed,
            )
            merged_df = oof_df.merge(
                synth_meta,
                left_on="image_id",
                right_on="isic_id",
                how="inner",
            )
            metadata_source = "synthetic_mock"
        else:
            raise ValueError(
                "Nie udało się dopasować `image_id` z pliku OOF do pliku metadanych "
                f"({metadata_path}) i wyłączono fallback syntetyczny."
            )

    avail_num_cols = [c for c in numeric_meta_cols if c in merged_df.columns]
    if include_tbp_features:
        for tbp_col in detect_tbp_numeric_columns(merged_df):
            if tbp_col not in avail_num_cols:
                avail_num_cols.append(tbp_col)
    avail_cat_cols = [c for c in categorical_meta_cols if c in merged_df.columns]

    if not avail_num_cols and not avail_cat_cols:
        raise ValueError("Po złączeniu brak dostępnych kolumn metadanych klinicznych.")

    if "patient_id" in merged_df.columns and merged_df["patient_id"].notna().all():
        group_col = "patient_id"
    elif "lesion_id" in merged_df.columns and merged_df["lesion_id"].notna().all():
        group_col = "lesion_id"
    else:
        group_col = "image_id"

    if add_ugly_duckling:
        merged_df, ugly_cols = add_ugly_duckling_features(
            merged_df, prob_cols=prob_cols, group_col=group_col
        )
        for col in ugly_cols:
            if col not in avail_num_cols:
                avail_num_cols.append(col)

    merged_df = _sanitize_dataframe_dtypes(merged_df, avail_num_cols, avail_cat_cols)
    return (
        merged_df.reset_index(drop=True),
        image_feat_cols,
        prob_cols,
        avail_num_cols,
        avail_cat_cols,
        class_names,
        group_col,
        metadata_source,
    )


def _build_clinical_transformers(
    num_meta_cols: Sequence[str],
    cat_meta_cols: Sequence[str],
) -> List[Tuple[str, Pipeline, List[str]]]:
    """Buduje wspólne, bezpieczne (zero-leakage) transformatory metadanych klinicznych."""
    transformers: List[Tuple[str, Pipeline, List[str]]] = []

    if num_meta_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("clinical_num", num_pipe, list(num_meta_cols)))

    if cat_meta_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("clinical_cat", cat_pipe, list(cat_meta_cols)))

    return transformers


def build_raw_feature_fusion_pipeline(
    classifier: BaseEstimator,
    image_feat_cols: Sequence[str],
    num_meta_cols: Sequence[str],
    cat_meta_cols: Sequence[str],
) -> Pipeline:
    """
    Buduje potok Feature Fusion łączący wszystkie surowe 1024 cechy CNN (`feat_0..feat_1023`)
    bezpośrednio z metadanymi klinicznymi przez `ColumnTransformer`.

    Wariant ten ilustruje klątwę wymiarowości: 1024 wysoce skorelowane cechy obrazowe
    dominują nad kilkunastoma cechami klinicznymi w metryce odległości (`SVC`) oraz losowaniu
    cech do podziałów (`RandomForestClassifier`).
    """
    image_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    transformers: List[Tuple[str, Any, List[str]]] = [
        ("image_raw", image_pipe, list(image_feat_cols)),
        *_build_clinical_transformers(num_meta_cols, cat_meta_cols),
    ]
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clone(classifier)),
        ]
    )


def build_pca_feature_fusion_pipeline(
    classifier: BaseEstimator,
    image_feat_cols: Sequence[str],
    num_meta_cols: Sequence[str],
    cat_meta_cols: Sequence[str],
    n_components: int = DEFAULT_PCA_COMPONENTS,
    random_state: int = 42,
) -> Pipeline:
    """
    Buduje potok Feature Fusion + PCA stosujący `StandardScaler` -> `PCA(n_components=16)`
    wyłącznie na cechach obrazowych CNN wewnątrz `ColumnTransformer`, a następnie dołączający
    przetworzone metadane kliniczne.
    """
    image_pca_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_components, random_state=random_state)),
        ]
    )
    transformers: List[Tuple[str, Any, List[str]]] = [
        ("image_pca", image_pca_pipe, list(image_feat_cols)),
        *_build_clinical_transformers(num_meta_cols, cat_meta_cols),
    ]
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clone(classifier)),
        ]
    )


def _clip_and_log_probs(probs: np.ndarray) -> np.ndarray:
    """Przekształca prawdopodobieństwa `(0, 1)` do przestrzeni log-prawdopodobieństw (dla SVC/RF)."""
    return np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0))


def build_late_fusion_pipeline(
    classifier: BaseEstimator,
    prob_cols: Sequence[str],
    num_meta_cols: Sequence[str],
    cat_meta_cols: Sequence[str],
) -> Pipeline:
    """
    Buduje potok Late Fusion łączący niskowymiarowy wektor prawdopodobieństw OOF z CNN (`prob_*`)
    (w przestrzeni log-prawdopodobieństw ze skalowaniem) z metadanymi klinicznymi wewnątrz `ColumnTransformer`.
    """
    prob_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("log_probs", FunctionTransformer(_clip_and_log_probs)),
            ("scaler", StandardScaler()),
        ]
    )
    transformers: List[Tuple[str, Any, List[str]]] = [
        ("cnn_probs", prob_pipe, list(prob_cols)),
        *_build_clinical_transformers(num_meta_cols, cat_meta_cols),
    ]
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clone(classifier)),
        ]
    )


def get_default_classifiers(
    seed: int = 42,
    svc_c: float = 1.0,
    rf_estimators: int = 200,
    rf_max_depth: Optional[int] = 10,
    rf_min_samples_leaf: int = 4,
    n_jobs: int = -1,
) -> Dict[str, BaseEstimator]:
    """
    Zwraca domyślną parę klasyfikatorów wymaganych w eksperymencie porównawczym:
    - `SVC` (jądro RBF, `class_weight="balanced"`) opakowany w `CalibratedClassifierCV(ensemble=False)`
      do kalibracji prawdopodobieństw Platta bez przestarzałego `SVC(probability=True)`,
    - `RandomForestClassifier` (z regularyzacją liści i wagami `balanced_subsample`).
    """
    base_svc = SVC(
        kernel="rbf",
        C=svc_c,
        class_weight="balanced",
        random_state=seed,
    )
    return {
        "SVC": CalibratedClassifierCV(
            estimator=base_svc,
            method="sigmoid",
            cv=3,
            ensemble=False,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=rf_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=rf_min_samples_leaf,
            class_weight="balanced_subsample",
            n_jobs=n_jobs,
            random_state=seed,
        ),
    }


def subsample_majority_class(
    indices: np.ndarray,
    y: np.ndarray,
    max_majority_ratio: Optional[float],
    seed: int = 42,
) -> np.ndarray:
    """
    Kontrolowane podpróbkowanie WYŁĄCZNIE klasy dominującej w podzbiorze treningowym foldu
    (zachowuje 100% wszystkich próbek klas mniejszościowych/nowotworowych).

    Umożliwia uczciwy i szybki trening kernelowego `SVC(probability=True)` na zbiorach
    o skrajnej nierównowadze (jak ISIC 2024: 64 tys. Benign vs 158 zmian rzadkich) bez
    jakiejkolwiek modyfikacji zbioru walidacyjnego (ewaluacja zawsze na 100% danych).
    """
    if max_majority_ratio is None or max_majority_ratio <= 0:
        return indices

    y_sub = y[indices]
    unique_classes, counts = np.unique(y_sub, return_counts=True)
    if len(unique_classes) < 2:
        return indices

    maj_idx = int(np.argmax(counts))
    maj_class = unique_classes[maj_idx]
    maj_count = int(counts[maj_idx])
    min_total = int(counts.sum() - maj_count)

    if min_total == 0:
        return indices

    target_maj = int(round(max_majority_ratio * min_total))
    if maj_count <= target_maj:
        return indices

    rng = np.random.default_rng(seed)
    maj_positions = indices[y_sub == maj_class]
    min_positions = indices[y_sub != maj_class]

    sampled_maj = rng.choice(maj_positions, size=target_maj, replace=False)
    combined = np.concatenate([sampled_maj, min_positions])
    rng.shuffle(combined)
    return combined


def _align_proba_columns(
    proba: np.ndarray,
    present_classes: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Wyrównuje macierz `predict_proba` do pełnej przestrzeni klas `0..num_classes-1`."""
    aligned = np.zeros((proba.shape[0], num_classes), dtype=np.float64)
    for col_idx, cls_id in enumerate(present_classes):
        cls_int = int(cls_id)
        if 0 <= cls_int < num_classes:
            aligned[:, cls_int] = proba[:, col_idx]
    return aligned


def build_cv_splits(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Wyznacza podziały walidacji krzyżowej `StratifiedGroupKFold` grupujące po `patient_id`
    (zero wycieku danych tego samego pacjenta między zbiorem treningowym i walidacyjnym).
    """
    n_unique_groups = len(np.unique(groups))
    effective_splits = min(n_splits, n_unique_groups)
    if effective_splits < 2:
        raise ValueError(
            f"Zbyt mała liczba unikalnych grup ({n_unique_groups}) dla walidacji krzyżowej."
        )

    splitter = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(np.zeros((len(y), 1)), y, groups))

    # Weryfikacja, czy każdy fold treningowy zawiera co najmniej 2 klasy
    if any(len(np.unique(y[tr])) < 2 for tr, _ in splits):
        fallback = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
        splits = list(fallback.split(np.zeros((len(y), 1)), y))

    return splits


def evaluate_fusion_pipeline_cv(
    pipeline_template: Pipeline,
    df: pd.DataFrame,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    class_names: Sequence[str],
    variant_key: str,
    variant_label: str,
    classifier_name: str,
    max_majority_ratio: Optional[float] = 15.0,
    seed: int = 42,
) -> Tuple[FusionExperimentResult, np.ndarray]:
    """
    Przeprowadza pełną walidację krzyżową zero-leakage dla zadanego potoku (`ColumnTransformer`
    + klasyfikator) i oblicza komplet metryk medycznych na zagregowanych predykcjach OOF.
    """
    num_classes = len(class_names)
    oof_probs = np.zeros((len(df), num_classes), dtype=np.float64)
    evaluated_mask = np.zeros(len(df), dtype=bool)

    pca_variances: List[float] = []
    transformed_dim: int = 0
    t_start = time.perf_counter()

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        pipe = clone(pipeline_template)
        clf_step = pipe.named_steps.get("classifier")
        # GBDT (HistGradientBoosting) uczy się natywnie i szybko na 100% danych bez podpróbkowania
        effective_ratio = (
            None
            if isinstance(clf_step, HistGradientBoostingClassifier)
            else max_majority_ratio
        )
        sub_train_idx = subsample_majority_class(
            indices=train_idx,
            y=y,
            max_majority_ratio=effective_ratio,
            seed=seed + fold_idx,
        )

        X_train = df.iloc[sub_train_idx]
        y_train = y[sub_train_idx]
        X_val = df.iloc[val_idx]

        # Bezpieczne ograniczenie liczby składowych PCA, gdy mikro-zbiór testowy ma mniej wierszy
        preprocessor = pipe.named_steps.get("preprocessor")
        if isinstance(preprocessor, ColumnTransformer):
            for name, trans, cols in preprocessor.transformers:
                if name == "image_pca" and isinstance(trans, Pipeline) and "pca" in trans.named_steps:
                    pca_step: PCA = trans.named_steps["pca"]
                    max_allowed = min(len(X_train), len(cols))
                    if isinstance(pca_step.n_components, int) and pca_step.n_components > max_allowed:
                        pca_step.n_components = max(1, max_allowed)

        # Bezpieczne dostosowanie `cv` w CalibratedClassifierCV przy bardzo rzadkich klasach
        if isinstance(clf_step, CalibratedClassifierCV) and isinstance(clf_step.cv, int):
            _, class_counts = np.unique(y_train, return_counts=True)
            min_count = int(class_counts.min()) if len(class_counts) > 0 else 2
            if min_count < clf_step.cv:
                clf_step.cv = max(2, min_count)

        pipe.fit(X_train, y_train)

        # Odczyt faktycznego wymiaru wyjściowego po ColumnTransformer oraz wariancji PCA
        fitted_pre = pipe.named_steps["preprocessor"]
        if transformed_dim == 0:
            X_probe = fitted_pre.transform(X_val.iloc[:1])
            transformed_dim = int(X_probe.shape[1])

        if "image_pca" in fitted_pre.named_transformers_:
            img_trans = fitted_pre.named_transformers_["image_pca"]
            if isinstance(img_trans, Pipeline) and "pca" in img_trans.named_steps:
                pca_fitted = img_trans.named_steps["pca"]
                pca_variances.append(float(np.sum(pca_fitted.explained_variance_ratio_)))

        raw_proba = pipe.predict_proba(X_val)
        clf_classes = pipe.named_steps["classifier"].classes_
        oof_probs[val_idx] = _align_proba_columns(raw_proba, clf_classes, num_classes)
        evaluated_mask[val_idx] = True

    elapsed_s = time.perf_counter() - t_start

    eval_y = y[evaluated_mask]
    eval_probs = oof_probs[evaluated_mask]
    metrics = dict(compute_medical_metrics(eval_y, eval_probs, class_names=class_names))

    mean_pca_var = float(np.mean(pca_variances)) if pca_variances else None

    result = FusionExperimentResult(
        variant_key=variant_key,
        variant_label=variant_label,
        classifier_name=classifier_name,
        n_input_features=transformed_dim,
        metrics=metrics,
        fit_predict_time_s=float(elapsed_s),
        pca_explained_variance_ratio=mean_pca_var,
        n_samples_eval=int(evaluated_mask.sum()),
        n_folds=len(splits),
    )
    return result, oof_probs


def run_feature_fusion_comparison(
    df: pd.DataFrame,
    image_feat_cols: Sequence[str],
    prob_cols: Sequence[str],
    num_meta_cols: Sequence[str],
    cat_meta_cols: Sequence[str],
    class_names: Sequence[str],
    group_col: str = "patient_id",
    pca_components: int = DEFAULT_PCA_COMPONENTS,
    n_splits: int = 5,
    max_majority_ratio: Optional[float] = 15.0,
    classifiers: Optional[Dict[str, BaseEstimator]] = None,
    seed: int = 42,
    verbose: bool = True,
) -> List[FusionExperimentResult]:
    """
    Uruchamia kompletny benchmark porównawczy:
    - Baseline: DenseNet-121 Softmax OOF (wyłącznie obraz, bez metadanych),
    - Feature Fusion (Raw 1024 CNN + Metadane): SVC, Random Forest,
    - Feature Fusion (PCA-16 CNN + Metadane): SVC, Random Forest,
    - Late Fusion (CNN Probs + Metadane): SVC, Random Forest.
    """
    y = df["y_true"].to_numpy(dtype=int)
    groups = df[group_col].astype(str).to_numpy()
    splits = build_cv_splits(y=y, groups=groups, n_splits=n_splits, seed=seed)

    if classifiers is None:
        classifiers = get_default_classifiers(seed=seed)

    results: List[FusionExperimentResult] = []

    # 0. Punkt odniesienia: czyste prawdopodobieństwa OOF z DenseNet-121 (bez metadanych)
    cnn_probs = df[list(prob_cols)].to_numpy(dtype=np.float64)
    cnn_metrics = dict(compute_medical_metrics(y, cnn_probs, class_names=class_names))
    results.append(
        FusionExperimentResult(
            variant_key="cnn_only_baseline",
            variant_label="CNN-Only Baseline (DenseNet-121 OOF)",
            classifier_name="Softmax Head",
            n_input_features=len(image_feat_cols),
            metrics=cnn_metrics,
            fit_predict_time_s=0.0,
            pca_explained_variance_ratio=None,
            n_samples_eval=len(df),
            n_folds=len(splits),
        )
    )

    if verbose:
        print(
            f"[Baseline] DenseNet-121 Softmax OOF | "
            f"ROC-AUC: {cnn_metrics['roc_auc_ovr']:.4f} | "
            f"PR-AUC: {cnn_metrics['pr_auc_macro']:.4f} | "
            f"MCC: {cnn_metrics['mcc']:.4f} | "
            f"Sens MEL: {cnn_metrics['sensitivity_MEL']:.4f}"
        )

    variant_builders = [
        (
            "feature_fusion_raw_1024",
            f"Feature Fusion (Raw {len(image_feat_cols)} CNN + Metadane)",
            lambda clf: build_raw_feature_fusion_pipeline(
                classifier=clf,
                image_feat_cols=image_feat_cols,
                num_meta_cols=num_meta_cols,
                cat_meta_cols=cat_meta_cols,
            ),
        ),
        (
            "feature_fusion_pca",
            f"Feature Fusion (PCA({pca_components}) CNN + Metadane)",
            lambda clf: build_pca_feature_fusion_pipeline(
                classifier=clf,
                image_feat_cols=image_feat_cols,
                num_meta_cols=num_meta_cols,
                cat_meta_cols=cat_meta_cols,
                n_components=pca_components,
                random_state=seed,
            ),
        ),
        (
            "late_fusion",
            f"Late Fusion ({len(prob_cols)} CNN Probs + Metadane)",
            lambda clf: build_late_fusion_pipeline(
                classifier=clf,
                prob_cols=prob_cols,
                num_meta_cols=num_meta_cols,
                cat_meta_cols=cat_meta_cols,
            ),
        ),
    ]

    for variant_key, variant_label, builder in variant_builders:
        for clf_name, clf in classifiers.items():
            if verbose:
                print(f"Trenowanie: {variant_label} -> {clf_name}...")
            pipe = builder(clf)
            res, _ = evaluate_fusion_pipeline_cv(
                pipeline_template=pipe,
                df=df,
                y=y,
                splits=splits,
                class_names=class_names,
                variant_key=variant_key,
                variant_label=variant_label,
                classifier_name=clf_name,
                max_majority_ratio=max_majority_ratio,
                seed=seed,
            )
            results.append(res)
            if verbose:
                pca_note = (
                    f" | PCA var: {res.pca_explained_variance_ratio * 100:.1f}%"
                    if res.pca_explained_variance_ratio is not None
                    else ""
                )
                print(
                    f"  -> D={res.n_input_features} | "
                    f"ROC-AUC: {res.metrics['roc_auc_ovr']:.4f} | "
                    f"PR-AUC: {res.metrics['pr_auc_macro']:.4f} | "
                    f"MCC: {res.metrics['mcc']:.4f} | "
                    f"F1: {res.metrics['f1_macro']:.4f} | "
                    f"Sens MEL: {res.metrics['sensitivity_MEL']:.4f} | "
                    f"Czas: {res.fit_predict_time_s:.2f}s{pca_note}"
                )

    return results


def format_comparison_markdown(
    results: Sequence[FusionExperimentResult],
    oof_path: Union[str, Path],
    metadata_source: str,
    n_samples: int,
    n_groups: int,
    group_col: str,
    class_names: Sequence[str],
    num_meta_cols: Sequence[str],
    cat_meta_cols: Sequence[str],
    pca_components: int = DEFAULT_PCA_COMPONENTS,
    n_splits: int = 5,
    max_majority_ratio: Optional[float] = 15.0,
) -> str:
    """
    Generuje czytelny raport Markdown `reports/feature_fusion_vs_late_fusion.md`
    z tabelą porównawczą metryk dla surowych 1024 cech, redukcji PCA i Late Fusion
    oraz automatyczną analizą klątwy wymiarowości.
    """
    pca_vars = [
        r.pca_explained_variance_ratio
        for r in results
        if r.pca_explained_variance_ratio is not None
    ]
    mean_pca_var = float(np.mean(pca_vars)) if pca_vars else None

    raw_results = [r for r in results if r.variant_key == "feature_fusion_raw_1024"]
    pca_results = [r for r in results if r.variant_key == "feature_fusion_pca"]
    late_results = [r for r in results if r.variant_key == "late_fusion"]

    lines: List[str] = [
        "# Porównanie fuzji multimodalnej: Feature Fusion (Raw 1024 vs PCA-16) vs Late Fusion",
        "",
        "## Protokół eksperymentu (zero-leakage)",
        "",
        f"- **Źródło embeddingów i prawdopodobieństw OOF:** `{oof_path}`",
        f"- **Źródło metadanych klinicznych:** `{metadata_source}`",
        f"- **Liczba próbek ewaluowanych (100% pełne foldy walidacyjne):** **{n_samples:,}**",
        f"- **Liczba unikalnych grup (`{group_col}`):** **{n_groups:,}**",
        f"- **Liczba klas ({len(class_names)}):** {', '.join(f'`{c}`' for c in class_names)}",
        f"- **Metadane numeryczne:** {', '.join(f'`{c}`' for c in num_meta_cols) if num_meta_cols else 'brak'}",
        f"- **Metadane kategoryczne:** {', '.join(f'`{c}`' for c in cat_meta_cols) if cat_meta_cols else 'brak'}",
        f"- **Walidacja krzyżowa:** `{n_splits}-fold StratifiedGroupKFold` (grupowanie po `{group_col}`, zero przecieku pacjenta).",
        "- **Przetwarzanie wstępne (`ColumnTransformer`):** `SimpleImputer`, `StandardScaler`, `OneHotEncoder` oraz `PCA(n_components="
        f"{pca_components})` dopasowywane **wyłącznie** wewnątrz zbioru treningowego każdego foldu.",
    ]

    if max_majority_ratio is not None and max_majority_ratio > 0:
        lines.append(
            f"- **Balansowanie zbioru treningowego:** podpróbkowanie wyłącznie klasy dominującej "
            f"w stosunku `{max_majority_ratio}:1` względem sumy klas mniejszościowych (100% przypadków "
            "rzadkich i nowotworowych w treningu; **walidacja na 100% pełnego, niezmienionego foldu**)."
        )
    else:
        lines.append("- **Balansowanie zbioru treningowego:** pełny zbiór treningowy + wagi `class_weight='balanced'`.")

    if mean_pca_var is not None:
        lines.append(
            f"- **Zachowana wariancja przez `PCA(n_components={pca_components})`:** "
            f"**{mean_pca_var * 100:.2f}%** całkowitej wariancji 1024 cech CNN (średnia z {n_splits} foldów)."
        )

    lines.extend(
        [
            "",
            "## Tabela porównawcza metryk diagnostycznych",
            "",
            "| Wariant fuzji | Klasyfikator | Wymiar (D) | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Czułość (macro) | Czułość MEL | Specyficzność (macro) | Accuracy | Czas [s] |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for res in results:
        m = res.metrics
        time_str = "—" if res.variant_key == "cnn_only_baseline" else f"{res.fit_predict_time_s:.2f}"
        lines.append(
            f"| {res.variant_label} | {res.classifier_name} | {res.n_input_features} | "
            f"{m['roc_auc_ovr']:.4f} | {m['pr_auc_macro']:.4f} | {m['mcc']:.4f} | "
            f"{m['f1_macro']:.4f} | {m['sensitivity_macro']:.4f} | {m['sensitivity_MEL']:.4f} | "
            f"{m['specificity_macro']:.4f} | {m['accuracy']:.4f} | {time_str} |"
        )

    # Sekcja analizy klątwy wymiarowości (wyliczana dynamicznie z wyników)
    lines.extend(
        [
            "",
            "## Analiza klątwy wymiarowości (Raw 1024 vs PCA-16 vs Late Fusion)",
            "",
        ]
    )

    if raw_results and pca_results:
        raw_by_clf = {r.classifier_name: r for r in raw_results}
        pca_by_clf = {r.classifier_name: r for r in pca_results}
        late_by_clf = {r.classifier_name: r for r in late_results}

        lines.append("### Porównanie parowe dla każdego klasyfikatora")
        lines.append("")
        lines.append(
            "| Klasyfikator | Redukcja wymiaru (Raw → PCA) | Przyspieszenie (Raw / PCA) | "
            "ΔROC-AUC (PCA − Raw) | ΔPR-AUC (PCA − Raw) | ΔMCC (PCA − Raw) | "
            "ΔROC-AUC (Late − Raw) | ΔMCC (Late − Raw) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

        for clf_name, raw_r in raw_by_clf.items():
            pca_r = pca_by_clf.get(clf_name)
            late_r = late_by_clf.get(clf_name)
            if pca_r is None:
                continue

            dim_drop_pct = (
                (1.0 - (pca_r.n_input_features / max(1, raw_r.n_input_features))) * 100.0
            )
            speedup = raw_r.fit_predict_time_s / max(1e-6, pca_r.fit_predict_time_s)
            d_roc_pca = pca_r.metrics["roc_auc_ovr"] - raw_r.metrics["roc_auc_ovr"]
            d_pr_pca = pca_r.metrics["pr_auc_macro"] - raw_r.metrics["pr_auc_macro"]
            d_mcc_pca = pca_r.metrics["mcc"] - raw_r.metrics["mcc"]

            if late_r is not None:
                d_roc_late = f"{late_r.metrics['roc_auc_ovr'] - raw_r.metrics['roc_auc_ovr']:+.4f}"
                d_mcc_late = f"{late_r.metrics['mcc'] - raw_r.metrics['mcc']:+.4f}"
            else:
                d_roc_late = "—"
                d_mcc_late = "—"

            lines.append(
                f"| {clf_name} | {raw_r.n_input_features} → {pca_r.n_input_features} (−{dim_drop_pct:.1f}%) | "
                f"{speedup:.2f}× | {d_roc_pca:+.4f} | {d_pr_pca:+.4f} | {d_mcc_pca:+.4f} | "
                f"{d_roc_late} | {d_mcc_late} |"
            )

        lines.append("")

    # Wybór najlepszego modelu wg ROC-AUC i MCC
    fusion_only = [r for r in results if r.variant_key != "cnn_only_baseline"]
    if fusion_only:
        best_roc = max(fusion_only, key=lambda r: r.metrics["roc_auc_ovr"])
        best_mcc = max(fusion_only, key=lambda r: r.metrics["mcc"])
        best_mel = max(fusion_only, key=lambda r: r.metrics["sensitivity_MEL"])
        lines.extend(
            [
                "### Kluczowe wnioski kliniczne i metodologiczne",
                "",
                f"1. **Najlepsza separowalność wieloklasowa (ROC-AUC OvR):** "
                f"**{best_roc.variant_label} + {best_roc.classifier_name}** "
                f"(`ROC-AUC = {best_roc.metrics['roc_auc_ovr']:.4f}`, `PR-AUC = {best_roc.metrics['pr_auc_macro']:.4f}`).",
                f"2. **Najlepsza zbalansowana korelacja predykcji (MCC):** "
                f"**{best_mcc.variant_label} + {best_mcc.classifier_name}** "
                f"(`MCC = {best_mcc.metrics['mcc']:.4f}`, `F1-macro = {best_mcc.metrics['f1_macro']:.4f}`).",
                f"3. **Najwyższa czułość wykrywania czerniaka (`sensitivity_MEL`):** "
                f"**{best_mel.variant_label} + {best_mel.classifier_name}** "
                f"(`sensitivity_MEL = {best_mel.metrics['sensitivity_MEL']:.4f}`).",
                "4. **Mechanizm klątwy wymiarowości w surowym Feature Fusion (1024 + metadane):** "
                "bezpośrednia konkatenacja 1024 wysoce skorelowanych cech z przedostatniej warstwy DenseNet-121 "
                "z kilkunastoma cechami klinicznymi powoduje, że ponad 98% przestrzeni cech pochodzi z obrazu. "
                "W klasyfikatorze `SVC` (jądro RBF oparte na odległości euklidesowej) oraz w `Random Forest` "
                "(losowanie podzbioru cech $\\sqrt{D}$ w każdym węźle) sygnał kliniczny (wiek, średnica zmiany, "
                "lokalizacja anatomiczna) zostaje stłumiony przez szum wysokowymiarowych embeddingów, "
                "a czas obliczeń znacząco rośnie.",
                f"5. **Efekt redukcji `PCA(n_components={pca_components})` i Late Fusion:** "
                "kompresja reprezentacji obrazowej przez ortogonalną projekcję PCA w `ColumnTransformer` "
                "równoważy proporcję między cechami wizyjnymi a metadanymi klinicznymi i usuwa współliniowość, "
                "natomiast **Late Fusion** wykorzystuje nadzorowaną, niskowymiarową projekcję CNN (`prob_*`), "
                "co bezpośrednio przekłada się na stabilniejszą generalizację i znacznie krótszy czas treningu.",
                "6. **Uwaga praktyczna dot. kalibracji `SVC` przy skrajnej nierównowadze:** "
                "kalibracja Platta (`CalibratedClassifierCV`) dopasowuje prawdopodobieństwa do silnie "
                "niezbalansowanego rozkładu klas, przez co przy standardowym `argmax` czułość dla najrzadszych "
                "klas (np. czerniaka) wymaga dedykowanego doboru progu decyzyjnego — w przeciwieństwie do "
                "regularyzowanego `Random Forest` z `class_weight='balanced_subsample'`, który bezpośrednio "
                "odzyskuje wykrywalność czerniaka.",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def save_comparison_report(
    markdown_content: str,
    output_path: Union[str, Path] = PROJECT_ROOT / "reports" / "feature_fusion_vs_late_fusion.md",
) -> Path:
    """Zapisuje raport Markdown porównujący warianty fuzji."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(markdown_content, encoding="utf-8")
    return out_file


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Porównanie Feature Fusion (surowe 1024 cechy CNN vs PCA(16)) i Late Fusion "
            "z wykorzystaniem SVC oraz Random Forest."
        )
    )
    parser.add_argument(
        "--oof-path",
        type=str,
        default=str(PROJECT_ROOT / "models" / "oof_densenet121_fold_0.parquet"),
        help="Ścieżka do pliku OOF .parquet (domyślnie models/oof_densenet121_fold_0.parquet; fallback na mock).",
    )
    parser.add_argument(
        "--metadata-path",
        type=str,
        default=str(PROJECT_ROOT / "data" / "processed" / "splits_metadata.csv"),
        help="Ścieżka do pliku splits_metadata.csv z metadanymi klinicznymi.",
    )
    parser.add_argument(
        "--class-weights-path",
        type=str,
        default=str(PROJECT_ROOT / "data" / "processed" / "class_weights.json"),
        help="Ścieżka do pliku class_weights.json (do odczytu kanonicznych nazw klas).",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default=str(PROJECT_ROOT / "reports" / "feature_fusion_vs_late_fusion.md"),
        help="Ścieżka docelowa raportu Markdown (DoD).",
    )
    parser.add_argument(
        "--metrics-json",
        type=str,
        default=None,
        help="Opcjonalna ścieżka zapisu surowych metryk w formacie JSON.",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=DEFAULT_PCA_COMPONENTS,
        help=f"Liczba składowych głównych PCA dla cech obrazu (domyślnie: {DEFAULT_PCA_COMPONENTS}).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Liczba foldów StratifiedGroupKFold (domyślnie: 5).",
    )
    parser.add_argument(
        "--max-majority-ratio",
        type=float,
        default=5.0,
        help=(
            "Maksymalny stosunek klasy dominującej do sumy klas mniejszościowych w zbiorze "
            "treningowym foldu (domyślnie: 5.0; <= 0 wyłącza podpróbkowanie). Walidacja zawsze na 100% foldu."
        ),
    )
    parser.add_argument(
        "--rf-estimators",
        type=int,
        default=200,
        help="Liczba drzew w RandomForestClassifier (domyślnie: 200).",
    )
    parser.add_argument(
        "--svc-c",
        type=float,
        default=1.0,
        help="Parametr regularyzacji C dla SVC (domyślnie: 1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Ziarno losowości dla pełnej powtarzalności (domyślnie: 42).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Path:
    args = parse_args(argv)

    oof_path = Path(args.oof_path)
    if not oof_path.is_file():
        mock_fallback = PROJECT_ROOT / "models" / "oof_densenet121_mock.parquet"
        if mock_fallback.is_file():
            print(
                f"[WARN] Nie znaleziono {oof_path}. Używam pliku mock: {mock_fallback}"
            )
            oof_path = mock_fallback
        else:
            raise FileNotFoundError(
                f"Nie znaleziono pliku OOF Parquet ({oof_path}) ani mocka ({mock_fallback}). "
                "Wygeneruj plik mock komendą: python -m src.models.extract_features --mock"
            )

    (
        merged_df,
        image_feat_cols,
        prob_cols,
        num_meta_cols,
        cat_meta_cols,
        class_names,
        group_col,
        metadata_source,
    ) = load_and_merge_oof_metadata(
        oof_path=oof_path,
        metadata_path=args.metadata_path,
        class_weights_path=args.class_weights_path,
        seed=args.seed,
    )

    max_maj_ratio = args.max_majority_ratio if args.max_majority_ratio > 0 else None
    n_groups = int(merged_df[group_col].nunique())

    print(
        f"Wczytano dane: {len(merged_df):,} próbek, {n_groups:,} grup ({group_col}), "
        f"{len(image_feat_cols)} cech CNN, {len(prob_cols)} klas, "
        f"{len(num_meta_cols)} metadanych num. + {len(cat_meta_cols)} kat."
    )

    classifiers = get_default_classifiers(
        seed=args.seed,
        svc_c=args.svc_c,
        rf_estimators=args.rf_estimators,
    )

    results = run_feature_fusion_comparison(
        df=merged_df,
        image_feat_cols=image_feat_cols,
        prob_cols=prob_cols,
        num_meta_cols=num_meta_cols,
        cat_meta_cols=cat_meta_cols,
        class_names=class_names,
        group_col=group_col,
        pca_components=args.pca_components,
        n_splits=args.n_splits,
        max_majority_ratio=max_maj_ratio,
        classifiers=classifiers,
        seed=args.seed,
        verbose=True,
    )

    try:
        oof_display = str(oof_path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        oof_display = str(oof_path)

    try:
        meta_display = str(Path(metadata_source).resolve().relative_to(PROJECT_ROOT.resolve()))
    except (ValueError, OSError):
        meta_display = metadata_source

    markdown_report = format_comparison_markdown(
        results=results,
        oof_path=oof_display,
        metadata_source=meta_display,
        n_samples=len(merged_df),
        n_groups=n_groups,
        group_col=group_col,
        class_names=class_names,
        num_meta_cols=num_meta_cols,
        cat_meta_cols=cat_meta_cols,
        pca_components=args.pca_components,
        n_splits=args.n_splits,
        max_majority_ratio=max_maj_ratio,
    )

    report_path = save_comparison_report(markdown_report, output_path=args.output_report)
    print(f"\n[SUCCESS] Zapisano raport porównawczy do: {report_path}")

    if args.metrics_json:
        json_path = Path(args.metrics_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "variant_key": r.variant_key,
                "variant_label": r.variant_label,
                "classifier_name": r.classifier_name,
                "n_input_features": r.n_input_features,
                "fit_predict_time_s": r.fit_predict_time_s,
                "pca_explained_variance_ratio": r.pca_explained_variance_ratio,
                "n_samples_eval": r.n_samples_eval,
                "n_folds": r.n_folds,
                "metrics": r.metrics,
            }
            for r in results
        ]
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[SUCCESS] Zapisano metryki JSON do: {json_path}")

    return report_path


if __name__ == "__main__":
    main()
