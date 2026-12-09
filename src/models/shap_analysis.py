#!/usr/bin/env python3
"""SHAP explanations for a fitted Late Fusion meta-classifier."""

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.feature_fusion import (  # noqa: E402
    DEFAULT_CATEGORICAL_CLINICAL_COLS,
    DEFAULT_NUMERIC_CLINICAL_COLS,
    _sanitize_dataframe_dtypes,
    infer_class_names,
    subsample_majority_class,
)

LOGGER = logging.getLogger("shap_analysis")
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "meta_classifier_best.joblib"
DEFAULT_TEST_PATH = PROJECT_ROOT / "models" / "oof_densenet121_fold_0.parquet"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "splits_metadata.csv"
DEFAULT_OPTUNA_PARAMS_PATH = PROJECT_ROOT / "reports" / "optuna_best_params.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "figures" / "xai"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "shap_interpretation.md"
N_BACKGROUND_SAMPLES = 100
SEED = 42


def _transformer_columns(preprocessor: Any, transformer_name: str) -> List[str]:
    for name, _, columns in preprocessor.transformers_:
        if name == transformer_name:
            if isinstance(columns, str):
                return [columns]
            return [str(column) for column in columns]
    return []


def _load_metadata(
    metadata_path: Optional[Path],
    required_features: Sequence[str],
) -> Tuple[Optional[pd.DataFrame], str]:
    if metadata_path is None or not metadata_path.is_file():
        return None, "OOF inline"

    header = pd.read_csv(metadata_path, nrows=0).columns
    join_key = next(
        (column for column in ("isic_id", "image_id", "nazwa_pliku") if column in header),
        None,
    )
    if join_key is None:
        raise ValueError(f"Nie znaleziono klucza obrazu w metadanych: {metadata_path}")

    wanted = set(required_features) | {
        "patient_id",
        "lesion_id",
        "split",
        "fold",
        "target",
    }
    columns = [join_key, *(column for column in header if column in wanted)]
    metadata = pd.read_csv(metadata_path, usecols=columns, low_memory=False)
    metadata[join_key] = metadata[join_key].astype(str)
    if metadata[join_key].duplicated().any():
        metadata = metadata.drop_duplicates(subset=[join_key])
    return metadata, str(metadata_path)


def _load_oof_frame(
    path: Path,
    prob_cols: Sequence[str],
    clinical_cols: Sequence[str],
    metadata: Optional[pd.DataFrame],
) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku OOF: {path}")
    available = set(pq.read_schema(path).names)
    requested = {"image_id", "y_true", "fold", *prob_cols, *clinical_cols}
    if "patient_id" in available:
        requested.add("patient_id")
    frame = pd.read_parquet(path, columns=sorted(requested & available))
    if "image_id" not in frame or "y_true" not in frame:
        raise ValueError(f"{path} musi zawierać image_id i y_true.")
    frame["image_id"] = frame["image_id"].astype(str)

    missing_features = [column for column in clinical_cols if column not in frame]
    if missing_features:
        if metadata is None:
            raise ValueError(
                f"Brak metadanych {missing_features} w {path}; podaj splits_metadata.csv."
            )
        key = next(
            (column for column in ("isic_id", "image_id", "nazwa_pliku") if column in metadata),
            None,
        )
        if key is None:
            raise ValueError("Metadane nie zawierają klucza isic_id/image_id/nazwa_pliku.")
        to_merge = metadata.copy()
        if key != "image_id":
            to_merge = to_merge.rename(columns={key: "image_id"})
        if "fold" in to_merge:
            to_merge = to_merge.rename(columns={"fold": "metadata_fold"})
        if "split" in to_merge:
            to_merge = to_merge.rename(columns={"split": "metadata_split"})
        if "target" in to_merge:
            to_merge = to_merge.rename(columns={"target": "metadata_target"})
        frame = frame.merge(
            to_merge,
            on="image_id",
            how="left",
            validate="one_to_one",
        )
        if frame[missing_features].isna().all(axis=1).any():
            unmatched = int(frame[missing_features].isna().all(axis=1).sum())
            raise ValueError(f"{unmatched} OOF próbek nie ma dopasowanych metadanych klinicznych.")
        if "metadata_split" in frame and not frame["metadata_split"].eq("train_val").all():
            raise ValueError("OOF zawiera rekord spoza puli train_val.")
        if "metadata_fold" in frame and "fold" in frame:
            if not frame["metadata_fold"].eq(frame["fold"]).all():
                raise ValueError("Numer folda w OOF nie zgadza się ze splits_metadata.csv.")
        if "metadata_target" in frame and not frame["metadata_target"].eq(frame["y_true"]).all():
            raise ValueError("Etykiety y_true z OOF nie zgadzają się z target w metadanych.")

    absent = [column for column in [*prob_cols, *clinical_cols] if column not in frame]
    if absent:
        raise ValueError(f"Brak wymaganych kolumn wejściowych w {path}: {absent}")
    num_present = [c for c in DEFAULT_NUMERIC_CLINICAL_COLS if c in frame]
    cat_present = [c for c in DEFAULT_CATEGORICAL_CLINICAL_COLS if c in frame]
    frame = _sanitize_dataframe_dtypes(frame, num_present, cat_present)
    return frame.reset_index(drop=True)


def _discover_train_paths(test_path: Path) -> List[Path]:
    match = re.fullmatch(r"(oof_.+)_fold_(\d+)", test_path.stem)
    if not match:
        return []
    prefix = match.group(1)
    return [
        path
        for path in sorted(test_path.parent.glob(f"{prefix}_fold_*.parquet"))
        if path.resolve() != test_path.resolve()
    ]


def _relative_display_path(path_value: Any) -> str:
    """Zamienia ścieżki wewnątrz repozytorium na ścieżki względne (bez lokalnych katalogów użytkownika)."""
    try:
        return str(Path(path_value).resolve().relative_to(PROJECT_ROOT.resolve()))
    except (TypeError, ValueError, OSError):
        return str(path_value)


def _align_pipeline_input(
    frame: pd.DataFrame,
    expected_columns: Sequence[str],
    required_features: Sequence[str],
) -> pd.DataFrame:
    missing_features = sorted(set(required_features) - set(frame.columns))
    if missing_features:
        raise ValueError(f"Brak cech wymaganych przez model: {missing_features}")
    aligned = {
        column: frame[column]
        if column in frame
        else np.zeros(len(frame), dtype=np.int8)
        for column in expected_columns
    }
    return pd.DataFrame(aligned, index=frame.index)


def _class_index(class_names: Sequence[str], target: str) -> Tuple[int, str, bool]:
    """Return class index, display name, and whether BCC uses a broader proxy."""
    normalized = [str(name).casefold().replace("_", " ") for name in class_names]
    if target == "MEL":
        matches = [
            i
            for i, name in enumerate(normalized)
            if "melanoma" in name or name.strip() == "mel"
        ]
        if not matches:
            raise ValueError(f"Nie znaleziono klasy MEL/Melanoma. Dostępne klasy: {list(class_names)}")
        return matches[0], str(class_names[matches[0]]), False

    exact_matches = [
        i
        for i, name in enumerate(normalized)
        if "basal cell" in name or "bcc" in name.split()
    ]
    if exact_matches:
        return exact_matches[0], str(class_names[exact_matches[0]]), False

    # W taksonomii ISIC 2024 `iddx_2` klasa "Malignant adnexal epithelial proliferations - Follicular"
    # odpowiada w 100% (163/163) rakowi podstawnokomórkowemu (Basal cell carcinoma, BCC),
    # natomiast "Malignant epidermal proliferations" obejmuje wyłącznie raka kolczystokomórkowego (SCC).
    follicular_matches = [
        i
        for i, name in enumerate(normalized)
        if "malignant adnexal epithelial proliferations" in name
        or ("adnexal" in name and "follicular" in name)
    ]
    if follicular_matches:
        idx = follicular_matches[0]
        display_name = f"{class_names[idx]} (BCC w taksonomii ISIC 2024 iddx_2)"
        return idx, display_name, True

    raise ValueError(
        "Nie znaleziono klasy BCC ('Basal cell carcinoma' / 'BCC') ani klasy ISIC 2024 iddx_2 "
        "'Malignant adnexal epithelial proliferations - Follicular'. "
        f"Dostępne klasy: {list(class_names)}"
    )


def _normalize_shap_values(
    values: Any,
    n_samples: int,
    n_features: int,
    n_classes: int,
) -> np.ndarray:
    """Normalize SHAP's version-dependent multiclass layouts to (samples, features, classes)."""
    if isinstance(values, list):
        if len(values) != n_classes:
            raise ValueError(
                f"SHAP zwrócił {len(values)} klas, oczekiwano {n_classes}."
            )
        result = np.stack([np.asarray(item) for item in values], axis=-1)
    else:
        result = np.asarray(values)

    if result.ndim == 2:
        if result.shape != (n_samples, n_features) or n_classes != 1:
            raise ValueError(f"Nieoczekiwany kształt wartości SHAP: {result.shape}.")
        result = result[:, :, np.newaxis]
    elif result.ndim == 3:
        expected = (n_samples, n_features, n_classes)
        if result.shape != expected:
            alternatives = (
                (n_classes, n_samples, n_features),
                (n_samples, n_classes, n_features),
            )
            if result.shape == alternatives[0]:
                result = np.moveaxis(result, 0, -1)
            elif result.shape == alternatives[1]:
                result = np.moveaxis(result, 1, -1)
            else:
                raise ValueError(
                    f"Nieoczekiwany kształt SHAP {result.shape}; oczekiwano {expected}."
                )
    else:
        raise ValueError(f"Nieobsługiwany wymiar wartości SHAP: {result.ndim}.")
    return result.astype(np.float64, copy=False)


def _normalize_base_values(
    base_values: Any,
    n_samples: int,
    n_classes: int,
) -> np.ndarray:
    base = np.asarray(base_values, dtype=np.float64)
    if base.ndim == 0:
        return np.full((n_samples, n_classes), float(base))
    if base.shape == (n_classes,):
        return np.broadcast_to(base, (n_samples, n_classes))
    if base.shape == (n_samples,):
        if n_classes != 1:
            raise ValueError(f"Nieoczekiwany kształt wartości bazowych SHAP: {base.shape}.")
        return base[:, np.newaxis]
    if base.shape == (n_samples, n_classes):
        return base
    if base.shape == (n_classes, n_samples):
        return base.T
    raise ValueError(f"Nieobsługiwany kształt wartości bazowych SHAP: {base.shape}.")


def _extract_shap_arrays(
    explanation: Any,
    n_samples: int,
    n_features: int,
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    values = _normalize_shap_values(
        explanation.values, n_samples, n_features, n_classes
    )
    base_values = _normalize_base_values(
        explanation.base_values, n_samples, n_classes
    )
    return values, base_values


def _feature_names(preprocessor: Any, n_features: int) -> List[str]:
    try:
        names = [str(name) for name in preprocessor.get_feature_names_out()]
    except (AttributeError, ValueError):
        names = []
        for transformer_name, transformer, input_columns in preprocessor.transformers_:
            if transformer == "drop":
                continue
            if isinstance(input_columns, str):
                source_names = [input_columns]
            else:
                source_names = [str(column) for column in input_columns]

            encoder = getattr(transformer, "named_steps", {}).get("encoder")
            if encoder is not None:
                transformed_names = [
                    str(name) for name in encoder.get_feature_names_out(source_names)
                ]
            else:
                transformed_names = source_names
            names.extend(
                f"{transformer_name}__{name}" for name in transformed_names
            )
        if len(names) != n_features:
            names = [f"feature_{i}" for i in range(n_features)]
    if len(names) != n_features:
        raise ValueError(
            f"Preprocessor podał {len(names)} nazw cech dla macierzy o {n_features} kolumnach."
        )
    return names


def _class_column(class_names: Sequence[str], class_id: Any) -> int:
    try:
        index = int(class_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Etykieta klasy modelu nie jest indeksem całkowitym: {class_id}") from exc
    if index < 0 or index >= len(class_names) or index != class_id:
        raise ValueError(f"Indeks klasy {class_id} nie pasuje do klas {list(class_names)}.")
    return index


def _clinical_feature_indices(feature_names: Sequence[str]) -> List[int]:
    return [
        i
        for i, name in enumerate(feature_names)
        if name.startswith(("clinical_num__age_approx", "clinical_cat__sex_"))
    ]


def _find_corrected_cases(
    y_true: np.ndarray,
    cnn_probabilities: np.ndarray,
    meta_probabilities: np.ndarray,
    shap_values: np.ndarray,
    feature_names: Sequence[str],
    class_ids: Sequence[Any],
) -> List[int]:
    """Find CNN errors corrected by fusion with positive age/sex SHAP support."""
    if not _clinical_feature_indices(feature_names):
        raise ValueError("Brak przetworzonych cech wieku lub płci w meta-klasyfikatorze.")
    cnn_predictions = np.argmax(cnn_probabilities, axis=1)
    meta_predictions = np.asarray(class_ids)[np.argmax(meta_probabilities, axis=1)]
    clinical_indices = _clinical_feature_indices(feature_names)

    candidates: List[Tuple[float, int]] = []
    for row in range(len(y_true)):
        if cnn_predictions[row] == y_true[row] or meta_predictions[row] != y_true[row]:
            continue
        correct_class = _class_column(class_ids, meta_predictions[row])
        clinical_contributions = shap_values[row, clinical_indices, correct_class]
        positive_support = float(np.maximum(clinical_contributions, 0.0).sum())
        if positive_support > 0:
            candidates.append((positive_support, row))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    return [row for _, row in candidates[:2]]


def _save_summary_plot(
    values: np.ndarray,
    X: np.ndarray,
    feature_names: Sequence[str],
    class_index: int,
    class_display: str,
    output_path: Path,
) -> None:
    shap.summary_plot(
        values[:, :, class_index],
        X,
        feature_names=list(feature_names),
        show=False,
        max_display=min(20, len(feature_names)),
    )
    plt.title(f"SHAP — {class_display}")
    plt.gcf().savefig(output_path, dpi=301, bbox_inches="tight")
    plt.close(plt.gcf())


def _mean_effects(
    values: np.ndarray,
    feature_names: Sequence[str],
    class_index: int,
    X: np.ndarray,
    raw_age: Optional[pd.Series],
) -> Dict[str, Any]:
    class_values = values[:, :, class_index]
    mean_abs = np.abs(class_values).mean(axis=0)
    top = np.argsort(mean_abs)[::-1][: min(8, len(feature_names))]
    age_indices = [i for i, name in enumerate(feature_names) if "age_approx" in name]
    sex_indices = [i for i, name in enumerate(feature_names) if "sex_" in name]
    cnn_indices = [i for i, name in enumerate(feature_names) if name.startswith("cnn_probs__")]

    age_correlation: Optional[float] = None
    if age_indices and raw_age is not None and raw_age.notna().sum() > 2:
        age_values = pd.to_numeric(raw_age, errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(age_values)
        if valid.sum() > 2:
            age_correlation = float(
                spearmanr(age_values[valid], class_values[valid, age_indices[0]]).statistic
            )

    return {
        "top": [(feature_names[i], float(mean_abs[i])) for i in top],
        "age_mean_abs": float(mean_abs[age_indices].sum()) if age_indices else None,
        "age_correlation": age_correlation,
        "sex": [
            (feature_names[i], float(class_values[:, i].mean()), float(mean_abs[i]))
            for i in sex_indices
        ],
        "cnn_mean_abs": float(mean_abs[cnn_indices].sum()) if cnn_indices else None,
    }


def _format_effects(display: str, effects: Dict[str, Any]) -> List[str]:
    lines = [f"### Klasa {display}", "", "| Cecha | Średnie |SHAP| |", "|---|---:|"]
    lines.extend(
        f"| `{name}` | {importance:.5f} |" for name, importance in effects["top"]
    )
    lines.append("")
    if effects["age_mean_abs"] is None:
        lines.append("- Wiek: brak osobnej cechy wieku w przetworzonej macierzy.")
    else:
        direction = effects["age_correlation"]
        if direction is not None and np.isfinite(direction):
            trend = (
                f"dodatnia zależność wiek–SHAP (rho Spearmana = {direction:.3f})"
                if direction > 0
                else f"ujemna zależność wiek–SHAP (rho Spearmana = {direction:.3f})"
            )
            interpretation = (
                "Starsze obserwacje częściej zwiększały wynik klasy."
                if direction > 0
                else "Starsze obserwacje częściej obniżały wynik klasy."
            )
        else:
            trend = "kierunek zależności nie został wyznaczony"
            interpretation = "Nie widać stabilnego globalnego kierunku wpływu wieku."
        lines.append(
            f"- Wiek: łączna średnia |SHAP| = {effects['age_mean_abs']:.5f}; {trend}. "
            f"{interpretation} To opisowa zależność modelowa, nie przyczynowa."
        )
    if effects["sex"]:
        sex_summary = ", ".join(
            f"`{name}`: średni SHAP {mean_value:+.5f}"
            for name, mean_value, importance in effects["sex"]
        )
        sex_mean_abs = sum(importance for _, _, importance in effects["sex"])
        lines.append(
            f"- Płeć: {sex_summary}; łączna średnia |SHAP| cech płci = "
            f"{sex_mean_abs:.5f}. Są to średnie po całym teście, a nie efekt dla konkretnej "
            "kategorii płci; różnice między osobami pokazuje waterfall."
        )
    else:
        lines.append("- Płeć: nie znaleziono zakodowanych cech płci.")
    lines.append(
        f"- Prawdopodobieństwa obrazu CNN: łączna średnia |SHAP| "
        f"{effects['cnn_mean_abs']:.5f}."
        if effects["cnn_mean_abs"] is not None
        else "- Brak cech prawdopodobieństw CNN w nazwach przetworzonych cech."
    )
    lines.append("")
    return lines


def run_shap_analysis(
    model_path: Path,
    test_path: Path,
    metadata_path: Optional[Path] = None,
    class_weights_path: Optional[Path] = None,
    optuna_params_path: Optional[Path] = DEFAULT_OPTUNA_PARAMS_PATH,
    train_paths: Optional[Sequence[Path]] = None,
    background_path: Optional[Path] = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
    seed: int = SEED,
) -> Dict[str, Path]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono meta-klasyfikatora: {model_path}")
    if not test_path.is_file():
        raise FileNotFoundError(
            f"Nie znaleziono testowego pliku OOF: {test_path}. "
            "Podaj testowy fold OOF przez --test-path."
        )

    pipeline = joblib.load(model_path)
    if not hasattr(pipeline, "named_steps") or not {
        "preprocessor",
        "classifier",
    }.issubset(pipeline.named_steps):
        raise TypeError("Meta-model musi być sklearn Pipeline z krokami preprocessor i classifier.")

    saved_preprocessor = pipeline.named_steps["preprocessor"]
    classifier_template = pipeline.named_steps["classifier"]
    prob_cols = _transformer_columns(saved_preprocessor, "cnn_probs")
    num_cols = _transformer_columns(saved_preprocessor, "clinical_num")
    cat_cols = _transformer_columns(saved_preprocessor, "clinical_cat")
    clinical_cols = [*num_cols, *cat_cols]
    required_features = [*prob_cols, *clinical_cols]
    if not prob_cols or not num_cols or not cat_cols:
        raise ValueError("Pipeline musi zawierać transformatory cnn_probs, clinical_num i clinical_cat.")
    if "age_approx" not in clinical_cols or "sex" not in clinical_cols:
        raise ValueError("Meta-klasyfikator nie został wytrenowany na wieku i płci.")

    metadata, metadata_source = _load_metadata(metadata_path, clinical_cols)
    class_names = infer_class_names(prob_cols, class_weights_path)
    df = _load_oof_frame(test_path, prob_cols, clinical_cols, metadata)
    if "age_approx" not in df or "sex" not in df:
        raise ValueError("Zbiór testowy musi zawierać rzeczywiste wartości wieku i płci.")
    if len(class_names) != len(classifier_template.classes_):
        raise ValueError(
            f"Model ma {len(classifier_template.classes_)} klas, a OOF {len(class_names)}."
        )

    if train_paths is None:
        train_paths = _discover_train_paths(test_path)
    training_fold_names: List[str] = []
    classifier = classifier_template
    preprocessor = saved_preprocessor
    feature_frame = df[required_features]
    if train_paths:
        train_frames = [
            _load_oof_frame(Path(path), prob_cols, clinical_cols, metadata)
            for path in train_paths
        ]
        train_df = pd.concat(train_frames, ignore_index=True)
        if train_df["image_id"].duplicated().any():
            raise ValueError("Próbki treningowe OOF powtarzają się między foldami.")
        if set(train_df["image_id"]) & set(df["image_id"]):
            raise ValueError("Testowy fold OOF występuje również w plikach treningowych.")
        if "patient_id" in train_df and "patient_id" in df:
            overlap = set(train_df["patient_id"].dropna()) & set(df["patient_id"].dropna())
            if overlap:
                raise ValueError(
                    f"Wykryto {len(overlap)} pacjentów obecnych w treningu i teście."
                )
        if "fold" in df:
            test_folds = set(df["fold"].dropna().astype(int).unique())
            train_folds = set(train_df["fold"].dropna().astype(int).unique())
            if len(test_folds) != 1 or test_folds & train_folds:
                raise ValueError("Test musi zawierać dokładnie jeden fold, rozłączny z treningiem.")
            training_fold_names = [str(fold) for fold in sorted(train_folds)]

        majority_ratio: Optional[float] = None
        if optuna_params_path is not None and optuna_params_path.is_file():
            optuna_payload = json.loads(optuna_params_path.read_text(encoding="utf-8"))
            best_params = optuna_payload.get("best_params", {})
            raw_ratio = best_params.get("max_majority_ratio")
            if raw_ratio is not None and float(raw_ratio) > 0:
                majority_ratio = float(raw_ratio)

        y_train = train_df["y_true"].to_numpy(dtype=int)
        if majority_ratio is not None:
            fit_indices = subsample_majority_class(
                indices=np.arange(len(train_df)),
                y=y_train,
                max_majority_ratio=majority_ratio,
                seed=seed,
            )
        else:
            fit_indices = np.arange(len(train_df))
        preprocessor = clone(saved_preprocessor)
        X_train = preprocessor.fit_transform(train_df.iloc[fit_indices][required_features])
        classifier = clone(classifier_template)
        classifier.fit(X_train, y_train[fit_indices])
        feature_frame = df[required_features]
        LOGGER.info(
            "Dopasowano meta-model bez test-folda: train_folds=%s, n_train=%d z %d",
            training_fold_names,
            len(fit_indices),
            len(train_df),
        )
    else:
        expected_columns = getattr(pipeline, "feature_names_in_", required_features)
        feature_frame = _align_pipeline_input(df, expected_columns, required_features)

    X = np.asarray(preprocessor.transform(feature_frame), dtype=np.float64)
    feature_names = _feature_names(preprocessor, X.shape[1])
    class_ids = np.asarray(classifier.classes_)
    if len(class_ids) != len(class_names):
        raise ValueError(
            f"Model ma {len(class_ids)} klas, ale plik OOF zawiera {len(class_names)}."
        )

    if isinstance(classifier, RandomForestClassifier):
        explainer = shap.TreeExplainer(classifier)
        explainer_type = "shap.TreeExplainer (RandomForestClassifier)"
        explanation = explainer(X)
    else:
        if background_path is None:
            raise ValueError(
                f"Estimator {type(classifier).__name__} nie jest drzewiasty. "
                "Podaj fold treningowy przez --background-path; "
                "wyjaśnienia zostaną obliczone przez shap.Explainer."
            )
        bg_df = _load_oof_frame(Path(background_path), prob_cols, clinical_cols, metadata)
        background = np.asarray(
            preprocessor.transform(bg_df[required_features]), dtype=np.float64
        )
        rng = np.random.default_rng(seed)
        if len(background) > N_BACKGROUND_SAMPLES:
            background = background[
                rng.choice(len(background), N_BACKGROUND_SAMPLES, replace=False)
            ]
        explanation_fn = lambda samples: classifier.predict_proba(samples)
        explainer = shap.Explainer(
            explanation_fn,
            shap.maskers.Independent(background),
            algorithm="permutation",
        )
        explainer_type = f"shap.Explainer (permutation, {type(classifier).__name__})"
        explanation = explainer(X, max_evals=2 * X.shape[1] + 1)

    values, base_values = _extract_shap_arrays(
        explanation, len(X), X.shape[1], len(class_ids)
    )
    meta_probabilities = np.asarray(classifier.predict_proba(X), dtype=np.float64)
    additive_predictions = base_values + values.sum(axis=1)
    if not np.allclose(additive_predictions, meta_probabilities, atol=1e-4, rtol=1e-3):
        max_error = float(np.max(np.abs(additive_predictions - meta_probabilities)))
        raise ValueError(
            "Wartości SHAP nie sumują się do predict_proba dla meta-klasyfikatora "
            f"(maksymalny błąd {max_error:.6g}); sprawdź wersję SHAP/model_output."
        )

    target_specs = {
        "MEL": _class_index(class_names, "MEL"),
        "BCC": _class_index(class_names, "BCC"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_paths: Dict[str, Path] = {}
    effects: Dict[str, Dict[str, Any]] = {}
    raw_age = df["age_approx"] if "age_approx" in df else None
    for key, (class_index, display_name, is_proxy) in target_specs.items():
        file_path = output_dir / f"shap_summary_{key.lower()}.png"
        _save_summary_plot(values, X, feature_names, class_index, display_name, file_path)
        summary_paths[key] = file_path
        effects[key] = _mean_effects(values, feature_names, class_index, X, raw_age)
        if is_proxy:
            LOGGER.warning(
                "BCC nie jest osobną klasą; wykres BCC używa proxy: %s", display_name
            )

    image_probabilities = df[prob_cols].to_numpy(dtype=np.float64)
    y_true = df["y_true"].to_numpy(dtype=int)
    corrected = _find_corrected_cases(
        y_true,
        image_probabilities,
        meta_probabilities,
        values,
        feature_names,
        class_ids,
    )
    if not corrected:
        raise ValueError(
            "Zbiór testowy nie zawiera przypadków skorygowanych przez fuzję z dodatnim wkładem wieku/płci. "
            "Wykresy globalne zostały zapisane."
        )
    if len(corrected) < 2:
        LOGGER.warning(
            "Znaleziono tylko %d przypadek skorygowany przez fuzję z dodatnim wkładem wieku/płci.",
            len(corrected),
        )

    local_paths: List[Path] = []
    local_rows: List[Dict[str, Any]] = []
    meta_predictions = class_ids[np.argmax(meta_probabilities, axis=1)]
    cnn_predictions = np.argmax(image_probabilities, axis=1)
    for case_number, row in enumerate(corrected, start=1):
        predicted_class = _class_column(class_ids, meta_predictions[row])
        case_values = shap.Explanation(
            values=values[row, :, predicted_class],
            base_values=base_values[row, predicted_class],
            data=X[row],
            feature_names=feature_names,
        )
        waterfall_path = output_dir / f"shap_waterfall_patient_{case_number}.png"
        shap.plots.waterfall(case_values, max_display=min(20, X.shape[1]), show=False)
        plt.gcf().savefig(waterfall_path, dpi=301, bbox_inches="tight")
        plt.close(plt.gcf())
        local_paths.append(waterfall_path)

        patient_id = (
            str(df.iloc[row]["image_id"])
            if pd.notna(df.iloc[row].get("image_id"))
            else str(df.index[row])
        )
        local_rows.append(
            {
                "sample_id": patient_id,
                "true": class_names[int(y_true[row])],
                "cnn": class_names[int(cnn_predictions[row])],
                "meta": class_names[int(meta_predictions[row])],
                "cnn_probability": float(image_probabilities[row, cnn_predictions[row]]),
                "meta_probability": float(meta_probabilities[row, predicted_class]),
                "age": df.iloc[row].get("age_approx"),
                "sex": df.iloc[row].get("sex"),
                "positive_demographic_shap": float(
                    np.maximum(
                        values[row, _clinical_feature_indices(feature_names), predicted_class],
                        0.0,
                    ).sum()
                ),
                "demographic_contributions": [
                    (feature_names[i], float(values[row, i, predicted_class]))
                    for i in _clinical_feature_indices(feature_names)
                ],
                "plot": waterfall_path.name,
            }
        )
        LOGGER.info(
            "Przypadek %d | ID/próbka=%s | prawda=%s | CNN=%s | meta=%s | wiek=%s | płeć=%s",
            case_number,
            patient_id,
            local_rows[-1]["true"],
            local_rows[-1]["cnn"],
            local_rows[-1]["meta"],
            local_rows[-1]["age"],
            local_rows[-1]["sex"],
        )

    model_display = _relative_display_path(model_path)
    test_display = _relative_display_path(test_path)
    metadata_display = (
        metadata_source
        if metadata_source == "OOF inline"
        else _relative_display_path(metadata_source)
    )

    report_lines = [
        "# Interpretacja SHAP meta-klasyfikatora Late Fusion",
        "",
        "## Metodologia",
        "",
        f"- Model: `{model_display}`; estymator: `{type(classifier).__name__}`.",
        f"- Explainer: `{explainer_type}`.",
        f"- Test: `{test_display}`; liczba próbek: **{len(df):,}**; metadane: `{metadata_display}`.",
        (
            f"- Weryfikacja bez przecieku: meta-model dopasowano ponownie z hiperparametrami "
            f"Issue #17 na foldach `{', '.join(training_fold_names)}`, a cały testowy fold "
            "pozostał wyłączony z treningu."
            if training_fold_names
            else "- Użyto zapisanego modelu bez refitu; uruchomienie na foldzie uwzględnionym w jego treningu nie jest niezależną ewaluacją."
        ),
        "- Dla Random Forest `TreeExplainer` wyjaśnia prawdopodobieństwa klas po preprocessing'u.",
        "- `summary_plot` pokazuje globalny rozkład wpływu cech na wynik klasy w całym zbiorze; `waterfall` rozkłada wynik pojedynczej próbki od wartości bazowej do predykcji.",
        "- Wartości SHAP opisują wkład modelowy, nie zależność przyczynową ani samodzielny dowód kliniczny.",
        "",
        "## Interpretacja globalna",
        "",
        *_format_effects(
            target_specs["MEL"][1], effects["MEL"]
        ),
        *_format_effects(
            target_specs["BCC"][1], effects["BCC"]
        ),
        (
            "> **Mapowanie BCC w taksonomii ISIC 2024 (`iddx_2`):** w zbiorze `splits_metadata.csv` "
            "klasa `Malignant adnexal epithelial proliferations - Follicular` składa się w **100% (163/163)** "
            "z rozpoznań `Basal cell carcinoma` (BCC), dlatego wykres `shap_summary_bcc.png` wyjaśnia "
            "bezpośrednio klasę odpowiadającą BCC (w odróżnieniu od klasy `Malignant epidermal proliferations`, "
            "która zawiera wyłącznie raka kolczystokomórkowego SCC)."
            if target_specs["BCC"][2]
            else "Klasa BCC występuje osobno w etykietach modelu."
        ),
        "",
        "## Analiza lokalna: korekta predykcji wizyjnej",
        "",
        "Wybrane próbki były błędnie klasyfikowane przez argmax prawdopodobieństw CNN, "
        "a meta-klasyfikator przewidział prawidłową klasę. Wkład SHAP wieku/płci dla klasy poprawnej "
        "jest dodatni. Prawdopodobieństwo CNN pokazuje, jak silnie obraz wspierał błędną klasę; "
        "SHAP waterfall pokazuje, jak cechy całej fuzji, w tym wiek/płeć, przesuwają wynik "
        "meta-modelu. Nie jest to dowód przyczynowy.",
        "",
        "| ID/próbka | Prawdziwa klasa | CNN (prawdopodobieństwo) | Late Fusion (prawdopodobieństwo) | Wiek | Płeć | SHAP wieku/płci dla poprawnej klasy | Waterfall |",
        "|---|---|---|---|---:|---|---|---|",
    ]
    report_lines.extend(
        f"| `{row['sample_id']}` | {row['true']} | {row['cnn']} "
        f"({row['cnn_probability']:.3f}) | {row['meta']} ({row['meta_probability']:.3f}) | "
        f"{row['age']} | {row['sex']} | "
        f"{', '.join(f'`{name}` {value:+.5f}' for name, value in row['demographic_contributions'])} | "
        f"`../figures/xai/{row['plot']}` |"
        for row in local_rows
    )
    report_lines.extend(
        [
            "",
            "## Wykresy",
            "",
            "- Global MEL: [`shap_summary_mel.png`](../figures/xai/shap_summary_mel.png)",
            "- Global BCC: [`shap_summary_bcc.png`](../figures/xai/shap_summary_bcc.png)",
            *(
                f"- Lokalny przypadek {idx}: [`{path.name}`](../figures/xai/{path.name})"
                for idx, path in enumerate(local_paths, start=1)
            ),
            "",
        ]
    )
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    artifacts: Dict[str, Path] = {
        "summary_mel": summary_paths["MEL"],
        "summary_bcc": summary_paths["BCC"],
        "report": report_path,
    }
    for idx, path in enumerate(local_paths, start=1):
        artifacts[f"waterfall_{idx}"] = path
    return artifacts


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Wyjaśnia SHAP zapisany meta-klasyfikator Late Fusion na niezależnym teście."
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--test-path",
        type=Path,
        default=DEFAULT_TEST_PATH,
        help="OOF Parquet jednego folda testowego; pozostałe foldy są używane do refitu bez przecieku.",
    )
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument(
        "--class-weights-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "class_weights.json",
    )
    parser.add_argument(
        "--optuna-params-path",
        type=Path,
        default=DEFAULT_OPTUNA_PARAMS_PATH,
        help="Parametry Issue #17 używane do refitu na pozostałych foldach.",
    )
    parser.add_argument(
        "--train-paths",
        type=Path,
        nargs="*",
        default=None,
        help="Pliki OOF treningowe; domyślnie pozostałe pliki fold z katalogu testu.",
    )
    parser.add_argument(
        "--background-path",
        type=Path,
        default=None,
        help="Niezależne dane treningowe wymagane dla nie-drzewiastych estimatorów.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Path]:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    return run_shap_analysis(
        model_path=args.model_path,
        test_path=args.test_path,
        metadata_path=args.metadata_path,
        class_weights_path=args.class_weights_path,
        optuna_params_path=args.optuna_params_path,
        train_paths=args.train_paths,
        background_path=args.background_path,
        output_dir=args.output_dir,
        report_path=args.report_path,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
