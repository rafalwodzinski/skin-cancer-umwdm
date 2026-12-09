#!/usr/bin/env python3
"""
Moduł Late Fusion (Stacking) + optymalizacja hiperparametrów Optuna dla diagnostyki
zmian skórnych ISIC 2024.

Realizuje:
1. Porównanie trzech modalności na identycznych podziałach `StratifiedGroupKFold`
   (grupowanie po `patient_id`, zero data leakage):
   - **Tylko obraz** (bazowy softmax DenseNet-121 OOF oraz meta-klasyfikatory na `prob_*`),
   - **Tylko klinika** (wyłącznie zakodowane metadane pacjenta: wiek, średnica zmiany, płeć, lokalizacja, flagi MNAR),
   - **Fuzja (Late Fusion)** (połączenie prawdopodobieństw CNN `prob_*` z cechami klinicznymi).
2. Trening i ewaluację trzech klasyfikatorów bazowych:
   - `LogisticRegression`,
   - `SVC` (jądro RBF, kalibracja Platta przez `CalibratedClassifierCV`),
   - `RandomForestClassifier`.
3. Optymalizację hiperparametrów najlepszego modelu fuzji za pomocą `optuna`
   (`def objective(trial)` + `study.optimize()`) pod kątem `MCC` lub `f1_macro`.
4. Eksport artefaktów DoD:
   - `models/meta_classifier_best.joblib` (gotowy `Pipeline` po reficie),
   - `reports/optuna_history.csv` i `reports/optuna_best_params.json`,
   - `reports/fusion_comparison.md` (tabela „Tylko obraz” vs „Tylko klinika” vs „Fuzja”).

Przykład użycia CLI:
    python -m src.models.late_fusion \\
        --oof-path models/oof_densenet121_fold_0.parquet \\
        --metadata-path data/processed/splits_metadata.csv \\
        --metric mcc \\
        --n-trials 30
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.feature_fusion import (
    _build_clinical_transformers,
    _clip_and_log_probs,
    build_cv_splits,
    build_late_fusion_pipeline,
    evaluate_fusion_pipeline_cv,
    load_and_merge_oof_metadata,
    subsample_majority_class,
)
from src.utils.metrics import (
    apply_majority_prior_scale,
    compute_biopsied_subset_metrics,
    compute_malignant_binary_metrics,
    compute_medical_metrics,
    tune_majority_prior_scale,
)

VALID_OPTUNA_METRICS: Tuple[str, ...] = ("mcc", "f1_macro")
CANONICAL_MODEL_KEYS: Dict[str, str] = {
    "logisticregression": "Logistic Regression",
    "logistic_regression": "Logistic Regression",
    "logistic regression": "Logistic Regression",
    "lr": "Logistic Regression",
    "svc": "SVC",
    "svm": "SVC",
    "randomforest": "Random Forest",
    "random_forest": "Random Forest",
    "random forest": "Random Forest",
    "rf": "Random Forest",
    "gbdt": "HistGradientBoosting",
    "histgradientboosting": "HistGradientBoosting",
    "hist_gradient_boosting": "HistGradientBoosting",
    "hist gradient boosting": "HistGradientBoosting",
}


@dataclass
class ModalityEvaluationResult:
    """Wynik ewaluacji jednej konfiguracji (modalność + klasyfikator)."""

    modality_key: str
    modality_label: str
    classifier_name: str
    n_input_features: int
    metrics: Dict[str, float]
    fit_predict_time_s: float
    is_tuned: bool = False
    n_samples_eval: int = 0
    n_folds: int = 0
    malignant_metrics: Optional[Dict[str, float]] = None
    biopsied_metrics: Optional[Dict[str, float]] = None


def build_image_only_pipeline(
    classifier: BaseEstimator,
    prob_cols: Sequence[str],
) -> Pipeline:
    """
    Buduje potok „Tylko obraz” wykorzystujący wyłącznie wektor prawdopodobieństw OOF z CNN
    (`prob_*` w przestrzeni log-prawdopodobieństw ze skalowaniem).
    """
    prob_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("log_probs", FunctionTransformer(_clip_and_log_probs)),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("cnn_probs", prob_pipe, list(prob_cols))],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clone(classifier)),
        ]
    )


def build_clinical_only_pipeline(
    classifier: BaseEstimator,
    num_meta_cols: Sequence[str],
    cat_meta_cols: Sequence[str],
) -> Pipeline:
    """
    Buduje potok „Tylko klinika” wykorzystujący wyłącznie przedbiopsyjne metadane pacjenta
    (numeryczne + kategoryczne zakodowane przez `OneHotEncoder` wewnątrz `ColumnTransformer`).
    Ściśle wyklucza pochodne cech CNN (`prob_*`, np. `prob_*_pat_z`), aby zachować czysty
    eksperyment ablacyjny bez przecieku sygnału wizyjnego.
    """
    pure_num_cols = [c for c in num_meta_cols if not str(c).startswith("prob_")]
    transformers = _build_clinical_transformers(pure_num_cols, cat_meta_cols)
    if not transformers:
        raise ValueError("Brak kolumn metadanych klinicznych do budowy potoku 'Tylko klinika'.")

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clone(classifier)),
        ]
    )


def get_late_fusion_classifiers(
    seed: int = 42,
    rf_estimators: int = 200,
    n_jobs: int = -1,
    include_gbdt: bool = False,
) -> Dict[str, BaseEstimator]:
    """
    Zwraca zestaw klasyfikatorów dla eksperymentu Late Fusion:
    - `LogisticRegression` (zbalansowane wagi klas),
    - `SVC` (jądro RBF, `class_weight="balanced"`, kalibracja Platta `CalibratedClassifierCV`),
    - `RandomForestClassifier` (regularyzowany, `class_weight="balanced_subsample"`),
    - opcjonalnie (`include_gbdt=True`) silnie regularyzowany `HistGradientBoostingClassifier`
      uczący się na 100% próbek (bez podpróbkowania klasy dominującej).
    """
    classifiers: Dict[str, BaseEstimator] = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        ),
        "SVC": CalibratedClassifierCV(
            estimator=SVC(
                kernel="rbf",
                C=1.0,
                class_weight="balanced",
                random_state=seed,
            ),
            method="sigmoid",
            cv=3,
            ensemble=False,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=rf_estimators,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=n_jobs,
            random_state=seed,
        ),
    }
    if include_gbdt:
        classifiers["HistGradientBoosting"] = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=4,
            min_samples_leaf=50,
            l2_regularization=10.0,
            learning_rate=0.05,
            random_state=seed,
        )
    return classifiers


def _zero_leakage_prior_calibrate_oof(
    y: np.ndarray,
    oof_probs: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    metric: str = "mcc",
) -> Tuple[np.ndarray, float, int]:
    """
    Stosuje bezwyciekową (out-of-fold) kalibrację mnożnika klasy dominującej:
    dla każdego foldu walidacyjnego `va_idx` dobiera skalarny mnożnik wyłącznie na `tr_idx`
    i aplikuje go na `va_idx`, kompensując silną nierównowagę klas bez użycia etykiet walidacyjnych.
    """
    cal_probs = np.zeros_like(oof_probs, dtype=np.float64)
    fold_scales: List[float] = []
    maj_cls_id = 0
    for tr_idx, va_idx in splits:
        scale_f, maj_cls_id = tune_majority_prior_scale(
            y_true=y[tr_idx],
            y_prob=oof_probs[tr_idx],
            metric=metric,
        )
        fold_scales.append(scale_f)
        cal_probs[va_idx] = apply_majority_prior_scale(
            oof_probs[va_idx],
            scale=scale_f,
            majority_class=maj_cls_id,
        )
    median_scale = float(np.median(fold_scales)) if fold_scales else 1.0
    return cal_probs, median_scale, int(maj_cls_id)


def _needs_prior_calibration(classifier: BaseEstimator, y: np.ndarray) -> bool:
    """Sprawdza, czy nie ważony GBDT na silnie niezbalansowanym zbiorze wymaga kalibracji progu a priori."""
    if not isinstance(classifier, HistGradientBoostingClassifier):
        return False
    if getattr(classifier, "class_weight", None) is not None:
        return False
    _, counts = np.unique(y, return_counts=True)
    if len(counts) < 2:
        return False
    imbalance_ratio = float(counts.max() / max(1, counts.sum() - counts.max()))
    return imbalance_ratio > 5.0


def evaluate_modalities_benchmark(
    df: pd.DataFrame,
    prob_cols: Sequence[str],
    num_meta_cols: Sequence[str],
    cat_meta_cols: Sequence[str],
    class_names: Sequence[str],
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    classifiers: Optional[Dict[str, BaseEstimator]] = None,
    max_majority_ratio: Optional[float] = 5.0,
    seed: int = 42,
    verbose: bool = True,
    cnn_baseline_name: str = "DenseNet-121 Softmax (OOF)",
) -> List[ModalityEvaluationResult]:
    """
    Ewaluuje wszystkie 3 modalności („Tylko obraz”, „Tylko klinika”, „Fuzja”)
    dla `LogisticRegression`, `SVC` oraz `RandomForestClassifier` na identycznych
    podziałach zero-leakage `StratifiedGroupKFold`.
    """
    y = df["y_true"].to_numpy(dtype=int)
    if classifiers is None:
        classifiers = get_late_fusion_classifiers(seed=seed)

    results: List[ModalityEvaluationResult] = []

    # 1. Czysty punkt odniesienia: bezpośrednie prawdopodobieństwa OOF DenseNet-121
    cnn_probs = df[list(prob_cols)].to_numpy(dtype=np.float64)
    cnn_metrics = dict(compute_medical_metrics(y, cnn_probs, class_names=class_names))
    cnn_mal = compute_malignant_binary_metrics(y, cnn_probs, class_names=class_names)
    cnn_bio = compute_biopsied_subset_metrics(y, cnn_probs, class_names=class_names)
    results.append(
        ModalityEvaluationResult(
            modality_key="image_only",
            modality_label="Tylko obraz",
            classifier_name=cnn_baseline_name,
            n_input_features=len(prob_cols),
            metrics=cnn_metrics,
            fit_predict_time_s=0.0,
            is_tuned=False,
            n_samples_eval=len(df),
            n_folds=len(splits),
            malignant_metrics=cnn_mal,
            biopsied_metrics=cnn_bio,
        )
    )
    if verbose:
        print(
            f"[Tylko obraz] {cnn_baseline_name} | "
            f"MCC: {cnn_metrics['mcc']:.4f} | F1: {cnn_metrics['f1_macro']:.4f} | "
            f"ROC-AUC: {cnn_metrics['roc_auc_ovr']:.4f} | pAUC@80: {cnn_mal['malignant_pauc_80_tpr']:.4f} | "
            f"MEL: {cnn_metrics['sensitivity_MEL']:.4f}"
        )

    modality_specs = [
        (
            "image_only",
            "Tylko obraz",
            lambda clf: build_image_only_pipeline(classifier=clf, prob_cols=prob_cols),
        ),
        (
            "clinical_only",
            "Tylko klinika",
            lambda clf: build_clinical_only_pipeline(
                classifier=clf,
                num_meta_cols=num_meta_cols,
                cat_meta_cols=cat_meta_cols,
            ),
        ),
        (
            "late_fusion",
            "Fuzja",
            lambda clf: build_late_fusion_pipeline(
                classifier=clf,
                prob_cols=prob_cols,
                num_meta_cols=num_meta_cols,
                cat_meta_cols=cat_meta_cols,
            ),
        ),
    ]

    for mod_key, mod_label, builder in modality_specs:
        for clf_name, clf in classifiers.items():
            if verbose:
                print(f"[{mod_label}] Trenowanie: {clf_name}...")
            pipe = builder(clf)
            eval_res, oof_probs = evaluate_fusion_pipeline_cv(
                pipeline_template=pipe,
                df=df,
                y=y,
                splits=splits,
                class_names=class_names,
                variant_key=mod_key,
                variant_label=mod_label,
                classifier_name=clf_name,
                max_majority_ratio=max_majority_ratio,
                seed=seed,
            )
            # Dla nieważonego GBDT (świetnie skalibrowany ranking, ale 99.75% prior Benign)
            # stosujemy bezwyciekową kalibrację progu klasy dominującej wewnątrz CV.
            eval_metrics = eval_res.metrics
            if _needs_prior_calibration(clf, y):
                cal_probs, _, _ = _zero_leakage_prior_calibrate_oof(
                    y=y, oof_probs=oof_probs, splits=splits, metric="mcc"
                )
                eval_metrics = dict(compute_medical_metrics(y, cal_probs, class_names=class_names))
                # Ranking (ROC-AUC / PR-AUC) zachowujemy z nieprzeskalowanego wyjścia probabilistycznego
                eval_metrics["roc_auc_ovr"] = eval_res.metrics["roc_auc_ovr"]
                eval_metrics["pr_auc_macro"] = eval_res.metrics["pr_auc_macro"]
            mal_metrics = compute_malignant_binary_metrics(y, oof_probs, class_names=class_names)
            bio_metrics = compute_biopsied_subset_metrics(y, oof_probs, class_names=class_names)
            results.append(
                ModalityEvaluationResult(
                    modality_key=mod_key,
                    modality_label=mod_label,
                    classifier_name=clf_name,
                    n_input_features=eval_res.n_input_features,
                    metrics=eval_metrics,
                    fit_predict_time_s=eval_res.fit_predict_time_s,
                    is_tuned=False,
                    n_samples_eval=eval_res.n_samples_eval,
                    n_folds=eval_res.n_folds,
                    malignant_metrics=mal_metrics,
                    biopsied_metrics=bio_metrics,
                )
            )
            if verbose:
                m = eval_metrics
                print(
                    f"  -> D={eval_res.n_input_features} | MCC: {m['mcc']:.4f} | "
                    f"F1: {m['f1_macro']:.4f} | ROC-AUC: {m['roc_auc_ovr']:.4f} | "
                    f"PR-AUC: {m['pr_auc_macro']:.4f} | pAUC@80: {mal_metrics['malignant_pauc_80_tpr']:.4f} | "
                    f"MEL: {m['sensitivity_MEL']:.4f} | Czas: {eval_res.fit_predict_time_s:.2f}s"
                )

    return results


def select_best_fusion_classifier(
    results: Sequence[ModalityEvaluationResult],
    metric: str = "mcc",
) -> ModalityEvaluationResult:
    """Wybiera najlepszy bazowy klasyfikator w wariancie `late_fusion` wg metryki docelowej."""
    if metric not in VALID_OPTUNA_METRICS:
        raise ValueError(f"Nieobsługiwana metryka '{metric}'. Dozwolone: {VALID_OPTUNA_METRICS}")

    fusion_candidates = [
        r for r in results if r.modality_key == "late_fusion" and not r.is_tuned
    ]
    if not fusion_candidates:
        raise ValueError("Brak wyników bazowych dla modalności 'late_fusion'.")

    return max(
        fusion_candidates,
        key=lambda r: (
            r.metrics.get(metric, -1.0),
            r.metrics.get("roc_auc_ovr", -1.0),
            r.metrics.get("pr_auc_macro", -1.0),
        ),
    )


def _instantiate_classifier_from_params(
    model_name: str,
    params: Dict[str, Any],
    seed: int = 42,
    n_jobs: int = -1,
) -> BaseEstimator:
    """Tworzy instancję klasyfikatora scikit-learn na podstawie hiperparametrów z Optuny."""
    canonical = CANONICAL_MODEL_KEYS.get(model_name.strip().lower(), model_name)

    if canonical == "Random Forest":
        return RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            min_samples_split=int(params["min_samples_split"]),
            max_features=params["max_features"],
            class_weight=params["class_weight"],
            n_jobs=n_jobs,
            random_state=seed,
        )

    if canonical == "Logistic Regression":
        return LogisticRegression(
            C=float(params["C"]),
            class_weight=params["class_weight"],
            max_iter=1000,
            random_state=seed,
        )

    if canonical == "SVC":
        base_svc = SVC(
            kernel=str(params["kernel"]),
            C=float(params["C"]),
            gamma=params.get("gamma", "scale"),
            class_weight="balanced",
            random_state=seed,
        )
        return CalibratedClassifierCV(
            estimator=base_svc,
            method="sigmoid",
            cv=3,
            ensemble=False,
        )

    if canonical == "HistGradientBoosting":
        return HistGradientBoostingClassifier(
            max_iter=int(params["max_iter"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            l2_regularization=float(params["l2_regularization"]),
            learning_rate=float(params["learning_rate"]),
            class_weight=params.get("class_weight", None),
            random_state=seed,
        )

    raise ValueError(f"Nieznany model do optymalizacji Optuna: '{model_name}'.")


def _suggest_trial_params(
    trial: optuna.Trial,
    model_name: str,
    tune_majority_ratio: bool = True,
) -> Tuple[Dict[str, Any], Optional[float]]:
    """Definiuje przestrzeń poszukiwań hiperparametrów Optuny dla wybranego modelu."""
    canonical = CANONICAL_MODEL_KEYS.get(model_name.strip().lower(), model_name)
    params: Dict[str, Any] = {}

    if canonical == "Random Forest":
        params["n_estimators"] = trial.suggest_int("n_estimators", 100, 400, step=50)
        params["max_depth"] = trial.suggest_int("max_depth", 4, 20)
        params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 12)
        params["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 16)
        params["max_features"] = trial.suggest_categorical(
            "max_features", ["sqrt", "log2", 0.5, 0.8]
        )
        params["class_weight"] = trial.suggest_categorical(
            "class_weight", ["balanced", "balanced_subsample"]
        )
    elif canonical == "Logistic Regression":
        params["C"] = trial.suggest_float("C", 1e-3, 100.0, log=True)
        params["class_weight"] = trial.suggest_categorical("class_weight", ["balanced", None])
    elif canonical == "SVC":
        params["kernel"] = trial.suggest_categorical("kernel", ["rbf", "linear"])
        params["C"] = trial.suggest_float("C", 1e-2, 50.0, log=True)
        if params["kernel"] == "rbf":
            params["gamma"] = trial.suggest_categorical("gamma", ["scale", "auto"])
        else:
            params["gamma"] = "scale"
    elif canonical == "HistGradientBoosting":
        # Silna regularyzacja bez niszczenia kalibracji (class_weight=None + zero-leakage prior scale)
        params["max_iter"] = trial.suggest_int("max_iter", 100, 250, step=50)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 6)
        params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 25, 150)
        params["l2_regularization"] = trial.suggest_float("l2_regularization", 2.0, 50.0, log=True)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.02, 0.10, log=True)
        params["class_weight"] = None
    else:
        raise ValueError(f"Nieznany model do optymalizacji Optuna: '{model_name}'.")

    ratio: Optional[float] = None
    if tune_majority_ratio and canonical != "HistGradientBoosting":
        ratio = float(trial.suggest_float("max_majority_ratio", 2.0, 20.0))

    return params, ratio


def optimize_late_fusion_with_optuna(
    df: pd.DataFrame,
    prob_cols: Sequence[str],
    num_meta_cols: Sequence[str],
    cat_meta_cols: Sequence[str],
    class_names: Sequence[str],
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    model_name: str,
    metric: str = "mcc",
    n_trials: int = 30,
    max_majority_ratio: Optional[float] = 5.0,
    tune_majority_ratio: bool = True,
    seed: int = 42,
    n_jobs: int = -1,
    verbose: bool = True,
) -> Tuple[optuna.Study, ModalityEvaluationResult, Pipeline, Dict[str, Any]]:
    """
    Przeprowadza optymalizację hiperparametrów wybranego modelu Late Fusion
    z użyciem frameworku **Optuna** (`def objective(trial)` + `study.optimize()`),
    maksymalizując zadaną metrykę (`mcc` lub `f1_macro`) w walidacji zero-leakage
    `StratifiedGroupKFold`.

    Po zakończeniu strojenia trenuje finalny `Pipeline` z najlepszymi hiperparametrami
    na pełnym zbiorze OOF (gotowy do zapisu jako `models/meta_classifier_best.joblib`).
    """
    if metric not in VALID_OPTUNA_METRICS:
        raise ValueError(f"Nieobsługiwana metryka '{metric}'. Dozwolone: {VALID_OPTUNA_METRICS}")

    canonical_model = CANONICAL_MODEL_KEYS.get(model_name.strip().lower(), model_name)
    y = df["y_true"].to_numpy(dtype=int)

    # Weryfikacja czy dane są silnie niezbalansowane (sens strojenia max_majority_ratio)
    # GBDT uczy się na 100% danych bez podpróbkowania klasy dominującej
    _, counts = np.unique(y, return_counts=True)
    imbalance_ratio = float(counts.max() / max(1, counts.sum() - counts.max())) if len(counts) > 1 else 1.0
    effective_tune_ratio = bool(
        canonical_model != "HistGradientBoosting"
        and tune_majority_ratio
        and max_majority_ratio is not None
        and max_majority_ratio > 0
        and imbalance_ratio > 2.0
    )

    if not verbose:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params, trial_ratio = _suggest_trial_params(
            trial=trial,
            model_name=canonical_model,
            tune_majority_ratio=effective_tune_ratio,
        )
        effective_ratio = trial_ratio if effective_tune_ratio else max_majority_ratio

        clf = _instantiate_classifier_from_params(
            model_name=canonical_model,
            params=params,
            seed=seed,
            n_jobs=n_jobs,
        )
        pipe = build_late_fusion_pipeline(
            classifier=clf,
            prob_cols=prob_cols,
            num_meta_cols=num_meta_cols,
            cat_meta_cols=cat_meta_cols,
        )

        eval_res, trial_oof_probs = evaluate_fusion_pipeline_cv(
            pipeline_template=pipe,
            df=df,
            y=y,
            splits=splits,
            class_names=class_names,
            variant_key="late_fusion_optuna",
            variant_label="Fuzja (Optuna)",
            classifier_name=f"{canonical_model} (Optuna)",
            max_majority_ratio=effective_ratio,
            seed=seed,
        )

        trial_metrics = eval_res.metrics
        if _needs_prior_calibration(clf, y):
            cal_probs, _, _ = _zero_leakage_prior_calibrate_oof(
                y=y, oof_probs=trial_oof_probs, splits=splits, metric=metric
            )
            trial_metrics = dict(compute_medical_metrics(y, cal_probs, class_names=class_names))
            trial_metrics["roc_auc_ovr"] = eval_res.metrics["roc_auc_ovr"]
            trial_metrics["pr_auc_macro"] = eval_res.metrics["pr_auc_macro"]

        for metric_k, metric_v in trial_metrics.items():
            trial.set_user_attr(metric_k, float(metric_v))
        trial.set_user_attr("fit_predict_time_s", float(eval_res.fit_predict_time_s))
        trial.set_user_attr("n_input_features", int(eval_res.n_input_features))

        return float(trial_metrics[metric])

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(
        study_name=f"late_fusion_{canonical_model.lower().replace(' ', '_')}_{metric}",
        direction="maximize",
        sampler=sampler,
    )

    t_opt_start = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    opt_elapsed_s = time.perf_counter() - t_opt_start

    best_trial = study.best_trial
    best_params = dict(best_trial.params)
    best_ratio = (
        float(best_params["max_majority_ratio"])
        if "max_majority_ratio" in best_params
        else max_majority_ratio
    )

    best_clf = _instantiate_classifier_from_params(
        model_name=canonical_model,
        params=best_params,
        seed=seed,
        n_jobs=n_jobs,
    )
    best_pipe_template = build_late_fusion_pipeline(
        classifier=best_clf,
        prob_cols=prob_cols,
        num_meta_cols=num_meta_cols,
        cat_meta_cols=cat_meta_cols,
    )

    # Powtórna czysta ewaluacja CV najlepszej konfiguracji dla spójnych metryk OOF
    best_cv_res, best_oof_probs = evaluate_fusion_pipeline_cv(
        pipeline_template=best_pipe_template,
        df=df,
        y=y,
        splits=splits,
        class_names=class_names,
        variant_key="late_fusion_optuna",
        variant_label="Fuzja (Optuna)",
        classifier_name=f"{canonical_model} (Optuna)",
        max_majority_ratio=best_ratio,
        seed=seed,
    )

    best_mal_metrics = compute_malignant_binary_metrics(y, best_oof_probs, class_names=class_names)
    best_bio_metrics = compute_biopsied_subset_metrics(y, best_oof_probs, class_names=class_names)

    # Zero-leakage post-processing kalibracji progu klasy dominującej (strojenie skali na train_idx foldu)
    cal_oof_probs, median_prior_scale, maj_cls_id = _zero_leakage_prior_calibrate_oof(
        y=y, oof_probs=best_oof_probs, splits=splits, metric=metric
    )
    prior_calibrated_metrics = dict(compute_medical_metrics(y, cal_oof_probs, class_names=class_names))
    prior_calibrated_metrics["roc_auc_ovr"] = best_cv_res.metrics["roc_auc_ovr"]
    prior_calibrated_metrics["pr_auc_macro"] = best_cv_res.metrics["pr_auc_macro"]

    reported_metrics = (
        prior_calibrated_metrics if _needs_prior_calibration(best_clf, y) else best_cv_res.metrics
    )

    tuned_result = ModalityEvaluationResult(
        modality_key="late_fusion_optuna",
        modality_label="Fuzja (Optuna)",
        classifier_name=f"{canonical_model} (Optuna)",
        n_input_features=best_cv_res.n_input_features,
        metrics=reported_metrics,
        fit_predict_time_s=best_cv_res.fit_predict_time_s,
        is_tuned=True,
        n_samples_eval=best_cv_res.n_samples_eval,
        n_folds=best_cv_res.n_folds,
        malignant_metrics=best_mal_metrics,
        biopsied_metrics=best_bio_metrics,
    )

    # Finalny refit meta-klasyfikatora na całym zbiorze OOF do zapisu w .joblib
    all_indices = np.arange(len(df))
    final_fit_ratio = None if canonical_model == "HistGradientBoosting" else best_ratio
    fit_indices = subsample_majority_class(
        indices=all_indices,
        y=y,
        max_majority_ratio=final_fit_ratio,
        seed=seed,
    )
    fitted_best_pipeline = clone(best_pipe_template)
    fitted_best_pipeline.fit(df.iloc[fit_indices], y[fit_indices])

    summary_meta: Dict[str, Any] = {
        "optimized_model": canonical_model,
        "target_metric": metric,
        "best_trial_number": int(best_trial.number),
        "best_score": float(best_trial.value),
        "n_trials": int(n_trials),
        "optimization_time_s": float(opt_elapsed_s),
        "best_params": best_params,
        "best_cv_metrics": best_cv_res.metrics,
        "best_malignant_metrics": best_mal_metrics,
        "best_biopsied_metrics": best_bio_metrics,
        "majority_prior_scale_median": median_prior_scale,
        "majority_class_idx": int(maj_cls_id),
        "prior_calibrated_cv_metrics": prior_calibrated_metrics,
        "fit_samples_final_model": int(len(fit_indices)),
    }

    if verbose:
        m = best_cv_res.metrics
        print(
            f"\n[Optuna BEST] {canonical_model} (trial #{best_trial.number}, {n_trials} trials, "
            f"{opt_elapsed_s:.1f}s) | {metric.upper()}: {m[metric]:.4f} | "
            f"ROC-AUC: {m['roc_auc_ovr']:.4f} | PR-AUC: {m['pr_auc_macro']:.4f} | "
            f"pAUC@80: {best_mal_metrics['malignant_pauc_80_tpr']:.4f} | "
            f"F1: {m['f1_macro']:.4f} | MEL: {m['sensitivity_MEL']:.4f}"
        )
        print(
            f"  [Zero-leakage prior scale={median_prior_scale:.3f}] "
            f"MCC: {prior_calibrated_metrics['mcc']:.4f} | "
            f"F1-macro: {prior_calibrated_metrics['f1_macro']:.4f}"
        )
        print(f"  Najlepsze parametry: {best_params}")

    return study, tuned_result, fitted_best_pipeline, summary_meta


def export_optuna_history(
    study: optuna.Study,
    history_csv_path: Union[str, Path] = PROJECT_ROOT / "reports" / "optuna_history.csv",
    best_params_json_path: Optional[Union[str, Path]] = PROJECT_ROOT / "reports" / "optuna_best_params.json",
    summary_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Optional[Path]]:
    """Eksportuje pełną historię prób Optuny do CSV oraz podsumowanie najlepszych parametrów do JSON."""
    csv_file = Path(history_csv_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)

    trials_df = study.trials_dataframe()
    trials_df.to_csv(csv_file, index=False)

    json_file: Optional[Path] = None
    if best_params_json_path is not None:
        json_file = Path(best_params_json_path)
        json_file.parent.mkdir(parents=True, exist_ok=True)
        payload = summary_meta if summary_meta is not None else {
            "best_trial_number": int(study.best_trial.number),
            "best_score": float(study.best_trial.value),
            "best_params": dict(study.best_trial.params),
        }
        json_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return csv_file, json_file


def save_best_meta_classifier(
    pipeline: Pipeline,
    output_path: Union[str, Path] = PROJECT_ROOT / "models" / "meta_classifier_best.joblib",
) -> Path:
    """Zapisuje finalny wytrenowany potok meta-klasyfikatora Late Fusion do `.joblib`."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_file)
    return out_file


def format_fusion_comparison_markdown(
    baseline_results: Sequence[ModalityEvaluationResult],
    tuned_result: ModalityEvaluationResult,
    optuna_summary: Dict[str, Any],
    oof_path: str,
    metadata_source: str,
    n_samples: int,
    n_groups: int,
    group_col: str,
    class_names: Sequence[str],
    prob_cols: Sequence[str],
    num_meta_cols: Sequence[str],
    cat_meta_cols: Sequence[str],
    n_splits: int,
    model_artifact_path: str,
    optuna_history_path: str,
) -> str:
    """
    Generuje raport Markdown `reports/fusion_comparison.md` zawierający:
    - główną tabelę porównawczą **„Tylko obraz” vs „Tylko klinika” vs „Fuzja”**,
    - szczegółowe porównanie `LogisticRegression`, `SVC` i `RandomForestClassifier` dla każdej modalności,
    - podsumowanie optymalizacji Optuna oraz uzasadnienie treningu stacking na predykcjach OOF.
    """
    target_metric = str(optuna_summary.get("target_metric", "mcc"))

    def _pick_best(mod_key: str) -> Optional[ModalityEvaluationResult]:
        cands = [r for r in baseline_results if r.modality_key == mod_key]
        if not cands:
            return None
        return max(
            cands,
            key=lambda r: (r.metrics.get(target_metric, -1.0), r.metrics.get("roc_auc_ovr", -1.0)),
        )

    best_image = _pick_best("image_only")
    best_clinical = _pick_best("clinical_only")
    best_fusion_base = _pick_best("late_fusion")

    lines: List[str] = [
        "# Porównanie modalności Late Fusion (Stacking + Optuna): Tylko obraz vs Tylko klinika vs Fuzja",
        "",
        "## Protokół eksperymentu (zero-leakage)",
        "",
        f"- **Źródło prawdopodobieństw OOF z CNN:** `{oof_path}` ({len(prob_cols)} cech prawdopodobieństw `prob_*`)",
        f"- **Źródło metadanych klinicznych:** `{metadata_source}`",
        f"- **Liczba próbek ewaluowanych (100% pełne foldy walidacyjne):** **{n_samples:,}**",
        f"- **Liczba unikalnych grup (`{group_col}`):** **{n_groups:,}**",
        f"- **Liczba klas ({len(class_names)}):** {', '.join(f'`{c}`' for c in class_names)}",
        f"- **Metadane kliniczne numeryczne ({len(num_meta_cols)}):** {', '.join(f'`{c}`' for c in num_meta_cols)}",
        f"- **Metadane kliniczne kategoryczne ({len(cat_meta_cols)}):** {', '.join(f'`{c}`' for c in cat_meta_cols)}",
        f"- **Walidacja krzyżowa:** `{n_splits}-fold StratifiedGroupKFold` po `{group_col}` (brak przecieku pacjenta).",
        f"- **Optymalizacja Optuna:** model **`{optuna_summary['optimized_model']}`**, "
        f"cel: maksymalizacja **`{target_metric}`**, liczba prób: **{optuna_summary['n_trials']}**.",
        f"- **Artefakty DoD:** `{model_artifact_path}` oraz `{optuna_history_path}`.",
        "",
        "## Podsumowanie główne: Tylko obraz vs Tylko klinika vs Fuzja",
        "",
        "| Modalność | Najlepszy model | Wymiar (D) | ROC-AUC (OvR) | PR-AUC (macro) | pAUC@80%TPR | MCC | F1 (macro) | Czułość (macro) | Czułość MEL | Specyficzność (macro) | Accuracy |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    summary_rows: List[Tuple[str, ModalityEvaluationResult]] = []
    if best_image is not None:
        summary_rows.append(("**Tylko obraz**", best_image))
    if best_clinical is not None:
        summary_rows.append(("**Tylko klinika**", best_clinical))
    if best_fusion_base is not None:
        summary_rows.append(("**Fuzja (bazowa)**", best_fusion_base))
    summary_rows.append(("**Fuzja (Optuna — najlepszy)**", tuned_result))

    for label, res in summary_rows:
        m = res.metrics
        pauc_str = (
            f"{res.malignant_metrics['malignant_pauc_80_tpr']:.4f}"
            if res.malignant_metrics is not None
            else "—"
        )
        lines.append(
            f"| {label} | {res.classifier_name} | {res.n_input_features} | "
            f"{m['roc_auc_ovr']:.4f} | {m['pr_auc_macro']:.4f} | {pauc_str} | {m['mcc']:.4f} | "
            f"{m['f1_macro']:.4f} | {m['sensitivity_macro']:.4f} | {m['sensitivity_MEL']:.4f} | "
            f"{m['specificity_macro']:.4f} | {m['accuracy']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Pełne porównanie klasyfikatorów (`LogisticRegression`, `SVC`, `RandomForestClassifier`, `HistGradientBoostingClassifier`)",
            "",
            "| Modalność | Klasyfikator | Wymiar (D) | ROC-AUC (OvR) | PR-AUC (macro) | pAUC@80%TPR | MCC | F1 (macro) | Czułość (macro) | Czułość MEL | Specyficzność (macro) | Accuracy | Czas [s] |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for res in [*baseline_results, tuned_result]:
        m = res.metrics
        pauc_str = (
            f"{res.malignant_metrics['malignant_pauc_80_tpr']:.4f}"
            if res.malignant_metrics is not None
            else "—"
        )
        time_str = "—" if res.fit_predict_time_s == 0.0 else f"{res.fit_predict_time_s:.2f}"
        lines.append(
            f"| {res.modality_label} | {res.classifier_name} | {res.n_input_features} | "
            f"{m['roc_auc_ovr']:.4f} | {m['pr_auc_macro']:.4f} | {pauc_str} | {m['mcc']:.4f} | "
            f"{m['f1_macro']:.4f} | {m['sensitivity_macro']:.4f} | {m['sensitivity_MEL']:.4f} | "
            f"{m['specificity_macro']:.4f} | {m['accuracy']:.4f} | {time_str} |"
        )

    # Dodatkowa tabela: Binarna detekcja nowotworów złośliwych (oficjalna metryka Kaggle ISIC 2024)
    if any(res.malignant_metrics is not None for _, res in summary_rows):
        lines.extend(
            [
                "",
                "## Binarna detekcja nowotworów złośliwych (oficjalna metryka Kaggle ISIC 2024: `pAUC@80%TPR`)",
                "",
                "| Modalność | Model | pAUC@80%TPR (max 0.20) | Malignant ROC-AUC | Malignant PR-AUC | Malignant Best MCC |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for label, res in summary_rows:
            if res.malignant_metrics is None:
                continue
            mm = res.malignant_metrics
            lines.append(
                f"| {label} | {res.classifier_name} | {mm['malignant_pauc_80_tpr']:.4f} | "
                f"{mm['malignant_roc_auc']:.4f} | {mm['malignant_pr_auc']:.4f} | "
                f"{mm['malignant_best_mcc']:.4f} |"
            )

    # Dodatkowa tabela: Podzbiór 6 klas po biopsji (bez Benign unspecified — odpowiednik ISIC 2019)
    biopsied_rows = [(label, res) for label, res in summary_rows if res.biopsied_metrics is not None]
    if biopsied_rows:
        n_bio = int(biopsied_rows[0][1].biopsied_metrics.get("n_samples", 0))  # type: ignore[union-attr]
        lines.extend(
            [
                "",
                f"## Ewaluacja wieloklasowa na podzbiorze zmian po biopsji (bez `Benign (unspecified)`, N={n_bio:,} — odpowiednik ISIC 2019)",
                "",
                "| Modalność | Model | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Czułość MEL |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for label, res in biopsied_rows:
            bm = res.biopsied_metrics
            assert bm is not None
            lines.append(
                f"| {label} | {res.classifier_name} | {bm['roc_auc_ovr']:.4f} | "
                f"{bm['pr_auc_macro']:.4f} | {bm['mcc']:.4f} | {bm['f1_macro']:.4f} | "
                f"{bm['sensitivity_MEL']:.4f} |"
            )

    # Podsumowanie Optuny
    base_score = (
        best_fusion_base.metrics.get(target_metric, 0.0) if best_fusion_base is not None else 0.0
    )
    tuned_score = tuned_result.metrics.get(target_metric, 0.0)
    delta_score = tuned_score - base_score

    prior_cal_lines: List[str] = []
    if "prior_calibrated_cv_metrics" in optuna_summary:
        pcm = optuna_summary["prior_calibrated_cv_metrics"]
        med_scale = float(optuna_summary.get("majority_prior_scale_median", 1.0))
        prior_cal_lines.append(
            f"- **Zero-leakage kalibracja progu klasy dominującej (`scale={med_scale:.3f}`):** "
            f"MCC = **`{pcm['mcc']:.4f}`**, F1 (macro) = **`{pcm['f1_macro']:.4f}`**, "
            f"Czułość MEL = `{pcm['sensitivity_MEL']:.4f}`"
        )

    lines.extend(
        [
            "",
            "## Wyniki optymalizacji hiperparametrów (Optuna)",
            "",
            f"- **Wybrany model:** `{optuna_summary['optimized_model']}`",
            f"- **Metryka docelowa:** `{target_metric}`",
            f"- **Najlepsza próba:** `trial #{optuna_summary['best_trial_number']}` z `{optuna_summary['n_trials']}` prób "
            f"(czas strojenia: `{optuna_summary['optimization_time_s']:.2f}s`)",
            f"- **Wynik przed vs po Optunie (`{target_metric}`):** `{base_score:.4f}` → **`{tuned_score:.4f}`** (`{delta_score:+.4f}`)",
            *prior_cal_lines,
            f"- **Najlepsze hiperparametry:** `{json.dumps(optuna_summary['best_params'], ensure_ascii=False)}`",
            f"- **Historia wszystkich prób:** `{optuna_history_path}`",
            "",
            "## Metodologia Stacking i wnioski kliniczne",
            "",
            "1. **Dlaczego trenujemy meta-klasyfikator wyłącznie na predykcjach Out-Of-Fold (OOF):** "
            "gdyby meta-model (`LogisticRegression`, `SVC`, `RandomForest`) był trenowany na prawdopodobieństwach "
            "wygenerowanych przez sieć CNN na jej własnym zbiorze treningowym, predykcje obrazu byłyby sztucznie "
            "pewne (przeuczone). Meta-klasyfikator nauczyłby się ślepo ufać wyjściu sieci CNN i całkowicie zignorowałby "
            "metadane kliniczne pacjenta (wiek, średnicę zmiany, lokalizację). Trening na predykcjach **OOF** "
            "odzwierciedla rzeczywisty poziom niepewności sieci na niewidzianych pacjentach i pozwala uczciwie połączyć "
            "sygnał wizyjny z klinicznym.",
            "2. **Wartość dodana fuzji multimodalnej:** same metadane kliniczne (*Tylko klinika*) dostarczają istotnej "
            "informacji ryzyka a priori (wiek, wielkość zmiany, lokalizacja anatomiczna), jednak mają ograniczoną "
            "zdolność rozróżniania podtypów morfologicznych. Połączenie prawdopodobieństw CNN z metadanymi w **Late Fusion** "
            "oraz dostrojenie hiperparametrów w **Optunie** pozwala zrównoważyć kompromis między precyzją (MCC/F1) "
            "a kliniczną czułością wykrywania czerniaka (`sensitivity_MEL`).",
            "",
        ]
    )

    return "\n".join(lines).rstrip() + "\n"


def save_fusion_comparison_report(
    markdown_content: str,
    output_path: Union[str, Path] = PROJECT_ROOT / "reports" / "fusion_comparison.md",
) -> Path:
    """Zapisuje raport porównawczy Late Fusion do pliku Markdown."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(markdown_content, encoding="utf-8")
    return out_file


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Late Fusion (Stacking OOF CNN + metadane kliniczne) z porównaniem "
            "LogisticRegression, SVC i RandomForest oraz optymalizacją Optuna."
        )
    )
    parser.add_argument(
        "--oof-path",
        type=str,
        default=str(PROJECT_ROOT / "models" / "oof_densenet121_fold_0.parquet"),
        help="Ścieżka do pliku OOF .parquet (fallback na models/oof_densenet121_mock.parquet).",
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
        help="Ścieżka do pliku class_weights.json (kanoniczne nazwy klas).",
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=list(VALID_OPTUNA_METRICS),
        default="mcc",
        help="Metryka optymalizowana przez Optunę: 'mcc' (domyślnie) lub 'f1_macro'.",
    )
    parser.add_argument(
        "--optimize-model",
        type=str,
        default="auto",
        help=(
            "Model do strojenia w Optunie ('auto' wybiera najlepszy z bazowego Late Fusion, "
            "lub jawnie: 'LogisticRegression', 'SVC', 'RandomForest', 'HistGradientBoosting')."
        ),
    )
    parser.add_argument(
        "--no-tbp-features",
        action="store_true",
        help="Wyłącza dołączanie przedbiopsyjnych cech morfometrycznych 3D-TBP (tbp_lv_*).",
    )
    parser.add_argument(
        "--no-ugly-duckling",
        action="store_true",
        help="Wyłącza bezwyciekowe cechy wewnątrzpacjenckie 'Ugly Duckling' (*_pat_z, patient_lesion_count).",
    )
    parser.add_argument(
        "--no-gbdt",
        action="store_true",
        help="Wyłącza regularyzowany HistGradientBoostingClassifier (GBDT na 100%% próbek).",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=30,
        help="Liczba prób optymalizacji Optuna (domyślnie: 30).",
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
            "Bazowy maksymalny stosunek klasy dominującej do mniejszościowych w treningu foldu "
            "(domyślnie: 5.0; <= 0 wyłącza podpróbkowanie). Walidacja zawsze na 100%% foldu."
        ),
    )
    parser.add_argument(
        "--no-tune-majority-ratio",
        action="store_true",
        help="Wyłącza strojenie proporcji klasy dominującej w Optunie.",
    )
    parser.add_argument(
        "--rf-estimators",
        type=int,
        default=200,
        help="Bazowa liczba drzew dla RandomForestClassifier przed Optuną (domyślnie: 200).",
    )
    parser.add_argument(
        "--output-model",
        type=str,
        default=str(PROJECT_ROOT / "models" / "meta_classifier_best.joblib"),
        help="Ścieżka zapisu najlepszego meta-klasyfikatora (.joblib, DoD).",
    )
    parser.add_argument(
        "--optuna-history",
        type=str,
        default=str(PROJECT_ROOT / "reports" / "optuna_history.csv"),
        help="Ścieżka eksportu historii prób Optuny (.csv, DoD).",
    )
    parser.add_argument(
        "--optuna-best-params",
        type=str,
        default=str(PROJECT_ROOT / "reports" / "optuna_best_params.json"),
        help="Ścieżka eksportu najlepszych parametrów Optuny (.json).",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default=str(PROJECT_ROOT / "reports" / "fusion_comparison.md"),
        help="Ścieżka docelowa tabeli porównawczej Markdown (DoD).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Ziarno losowości dla pełnej powtarzalności (domyślnie: 42).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Path]:
    args = parse_args(argv)

    oof_path = Path(args.oof_path)
    if not oof_path.is_file():
        mock_fallback = PROJECT_ROOT / "models" / "oof_densenet121_mock.parquet"
        if mock_fallback.is_file():
            print(f"[WARN] Nie znaleziono {oof_path}. Używam pliku mock: {mock_fallback}")
            oof_path = mock_fallback
        else:
            raise FileNotFoundError(
                f"Nie znaleziono pliku OOF Parquet ({oof_path}) ani mocka ({mock_fallback}). "
                "Wygeneruj plik mock komendą: python -m src.models.extract_features --mock"
            )

    (
        merged_df,
        _image_feat_cols,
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
        include_tbp_features=not args.no_tbp_features,
        add_ugly_duckling=not args.no_ugly_duckling,
    )

    max_maj_ratio = args.max_majority_ratio if args.max_majority_ratio > 0 else None
    y = merged_df["y_true"].to_numpy(dtype=int)
    groups = merged_df[group_col].astype(str).to_numpy()
    splits = build_cv_splits(y=y, groups=groups, n_splits=args.n_splits, seed=args.seed)
    n_groups = int(merged_df[group_col].nunique())

    print(
        f"Wczytano dane Late Fusion: {len(merged_df):,} próbek, {n_groups:,} grup ({group_col}), "
        f"{len(prob_cols)} prawdopodobieństw CNN, {len(num_meta_cols)} metadanych num. + "
        f"{len(cat_meta_cols)} kat."
    )

    classifiers = get_late_fusion_classifiers(
        seed=args.seed,
        rf_estimators=args.rf_estimators,
        include_gbdt=not args.no_gbdt,
    )

    oof_stem_lower = oof_path.stem.lower()
    if "efficientnet" in oof_stem_lower:
        cnn_baseline_name = "EfficientNet-B4 Softmax (OOF)"
    elif "densenet" in oof_stem_lower:
        cnn_baseline_name = "DenseNet-121 Softmax (OOF)"
    else:
        cnn_baseline_name = "CNN Softmax (OOF)"

    baseline_results = evaluate_modalities_benchmark(
        df=merged_df,
        prob_cols=prob_cols,
        num_meta_cols=num_meta_cols,
        cat_meta_cols=cat_meta_cols,
        class_names=class_names,
        splits=splits,
        classifiers=classifiers,
        max_majority_ratio=max_maj_ratio,
        seed=args.seed,
        verbose=True,
        cnn_baseline_name=cnn_baseline_name,
    )

    if args.optimize_model.strip().lower() == "auto":
        best_base = select_best_fusion_classifier(baseline_results, metric=args.metric)
        target_model_name = best_base.classifier_name
    else:
        target_model_name = CANONICAL_MODEL_KEYS.get(
            args.optimize_model.strip().lower(), args.optimize_model
        )

    print(
        f"\n===== START OPTYMALIZACJI OPTUNA: {target_model_name} "
        f"(metryka={args.metric}, n_trials={args.n_trials}) ====="
    )

    study, tuned_result, fitted_best_pipeline, optuna_summary = optimize_late_fusion_with_optuna(
        df=merged_df,
        prob_cols=prob_cols,
        num_meta_cols=num_meta_cols,
        cat_meta_cols=cat_meta_cols,
        class_names=class_names,
        splits=splits,
        model_name=target_model_name,
        metric=args.metric,
        n_trials=args.n_trials,
        max_majority_ratio=max_maj_ratio,
        tune_majority_ratio=not args.no_tune_majority_ratio,
        seed=args.seed,
        verbose=True,
    )

    saved_model = save_best_meta_classifier(fitted_best_pipeline, output_path=args.output_model)
    saved_history, saved_params = export_optuna_history(
        study=study,
        history_csv_path=args.optuna_history,
        best_params_json_path=args.optuna_best_params,
        summary_meta=optuna_summary,
    )

    def _rel_display(path_str: Union[str, Path]) -> str:
        try:
            return str(Path(path_str).resolve().relative_to(PROJECT_ROOT.resolve()))
        except (ValueError, OSError):
            return str(path_str)

    report_md = format_fusion_comparison_markdown(
        baseline_results=baseline_results,
        tuned_result=tuned_result,
        optuna_summary=optuna_summary,
        oof_path=_rel_display(oof_path),
        metadata_source=_rel_display(metadata_source),
        n_samples=len(merged_df),
        n_groups=n_groups,
        group_col=group_col,
        class_names=class_names,
        prob_cols=prob_cols,
        num_meta_cols=num_meta_cols,
        cat_meta_cols=cat_meta_cols,
        n_splits=len(splits),
        model_artifact_path=_rel_display(saved_model),
        optuna_history_path=_rel_display(saved_history),
    )
    saved_report = save_fusion_comparison_report(report_md, output_path=args.output_report)

    print(f"\n[SUCCESS] Zapisano meta-klasyfikator: {saved_model}")
    print(f"[SUCCESS] Zapisano historię Optuny: {saved_history}")
    if saved_params is not None:
        print(f"[SUCCESS] Zapisano najlepsze parametry: {saved_params}")
    print(f"[SUCCESS] Zapisano raport porównawczy: {saved_report}")

    return {
        "model": saved_model,
        "optuna_history": saved_history,
        "optuna_best_params": saved_params if saved_params is not None else saved_history,
        "report": saved_report,
    }


if __name__ == "__main__":
    main()
