#!/usr/bin/env python3
"""
Skrypt przygotowania danych i podziałów walidacyjnych dla zbioru ISIC 2024 (Issue #14).

Realizuje:
1. Filtrowanie klas poniżej ustalonej minimalnej liczności (`filter_classes_by_min_count`).
2. Podział `StratifiedGroupKFold` eliminujący wyciek danych tego samego pacjenta/zmiany
   między foldami oraz wydzielający chroniony `test_set` (`create_stratified_group_splits`).
3. Imputację medycznych braków MNAR (mediana wieku i dominanta płci wyliczane wyłącznie
   na zbiorze treningowym + flagi `age_is_missing` i `sex_is_missing`, zero leakage).
4. Wyznaczenie i zapis wag klas za pomocą `sklearn.utils.class_weight.compute_class_weight`
   do pliku `class_weights.json`.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_raw_isic_metadata(raw_dir: Union[str, Path] = PROJECT_ROOT / "data" / "raw") -> pd.DataFrame:
    """
    Wczytuje i łączy surowe pliki metadanych ISIC 2024 (`metadata.csv`,
    `ISIC_2024_Training_Supplement.csv`, `ISIC_2024_Training_GroundTruth.csv`) po `isic_id`.

    Dla rekordów z brakiem `lesion_id` przypisuje unikalny identyfikator na podstawie `isic_id`,
    dzięki czemu kolumna `lesion_id` jest zawsze kompletna i gotowa do weryfikacji braku wycieku.
    """
    raw_path = Path(raw_dir)
    meta_path = raw_path / "ISIC_2024_Training_Input" / "metadata.csv"
    sup_path = raw_path / "ISIC_2024_Training_Supplement.csv"
    gt_path = raw_path / "ISIC_2024_Training_GroundTruth.csv"

    missing = [str(p) for p in (meta_path, sup_path, gt_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Brak wymaganych plików metadanych ISIC 2024:\n"
            + "\n".join(f"  - {m}" for m in missing)
            + "\nUruchom najpierw: python src/data/download_data.py --metadata-only"
        )

    meta_df = pd.read_csv(meta_path, low_memory=False)
    sup_df = pd.read_csv(sup_path, low_memory=False)
    gt_df = pd.read_csv(gt_path, low_memory=False)

    df = meta_df.merge(sup_df, on="isic_id", how="inner")
    df = df.merge(gt_df, on="isic_id", how="inner")

    if "lesion_id" not in df.columns:
        df["lesion_id"] = df["isic_id"].astype(str)
    else:
        df["lesion_id"] = df["lesion_id"].fillna(df["isic_id"]).astype(str)

    return df


def filter_classes_by_min_count(
    df: pd.DataFrame,
    target_col: str = "iddx_1",
    min_samples: int = 50,
    fill_missing_label: Optional[str] = None,
) -> pd.DataFrame:
    """
    Zostawia wyłącznie klasy, których liczność wynosi co najmniej `min_samples`.

    Args:
        df (pd.DataFrame): Ramka metadanych.
        target_col (str): Nazwa kolumny z etykietą klasy (np. `'iddx_1'`, `'iddx_2'` lub `'iddx_3'`).
        min_samples (int): Minimalna wymagana liczba przykładów w klasie.
        fill_missing_label (str, optional): Jeśli podano (np. `'Benign (unspecified)'`),
            uzupełnia braki w `target_col` tą etykietą (dla rekordów `iddx_1 == 'Benign'`,
            jeśli kolumna `iddx_1` istnieje), zachowując wszystkie zdjęcia łagodne w treningu
            wieloklasowym.

    Returns:
        pd.DataFrame: Przefiltrowana kopia ramki danych (ze zresetowanym indeksem).

    Raises:
        ValueError: Gdy kolumna nie istnieje lub po filtrowaniu nie zostają żadne klasy.
    """
    if target_col not in df.columns:
        raise ValueError(f"Brak kolumny docelowej '{target_col}' w ramce danych.")

    work_df = df.copy()
    if fill_missing_label is not None:
        if "iddx_1" in work_df.columns and target_col != "iddx_1":
            benign_missing_mask = work_df[target_col].isna() & (
                work_df["iddx_1"].astype(str).str.strip() == "Benign"
            )
            work_df.loc[benign_missing_mask, target_col] = fill_missing_label
        else:
            work_df[target_col] = work_df[target_col].fillna(fill_missing_label)

    valid_df = work_df.dropna(subset=[target_col]).copy()
    counts = valid_df[target_col].value_counts()
    valid_classes = counts[counts >= min_samples].index.tolist()

    if not valid_classes:
        raise ValueError(
            f"Żadna klasa w kolumnie '{target_col}' nie ma co najmniej {min_samples} próbek."
        )

    filtered = valid_df[valid_df[target_col].isin(valid_classes)].reset_index(drop=True)
    return filtered


def create_stratified_group_splits(
    df: pd.DataFrame,
    target_col: str = "iddx_1",
    group_col: Optional[str] = None,
    n_splits: int = 5,
    test_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Dzieli dane z użyciem `StratifiedGroupKFold`, chroniąc wydzielony `test_set`
    oraz eliminując wyciek zdjęć tej samej zmiany (`lesion_id`) i pacjenta (`patient_id`)
    między foldami.

    Konwencja przypisywania kolumn:
    - `split`: `'test'` dla chronionego zbioru testowego, `'train_val'` dla puli walidacji krzyżowej.
    - `fold`: `-1` dla `test_set`, `0 .. n_splits-1` dla foldów walidacji krzyżowej.
    - `target`: deterministycznie zakodowana etykieta numeryczna (`0 .. C-1`).

    Args:
        df (pd.DataFrame): Przefiltrowana ramka danych.
        target_col (str): Kolumna z etykietą klasy do stratyfikacji.
        group_col (str, optional): Kolumna grupująca. Domyślnie `'patient_id'` jeśli obecna
            (co automatycznie gwarantuje rozłączność zarówno `patient_id`, jak i `lesion_id`),
            a w przeciwnym razie `'lesion_id'`.
        n_splits (int): Liczba foldów walidacji krzyżowej w puli `train_val`.
        test_splits (int): Liczba podziałów do wydzielenia chronionego `test_set`
            (np. `5` oznacza ok. 20% danych w `test_set`).
        random_state (int): Ziarno losowości dla pełnej powtarzalności.

    Returns:
        pd.DataFrame: Kopia ramki z przypisanymi kolumnami `split`, `fold` i `target`.
    """
    result = df.copy().reset_index(drop=True)

    # Upewnienie się, że kolumna lesion_id istnieje i nie ma braków
    if "lesion_id" not in result.columns:
        fallback_ids = (
            result["isic_id"].astype(str)
            if "isic_id" in result.columns
            else pd.Series([f"lesion_{i}" for i in range(len(result))], index=result.index)
        )
        result["lesion_id"] = fallback_ids
    else:
        fallback_ids = (
            result["isic_id"].astype(str)
            if "isic_id" in result.columns
            else pd.Series([f"lesion_{i}" for i in range(len(result))], index=result.index)
        )
        result["lesion_id"] = result["lesion_id"].fillna(fallback_ids).astype(str)

    if group_col is None:
        effective_group_col = "patient_id" if "patient_id" in result.columns else "lesion_id"
    else:
        if group_col not in result.columns:
            raise ValueError(f"Brak kolumny grupującej '{group_col}' w ramce danych.")
        effective_group_col = group_col

    # Deterministyczne mapowanie klas do liczb całkowitych 0..C-1
    sorted_classes = sorted(result[target_col].unique().tolist(), key=str)
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(sorted_classes)}
    result["target"] = result[target_col].map(class_to_idx).astype(int)

    # 1. Wydzielenie chronionego test_set (fold 0 z podziału na test_splits grup)
    outer_sgkf = StratifiedGroupKFold(
        n_splits=test_splits,
        shuffle=True,
        random_state=random_state,
    )
    train_val_idx, test_idx = next(
        outer_sgkf.split(result, result["target"], groups=result[effective_group_col])
    )

    result["split"] = "train_val"
    result["fold"] = -1
    result.loc[test_idx, "split"] = "test"
    result.loc[test_idx, "fold"] = -1

    # 2. Podział puli train_val na n_splits foldów StratifiedGroupKFold
    train_val_df = result.iloc[train_val_idx]
    inner_sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    for fold_num, (_, val_rel_idx) in enumerate(
        inner_sgkf.split(
            train_val_df,
            train_val_df["target"],
            groups=train_val_df[effective_group_col],
        )
    ):
        val_abs_idx = train_val_df.index[val_rel_idx]
        result.loc[val_abs_idx, "fold"] = fold_num

    # Weryfikacja braku wycieku (zero leakage) na poziomie lesion_id oraz effective_group_col
    test_lesions = set(result.loc[result["split"] == "test", "lesion_id"])
    train_val_lesions = set(result.loc[result["split"] == "train_val", "lesion_id"])
    assert train_val_lesions.isdisjoint(test_lesions), (
        "Wykryto wyciek lesion_id między train_val a test_set!"
    )

    for fold_num in range(n_splits):
        val_mask = (result["split"] == "train_val") & (result["fold"] == fold_num)
        train_mask = (result["split"] == "train_val") & (result["fold"] != fold_num)
        train_lesions = set(result.loc[train_mask, "lesion_id"])
        val_lesions = set(result.loc[val_mask, "lesion_id"])
        assert train_lesions.isdisjoint(val_lesions), (
            f"Wykryto wyciek lesion_id w foldzie {fold_num}!"
        )

    return result


def impute_clinical_features(
    train_df: pd.DataFrame,
    val_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
    age_col: str = "age_approx",
    sex_col: str = "sex",
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame], Dict[str, Any]]:
    """
    Imputuje medyczne braki danych (MNAR) z zachowaniem rygoru zero leakage:
    wylicza medianę wieku oraz najczęstszą wartość płci (dominantę) WYŁĄCZNIE na `train_df`,
    a następnie stosuje te same statystyki do `val_df` i `test_df`.

    Dodaje binarne flagi braków:
    - `age_is_missing` (1 jeśli pierwotnie brakowało wieku, 0 w przeciwnym razie),
    - `sex_is_missing` (1 jeśli pierwotnie brakowało płci, 0 w przeciwnym razie).

    Args:
        train_df (pd.DataFrame): Zbiór treningowy (jedyne źródło statystyk imputacji).
        val_df (pd.DataFrame, optional): Zbiór walidacyjny.
        test_df (pd.DataFrame, optional): Zbiór testowy.
        age_col (str): Nazwa kolumny z wiekiem pacjenta (domyślnie `'age_approx'`).
        sex_col (str): Nazwa kolumny z płcią pacjenta (domyślnie `'sex'`).

    Returns:
        tuple: `(train_imputed, val_imputed, test_imputed, imputation_stats)`
    """
    if age_col not in train_df.columns:
        raise ValueError(f"Brak kolumny wieku '{age_col}' w train_df.")
    if sex_col not in train_df.columns:
        raise ValueError(f"Brak kolumny płci '{sex_col}' w train_df.")

    # Wyliczenie statystyk WYŁĄCZNIE na zbiorze treningowym (zero leakage)
    age_median_raw = train_df[age_col].median()
    age_median = float(age_median_raw) if pd.notna(age_median_raw) else 0.0

    sex_modes = train_df[sex_col].dropna().mode()
    sex_mode = str(sex_modes.iloc[0]) if len(sex_modes) > 0 else "unknown"

    stats: Dict[str, Any] = {
        "age_median": age_median,
        "sex_mode": sex_mode,
    }

    def _apply(frame: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if frame is None:
            return None
        out = frame.copy()
        out["age_is_missing"] = out[age_col].isna().astype(int)
        out["sex_is_missing"] = out[sex_col].isna().astype(int)
        out[age_col] = out[age_col].fillna(age_median)
        out[sex_col] = out[sex_col].fillna(sex_mode)
        return out

    return _apply(train_df), _apply(val_df), _apply(test_df), stats


def get_fold_splits(
    splits_df: pd.DataFrame,
    fold_idx: int,
    age_col: str = "age_approx",
    sex_col: str = "sex",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Zwraca rozłączne ramki `(train_df, val_df, test_df)` dla zadanego foldu `fold_idx`
    z rygorystyczną, fold-specyficzną imputacją zero-leakage (statystyki liczone
    WYŁĄCZNIE na `fold != fold_idx`, z pełną izolacją `val_df` i chronionego `test_df`).

    Jeśli w `splits_df` zapisano już zaimputowane kolumny wraz z flagami `age_is_missing` /
    `sex_is_missing`, funkcja przed ponownym dopasowaniem mediany i dominanty przywraca `NaN`
    w miejscach pierwotnych braków, eliminując jakikolwiek przeciek między foldami CV.
    """
    if "split" not in splits_df.columns or "fold" not in splits_df.columns:
        raise ValueError("Ramka splits_df musi zawierać kolumny 'split' oraz 'fold'.")

    work_df = splits_df.copy()
    if "age_is_missing" in work_df.columns and age_col in work_df.columns:
        work_df.loc[work_df["age_is_missing"] == 1, age_col] = np.nan
    if "sex_is_missing" in work_df.columns and sex_col in work_df.columns:
        work_df.loc[work_df["sex_is_missing"] == 1, sex_col] = np.nan

    train_val = work_df[work_df["split"] == "train_val"]
    test_df = work_df[work_df["split"] == "test"]

    available_folds = sorted(train_val["fold"].unique().tolist())
    if fold_idx not in available_folds:
        raise ValueError(
            f"Nieprawidłowy fold_idx={fold_idx}. Dostępne foldy: {available_folds}."
        )

    train_df = train_val[train_val["fold"] != fold_idx]
    val_df = train_val[train_val["fold"] == fold_idx]

    assert set(train_df["lesion_id"]).isdisjoint(set(val_df["lesion_id"])), (
        f"Wykryto wyciek lesion_id między train a val w foldzie {fold_idx}!"
    )
    assert set(train_df["lesion_id"]).isdisjoint(set(test_df["lesion_id"])), (
        "Wykryto wyciek lesion_id między train a test_set!"
    )

    tr_imp, val_imp, te_imp, stats = impute_clinical_features(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        age_col=age_col,
        sex_col=sex_col,
    )
    assert val_imp is not None and te_imp is not None
    return tr_imp.reset_index(drop=True), val_imp.reset_index(drop=True), te_imp.reset_index(drop=True), stats


def compute_and_save_class_weights(
    y_train: Sequence[Any],
    output_path: Union[str, Path],
    class_to_idx: Optional[Dict[str, int]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Wylicza zrównoważone wagi klas za pomocą `sklearn.utils.class_weight.compute_class_weight`
    (wyłącznie na etykietach treningowych) i zapisuje słownik wag do pliku JSON.

    Args:
        y_train (Sequence): Wektor etykiet klas ze zbioru treningowego.
        output_path (str lub Path): Ścieżka docelowa pliku `class_weights.json`.
        class_to_idx (Dict[str, int], optional): Mapowanie nazw klas na indeksy całkowite.

    Returns:
        dict: Zapisany słownik zawierający wagi klas i metadane liczności.
    """
    y_arr = np.asarray(y_train)
    unique_classes = np.unique(y_arr)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=y_arr,
    )

    weights_by_class: Dict[str, float] = {
        str(cls): float(w) for cls, w in zip(unique_classes, weights)
    }

    counts_series = pd.Series(y_arr).value_counts()
    train_counts: Dict[str, int] = {
        str(cls): int(counts_series[cls]) for cls in unique_classes
    }

    payload: Dict[str, Any] = {
        "strategy": "balanced",
        "weights_by_class": weights_by_class,
        "train_class_counts": train_counts,
    }

    if class_to_idx is not None:
        sorted_mapping = dict(sorted(class_to_idx.items(), key=lambda kv: int(kv[1])))
        payload["class_to_idx"] = {str(k): int(v) for k, v in sorted_mapping.items()}
        payload["weights_by_index"] = {
            str(sorted_mapping[str(cls)]): float(w)
            for cls, w in zip(unique_classes, weights)
            if str(cls) in sorted_mapping
        }

    if extra_metadata:
        payload.update(extra_metadata)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, mode="w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)

    return payload


def run_split_pipeline(
    raw_dir: Union[str, Path] = PROJECT_ROOT / "data" / "raw",
    output_dir: Union[str, Path] = PROJECT_ROOT / "data" / "processed",
    target_col: str = "iddx_1",
    min_samples: int = 50,
    n_splits: int = 5,
    test_splits: int = 5,
    random_state: int = 42,
    fill_missing_benign: bool = False,
    missing_benign_label: str = "Benign (unspecified)",
) -> Tuple[Path, Path]:
    """
    Uruchamia kompletny potok przygotowania podziałów i zapisu artefaktów:
    - `splits_metadata.csv`
    - `class_weights.json`
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Wczytywanie metadanych ISIC 2024 z: {raw_dir}")
    df = load_raw_isic_metadata(raw_dir)
    print(f"[INFO] Wczytano {len(df):,} rekordów.")

    filtered_df = filter_classes_by_min_count(
        df,
        target_col=target_col,
        min_samples=min_samples,
        fill_missing_label=(missing_benign_label if fill_missing_benign else None),
    )
    print(
        f"[INFO] Po filtrowaniu (min_samples={min_samples}, target='{target_col}'): "
        f"{len(filtered_df):,} rekordów, klasy: {filtered_df[target_col].value_counts().to_dict()}"
    )

    splits_df = create_stratified_group_splits(
        filtered_df,
        target_col=target_col,
        n_splits=n_splits,
        test_splits=test_splits,
        random_state=random_state,
    )

    # Imputacja zero-leakage: statystyki wyliczone na train_val, zastosowane na test_set
    # (Uwaga: podczas treningu konkretnego foldu k należy wywołać impute_clinical_features
    # oddzielnie na train_k -> val_k, test_set, co gwarantuje brak przecieku także między foldami.)
    train_val_df = splits_df[splits_df["split"] == "train_val"]
    test_df = splits_df[splits_df["split"] == "test"]
    train_val_imp, _, test_imp, imp_stats = impute_clinical_features(
        train_df=train_val_df,
        val_df=None,
        test_df=test_df,
    )
    final_df = pd.concat([train_val_imp, test_imp], axis=0).sort_index().reset_index(drop=True)

    print(
        f"[INFO] Imputacja MNAR (wyłącznie z puli treningowej): "
        f"age_median={imp_stats['age_median']}, sex_mode='{imp_stats['sex_mode']}'"
    )

    # Zapis splits_metadata.csv
    splits_path = out_dir / "splits_metadata.csv"
    final_df.to_csv(splits_path, index=False)
    print(f"[INFO] Zapisano podziały do: {splits_path}")

    # Obliczenie i zapis wag klas (wyłącznie z puli train_val oraz osobno dla każdego foldu treningowego)
    class_to_idx = dict(
        sorted(
            final_df[[target_col, "target"]]
            .drop_duplicates()
            .set_index(target_col)["target"]
            .to_dict()
            .items(),
            key=lambda kv: int(kv[1]),
        )
    )

    weights_per_fold: Dict[str, Dict[str, float]] = {}
    for fold_num in range(n_splits):
        y_fold_train = train_val_df.loc[train_val_df["fold"] != fold_num, target_col].values
        fold_classes = np.unique(y_fold_train)
        fold_w = compute_class_weight(
            class_weight="balanced",
            classes=fold_classes,
            y=y_fold_train,
        )
        weights_per_fold[f"fold_{fold_num}"] = {
            str(cls): float(w) for cls, w in zip(fold_classes, fold_w)
        }

    weights_path = out_dir / "class_weights.json"
    weights_payload = compute_and_save_class_weights(
        y_train=train_val_df[target_col].values,
        output_path=weights_path,
        class_to_idx=class_to_idx,
        extra_metadata={"weights_per_fold": weights_per_fold},
    )
    print(f"[INFO] Zapisano wagi klas do: {weights_path}")
    print(f"[INFO] Wagi klas: {weights_payload['weights_by_class']}")

    # Jawna weryfikacja DoD dla foldu 0
    val_0 = final_df[(final_df["split"] == "train_val") & (final_df["fold"] == 0)]
    train_0 = final_df[(final_df["split"] == "train_val") & (final_df["fold"] != 0)]
    is_disjoint = set(train_0["lesion_id"]).isdisjoint(set(val_0["lesion_id"]))
    assert is_disjoint is True
    print(f"[OK] Asercja DoD set(train_df['lesion_id']).isdisjoint(set(val_df['lesion_id'])) == {is_disjoint}")

    return splits_path, weights_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filtrowanie klas, imputacja MNAR, podział StratifiedGroupKFold oraz zapis class_weights.json."
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "raw"),
        help="Katalog z surowymi plikami CSV ISIC 2024.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "processed"),
        help="Katalog wyjściowy na splits_metadata.csv oraz class_weights.json.",
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default="iddx_1",
        help="Kolumna z etykietą klasy (domyślnie: iddx_1).",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=50,
        help="Minimalna liczność klasy zachowywanej w zbiorze (domyślnie: 50).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Liczba foldów walidacji krzyżowej StratifiedGroupKFold (domyślnie: 5).",
    )
    parser.add_argument(
        "--test-splits",
        type=int,
        default=5,
        help="Liczba podziałów do wydzielenia chronionego test_set (domyślnie: 5 -> ~20%% test).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Ziarno losowości (domyślnie: 42).",
    )
    parser.add_argument(
        "--fill-missing-benign",
        action="store_true",
        help="Zachowuje nieopisane zmiany łagodne (NaN w iddx_2/iddx_3) jako osobną klasę 'Benign (unspecified)'.",
    )
    parser.add_argument(
        "--missing-benign-label",
        type=str,
        default="Benign (unspecified)",
        help="Nazwa klasy dla nieopisanych zmian łagodnych przy --fill-missing-benign.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_split_pipeline(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        target_col=args.target_col,
        min_samples=args.min_samples,
        n_splits=args.n_splits,
        test_splits=args.test_splits,
        random_state=args.seed,
        fill_missing_benign=args.fill_missing_benign,
        missing_benign_label=args.missing_benign_label,
    )


if __name__ == "__main__":
    main()
