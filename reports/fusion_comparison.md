# Porównanie modalności Late Fusion (Stacking + Optuna): Tylko obraz vs Tylko klinika vs Fuzja

## Protokół eksperymentu (zero-leakage)

- **Źródło prawdopodobieństw OOF z CNN:** `models/oof_densenet121_fold_0.parquet` (7 cech prawdopodobieństw `prob_*`)
- **Źródło metadanych klinicznych:** `data/processed/splits_metadata.csv`
- **Liczba próbek ewaluowanych (100% pełne foldy walidacyjne):** **64,157**
- **Liczba unikalnych grup (`patient_id`):** **167**
- **Liczba klas (7):** `Benign (unspecified)`, `Benign epidermal proliferations`, `Benign melanocytic proliferations`, `Indeterminate melanocytic proliferations`, `Malignant adnexal epithelial proliferations - Follicular`, `Malignant epidermal proliferations`, `Malignant melanocytic proliferations (Melanoma)`
- **Metadane kliniczne numeryczne (4):** `age_approx`, `clin_size_long_diam_mm`, `age_is_missing`, `sex_is_missing`
- **Metadane kliniczne kategoryczne (2):** `sex`, `anatom_site_general`
- **Walidacja krzyżowa:** `5-fold StratifiedGroupKFold` po `patient_id` (brak przecieku pacjenta).
- **Optymalizacja Optuna:** model **`Random Forest`**, cel: maksymalizacja **`mcc`**, liczba prób: **30**.
- **Artefakty DoD:** `models/meta_classifier_best.joblib` oraz `reports/optuna_history.csv`.

## Podsumowanie główne: Tylko obraz vs Tylko klinika vs Fuzja

| Modalność | Najlepszy model | Wymiar (D) | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Czułość (macro) | Czułość MEL | Specyficzność (macro) | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tylko obraz** | DenseNet-121 Softmax (OOF) | 7 | 0.8700 | 0.1530 | 0.0704 | 0.1582 | 0.2962 | 0.2400 | 0.9122 | 0.9539 |
| **Tylko klinika** | Random Forest | 11 | 0.6927 | 0.1439 | 0.0294 | 0.1280 | 0.2044 | 0.2000 | 0.9081 | 0.7861 |
| **Fuzja (bazowa)** | Random Forest | 18 | 0.8636 | 0.1479 | 0.0597 | 0.1403 | 0.3196 | 0.2800 | 0.9349 | 0.8665 |
| **Fuzja (Optuna — najlepszy)** | Random Forest (Optuna) | 18 | 0.8773 | 0.1518 | 0.0696 | 0.1465 | 0.3336 | 0.2400 | 0.9332 | 0.9047 |

## Pełne porównanie klasyfikatorów (`LogisticRegression`, `SVC`, `RandomForestClassifier`)

| Modalność | Klasyfikator | Wymiar (D) | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Czułość (macro) | Czułość MEL | Specyficzność (macro) | Accuracy | Czas [s] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tylko obraz | DenseNet-121 Softmax (OOF) | 7 | 0.8700 | 0.1530 | 0.0704 | 0.1582 | 0.2962 | 0.2400 | 0.9122 | 0.9539 | — |
| Tylko obraz | Logistic Regression | 7 | 0.7558 | 0.1466 | 0.0330 | 0.1113 | 0.3275 | 0.2000 | 0.9268 | 0.6011 | 0.12 |
| Tylko obraz | SVC | 7 | 0.7569 | 0.1457 | 0.0091 | 0.1491 | 0.1570 | 0.0000 | 0.8579 | 0.9966 | 1.44 |
| Tylko obraz | Random Forest | 7 | 0.8275 | 0.1462 | 0.0537 | 0.1369 | 0.3034 | 0.1600 | 0.9319 | 0.8456 | 1.14 |
| Tylko klinika | Logistic Regression | 11 | 0.6306 | 0.1438 | 0.0184 | 0.0874 | 0.2733 | 0.3600 | 0.8954 | 0.4262 | 0.13 |
| Tylko klinika | SVC | 11 | 0.5963 | 0.1437 | 0.0000 | 0.1427 | 0.1429 | 0.0000 | 0.8571 | 0.9975 | 1.67 |
| Tylko klinika | Random Forest | 11 | 0.6927 | 0.1439 | 0.0294 | 0.1280 | 0.2044 | 0.2000 | 0.9081 | 0.7861 | 1.14 |
| Fuzja | Logistic Regression | 18 | 0.7436 | 0.1452 | 0.0370 | 0.1135 | 0.3801 | 0.2800 | 0.9315 | 0.6220 | 0.18 |
| Fuzja | SVC | 18 | 0.7504 | 0.1457 | 0.0217 | 0.1491 | 0.1741 | 0.0000 | 0.8658 | 0.9885 | 1.47 |
| Fuzja | Random Forest | 18 | 0.8636 | 0.1479 | 0.0597 | 0.1403 | 0.3196 | 0.2800 | 0.9349 | 0.8665 | 1.12 |
| Fuzja (Optuna) | Random Forest (Optuna) | 18 | 0.8773 | 0.1518 | 0.0696 | 0.1465 | 0.3336 | 0.2400 | 0.9332 | 0.9047 | 1.62 |

## Wyniki optymalizacji hiperparametrów (Optuna)

- **Wybrany model:** `Random Forest`
- **Metryka docelowa:** `mcc`
- **Najlepsza próba:** `trial #11` z `30` prób (czas strojenia: `42.89s`)
- **Wynik przed vs po Optunie (`mcc`):** `0.0597` → **`0.0696`** (`+0.0099`)
- **Najlepsze hiperparametry:** `{"n_estimators": 300, "max_depth": 11, "min_samples_leaf": 1, "min_samples_split": 16, "max_features": "sqrt", "class_weight": "balanced_subsample", "max_majority_ratio": 9.944986700567837}`
- **Historia wszystkich prób:** `reports/optuna_history.csv`

## Metodologia Stacking i wnioski kliniczne

1. **Dlaczego trenujemy meta-klasyfikator wyłącznie na predykcjach Out-Of-Fold (OOF):** gdyby meta-model (`LogisticRegression`, `SVC`, `RandomForest`) był trenowany na prawdopodobieństwach wygenerowanych przez sieć CNN na jej własnym zbiorze treningowym, predykcje obrazu byłyby sztucznie pewne (przeuczone). Meta-klasyfikator nauczyłby się ślepo ufać wyjściu sieci CNN i całkowicie zignorowałby metadane kliniczne pacjenta (wiek, średnicę zmiany, lokalizację). Trening na predykcjach **OOF** odzwierciedla rzeczywisty poziom niepewności sieci na niewidzianych pacjentach i pozwala uczciwie połączyć sygnał wizyjny z klinicznym.
2. **Wartość dodana fuzji multimodalnej:** same metadane kliniczne (*Tylko klinika*) dostarczają istotnej informacji ryzyka a priori (wiek, wielkość zmiany, lokalizacja anatomiczna), jednak mają ograniczoną zdolność rozróżniania podtypów morfologicznych. Połączenie prawdopodobieństw CNN z metadanymi w **Late Fusion** oraz dostrojenie hiperparametrów w **Optunie** pozwala zrównoważyć kompromis między precyzją (MCC/F1) a kliniczną czułością wykrywania czerniaka (`sensitivity_MEL`).
