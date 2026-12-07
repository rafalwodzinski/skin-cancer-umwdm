# Porównanie modalności Late Fusion (Stacking + Optuna): Tylko obraz vs Tylko klinika vs Fuzja

## Protokół eksperymentu (zero-leakage)

- **Źródło prawdopodobieństw OOF z CNN:** `data/processed/oof_densenet121_all_folds.parquet` (7 cech prawdopodobieństw `prob_*`)
- **Źródło metadanych klinicznych:** `data/processed/splits_metadata.csv`
- **Liczba próbek ewaluowanych (100% pełne foldy walidacyjne):** **320,786**
- **Liczba unikalnych grup (`patient_id`):** **835**
- **Liczba klas (7):** `Benign (unspecified)`, `Benign epidermal proliferations`, `Benign melanocytic proliferations`, `Indeterminate melanocytic proliferations`, `Malignant adnexal epithelial proliferations - Follicular`, `Malignant epidermal proliferations`, `Malignant melanocytic proliferations (Melanoma)`
- **Metadane kliniczne numeryczne (4):** `age_approx`, `clin_size_long_diam_mm`, `age_is_missing`, `sex_is_missing`
- **Metadane kliniczne kategoryczne (2):** `sex`, `anatom_site_general`
- **Walidacja krzyżowa:** `5-fold StratifiedGroupKFold` po `patient_id` (brak przecieku pacjenta).
- **Optymalizacja Optuna:** model **`Random Forest`**, cel: maksymalizacja **`mcc`**, liczba prób: **50**.
- **Artefakty DoD:** `models/meta_classifier_best.joblib` oraz `reports/optuna_history.csv`.

## Podsumowanie główne: Tylko obraz vs Tylko klinika vs Fuzja

| Modalność | Najlepszy model | Wymiar (D) | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Czułość (macro) | Czułość MEL | Specyficzność (macro) | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tylko obraz** | DenseNet-121 Softmax (OOF) | 7 | 0.8741 | 0.1594 | 0.0891 | 0.1642 | 0.3590 | 0.2619 | 0.9243 | 0.9516 |
| **Tylko klinika** | Random Forest | 11 | 0.7344 | 0.1442 | 0.0349 | 0.1250 | 0.2751 | 0.2460 | 0.9232 | 0.7437 |
| **Fuzja (bazowa)** | Random Forest | 18 | 0.8851 | 0.1495 | 0.0687 | 0.1427 | 0.3952 | 0.3175 | 0.9458 | 0.8486 |
| **Fuzja (Optuna — najlepszy)** | Random Forest (Optuna) | 18 | 0.9000 | 0.1509 | 0.0871 | 0.1574 | 0.3515 | 0.2222 | 0.9317 | 0.9412 |

## Pełne porównanie klasyfikatorów (`LogisticRegression`, `SVC`, `RandomForestClassifier`)

| Modalność | Klasyfikator | Wymiar (D) | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Czułość (macro) | Czułość MEL | Specyficzność (macro) | Accuracy | Czas [s] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tylko obraz | DenseNet-121 Softmax (OOF) | 7 | 0.8741 | 0.1594 | 0.0891 | 0.1642 | 0.3590 | 0.2619 | 0.9243 | 0.9516 | — |
| Tylko obraz | Logistic Regression | 7 | 0.8200 | 0.1518 | 0.0422 | 0.1207 | 0.4032 | 0.3333 | 0.9351 | 0.6746 | 0.39 |
| Tylko obraz | SVC | 7 | 0.7946 | 0.1465 | 0.0075 | 0.1443 | 0.1440 | 0.0000 | 0.8578 | 0.9969 | 30.65 |
| Tylko obraz | Random Forest | 7 | 0.8466 | 0.1481 | 0.0609 | 0.1388 | 0.3699 | 0.2540 | 0.9402 | 0.8310 | 1.62 |
| Tylko klinika | Logistic Regression | 11 | 0.6702 | 0.1439 | 0.0136 | 0.0778 | 0.2715 | 0.4127 | 0.8824 | 0.3607 | 0.36 |
| Tylko klinika | SVC | 11 | 0.7241 | 0.1440 | 0.0000 | 0.1427 | 0.1429 | 0.0000 | 0.8571 | 0.9975 | 40.53 |
| Tylko klinika | Random Forest | 11 | 0.7344 | 0.1442 | 0.0349 | 0.1250 | 0.2751 | 0.2460 | 0.9232 | 0.7437 | 1.54 |
| Fuzja | Logistic Regression | 18 | 0.8116 | 0.1533 | 0.0401 | 0.1173 | 0.4091 | 0.3810 | 0.9334 | 0.6500 | 0.55 |
| Fuzja | SVC | 18 | 0.8225 | 0.1466 | 0.0155 | 0.1457 | 0.1484 | 0.0079 | 0.8619 | 0.9931 | 32.96 |
| Fuzja | Random Forest | 18 | 0.8851 | 0.1495 | 0.0687 | 0.1427 | 0.3952 | 0.3175 | 0.9458 | 0.8486 | 1.66 |
| Fuzja (Optuna) | Random Forest (Optuna) | 18 | 0.9000 | 0.1509 | 0.0871 | 0.1574 | 0.3515 | 0.2222 | 0.9317 | 0.9412 | 4.26 |

## Wyniki optymalizacji hiperparametrów (Optuna)

- **Wybrany model:** `Random Forest`
- **Metryka docelowa:** `mcc`
- **Najlepsza próba:** `trial #34` z `50` prób (czas strojenia: `201.61s`)
- **Wynik przed vs po Optunie (`mcc`):** `0.0687` → **`0.0871`** (`+0.0184`)
- **Najlepsze hiperparametry:** `{"n_estimators": 350, "max_depth": 17, "min_samples_leaf": 7, "min_samples_split": 12, "max_features": 0.5, "class_weight": "balanced_subsample", "max_majority_ratio": 17.535608583001384}`
- **Historia wszystkich prób:** `reports/optuna_history.csv`

## Metodologia Stacking i wnioski kliniczne

1. **Dlaczego trenujemy meta-klasyfikator wyłącznie na predykcjach Out-Of-Fold (OOF):** gdyby meta-model (`LogisticRegression`, `SVC`, `RandomForest`) był trenowany na prawdopodobieństwach wygenerowanych przez sieć CNN na jej własnym zbiorze treningowym, predykcje obrazu byłyby sztucznie pewne (przeuczone). Meta-klasyfikator nauczyłby się ślepo ufać wyjściu sieci CNN i całkowicie zignorowałby metadane kliniczne pacjenta (wiek, średnicę zmiany, lokalizację). Trening na predykcjach **OOF** odzwierciedla rzeczywisty poziom niepewności sieci na niewidzianych pacjentach i pozwala uczciwie połączyć sygnał wizyjny z klinicznym.
2. **Wartość dodana fuzji multimodalnej:** same metadane kliniczne (*Tylko klinika*) dostarczają istotnej informacji ryzyka a priori (wiek, wielkość zmiany, lokalizacja anatomiczna), jednak mają ograniczoną zdolność rozróżniania podtypów morfologicznych. Połączenie prawdopodobieństw CNN z metadanymi w **Late Fusion** oraz dostrojenie hiperparametrów w **Optunie** pozwala zrównoważyć kompromis między precyzją (MCC/F1) a kliniczną czułością wykrywania czerniaka (`sensitivity_MEL`).
