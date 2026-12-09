# Porównanie modalności Late Fusion (Stacking + Optuna): Tylko obraz vs Tylko klinika vs Fuzja

## Protokół eksperymentu (zero-leakage)

- **Źródło prawdopodobieństw OOF z CNN:** `data/processed/oof_densenet121_all_folds.parquet` (7 cech prawdopodobieństw `prob_*`)
- **Źródło metadanych klinicznych:** `data/processed/splits_metadata.csv`
- **Liczba próbek ewaluowanych (100% pełne foldy walidacyjne):** **320,786**
- **Liczba unikalnych grup (`patient_id`):** **835**
- **Liczba klas (7):** `Benign (unspecified)`, `Benign epidermal proliferations`, `Benign melanocytic proliferations`, `Indeterminate melanocytic proliferations`, `Malignant adnexal epithelial proliferations - Follicular`, `Malignant epidermal proliferations`, `Malignant melanocytic proliferations (Melanoma)`
- **Metadane kliniczne numeryczne (52):** `age_approx`, `clin_size_long_diam_mm`, `age_is_missing`, `sex_is_missing`, `tbp_lv_A`, `tbp_lv_Aext`, `tbp_lv_B`, `tbp_lv_Bext`, `tbp_lv_C`, `tbp_lv_Cext`, `tbp_lv_H`, `tbp_lv_Hext`, `tbp_lv_L`, `tbp_lv_Lext`, `tbp_lv_areaMM2`, `tbp_lv_area_perim_ratio`, `tbp_lv_color_std_mean`, `tbp_lv_deltaA`, `tbp_lv_deltaB`, `tbp_lv_deltaL`, `tbp_lv_deltaLB`, `tbp_lv_deltaLBnorm`, `tbp_lv_eccentricity`, `tbp_lv_minorAxisMM`, `tbp_lv_nevi_confidence`, `tbp_lv_norm_border`, `tbp_lv_norm_color`, `tbp_lv_perimeterMM`, `tbp_lv_radial_color_std_max`, `tbp_lv_stdL`, `tbp_lv_stdLExt`, `tbp_lv_symm_2axis`, `tbp_lv_symm_2axis_angle`, `tbp_lv_x`, `tbp_lv_y`, `tbp_lv_z`, `patient_lesion_count`, `clin_size_long_diam_mm_pat_z`, `tbp_lv_deltaLBnorm_pat_z`, `tbp_lv_color_std_mean_pat_z`, `tbp_lv_areaMM2_pat_z`, `tbp_lv_L_pat_z`, `tbp_lv_nevi_confidence_pat_z`, `tbp_lv_norm_border_pat_z`, `tbp_lv_norm_color_pat_z`, `prob_Benign_unspecified_pat_z`, `prob_Benign_epidermal_proliferations_pat_z`, `prob_Benign_melanocytic_proliferations_pat_z`, `prob_Indeterminate_melanocytic_proliferations_pat_z`, `prob_Malignant_adnexal_epithelial_proliferations_Follicular_pat_z`, `prob_Malignant_epidermal_proliferations_pat_z`, `prob_Malignant_melanocytic_proliferations_Melanoma_pat_z`
- **Metadane kliniczne kategoryczne (2):** `sex`, `anatom_site_general`
- **Walidacja krzyżowa:** `5-fold StratifiedGroupKFold` po `patient_id` (brak przecieku pacjenta).
- **Optymalizacja Optuna:** model **`HistGradientBoosting`**, cel: maksymalizacja **`mcc`**, liczba prób: **20**.
- **Artefakty DoD:** `models/meta_classifier_best.joblib` oraz `reports/optuna_history.csv`.

## Podsumowanie główne: Tylko obraz vs Tylko klinika vs Fuzja

| Modalność | Najlepszy model | Wymiar (D) | ROC-AUC (OvR) | PR-AUC (macro) | pAUC@80%TPR | MCC | F1 (macro) | Czułość (macro) | Czułość MEL | Specyficzność (macro) | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tylko obraz** | DenseNet-121 Softmax (OOF) | 7 | 0.8814 | 0.1572 | 0.1368 | 0.0903 | 0.1611 | 0.3416 | 0.2222 | 0.9249 | 0.9531 |
| **Tylko klinika** | HistGradientBoosting | 52 | 0.9400 | 0.1681 | 0.1520 | 0.1184 | 0.1921 | 0.2717 | 0.0952 | 0.9058 | 0.9856 |
| **Fuzja (bazowa)** | HistGradientBoosting | 66 | 0.9474 | 0.1802 | 0.1591 | 0.1374 | 0.1996 | 0.2830 | 0.1270 | 0.9099 | 0.9876 |
| **Fuzja (Optuna — najlepszy)** | HistGradientBoosting (Optuna) | 66 | 0.9475 | 0.1786 | 0.1587 | 0.1433 | 0.2041 | 0.3033 | 0.1667 | 0.9151 | 0.9864 |

## Pełne porównanie klasyfikatorów (`LogisticRegression`, `SVC`, `RandomForestClassifier`, `HistGradientBoostingClassifier`)

| Modalność | Klasyfikator | Wymiar (D) | ROC-AUC (OvR) | PR-AUC (macro) | pAUC@80%TPR | MCC | F1 (macro) | Czułość (macro) | Czułość MEL | Specyficzność (macro) | Accuracy | Czas [s] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tylko obraz | DenseNet-121 Softmax (OOF) | 7 | 0.8814 | 0.1572 | 0.1368 | 0.0903 | 0.1611 | 0.3416 | 0.2222 | 0.9249 | 0.9531 | — |
| Tylko obraz | Logistic Regression | 7 | 0.8265 | 0.1500 | 0.1147 | 0.0420 | 0.1197 | 0.3895 | 0.3571 | 0.9368 | 0.6686 | 0.37 |
| Tylko obraz | SVC | 7 | 0.8092 | 0.1460 | 0.1077 | 0.0133 | 0.1452 | 0.1448 | 0.0000 | 0.8583 | 0.9969 | 31.16 |
| Tylko obraz | Random Forest | 7 | 0.8535 | 0.1485 | 0.1271 | 0.0600 | 0.1358 | 0.3813 | 0.2778 | 0.9410 | 0.8150 | 1.66 |
| Tylko obraz | HistGradientBoosting | 7 | 0.8846 | 0.1541 | 0.1328 | 0.0863 | 0.1724 | 0.2220 | 0.0476 | 0.8865 | 0.9887 | 9.99 |
| Tylko klinika | Logistic Regression | 52 | 0.8066 | 0.1454 | 0.1014 | 0.0413 | 0.1177 | 0.3843 | 0.3016 | 0.9358 | 0.6563 | 1.30 |
| Tylko klinika | SVC | 52 | 0.8417 | 0.1554 | 0.0686 | 0.0774 | 0.1634 | 0.2279 | 0.0873 | 0.8967 | 0.9781 | 50.86 |
| Tylko klinika | Random Forest | 52 | 0.9052 | 0.1503 | 0.1293 | 0.0844 | 0.1529 | 0.3491 | 0.2778 | 0.9431 | 0.9089 | 1.97 |
| Tylko klinika | HistGradientBoosting | 52 | 0.9400 | 0.1681 | 0.1520 | 0.1184 | 0.1921 | 0.2717 | 0.0952 | 0.9058 | 0.9856 | 46.29 |
| Fuzja | Logistic Regression | 66 | 0.8245 | 0.1463 | 0.1184 | 0.0471 | 0.1226 | 0.3957 | 0.3016 | 0.9441 | 0.6973 | 1.70 |
| Fuzja | SVC | 66 | 0.8384 | 0.1522 | 0.0885 | 0.0837 | 0.1643 | 0.2504 | 0.0873 | 0.9022 | 0.9756 | 46.11 |
| Fuzja | Random Forest | 66 | 0.9162 | 0.1536 | 0.1493 | 0.0818 | 0.1479 | 0.3824 | 0.3413 | 0.9492 | 0.8873 | 2.07 |
| Fuzja | HistGradientBoosting | 66 | 0.9474 | 0.1802 | 0.1591 | 0.1374 | 0.1996 | 0.2830 | 0.1270 | 0.9099 | 0.9876 | 44.66 |
| Fuzja (Optuna) | HistGradientBoosting (Optuna) | 66 | 0.9475 | 0.1786 | 0.1587 | 0.1433 | 0.2041 | 0.3033 | 0.1667 | 0.9151 | 0.9864 | 46.76 |

## Binarna detekcja nowotworów złośliwych (oficjalna metryka Kaggle ISIC 2024: `pAUC@80%TPR`)

| Modalność | Model | pAUC@80%TPR (max 0.20) | Malignant ROC-AUC | Malignant PR-AUC | Malignant Best MCC |
|---|---|---:|---:|---:|---:|
| **Tylko obraz** | DenseNet-121 Softmax (OOF) | 0.1368 | 0.9104 | 0.0366 | 0.1151 |
| **Tylko klinika** | HistGradientBoosting | 0.1520 | 0.9423 | 0.0740 | 0.1682 |
| **Fuzja (bazowa)** | HistGradientBoosting | 0.1591 | 0.9513 | 0.1049 | 0.2002 |
| **Fuzja (Optuna — najlepszy)** | HistGradientBoosting (Optuna) | 0.1587 | 0.9508 | 0.1011 | 0.1967 |

## Ewaluacja wieloklasowa na podzbiorze zmian po biopsji (bez `Benign (unspecified)`, N=792 — odpowiednik ISIC 2019)

| Modalność | Model | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Czułość MEL |
|---|---|---:|---:|---:|---:|---:|
| **Tylko obraz** | DenseNet-121 Softmax (OOF) | 0.7758 | 0.4124 | 0.3797 | 0.4018 | 0.3571 |
| **Tylko klinika** | HistGradientBoosting | 0.7592 | 0.3713 | 0.3635 | 0.3461 | 0.2460 |
| **Fuzja (bazowa)** | HistGradientBoosting | 0.7640 | 0.3899 | 0.3778 | 0.3699 | 0.2937 |
| **Fuzja (Optuna — najlepszy)** | HistGradientBoosting (Optuna) | 0.7665 | 0.3978 | 0.4025 | 0.3894 | 0.2937 |

## Wyniki optymalizacji hiperparametrów (Optuna)

- **Wybrany model:** `HistGradientBoosting`
- **Metryka docelowa:** `mcc`
- **Najlepsza próba:** `trial #4` z `20` prób (czas strojenia: `1201.34s`)
- **Wynik przed vs po Optunie (`mcc`):** `0.1374` → **`0.1433`** (`+0.0059`)
- **Zero-leakage kalibracja progu klasy dominującej (`scale=0.024`):** MCC = **`0.1433`**, F1 (macro) = **`0.2041`**, Czułość MEL = `0.1667`
- **Najlepsze hiperparametry:** `{"max_iter": 200, "max_depth": 3, "min_samples_leaf": 61, "l2_regularization": 6.504020089889653, "learning_rate": 0.04166863122305895}`
- **Historia wszystkich prób:** `reports/optuna_history.csv`

## Metodologia Stacking i wnioski kliniczne

1. **Dlaczego trenujemy meta-klasyfikator wyłącznie na predykcjach Out-Of-Fold (OOF):** gdyby meta-model (`LogisticRegression`, `SVC`, `RandomForest`) był trenowany na prawdopodobieństwach wygenerowanych przez sieć CNN na jej własnym zbiorze treningowym, predykcje obrazu byłyby sztucznie pewne (przeuczone). Meta-klasyfikator nauczyłby się ślepo ufać wyjściu sieci CNN i całkowicie zignorowałby metadane kliniczne pacjenta (wiek, średnicę zmiany, lokalizację). Trening na predykcjach **OOF** odzwierciedla rzeczywisty poziom niepewności sieci na niewidzianych pacjentach i pozwala uczciwie połączyć sygnał wizyjny z klinicznym.
2. **Wartość dodana fuzji multimodalnej:** same metadane kliniczne (*Tylko klinika*) dostarczają istotnej informacji ryzyka a priori (wiek, wielkość zmiany, lokalizacja anatomiczna), jednak mają ograniczoną zdolność rozróżniania podtypów morfologicznych. Połączenie prawdopodobieństw CNN z metadanymi w **Late Fusion** oraz dostrojenie hiperparametrów w **Optunie** pozwala zrównoważyć kompromis między precyzją (MCC/F1) a kliniczną czułością wykrywania czerniaka (`sensitivity_MEL`).
