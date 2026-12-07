# Porównanie fuzji multimodalnej: Feature Fusion (Raw 1024 vs PCA-16) vs Late Fusion

## Protokół eksperymentu (zero-leakage)

- **Źródło embeddingów i prawdopodobieństw OOF:** `models/oof_densenet121_fold_0.parquet`
- **Źródło metadanych klinicznych:** `data/processed/splits_metadata.csv`
- **Liczba próbek ewaluowanych (100% pełne foldy walidacyjne):** **64,157**
- **Liczba unikalnych grup (`patient_id`):** **167**
- **Liczba klas (7):** `Benign (unspecified)`, `Benign epidermal proliferations`, `Benign melanocytic proliferations`, `Indeterminate melanocytic proliferations`, `Malignant adnexal epithelial proliferations - Follicular`, `Malignant epidermal proliferations`, `Malignant melanocytic proliferations (Melanoma)`
- **Metadane numeryczne:** `age_approx`, `clin_size_long_diam_mm`, `age_is_missing`, `sex_is_missing`
- **Metadane kategoryczne:** `sex`, `anatom_site_general`
- **Walidacja krzyżowa:** `5-fold StratifiedGroupKFold` (grupowanie po `patient_id`, zero przecieku pacjenta).
- **Przetwarzanie wstępne (`ColumnTransformer`):** `SimpleImputer`, `StandardScaler`, `OneHotEncoder` oraz `PCA(n_components=16)` dopasowywane **wyłącznie** wewnątrz zbioru treningowego każdego foldu.
- **Balansowanie zbioru treningowego:** podpróbkowanie wyłącznie klasy dominującej w stosunku `5.0:1` względem sumy klas mniejszościowych (100% przypadków rzadkich i nowotworowych w treningu; **walidacja na 100% pełnego, niezmienionego foldu**).
- **Zachowana wariancja przez `PCA(n_components=16)`:** **35.68%** całkowitej wariancji 1024 cech CNN (średnia z 5 foldów).

## Tabela porównawcza metryk diagnostycznych

| Wariant fuzji | Klasyfikator | Wymiar (D) | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Czułość (macro) | Czułość MEL | Specyficzność (macro) | Accuracy | Czas [s] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN-Only Baseline (DenseNet-121 OOF) | Softmax Head | 1024 | 0.8700 | 0.1530 | 0.0704 | 0.1582 | 0.2962 | 0.2400 | 0.9122 | 0.9539 | — |
| Feature Fusion (Raw 1024 CNN + Metadane) | SVC | 1035 | 0.7055 | 0.1470 | 0.0397 | 0.1488 | 0.1562 | 0.0000 | 0.8673 | 0.9928 | 13.36 |
| Feature Fusion (Raw 1024 CNN + Metadane) | Random Forest | 1035 | 0.7985 | 0.1480 | 0.0282 | 0.1466 | 0.1486 | 0.0000 | 0.8623 | 0.9954 | 1.88 |
| Feature Fusion (PCA(16) CNN + Metadane) | SVC | 27 | 0.7879 | 0.1456 | 0.0238 | 0.1446 | 0.1752 | 0.0000 | 0.8703 | 0.9821 | 2.21 |
| Feature Fusion (PCA(16) CNN + Metadane) | Random Forest | 27 | 0.7909 | 0.1510 | 0.0651 | 0.1576 | 0.2296 | 0.0800 | 0.8993 | 0.9704 | 1.56 |
| Late Fusion (7 CNN Probs + Metadane) | SVC | 18 | 0.7504 | 0.1457 | 0.0217 | 0.1491 | 0.1741 | 0.0000 | 0.8658 | 0.9885 | 1.46 |
| Late Fusion (7 CNN Probs + Metadane) | Random Forest | 18 | 0.8636 | 0.1479 | 0.0597 | 0.1403 | 0.3196 | 0.2800 | 0.9349 | 0.8665 | 1.10 |

## Analiza klątwy wymiarowości (Raw 1024 vs PCA-16 vs Late Fusion)

### Porównanie parowe dla każdego klasyfikatora

| Klasyfikator | Redukcja wymiaru (Raw → PCA) | Przyspieszenie (Raw / PCA) | ΔROC-AUC (PCA − Raw) | ΔPR-AUC (PCA − Raw) | ΔMCC (PCA − Raw) | ΔROC-AUC (Late − Raw) | ΔMCC (Late − Raw) |
|---|---|---:|---:|---:|---:|---:|---:|
| SVC | 1035 → 27 (−97.4%) | 6.04× | +0.0824 | -0.0014 | -0.0159 | +0.0449 | -0.0180 |
| Random Forest | 1035 → 27 (−97.4%) | 1.20× | -0.0076 | +0.0030 | +0.0369 | +0.0651 | +0.0315 |

### Kluczowe wnioski kliniczne i metodologiczne

1. **Najlepsza separowalność wieloklasowa (ROC-AUC OvR):** **Late Fusion (7 CNN Probs + Metadane) + Random Forest** (`ROC-AUC = 0.8636`, `PR-AUC = 0.1479`).
2. **Najlepsza zbalansowana korelacja predykcji (MCC):** **Feature Fusion (PCA(16) CNN + Metadane) + Random Forest** (`MCC = 0.0651`, `F1-macro = 0.1576`).
3. **Najwyższa czułość wykrywania czerniaka (`sensitivity_MEL`):** **Late Fusion (7 CNN Probs + Metadane) + Random Forest** (`sensitivity_MEL = 0.2800`).
4. **Mechanizm klątwy wymiarowości w surowym Feature Fusion (1024 + metadane):** bezpośrednia konkatenacja 1024 wysoce skorelowanych cech z przedostatniej warstwy DenseNet-121 z kilkunastoma cechami klinicznymi powoduje, że ponad 98% przestrzeni cech pochodzi z obrazu. W klasyfikatorze `SVC` (jądro RBF oparte na odległości euklidesowej) oraz w `Random Forest` (losowanie podzbioru cech $\sqrt{D}$ w każdym węźle) sygnał kliniczny (wiek, średnica zmiany, lokalizacja anatomiczna) zostaje stłumiony przez szum wysokowymiarowych embeddingów, a czas obliczeń znacząco rośnie.
5. **Efekt redukcji `PCA(n_components=16)` i Late Fusion:** kompresja reprezentacji obrazowej przez ortogonalną projekcję PCA w `ColumnTransformer` równoważy proporcję między cechami wizyjnymi a metadanymi klinicznymi i usuwa współliniowość, natomiast **Late Fusion** wykorzystuje nadzorowaną, niskowymiarową projekcję CNN (`prob_*`), co bezpośrednio przekłada się na stabilniejszą generalizację i znacznie krótszy czas treningu.
6. **Uwaga praktyczna dot. kalibracji `SVC` przy skrajnej nierównowadze:** kalibracja Platta (`CalibratedClassifierCV`) dopasowuje prawdopodobieństwa do silnie niezbalansowanego rozkładu klas, przez co przy standardowym `argmax` czułość dla najrzadszych klas (np. czerniaka) wymaga dedykowanego doboru progu decyzyjnego — w przeciwieństwie do regularyzowanego `Random Forest` z `class_weight='balanced_subsample'`, który bezpośrednio odzyskuje wykrywalność czerniaka.
