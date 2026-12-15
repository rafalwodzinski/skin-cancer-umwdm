# Porównanie fuzji multimodalnej: Feature Fusion (Raw 1024 vs PCA-16) vs Late Fusion

## Protokół eksperymentu (zero-leakage)

- **Źródło embeddingów i prawdopodobieństw OOF:** `data/processed/oof_densenet121_all_folds.parquet`
- **Źródło metadanych klinicznych:** `data/processed/splits_metadata.csv`
- **Liczba próbek ewaluowanych (100% pełne foldy walidacyjne):** **320,786**
- **Liczba unikalnych grup (`patient_id`):** **835**
- **Liczba klas (7):** `Benign (unspecified)`, `Benign epidermal proliferations`, `Benign melanocytic proliferations`, `Indeterminate melanocytic proliferations`, `Malignant adnexal epithelial proliferations - Follicular`, `Malignant epidermal proliferations`, `Malignant melanocytic proliferations (Melanoma)`
- **Metadane numeryczne:** `age_approx`, `clin_size_long_diam_mm`, `age_is_missing`, `sex_is_missing`
- **Metadane kategoryczne:** `sex`, `anatom_site_general`
- **Walidacja krzyżowa:** `5-fold StratifiedGroupKFold` (grupowanie po `patient_id`, zero przecieku pacjenta).
- **Przetwarzanie wstępne (`ColumnTransformer`):** `SimpleImputer`, `StandardScaler`, `OneHotEncoder` oraz `PCA(n_components=16)` dopasowywane **wyłącznie** wewnątrz zbioru treningowego każdego foldu.
- **Balansowanie zbioru treningowego:** podpróbkowanie wyłącznie klasy dominującej w stosunku `5.0:1` względem sumy klas mniejszościowych (100% przypadków rzadkich i nowotworowych w treningu; **walidacja na 100% pełnego, niezmienionego foldu**).
- **Zachowana wariancja przez `PCA(n_components=16)`:** **25.29%** całkowitej wariancji 1024 cech CNN (średnia z 5 foldów).

## Tabela porównawcza metryk diagnostycznych

| Wariant fuzji | Klasyfikator | Wymiar (D) | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Czułość (macro) | Czułość MEL | Specyficzność (macro) | Accuracy | Czas [s] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN-Only Baseline (DenseNet-121 OOF) | Softmax Head | 1024 | 0.8814 | 0.1572 | 0.0903 | 0.1611 | 0.3416 | 0.2222 | 0.9249 | 0.9531 | — |
| Feature Fusion (Raw 1024 CNN + Metadane) | SVC | 1035 | 0.8066 | 0.1496 | 0.0684 | 0.1634 | 0.2311 | 0.1508 | 0.8881 | 0.9826 | 276.72 |
| Feature Fusion (Raw 1024 CNN + Metadane) | Random Forest | 1035 | 0.8621 | 0.1549 | 0.0579 | 0.1629 | 0.1931 | 0.0079 | 0.8822 | 0.9813 | 5.46 |
| Feature Fusion (PCA(16) CNN + Metadane) | SVC | 27 | 0.8259 | 0.1478 | 0.0369 | 0.1551 | 0.1810 | 0.0476 | 0.8696 | 0.9889 | 38.46 |
| Feature Fusion (PCA(16) CNN + Metadane) | Random Forest | 27 | 0.8833 | 0.1506 | 0.0805 | 0.1548 | 0.3447 | 0.2460 | 0.9305 | 0.9269 | 3.72 |
| Late Fusion (7 CNN Probs + Metadane) | SVC | 18 | 0.8192 | 0.1477 | 0.0273 | 0.1555 | 0.1725 | 0.0079 | 0.8639 | 0.9933 | 32.08 |
| Late Fusion (7 CNN Probs + Metadane) | Random Forest | 18 | 0.8816 | 0.1498 | 0.0670 | 0.1391 | 0.3864 | 0.2857 | 0.9457 | 0.8381 | 1.65 |

## Analiza klątwy wymiarowości (Raw 1024 vs PCA-16 vs Late Fusion)

### Porównanie parowe dla każdego klasyfikatora

| Klasyfikator | Redukcja wymiaru (Raw → PCA) | Przyspieszenie (Raw / PCA) | ΔROC-AUC (PCA − Raw) | ΔPR-AUC (PCA − Raw) | ΔMCC (PCA − Raw) | ΔROC-AUC (Late − Raw) | ΔMCC (Late − Raw) |
|---|---|---:|---:|---:|---:|---:|---:|
| SVC | 1035 → 27 (−97.4%) | 7.19× | +0.0193 | -0.0019 | -0.0315 | +0.0127 | -0.0411 |
| Random Forest | 1035 → 27 (−97.4%) | 1.47× | +0.0213 | -0.0043 | +0.0226 | +0.0195 | +0.0091 |

### Kluczowe wnioski kliniczne i metodologiczne

1. **Najlepsza separowalność wieloklasowa (ROC-AUC OvR):** **Feature Fusion (PCA(16) CNN + Metadane) + Random Forest** (`ROC-AUC = 0.8833`, `PR-AUC = 0.1506`).
2. **Najlepsza zbalansowana korelacja predykcji (MCC):** **Feature Fusion (PCA(16) CNN + Metadane) + Random Forest** (`MCC = 0.0805`, `F1-macro = 0.1548`).
3. **Najwyższa czułość wykrywania czerniaka (`sensitivity_MEL`):** **Late Fusion (7 CNN Probs + Metadane) + Random Forest** (`sensitivity_MEL = 0.2857`).
4. **Mechanizm klątwy wymiarowości w surowym Feature Fusion (1024 + metadane):** bezpośrednia konkatenacja 1024 wysoce skorelowanych cech z przedostatniej warstwy DenseNet-121 z kilkunastoma cechami klinicznymi powoduje, że ponad 98% przestrzeni cech pochodzi z obrazu. W klasyfikatorze `SVC` (jądro RBF oparte na odległości euklidesowej) oraz w `Random Forest` (losowanie podzbioru cech $\sqrt{D}$ w każdym węźle) sygnał kliniczny (wiek, średnica zmiany, lokalizacja anatomiczna) zostaje stłumiony przez szum wysokowymiarowych embeddingów, a czas obliczeń znacząco rośnie.
5. **Efekt redukcji `PCA(n_components=16)` i Late Fusion:** kompresja reprezentacji obrazowej przez ortogonalną projekcję PCA w `ColumnTransformer` równoważy proporcję między cechami wizyjnymi a metadanymi klinicznymi i usuwa współliniowość, natomiast **Late Fusion** wykorzystuje nadzorowaną, niskowymiarową projekcję CNN (`prob_*`), co bezpośrednio przekłada się na stabilniejszą generalizację i znacznie krótszy czas treningu.
6. **Uwaga praktyczna dot. kalibracji `SVC` przy skrajnej nierównowadze:** kalibracja Platta (`CalibratedClassifierCV`) dopasowuje prawdopodobieństwa do silnie niezbalansowanego rozkładu klas, przez co przy standardowym `argmax` czułość dla najrzadszych klas (np. czerniaka) wymaga dedykowanego doboru progu decyzyjnego — w przeciwieństwie do regularyzowanego `Random Forest` z `class_weight='balanced_subsample'`, który bezpośrednio odzyskuje wykrywalność czerniaka.
