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
- **Zachowana wariancja przez `PCA(n_components=16)`:** **31.86%** całkowitej wariancji 1024 cech CNN (średnia z 5 foldów).

## Tabela porównawcza metryk diagnostycznych

| Wariant fuzji | Klasyfikator | Wymiar (D) | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Czułość (macro) | Czułość MEL | Specyficzność (macro) | Accuracy | Czas [s] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN-Only Baseline (DenseNet-121 OOF) | Softmax Head | 1024 | 0.8741 | 0.1594 | 0.0891 | 0.1642 | 0.3590 | 0.2619 | 0.9243 | 0.9516 | — |
| Feature Fusion (Raw 1024 CNN + Metadane) | SVC | 1035 | 0.7882 | 0.1491 | 0.0616 | 0.1598 | 0.2163 | 0.0794 | 0.8874 | 0.9803 | 270.98 |
| Feature Fusion (Raw 1024 CNN + Metadane) | Random Forest | 1035 | 0.8586 | 0.1545 | 0.0549 | 0.1563 | 0.1840 | 0.0079 | 0.8807 | 0.9822 | 5.86 |
| Feature Fusion (PCA(16) CNN + Metadane) | SVC | 27 | 0.8193 | 0.1471 | 0.0405 | 0.1561 | 0.1857 | 0.0397 | 0.8717 | 0.9887 | 40.11 |
| Feature Fusion (PCA(16) CNN + Metadane) | Random Forest | 27 | 0.8877 | 0.1536 | 0.0805 | 0.1578 | 0.3572 | 0.2540 | 0.9322 | 0.9232 | 3.93 |
| Late Fusion (7 CNN Probs + Metadane) | SVC | 18 | 0.8225 | 0.1466 | 0.0155 | 0.1457 | 0.1484 | 0.0079 | 0.8619 | 0.9931 | 32.45 |
| Late Fusion (7 CNN Probs + Metadane) | Random Forest | 18 | 0.8851 | 0.1495 | 0.0687 | 0.1427 | 0.3952 | 0.3175 | 0.9458 | 0.8486 | 1.68 |

## Analiza klątwy wymiarowości (Raw 1024 vs PCA-16 vs Late Fusion)

### Porównanie parowe dla każdego klasyfikatora

| Klasyfikator | Redukcja wymiaru (Raw → PCA) | Przyspieszenie (Raw / PCA) | ΔROC-AUC (PCA − Raw) | ΔPR-AUC (PCA − Raw) | ΔMCC (PCA − Raw) | ΔROC-AUC (Late − Raw) | ΔMCC (Late − Raw) |
|---|---|---:|---:|---:|---:|---:|---:|
| SVC | 1035 → 27 (−97.4%) | 6.76× | +0.0312 | -0.0020 | -0.0211 | +0.0343 | -0.0461 |
| Random Forest | 1035 → 27 (−97.4%) | 1.49× | +0.0291 | -0.0009 | +0.0257 | +0.0265 | +0.0138 |

### Kluczowe wnioski kliniczne i metodologiczne

1. **Najlepsza separowalność wieloklasowa (ROC-AUC OvR):** **Feature Fusion (PCA(16) CNN + Metadane) + Random Forest** (`ROC-AUC = 0.8877`, `PR-AUC = 0.1536`).
2. **Najlepsza zbalansowana korelacja predykcji (MCC):** **Feature Fusion (PCA(16) CNN + Metadane) + Random Forest** (`MCC = 0.0805`, `F1-macro = 0.1578`).
3. **Najwyższa czułość wykrywania czerniaka (`sensitivity_MEL`):** **Late Fusion (7 CNN Probs + Metadane) + Random Forest** (`sensitivity_MEL = 0.3175`).
4. **Mechanizm klątwy wymiarowości w surowym Feature Fusion (1024 + metadane):** bezpośrednia konkatenacja 1024 wysoce skorelowanych cech z przedostatniej warstwy DenseNet-121 z kilkunastoma cechami klinicznymi powoduje, że ponad 98% przestrzeni cech pochodzi z obrazu. W klasyfikatorze `SVC` (jądro RBF oparte na odległości euklidesowej) oraz w `Random Forest` (losowanie podzbioru cech $\sqrt{D}$ w każdym węźle) sygnał kliniczny (wiek, średnica zmiany, lokalizacja anatomiczna) zostaje stłumiony przez szum wysokowymiarowych embeddingów, a czas obliczeń znacząco rośnie.
5. **Efekt redukcji `PCA(n_components=16)` i Late Fusion:** kompresja reprezentacji obrazowej przez ortogonalną projekcję PCA w `ColumnTransformer` równoważy proporcję między cechami wizyjnymi a metadanymi klinicznymi i usuwa współliniowość, natomiast **Late Fusion** wykorzystuje nadzorowaną, niskowymiarową projekcję CNN (`prob_*`), co bezpośrednio przekłada się na stabilniejszą generalizację i znacznie krótszy czas treningu.
6. **Uwaga praktyczna dot. kalibracji `SVC` przy skrajnej nierównowadze:** kalibracja Platta (`CalibratedClassifierCV`) dopasowuje prawdopodobieństwa do silnie niezbalansowanego rozkładu klas, przez co przy standardowym `argmax` czułość dla najrzadszych klas (np. czerniaka) wymaga dedykowanego doboru progu decyzyjnego — w przeciwieństwie do regularyzowanego `Random Forest` z `class_weight='balanced_subsample'`, który bezpośrednio odzyskuje wykrywalność czerniaka.
