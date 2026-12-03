# Wyniki EDA klinicznej ISIC 2024

- Źródło: prywatny zbiór zespołu na Kaggle `rafalwodzinski/isic2024` (ISIC 2024 SLICE-3D, pobrany trybem `--metadata-only`).
- Rekordy wczytane (wycinki zmian): **401,059**.
- Liczba unikalnych pacjentów (`patient_id`): **1,042**.
- Klasy główne (`iddx_1`): **Benign, Malignant, Indeterminate** (wszystkie 3 klasy, bez filtrowania; `Malignant` odpowiada dokładnie `malignant == 1`).
- Klasy szczegółowe: **26** (wszystkie 25 rozpoznań `iddx_3` + `Benign (nieokreślone)`).

## Liczebność klas głównych (`iddx_1`)

| Klasa główna | Liczba | Udział całego zbioru |
|---|---:|---:|
| Benign | 400,552 | 99.87% |
| Malignant | 393 | 0.10% |
| Indeterminate | 114 | 0.03% |

## Liczebność wszystkich klas szczegółowych (`iddx_3`)

| Diagnoza szczegółowa | Klasa główna | Liczba | Udział całego zbioru |
|---|---|---:|---:|
| Benign (nieokreślone) | Benign | 399,994 | 99.7345% |
| Nevus | Benign | 443 | 0.1105% |
| Basal cell carcinoma | Malignant | 163 | 0.0406% |
| Melanoma in situ | Malignant | 80 | 0.0199% |
| Atypical melanocytic neoplasm | Indeterminate | 64 | 0.0160% |
| Melanoma Invasive | Malignant | 63 | 0.0157% |
| Seborrheic keratosis | Benign | 57 | 0.0142% |
| Squamous cell carcinoma in situ | Malignant | 49 | 0.0122% |
| Solar or actinic keratosis | Indeterminate | 39 | 0.0097% |
| Squamous cell carcinoma, Invasive | Malignant | 22 | 0.0055% |
| Melanoma, NOS | Malignant | 13 | 0.0032% |
| Solar lentigo | Benign | 12 | 0.0030% |
| Lichen planus like keratosis | Benign | 11 | 0.0027% |
| Dermatofibroma | Benign | 11 | 0.0027% |
| Atypical intraepithelial melanocytic proliferation | Indeterminate | 11 | 0.0027% |
| Verruca | Benign | 7 | 0.0017% |
| Lentigo NOS | Benign | 5 | 0.0012% |
| Pigmented benign keratosis | Benign | 3 | 0.0007% |
| Hemangioma | Benign | 3 | 0.0007% |
| Angiofibroma | Benign | 2 | 0.0005% |
| Squamous cell carcinoma, NOS | Malignant | 2 | 0.0005% |
| Trichilemmal or isthmic-catagen or pilar cyst | Benign | 1 | 0.0002% |
| Scar | Benign | 1 | 0.0002% |
| Melanoma metastasis | Malignant | 1 | 0.0002% |
| Hidradenoma | Benign | 1 | 0.0002% |
| Fibroepithelial polyp | Benign | 1 | 0.0002% |

## Braki danych w metadanych i suplemencie

| Zmienna | Braki (%) |
|---|---:|
| iddx_5 | 100.00% |
| mel_mitotic_index | 99.99% |
| mel_thick_mm | 99.98% |
| iddx_4 | 99.86% |
| iddx_3 | 99.73% |
| iddx_2 | 99.73% |
| lesion_id | 94.50% |
| sex | 2.87% |
| anatom_site_general | 1.44% |
| age_approx | 0.70% |
| iddx_1 | 0.00% |
| malignant | 0.00% |
| patient_id | 0.00% |
| clin_size_long_diam_mm | 0.00% |
| tbp_lv_dnn_lesion_confidence | 0.00% |

## Testy chi-kwadrat niezależności (vs `iddx_1`)

| Cecha | χ² | df | p-value | V Craméra | N | Min. oczekiwana | Oczekiwane < 5 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| anatom_site_general | 404.2517 | 8 | 2.30688e-82 | 0.023 | 395,303 | 3.474 | 6.7% |
| sex | 16.1722 | 2 | 0.000307788 | 0.006 | 389,542 | 34.696 | 0.0% |

## Testy Kruskala-Wallisa (vs wszystkie klasy `iddx_1`)

- **Wiek (`age_approx`)**: H = **29.6818**, df = **2**, p-value = **3.58662e-07**, ε² = **0.00007**, N = **398,261**.
  - Kompletne obserwacje wg klasy: Benign: 397,758; Malignant: 390; Indeterminate: 113.
- **Średnica zmiany (`clin_size_long_diam_mm`)**: H = **64.5409**, df = **2**, p-value = **9.66318e-15**, ε² = **0.00016**, N = **401,059**.
  - Kompletne obserwacje wg klasy: Benign: 400,552; Malignant: 393; Indeterminate: 114.
- **Wiek między wszystkimi klasami szczegółowymi (`detailed_diagnosis`)**: H = **303.6080**, df = **25**, p-value = **1.13466e-49**, ε² = **0.00070** (uwaga: 9 klas ma n < 5, w tym 5 klas z n = 1).
- **Wiek między klasami szczegółowymi z n >= 5 (analiza wrażliwości, 17 klas)**: H = **294.2121**, df = **16**, p-value = **4.02409e-53**, ε² = **0.00070**.

## Interpretacja i ograniczenia

1. **Skrajna nierównowaga klas:** Klasa `Malignant` stanowi jedynie 0.10% zbioru (393 z 401,059 wycinków), a klasa `Indeterminate` 0.03% (114 wycinków). Z tego powodu wielkości efektu (V Craméra, ε²) w porównaniach całego zbioru są małe mimo niskich wartości p-value przy dużym N.
2. **Zależność na poziomie pacjenta:** 401,059 obserwacji pochodzi od 1,042 pacjentów, przez co wycinki tego samego pacjenta dzielą cechy demograficzne (wiek, płeć) i są skorelowane. Podział na zbiory treningowe/walidacyjne musi bezwzględnie grupować po `patient_id` (np. `StratifiedGroupKFold`), aby uniknąć przecieku danych.
3. **Braki danych w metadanych:** Kolumny demograficzne i lokalizacja mają umiarkowane braki (`sex`: 2.87%, `anatom_site_general`: 1.44%, `age_approx`: 0.70%), natomiast szczegółowa taksonomia (`iddx_2`–`iddx_5`), `lesion_id` (94.50%) oraz parametry histopatologiczne (`mel_thick_mm`, `mel_mitotic_index` >99.9%) występują niemal wyłącznie dla wybranego podzbioru zmian poddanych weryfikacji/biopsji.
4. **Wartość kliniczna zmiennych:** Średnica zmiany (`clin_size_long_diam_mm`), lokalizacja anatomiczna oraz wiek różnią się statystycznie między klasami i stanowią obiecujące cechy do fuzji multimodalnej z obrazami TBP, co należy zweryfikować w walidacji krzyżowej modeli.

## Wygenerowane wykresy

- `figures/eda/class_distribution.png`
- `figures/eda/age_distribution.png`
- `figures/eda/site_diagnosis_heatmap.png`
- `figures/eda/missingness.png`
- `figures/eda/clinical_features_by_class.png`
