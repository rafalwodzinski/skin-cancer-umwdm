# Interpretacja SHAP meta-klasyfikatora Late Fusion

## Metodologia

- Model: `models/meta_classifier_best.joblib`; estymator: `RandomForestClassifier`.
- Explainer: `shap.TreeExplainer (RandomForestClassifier)`.
- Test: `models/oof_densenet121_fold_0.parquet`; liczba próbek: **64,157**; metadane: `data/processed/splits_metadata.csv`.
- Weryfikacja bez przecieku: meta-model dopasowano ponownie z hiperparametrami Issue #17 na foldach `1, 2, 3, 4`, a cały testowy fold pozostał wyłączony z treningu.
- Dla Random Forest `TreeExplainer` wyjaśnia prawdopodobieństwa klas po preprocessing'u.
- `summary_plot` pokazuje globalny rozkład wpływu cech na wynik klasy w całym zbiorze; `waterfall` rozkłada wynik pojedynczej próbki od wartości bazowej do predykcji.
- Wartości SHAP opisują wkład modelowy, nie zależność przyczynową ani samodzielny dowód kliniczny.

## Interpretacja globalna

### Klasa Malignant melanocytic proliferations (Melanoma)

| Cecha | Średnie |SHAP| |
|---|---:|
| `clinical_num__clin_size_long_diam_mm` | 0.03762 |
| `cnn_probs__prob_Benign_melanocytic_proliferations` | 0.03736 |
| `cnn_probs__prob_Benign_unspecified` | 0.02827 |
| `cnn_probs__prob_Malignant_melanocytic_proliferations_Melanoma` | 0.02064 |
| `clinical_num__age_approx` | 0.01032 |
| `cnn_probs__prob_Malignant_adnexal_epithelial_proliferations_Follicular` | 0.00962 |
| `cnn_probs__prob_Malignant_epidermal_proliferations` | 0.00747 |
| `cnn_probs__prob_Benign_epidermal_proliferations` | 0.00647 |

- Wiek: łączna średnia |SHAP| = 0.01032; dodatnia zależność wiek–SHAP (rho Spearmana = 0.857). Starsze obserwacje częściej zwiększały wynik klasy. To opisowa zależność modelowa, nie przyczynowa.
- Płeć: `clinical_num__sex_is_missing`: średni SHAP -0.00002, `clinical_cat__sex_female`: średni SHAP -0.00017, `clinical_cat__sex_male`: średni SHAP -0.00010; łączna średnia |SHAP| cech płci = 0.00125. Są to średnie po całym teście, a nie efekt dla konkretnej kategorii płci; różnice między osobami pokazuje waterfall.
- Prawdopodobieństwa obrazu CNN: łączna średnia |SHAP| 0.11625.

### Klasa Malignant adnexal epithelial proliferations - Follicular (BCC w taksonomii ISIC 2024 iddx_2)

| Cecha | Średnie |SHAP| |
|---|---:|
| `cnn_probs__prob_Malignant_adnexal_epithelial_proliferations_Follicular` | 0.05698 |
| `cnn_probs__prob_Malignant_epidermal_proliferations` | 0.03314 |
| `cnn_probs__prob_Benign_unspecified` | 0.02685 |
| `clinical_num__clin_size_long_diam_mm` | 0.02545 |
| `cnn_probs__prob_Benign_melanocytic_proliferations` | 0.02114 |
| `cnn_probs__prob_Indeterminate_melanocytic_proliferations` | 0.00802 |
| `clinical_num__age_approx` | 0.00614 |
| `cnn_probs__prob_Benign_epidermal_proliferations` | 0.00415 |

- Wiek: łączna średnia |SHAP| = 0.00614; dodatnia zależność wiek–SHAP (rho Spearmana = 0.668). Starsze obserwacje częściej zwiększały wynik klasy. To opisowa zależność modelowa, nie przyczynowa.
- Płeć: `clinical_num__sex_is_missing`: średni SHAP +0.00000, `clinical_cat__sex_female`: średni SHAP +0.00036, `clinical_cat__sex_male`: średni SHAP +0.00033; łączna średnia |SHAP| cech płci = 0.00154. Są to średnie po całym teście, a nie efekt dla konkretnej kategorii płci; różnice między osobami pokazuje waterfall.
- Prawdopodobieństwa obrazu CNN: łączna średnia |SHAP| 0.15307.

> **Mapowanie BCC w taksonomii ISIC 2024 (`iddx_2`):** w zbiorze `splits_metadata.csv` klasa `Malignant adnexal epithelial proliferations - Follicular` składa się w **100% (163/163)** z rozpoznań `Basal cell carcinoma` (BCC), dlatego wykres `shap_summary_bcc.png` wyjaśnia bezpośrednio klasę odpowiadającą BCC (w odróżnieniu od klasy `Malignant epidermal proliferations`, która zawiera wyłącznie raka kolczystokomórkowego SCC).

## Analiza lokalna: korekta predykcji wizyjnej

Wybrane próbki były błędnie klasyfikowane przez argmax prawdopodobieństw CNN, a meta-klasyfikator przewidział prawidłową klasę. Wkład SHAP wieku/płci dla klasy poprawnej jest dodatni. Prawdopodobieństwo CNN pokazuje, jak silnie obraz wspierał błędną klasę; SHAP waterfall pokazuje, jak cechy całej fuzji, w tym wiek/płeć, przesuwają wynik meta-modelu. Nie jest to dowód przyczynowy.

| ID/próbka | Prawdziwa klasa | CNN (prawdopodobieństwo) | Late Fusion (prawdopodobieństwo) | Wiek | Płeć | SHAP wieku/płci dla poprawnej klasy | Waterfall |
|---|---|---|---|---:|---|---|---|
| `ISIC_9618601` | Benign (unspecified) | Benign epidermal proliferations (0.651) | Benign (unspecified) (0.455) | 75.0 | male | `clinical_num__age_approx` +0.07992, `clinical_cat__sex_female` +0.00323, `clinical_cat__sex_male` +0.00293 | `../figures/xai/shap_waterfall_patient_1.png` |
| `ISIC_5045126` | Benign (unspecified) | Benign epidermal proliferations (0.470) | Benign (unspecified) (0.557) | 75.0 | male | `clinical_num__age_approx` +0.07166, `clinical_cat__sex_female` +0.00516, `clinical_cat__sex_male` +0.00375 | `../figures/xai/shap_waterfall_patient_2.png` |

## Wykresy

- Global MEL: [`shap_summary_mel.png`](../figures/xai/shap_summary_mel.png)
- Global BCC: [`shap_summary_bcc.png`](../figures/xai/shap_summary_bcc.png)
- Lokalny przypadek 1: [`shap_waterfall_patient_1.png`](../figures/xai/shap_waterfall_patient_1.png)
- Lokalny przypadek 2: [`shap_waterfall_patient_2.png`](../figures/xai/shap_waterfall_patient_2.png)
