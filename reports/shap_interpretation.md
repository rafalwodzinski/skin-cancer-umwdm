# Interpretacja SHAP meta-klasyfikatora Late Fusion

## Metodologia

- Model: `models/meta_classifier_best.joblib`; estymator: `HistGradientBoostingClassifier`.
- Explainer: `shap.TreeExplainer (HistGradientBoostingClassifier, log-odds)`.
- Test: `models/oof_densenet121_fold_0.parquet`; liczba próbek: **5,000**; metadane: `data/processed/splits_metadata.csv`.
- Weryfikacja bez przecieku: meta-model dopasowano ponownie z hiperparametrami Issue #17 na foldach `1, 2, 3, 4`, a cały testowy fold pozostał wyłączony z treningu.
- Dla Random Forest `TreeExplainer` wyjaśnia prawdopodobieństwa klas po preprocessing'u.
- `summary_plot` pokazuje globalny rozkład wpływu cech na wynik klasy w całym zbiorze; `waterfall` rozkłada wynik pojedynczej próbki od wartości bazowej do predykcji.
- Wartości SHAP opisują wkład modelowy, nie zależność przyczynową ani samodzielny dowód kliniczny.

## Interpretacja globalna

### Klasa Malignant melanocytic proliferations (Melanoma)

| Cecha | Średnie |SHAP| |
|---|---:|
| `cnn_probs__prob_Malignant_melanocytic_proliferations_Melanoma` | 0.20500 |
| `clinical_num__prob_Benign_unspecified_pat_z` | 0.16210 |
| `clinical_num__prob_Malignant_melanocytic_proliferations_Melanoma_pat_z` | 0.15605 |
| `clinical_num__tbp_lv_y` | 0.15014 |
| `clinical_num__tbp_lv_deltaLBnorm_pat_z` | 0.11556 |
| `clinical_num__tbp_lv_minorAxisMM` | 0.10297 |
| `clinical_num__patient_lesion_count` | 0.10005 |
| `clinical_num__tbp_lv_x` | 0.08049 |

- Wiek: łączna średnia |SHAP| = 0.01374; dodatnia zależność wiek–SHAP (rho Spearmana = 0.645). Starsze obserwacje częściej zwiększały wynik klasy. To opisowa zależność modelowa, nie przyczynowa.
- Płeć: `clinical_num__sex_is_missing`: średni SHAP +0.00000, `clinical_cat__sex_female`: średni SHAP +0.00000, `clinical_cat__sex_male`: średni SHAP +0.00000; łączna średnia |SHAP| cech płci = 0.00000. Są to średnie po całym teście, a nie efekt dla konkretnej kategorii płci; różnice między osobami pokazuje waterfall.
- Prawdopodobieństwa obrazu CNN: łączna średnia |SHAP| 0.38970.

### Klasa Malignant adnexal epithelial proliferations - Follicular (BCC w taksonomii ISIC 2024 iddx_2)

| Cecha | Średnie |SHAP| |
|---|---:|
| `cnn_probs__prob_Malignant_adnexal_epithelial_proliferations_Follicular` | 0.26302 |
| `cnn_probs__prob_Malignant_epidermal_proliferations` | 0.16373 |
| `clinical_num__age_approx` | 0.15945 |
| `clinical_num__tbp_lv_nevi_confidence` | 0.15593 |
| `cnn_probs__prob_Indeterminate_melanocytic_proliferations` | 0.10488 |
| `clinical_num__tbp_lv_deltaA` | 0.09507 |
| `clinical_num__tbp_lv_stdLExt` | 0.08437 |
| `clinical_num__tbp_lv_deltaLBnorm` | 0.07962 |

- Wiek: łączna średnia |SHAP| = 0.15945; dodatnia zależność wiek–SHAP (rho Spearmana = 0.724). Starsze obserwacje częściej zwiększały wynik klasy. To opisowa zależność modelowa, nie przyczynowa.
- Płeć: `clinical_num__sex_is_missing`: średni SHAP +0.00000, `clinical_cat__sex_female`: średni SHAP -0.00078, `clinical_cat__sex_male`: średni SHAP +0.00000; łączna średnia |SHAP| cech płci = 0.00552. Są to średnie po całym teście, a nie efekt dla konkretnej kategorii płci; różnice między osobami pokazuje waterfall.
- Prawdopodobieństwa obrazu CNN: łączna średnia |SHAP| 0.60685.

> **Mapowanie BCC w taksonomii ISIC 2024 (`iddx_2`):** w zbiorze `splits_metadata.csv` klasa `Malignant adnexal epithelial proliferations - Follicular` składa się w **100% (163/163)** z rozpoznań `Basal cell carcinoma` (BCC), dlatego wykres `shap_summary_bcc.png` wyjaśnia bezpośrednio klasę odpowiadającą BCC (w odróżnieniu od klasy `Malignant epidermal proliferations`, która zawiera wyłącznie raka kolczystokomórkowego SCC).

## Analiza lokalna: korekta predykcji wizyjnej

Wybrane próbki były błędnie klasyfikowane przez argmax prawdopodobieństw CNN, a meta-klasyfikator przewidział prawidłową klasę. Wkład SHAP wieku/płci dla klasy poprawnej jest dodatni. Prawdopodobieństwo CNN pokazuje, jak silnie obraz wspierał błędną klasę; SHAP waterfall pokazuje, jak cechy całej fuzji, w tym wiek/płeć, przesuwają wynik meta-modelu. Nie jest to dowód przyczynowy.

| ID/próbka | Prawdziwa klasa | CNN (prawdopodobieństwo) | Late Fusion (prawdopodobieństwo) | Wiek | Płeć | SHAP wieku/płci dla poprawnej klasy | Waterfall |
|---|---|---|---|---:|---|---|---|
| `ISIC_2920305` | Benign epidermal proliferations | Benign (unspecified) (0.558) | Benign epidermal proliferations (0.320) | 65.0 | male | `clinical_num__age_approx` +0.17197, `clinical_cat__sex_female` +0.03042, `clinical_cat__sex_male` +0.00313 | `../figures/xai/shap_waterfall_patient_1.png` |
| `ISIC_0911056` | Benign melanocytic proliferations | Benign (unspecified) (0.414) | Benign melanocytic proliferations (0.491) | 40.0 | male | `clinical_num__age_approx` +0.14450, `clinical_cat__sex_female` +0.00000, `clinical_cat__sex_male` +0.00000 | `../figures/xai/shap_waterfall_patient_2.png` |

## Wykresy

- Global MEL: [`shap_summary_mel.png`](../figures/xai/shap_summary_mel.png)
- Global BCC: [`shap_summary_bcc.png`](../figures/xai/shap_summary_bcc.png)
- Lokalny przypadek 1: [`shap_waterfall_patient_1.png`](../figures/xai/shap_waterfall_patient_1.png)
- Lokalny przypadek 2: [`shap_waterfall_patient_2.png`](../figures/xai/shap_waterfall_patient_2.png)
