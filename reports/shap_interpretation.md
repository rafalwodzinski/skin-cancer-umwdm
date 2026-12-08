# Interpretacja SHAP meta-klasyfikatora Late Fusion

## Metodologia

- Model: `/Users/julitaskorzycka/Desktop/skin-cancer-umwdm/models/meta_classifier_best.joblib`; estymator: `RandomForestClassifier`.
- Explainer: `shap.TreeExplainer (RandomForestClassifier)`.
- Test: `/Users/julitaskorzycka/Desktop/skin-cancer-umwdm/models/oof_densenet121_fold_0.parquet`; liczba próbek: **64,157**; metadane: `/Users/julitaskorzycka/Desktop/skin-cancer-umwdm/data/processed/splits_metadata.csv`.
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

- Wiek: łączna średnia |SHAP| = 0.01032; dodatnia zależność wiek–SHAP (rho Spearmana = 0.857). Starszy wiek częściej zwiększał wynik klasy MEL w tym foldzie. To opisowa zależność modelowa, nie przyczynowa.
- Płeć: średni SHAP po całym teście: `clinical_num__sex_is_missing` -0.00002, `clinical_cat__sex_female` -0.00017, `clinical_cat__sex_male` -0.00010; łączna średnia |SHAP| cech płci = 0.00124. Średni wkład jest niewielki w porównaniu z prawdopodobieństwami obrazu CNN (0.11625) i wiekiem (0.01032). To średnie globalne, nie efekt dla konkretnej kategorii płci.
- Prawdopodobieństwa obrazu CNN: łączna średnia |SHAP| 0.11625.

### Klasa BCC proxy: Malignant epidermal proliferations (szersza klasa; nie jest specyficzna dla BCC)

| Cecha | Średnie |SHAP| |
|---|---:|
| `cnn_probs__prob_Malignant_epidermal_proliferations` | 0.06984 |
| `cnn_probs__prob_Benign_unspecified` | 0.02455 |
| `cnn_probs__prob_Benign_melanocytic_proliferations` | 0.02168 |
| `cnn_probs__prob_Malignant_adnexal_epithelial_proliferations_Follicular` | 0.02118 |
| `clinical_num__clin_size_long_diam_mm` | 0.01283 |
| `cnn_probs__prob_Indeterminate_melanocytic_proliferations` | 0.01058 |
| `clinical_num__age_approx` | 0.00956 |
| `cnn_probs__prob_Benign_epidermal_proliferations` | 0.00460 |

- Wiek: łączna średnia |SHAP| = 0.00956; dodatnia zależność wiek–SHAP (rho Spearmana = 0.608). Starszy wiek częściej zwiększał wynik tej szerszej klasy w tym foldzie. To opisowa zależność modelowa, nie przyczynowa.
- Płeć: średni SHAP po całym teście: `clinical_num__sex_is_missing` +0.00000, `clinical_cat__sex_female` -0.00103, `clinical_cat__sex_male` -0.00105; łączna średnia |SHAP| cech płci = 0.00328. Wartość jest znacznie mniejsza niż wkład prawdopodobieństw CNN (0.15685). To średnie globalne, nie efekt dla konkretnej kategorii płci.
- Prawdopodobieństwa obrazu CNN: łączna średnia |SHAP| 0.15685.

> **Ograniczenie BCC:** osobna klasa BCC nie występuje w etykietach modelu. Wykres `shap_summary_bcc.png` używa szerszej klasy `Malignant epidermal proliferations` jako jawnie oznaczonego proxy i nie może być interpretowany jako wyjaśnienie BCC specyficzne.

## Analiza lokalna: korekta predykcji wizyjnej

Wybrane próbki były błędnie klasyfikowane przez argmax prawdopodobieństw CNN, a meta-klasyfikator przewidział prawidłową klasę. Wkład SHAP wieku/płci dla klasy poprawnej jest dodatni. Prawdopodobieństwo CNN pokazuje, jak silnie obraz wspierał błędną klasę; SHAP waterfall pokazuje, jak cechy całej fuzji, w tym wiek/płeć, przesuwają wynik meta-modelu. Nie jest to dowód przyczynowy.

| ID/próbka | Prawdziwa klasa | CNN (prawdopodobieństwo) | Late Fusion (prawdopodobieństwo) | Wiek | Płeć | SHAP wieku/płci dla poprawnej klasy | Waterfall |
|---|---|---|---|---:|---|---|---|
| `ISIC_9618601` | Benign (unspecified) | Benign epidermal proliferations (0.651) | Benign (unspecified) (0.455) | 75.0 | male | `clinical_num__age_approx` +0.07992, `clinical_cat__sex_female` +0.00323, `clinical_cat__sex_male` +0.00293 | `../figures/xai/shap_waterfall_patient_1.png` |
| `ISIC_5045126` | Benign (unspecified) | Benign epidermal proliferations (0.470) | Benign (unspecified) (0.557) | 75.0 | male | `clinical_num__age_approx` +0.07166, `clinical_cat__sex_female` +0.00516, `clinical_cat__sex_male` +0.00375 | `../figures/xai/shap_waterfall_patient_2.png` |

## Wykresy

- Global MEL: [`shap_summary_mel.png`](../figures/xai/shap_summary_mel.png)
- Global BCC / jawnie oznaczone proxy: [`shap_summary_bcc.png`](../figures/xai/shap_summary_bcc.png)
- Lokalny przypadek 1: [`shap_waterfall_patient_1.png`](../figures/xai/shap_waterfall_patient_1.png)
- Lokalny przypadek 2: [`shap_waterfall_patient_2.png`](../figures/xai/shap_waterfall_patient_2.png)
