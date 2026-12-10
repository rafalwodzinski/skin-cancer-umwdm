# Analiza błędów - Grad-CAM

## Podsumowanie
- Analizowane błędy: 20
- False Negatives dla MEL: 20
- Architektura: `densenet121`
- Siatka błędów: [`gradcam_errors.png`](../figures/xai/gradcam_errors.png)
- Siatka poprawnych diagnoz: [`gradcam_correct.png`](../figures/xai/gradcam_correct.png)

## Hipotezy przyczyn błędów
- Artefakty obrazu, włosy i liniowe markery.
- Słaby kontrast lub graniczne cechy zmiany.
- Nierównomierność liczności klas i podobieństwo wizualne klas.
- Niewłaściwa lokalizacja przez sieć (np. skóra, narzędzie, tło).
- Niedostateczna rejestracja nieregularności, wielobarwności i asymetrii.

## Przypadki do ręcznej analizy

| # | image_id | typ | true | pred | confidence | obserwacje kliniczno-wizualne |
| ---: | --- | --- | --- | --- | ---: | --- |
| 1 | `ISIC_4867539` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.997 | TODO: uzupełnić po obejrzeniu mapy |
| 2 | `ISIC_2346081` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.996 | TODO: uzupełnić po obejrzeniu mapy |
| 3 | `ISIC_3581982` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.983 | TODO: uzupełnić po obejrzeniu mapy |
| 4 | `ISIC_9452490` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.961 | TODO: uzupełnić po obejrzeniu mapy |
| 5 | `ISIC_0275647` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.958 | TODO: uzupełnić po obejrzeniu mapy |
| 6 | `ISIC_3266736` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.956 | TODO: uzupełnić po obejrzeniu mapy |
| 7 | `ISIC_4882116` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.946 | TODO: uzupełnić po obejrzeniu mapy |
| 8 | `ISIC_6177157` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.935 | TODO: uzupełnić po obejrzeniu mapy |
| 9 | `ISIC_8521796` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.924 | TODO: uzupełnić po obejrzeniu mapy |
| 10 | `ISIC_6561814` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign melanocytic proliferations | 0.923 | TODO: uzupełnić po obejrzeniu mapy |
| 11 | `ISIC_1257488` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.922 | TODO: uzupełnić po obejrzeniu mapy |
| 12 | `ISIC_3964079` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.922 | TODO: uzupełnić po obejrzeniu mapy |
| 13 | `ISIC_3398012` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.912 | TODO: uzupełnić po obejrzeniu mapy |
| 14 | `ISIC_8487444` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign melanocytic proliferations | 0.911 | TODO: uzupełnić po obejrzeniu mapy |
| 15 | `ISIC_5624290` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.910 | TODO: uzupełnić po obejrzeniu mapy |
| 16 | `ISIC_9735344` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.903 | TODO: uzupełnić po obejrzeniu mapy |
| 17 | `ISIC_7703236` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.893 | TODO: uzupełnić po obejrzeniu mapy |
| 18 | `ISIC_1621074` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign (unspecified) | 0.884 | TODO: uzupełnić po obejrzeniu mapy |
| 19 | `ISIC_4629159` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Benign melanocytic proliferations | 0.883 | TODO: uzupełnić po obejrzeniu mapy |
| 20 | `ISIC_1186361` | FN_MEL | Malignant melanocytic proliferations (Melanoma) | Malignant adnexal epithelial proliferations - Follicular | 0.877 | TODO: uzupełnić po obejrzeniu mapy |

## Wnioski końcowe

TODO: Podsumować wspólne wzorce uwidocznione na mapach Grad-CAM.

## Zalecane kroki

- TODO: poprawić augmentacje dla dominujących artefaktów.
- TODO: wskazać klasy wymagające większej liczby lub lepszego jakościowo zbioru treningowego.
- TODO: ustalić kliniczne kryterium priorytetu dla False Negatives MEL.
