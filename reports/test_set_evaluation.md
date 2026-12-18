# Ewaluacja końcowa na odłożonym zbiorze testowym ISIC 2024 (`split == 'test'`)

## Protokół ewaluacji końcowej (zero-leakage)
- **Rozmiar zbioru testowego:** **80,199** obrazów od **207** całkowicie niewidzianych pacjentów (`0` wspólnych `patient_id` z `train_val`).
- **Rozkład złośliwych w teście:** **82** nowotworów złośliwych (BCC: `33`, SCC: `18`, MEL: `31`), łącznie **202** zmian szczegółowych po biopsji.
- **Zamrożone parametry z 5-fold CV:** meta-klasyfikator `models/meta_classifier_best.joblib` (wytrenowany na 100% `train_val`), mnożnik kalibracji progu klasy dominującej `s = 0.0239` oraz próg binarny `p_mal >= 0.03` (bez żadnego strojenia na zbiorze testowym).

## Wyniki wieloklasowe i binarne na zbiorze testowym (N = 80 199)

| Model | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Sens. MEL | pAUC@80%TPR | Mal. ROC-AUC | Mal. PR-AUC | Biopsied MCC (N=202) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tylko obraz (EfficientNet-B4, 5-fold ens.)** | 0.8182 | 0.1473 | 0.0495 | 0.1495 | 0.1290 | 0.1093 | 0.8538 | 0.0096 | 0.2794 |
| **Tylko obraz (DenseNet-121, 5-fold ens.)** | 0.9188 | 0.1531 | 0.0887 | 0.1570 | 0.2258 | 0.1612 | 0.9449 | 0.0319 | 0.2388 |
| **Tylko klinika (GBDT 3D-TBP)** | 0.9454 | 0.1651 | 0.1152 | 0.1896 | 0.0645 | 0.1585 | 0.9495 | 0.1004 | 0.2846 |
| **Late Fusion (GBDT + Optuna, zamrożony)** | 0.9627 | 0.1724 | 0.1587 | 0.2175 | 0.2258 | 0.1783 | 0.9727 | 0.1526 | 0.3182 |

## Wyniki per klasa (Late Fusion GBDT + Optuna, zamrożony s = 0.0239)

| ID | Klasa | Liczba (N) | TP | Recall | Precision | F1 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Benign (unspecified) | 79997 | 79146 | 0.9894 | 0.9986 | 0.9940 |
| 1 | Benign epidermal proliferations | 17 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 2 | Benign melanocytic proliferations | 89 | 29 | 0.3258 | 0.0469 | 0.0820 |
| 3 | Indeterminate melanocytic proliferations | 14 | 1 | 0.0714 | 0.5000 | 0.1250 |
| 4 | Malignant adnexal epithelial proliferations - Follicular | 33 | 9 | 0.2727 | 0.0506 | 0.0853 |
| 5 | Malignant epidermal proliferations | 18 | 3 | 0.1667 | 0.1000 | 0.1250 |
| 6 | Malignant melanocytic proliferations (Melanoma) | 31 | 7 | 0.2258 | 0.0737 | 0.1111 |
