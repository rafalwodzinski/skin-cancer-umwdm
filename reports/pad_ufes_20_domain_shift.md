# Ewaluacja Zero-Shot na zbiorze zdjęć ze smartfonów (PAD-UFES-20) — Analiza Covariate / Domain Shift

## Charakterystyka zbioru zewnętrznego i źródła przesunięcia domenowego

- **Zbiór testowy (zero-shot, bez żadnego douczania):** `PAD-UFES-20` (**N = 2,298** zdjęć klinicznych wykonanych aparatami różnych smartfonów).
- **Rozkład diagnoz:** `NEV`: 244, `SEK`: 235, `ACK`: 730, `BCC`: 845, `SCC`: 192, `MEL`: 52 (łącznie nowotwory złośliwe `BCC+SCC+MEL`: **1,089** / **47.4%**, w tym czerniak `MEL`: **52**).
- **Przesunięcie kowariantów (*Covariate Shift*):** modele trenowano wyłącznie na zestandaryzowanych, niskorozdzielczych wycinkach 3D Total Body Photography (**ISIC 2024**, stałe oświetlenie bez refleksów, mediana `133×133 px`), natomiast `PAD-UFES-20` to niekontrolowane fotografie makro ze smartfonów (zmienny balans bieli, cienie, głębia ostrości, tło, odległość od skóry).
- **Przesunięcie rozkładu klas (*Prior / Label Shift*):** w ISIC 2024 nowotwory złośliwe stanowią `0.12%` puli (1:800), podczas gdy w klinicznej kohortcie PAD-UFES-20 aż **`47.4%`**. Co więcej, w PAD-UFES-20 dominują raki skóry (`BCC` 845, `SCC` 192) oraz nieobecne w 7-klasowym schemacie ISIC 2024 rogowacenie słoneczne (`ACK` 730).
- **Ograniczenie multimodalne:** nasz najsilniejszy meta-klasyfikator **Late Fusion (`HistGradientBoosting`, `ROC-AUC = 0.9475`)** wykorzystuje 32 cechy morfometrii 3D-TBP (`tbp_lv_*`), które nie są dostępne na zwykłych zdjęciach ze smartfona — dlatego w scenariuszu mobilnym system musi opierać się wyłącznie na modelach wizyjnych CNN (lub osobnym, lekkim meta-klasyfikatorze na podstawowych cechach demograficznych).

![Analiza Domain Shift PAD-UFES-20](../figures/pad_ufes_20_domain_shift.png)

## Porównanie ilościowe: In-Domain (ISIC 2024 5-fold OOF) vs Zero-Shot Smartfony (PAD-UFES-20)

| Architektura | Domena / Zbiór | N próbek | Malignant ROC-AUC | pAUC@80%TPR (max 0.20) | Malignant PR-AUC* | Malignant Best MCC | MEL ROC-AUC | MEL pAUC@80%TPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **DenseNet-121** | ISIC 2024 (In-Domain OOF) | 320,786 | 0.9104 | 0.1368 | 0.0366 | 0.1151 | 0.8992 | 0.1304 |
| **DenseNet-121** | **PAD-UFES-20 (Zero-Shot 5-fold ens.)** | **2,298** | **0.6546** | **0.0376** | **0.6185** | **0.2631** | **0.7657** | **0.0592** |
| *DenseNet-121 (Δ Domain Shift)* | *PAD-UFES-20 − ISIC 2024* | — | *-0.2557* | *-0.0992* | —* | —* | *-0.1335* | *-0.0712* |
| **EfficientNet-B4** | ISIC 2024 (In-Domain OOF) | 320,786 | 0.8229 | 0.0908 | 0.0154 | 0.0536 | 0.8310 | 0.0897 |
| **EfficientNet-B4** | **PAD-UFES-20 (Zero-Shot 5-fold ens.)** | **2,298** | **0.5655** | **0.0253** | **0.5657** | **0.1651** | **0.6372** | **0.0368** |
| *EfficientNet-B4 (Δ Domain Shift)* | *PAD-UFES-20 − ISIC 2024* | — | *-0.2575* | *-0.0655* | —* | —* | *-0.1938* | *-0.0529* |

*\*Uwaga: `PR-AUC` i `MCC` silnie zależą od częstości bazowej klasy pozytywnej (prevalencja złośliwych rośnie z `0.12%` w ISIC 2024 do `47.4%` w PAD-UFES-20), dlatego rzetelną, niezależną od proporcji klas miarą spadku jakości przy zmianie kamery są **`ROC-AUC`** oraz **`pAUC@80%TPR`**.*

## Stabilność po pojedynczych foldach (średnia ± std z 5 modeli foldowych na PAD-UFES-20)

| Architektura | Malignant ROC-AUC (mean ± std) | pAUC@80%TPR (mean ± std) | MEL ROC-AUC (mean ± std) | Podzbiór z biopsją (`biopsed=True`) ROC-AUC |
|---|---:|---:|---:|---:|
| **DenseNet-121** | 0.6382 ± 0.0226 | 0.0372 ± 0.0017 | 0.7394 ± 0.0395 | 0.5779 |
| **EfficientNet-B4** | 0.5578 ± 0.0043 | 0.0228 ± 0.0015 | 0.6289 ± 0.0108 | 0.5336 |

## Ewaluacja wieloklasowa na 5 wspólnych podtypach (`SEK`, `NEV`, `BCC`, `SCC`, `MEL`, bez `ACK`)

| Architektura | Domena | N | ROC-AUC (OvR) | PR-AUC (macro) | MCC | F1 (macro) | Czułość MEL |
|---|---|---:|---:|---:|---:|---:|---:|
| DenseNet-121 | ISIC 2024 (5 wspólnych klas) | 731 | 0.8154 | 0.5025 | 0.4449 | 0.4952 | 0.3651 |
| **DenseNet-121** | **PAD-UFES-20 Zero-Shot (5 klas)** | **1,568** | **0.6796** | **0.3132** | **0.1708** | **0.2624** | **0.2885** |
| EfficientNet-B4 | ISIC 2024 (5 wspólnych klas) | 731 | 0.7521 | 0.3906 | 0.3141 | 0.3600 | 0.2460 |
| **EfficientNet-B4** | **PAD-UFES-20 Zero-Shot (5 klas)** | **1,568** | **0.5938** | **0.2714** | **0.0628** | **0.1119** | **0.1731** |

## Rozkład predykcji `DenseNet-121` (5-fold ensemble) per diagnoza PAD-UFES-20

| Diagnoza PAD-UFES-20 | Kategoria | N | Średnie `p_malignant` | Mediana `p_malignant` | Średnie `p_MEL` | Odsetek alarmów (`p_mal ≥ 0.5`) |
|---|---|---:|---:|---:|---:|---:|
| `NEV` | Łagodna | 244 | 0.0752 | 0.0344 | 0.0404 | 2.0% |
| `SEK` | Łagodna | 235 | 0.1175 | 0.0549 | 0.0794 | 3.8% |
| `ACK` | Przednowotworowa | 730 | 0.1598 | 0.0651 | 0.0383 | 9.5% |
| `BCC` | Złośliwa | 845 | 0.2456 | 0.1613 | 0.0470 | 17.3% |
| `SCC` | Złośliwa | 192 | 0.2489 | 0.1693 | 0.0519 | 16.7% |
| `MEL` | Złośliwa | 52 | 0.2227 | 0.1308 | 0.1888 | 17.3% |

## Wnioski do sekcji „Ograniczenia Modelu”

1. **Wyraźny efekt *Covariate / Domain Shift* przy przejściu z 3D-TBP na smartfon:** w ewaluacji zero-shot na 2,298 zdjęciach ze smartfonów (`PAD-UFES-20`) 5-foldowy zespół `DenseNet-121` osiągnął binarne `Malignant ROC-AUC = 0.6546`, `pAUC@80%TPR = 0.0376` (z 0.20) oraz `MEL ROC-AUC = 0.7657`. W porównaniu z ewaluacją wewnątrzdomenową ISIC 2024 OOF (`ROC-AUC = 0.9104`, `pAUC@80%TPR = 0.1368`) oznacza to wyraźny spadek jakości (**`Δ ROC-AUC = -0.2557`**, **`Δ pAUC@80%TPR = -0.0992`**).
2. **Konieczność adaptacji domenowej przed wdrożeniem mobilnym:** zmiana optyki, oświetlenia, odległości fotografowania oraz nieobecność wystandaryzowanych cech 3D-TBP (`tbp_lv_*`) sprawiają, że model wytrenowany wyłącznie na ISIC 2024 nie powinien być używany bezpośrednio do diagnostyki ze zwykłego telefonu bez etapu dostrajania (*fine-tuning* na danych smartfonowych) i rekalibracji progu decyzyjnego.
3. **Przewaga rozróżniania czerniaka nad zmianami niebarwnikowymi:** w obrazach mobilnych model najlepiej odróżnia silnie wybarwione czerniaki (`MEL`) od łagodnych znamion, natomiast największe nakładanie się rozkładów ryzyka dotyczy rogowacenia słonecznego (`ACK`) i niebarwnikowych raków skóry (`BCC`/`SCC`), które na smartfonie bez dermatoskopu mają bardzo zbliżoną teksturę.
