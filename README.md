# Wieloklasowa diagnostyka nowotworów i zmian skórnych (ISIC 2024)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![Gradio](https://img.shields.io/badge/Gradio-5.x%20GUI-orange)
![Tests](https://img.shields.io/badge/Tests-123%20Passed-brightgreen)

Modularne repozytorium projektu z przedmiotu **Uczenie Maszynowe w Diagnostyce Medycznej** (Politechnika Krakowska, Wydział Informatyki i Matematyki): *"Wieloklasowa diagnostyka nowotworów i zmian skórnych z wykorzystaniem fuzji multimodalnej (sieci CNN + metadane kliniczne 3D-TBP) oraz metod wyjaśnialnej sztucznej inteligencji (XAI) na zbiorze ISIC 2024"*.

System łączy głębokie sieci konwolucyjne (**DenseNet-121** jako model bazowy oraz **EfficientNet-B4** jako model porównawczy, a także eksperyment segmentacji **U-Net**) z przedbiopsyjnymi metadanymi klinicznymi, 32 cechami morfometrii 3D-TBP (`tbp_lv_*`) i kontekstem wewnątrzpacjenckim *Ugly Duckling* (`*_pat_z`) w potoku **Late Fusion** (`HistGradientBoosting` + strojenie bayesowskie **Optuna TPE**). Całość uzupełniają wyjaśnienia **SHAP** i bezwyciekowy **Grad-CAM**, ewaluacja przesunięcia domenowego na zdjęciach ze smartfonów (**PAD-UFES-20**) oraz dwutrybowy interfejs diagnostyczny **Gradio**.

### Najważniejsze wyniki projektu

| Eksperyment / Zbiór | Model / Wariant | ROC-AUC (OvR) | Mal. ROC-AUC | pAUC@80%TPR (max 0,20) | MCC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **5-fold CV (OOF, N = 320 786)** | DenseNet-121 (tylko obraz) | 0,8814 | 0,9104 | 0,1368 | 0,0903 |
| **5-fold CV (OOF, N = 320 786)** | EfficientNet-B4 (tylko obraz) | 0,8041 | 0,8229 | 0,0908 | 0,0479 |
| **5-fold CV (OOF, N = 320 786)** | Late Fusion GUI (obraz + 5 cech wywiadu) | 0,9260 | 0,9426 | 0,1547 | 0,1080 |
| **5-fold CV (OOF, N = 320 786)** | Late Fusion 3D-TBP + Optuna (61 cech) | 0,9475 | 0,9508 | 0,1587 | 0,1433 |
| **Zbiór testowy Hold-Out (N = 80 199)** | **Late Fusion 3D-TBP (5-fold ensemble)** | **0,9627** | **0,9727** | **0,1783** | **0,1587** |
| **Zero-Shot Smartfon (PAD-UFES-20, N = 2 298)** | DenseNet-121 (5-fold ensemble, Domain Shift) | 0,6796 *(5 kl.)* | 0,6546 | 0,0376 | — |

---

## 📁 Struktura repozytorium

```text
skin-cancer-umwdm/
├── 01_clinical_eda.ipynb     # EDA kliniczna i testy statystyczne dla ISIC 2024
├── app.py                    # Dwutrybowy panel diagnostyczny Gradio (uproszczony + 3D-TBP)
├── train.py                  # Główny skrypt CLI do treningu pojedynczego foldu CNN
├── environment.yml           # Definicja środowiska Conda / Mamba
├── requirements.txt          # Zależności dla instalatora pip / venv
├── requirements-hf.txt       # Odchudzone zależności pod wdrożenie na Hugging Face Spaces
├── .env.example              # Szablon konfiguracji zmiennych środowiskowych (Kaggle + HF Hub)
├── .gitignore                # Reguły ignorowania plików dla Git
├── README.md                 # Dokumentacja projektu
│
├── examples/                 # Przykładowe przypadki pacjentów do sekcji `gr.Examples()` w `app.py`
├── docs/                     # Instrukcja wdrożenia demo na Hugging Face Spaces (`hf_spaces_deployment.md`)
│
├── data/                     # Katalog danych lokalnych (ignorowany w git)
│   ├── raw/                  # Surowe obrazy i metadane ISIC 2024, ISIC 2018 Task 1, PAD-UFES-20
│   └── processed/            # Podziały StratifiedGroupKFold (`splits_metadata.csv`), `class_weights.json`, OOF
│
├── models/                   # Lokalne wagi modeli i artefakty (.pth, .joblib, .parquet) (ignorowane w git)
├── reports/                  # Raporty eksperymentów (.md, .csv, .json): EDA, CV, Optuna, XAI, test, PAD-UFES-20
│
├── src/                      # Kod źródłowy (pakiet modularny)
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── augmentations.py  # Potoki augmentacji Albumentations (klasyfikacja + U-Net)
│   │   ├── dataset.py        # Klasa ISICDataset (obrazy, maski, metadane), padding do 16
│   │   ├── download_data.py  # Pobieranie ISIC 2024, ISIC 2018 Task 1 i PAD-UFES-20 z Kaggle API
│   │   ├── prepare_splits.py # StratifiedGroupKFold (zero-leakage po patient_id), imputacja MNAR, wagi klas
│   │   └── visualize_augmentations.py # Podgląd transformacji Albumentations
│   ├── models/
│   │   ├── __init__.py
│   │   ├── densenet.py       # Fabryka modeli timm (DenseNet-121, EfficientNet-B4) i ekstraktor embeddingów
│   │   ├── efficientnet_b4.py # CV EfficientNet-B4, OOF, Late Fusion i porównanie architektur
│   │   ├── evaluate_test_set.py # Jednorazowa ewaluacja końcowa zamrożonego systemu na zbiorze testowym (N=80 199)
│   │   ├── extract_features.py # Eksport OOF .parquet (embeddingi CNN + prawdopodobieństwa + image_id)
│   │   ├── feature_fusion.py # Eksperyment: Feature Fusion (Raw 1024 vs PCA-16) vs Late Fusion (SVC, RF)
│   │   ├── gradcam_analysis.py # Mapy cieplne Grad-CAM (strict OOF per-fold) oraz analiza błędów FN_MEL
│   │   ├── inference.py      # Dwutrybowy silnik wnioskowania pojedynczej próbki (CNN + Late Fusion + Grad-CAM)
│   │   ├── late_fusion.py    # Late Fusion (Stacking OOF + 3D-TBP + Ugly Duckling) + Optuna i eksport .joblib
│   │   ├── pad_ufes_eval.py  # Ewaluacja zero-shot na zdjęciach ze smartfonów (PAD-UFES-20, Domain Shift)
│   │   ├── shap_analysis.py  # Wyjaśnialność SHAP (globalne MEL/BCC + lokalne waterfall)
│   │   ├── train_gui_meta.py # Trening lekkiego 14-cechowego meta-klasyfikatora dla trybu uproszczonego GUI
│   │   ├── trainer.py        # Klasa Trainer (AMP, BalancedEpochSampler, CrossEntropyLoss, CSVLogger)
│   │   └── unet_segmentation.py # Trening U-Net (ResNet-34), maski dla ISIC 2024 i CV przed/po maskowaniu
│   └── utils/
│       ├── __init__.py
│       ├── artifact_sync.py  # Synchronizacja (download/upload) artefaktów modeli z Kaggle
│       ├── demo_examples.py  # Generator i loader przykładowych przypadków do Gradio `gr.Examples()`
│       ├── device_check.py   # Weryfikacja akceleratora sprzętowego (CUDA / MPS / CPU)
│       ├── logger.py         # Eksport modułu CSVLogger
│       └── metrics.py        # Metryki medyczne (MCC, F1, ROC-AUC, PR-AUC, pAUC@80%TPR, kalibracja priora)
│
├── tests/                    # Pakiet 123 testów jednostkowych i integracyjnych (pytest)
│   ├── __init__.py
│   ├── conftest.py           # Fixtury (syntetyczne obrazy, ramki metadanych)
│   ├── test_app_gui.py       # Testy panelu Gradio (`app.py`), dwutrybowego `inference.py` i parsera 3D-TBP
│   ├── test_augmentations.py # Testy potoków Albumentations
│   ├── test_data_infrastructure.py # Testy infrastruktury danych, Kaggle API i akceleratorów
│   ├── test_dataset.py       # Testy kształtu tensorów, paddingu do 16 i masek
│   ├── test_densenet.py      # Testy timm DenseNet-121 i ekstraktora 1024 cech
│   ├── test_efficientnet_b4.py # Testy akumulacji gradientów, OOF i porównania architektur
│   ├── test_feature_fusion.py # Testy potoków Feature Fusion (Raw 1024 vs PCA-16) i Late Fusion
│   ├── test_gradcam_analysis.py # Testy strict OOF Grad-CAM i analizy błędów FN_MEL
│   ├── test_late_fusion.py   # Testy Late Fusion (Tylko obraz/klinika/Fuzja), Optuny i serializacji .joblib
│   ├── test_metrics.py       # Weryfikacja metryk medycznych, pAUC@80%TPR i CSVLoggera
│   ├── test_pad_ufes_eval.py # Testy mapowania taksonomii i ewaluacji zero-shot PAD-UFES-20
│   ├── test_prepare_splits.py # Testy zero-leakage StratifiedGroupKFold i wag klas
│   ├── test_shap_analysis.py # Testy wieloklasowego SHAP, mapowania MEL/BCC i raportu XAI
│   ├── test_trainer.py       # Testy CrossEntropyLoss z JSON, Trainera, CLI i eksportu OOF .parquet
│   └── test_unet_segmentation.py # Maski U-Net, dylatacja, wizualizacja i porównanie CV
│
├── figures/                  # Wykresy i wizualizacje badawcze (300 DPI)
│   ├── eda/                  # Wykresy z EDA klinicznej ISIC 2024 (.png)
│   ├── xai/                  # Globalne/lokalne wykresy SHAP oraz siatki Grad-CAM (.png)
│   ├── learning_curves_densenet.png
│   ├── models_and_optuna_comparison.png
│   ├── roc_pauc_and_confusion_matrix.png
│   ├── test_set_evaluation.png
│   ├── pad_ufes_20_domain_shift.png
│   ├── unet_segmentation_examples.png
│   └── augmentation_preview.png
│
└── old_notebooks/            # Pierwotne notatniki badawcze z poprzedniej fazy projektu (archiwum)
    ├── 01_data_preparation.ipynb
    ├── 02_densente_training.ipynb
    ├── 03_hybrid_models_training.ipynb
    └── 04_models_comparison.ipynb
```

---

## ⚙️ Instalacja środowiska (Environment Setup)

Projekt można zainstalować zarówno za pomocą menedżera **Conda / Mamba**, jak i standardowego **Python venv + pip**.

### Wariant 1: Conda / Mamba (Rekomendowany)

```bash
# 1. Klonowanie repozytorium (jeśli jeszcze nie sklonowano)
git clone https://github.com/rafalwodzinski/skin-cancer-umwdm.git
cd skin-cancer-umwdm

# 2. Utworzenie środowiska z pliku environment.yml
conda env create -f environment.yml
# LUB (znacznie szybsza instalacja przez mamba):
# mamba env create -f environment.yml

# 3. Aktywacja środowiska
conda activate skin-cancer-umwdm
```

### Wariant 2: Python Virtual Environment (`venv` + `pip`)

```bash
# 1. Utworzenie wirtualnego środowiska (Python 3.11+)
python3 -m venv venv

# 2. Aktywacja środowiska
# Na systemach macOS / Linux:
source venv/bin/activate
# Na systemie Windows:
# venv\Scripts\activate

# 3. Aktualizacja pip i instalacja zależności
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🔑 Konfiguracja zmiennych środowiskowych (`.env`)

Do komunikacji z Kaggle API (pobieranie surowych danych i artefaktów modeli) wymagane są klucze uwierzytelniające.

1. Utwórz lokalny plik `.env` na podstawie szablonu:
   ```bash
   cp .env.example .env
   ```
2. Poproś właściciela zbiorów na Kaggle o dodanie Twojego konta w **Settings -> Sharing** (rola **Viewer** do pobierania `isic2024`, rola **Editor** do wysyłania artefaktów do `skin-cancer-models-artifacts`).
3. Pobierz swój token z Kaggle: przejdź do profilu [Kaggle](https://www.kaggle.com/) -> `Settings` -> sekcja `API` -> wygeneruj nowy token (`KGAT_...` lub klasyczny `kaggle.json`).
4. Uzupełnij w pliku `.env` swoje wartości (wystarczy `KAGGLE_API_TOKEN` dla nowego tokenu `KGAT_...` albo para `KAGGLE_USERNAME` + `KAGGLE_KEY`):
   ```env
   KAGGLE_API_TOKEN=KGAT_twoj_token_api
   # LUB klasycznie:
   KAGGLE_USERNAME=twoj_login_kaggle
   KAGGLE_KEY=twoj_klucz_api_kaggle

   # Identyfikatory prywatnych zbiorów zespołu (nie zmieniaj właściciela!):
   KAGGLE_RAW_DATASET="rafalwodzinski/isic2024"
   KAGGLE_ARTIFACTS_DATASET="rafalwodzinski/skin-cancer-models-artifacts"
   ```
> [!NOTE]
> Plik `.env` jest ignorowany przez `.gitignore` i nie zostanie przypadkowo wypchnięty do repozytorium.

---

## ⚡ Weryfikacja akceleracji sprzętowej (`device_check.py`)

Aby upewnić się, że PyTorch poprawnie wykrywa akcelerację sprzętową (**NVIDIA CUDA** lub **Apple Silicon MPS**):

```bash
python src/utils/device_check.py
```

Skrypt weryfikuje dostępność w hierarchii: `cuda` -> `mps` -> `cpu` i wyświetli aktywne urządzenie oraz wersję PyTorch.

---

## 📦 Architektura danych i synchronizacja Kaggle API

Repozytorium GitHub nie przechowuje dużych plików binarnych (obrazów, plików wag `.pth`, wektorów `.parquet`). Wszystkie dane przechowywane są na platformie Kaggle.

> [!IMPORTANT]
> **Zasada podziału zadań w zespole:**
> - **Surowe obrazy (`download_data.py`) pobierają TYLKO osoby trenujące sieci konwolucyjne / wizyjne na mocnym sprzęcie.**
> - **Reszta zespołu NIE pobiera surowych danych! Wszyscy pozostali członkowie zespołu korzystają wyłącznie ze współdzielonych wag modeli i wyekstrahowanych cech przy użyciu `src/utils/artifact_sync.py`.**

### 1. Pobieranie surowych danych z Kaggle API (`download_data.py`)

```bash
# Główny zbiór treningowy ISIC 2024 (do data/raw/):
python src/data/download_data.py

# Pobranie wyłącznie plików metadanych (.csv) ISIC 2024 bez obrazów (np. do EDA):
python src/data/download_data.py --metadata-only

# Zbiór segmentacyjny ISIC 2018 Task 1 (2 594 obrazy + maski ground truth do U-Net -> data/raw/isic2018_task1/):
python src/data/download_data.py --preset isic2018_task1

# Zbiór klinicznych zdjęć ze smartfonów PAD-UFES-20 (walidacja zewnętrzna -> data/raw/pad_ufes_20/):
python src/data/download_data.py --preset pad_ufes_20

# Wymuszenie ponownego pobrania nawet jeśli dane już istnieją:
python src/data/download_data.py --force
```

Skrypt automatycznie sprawdza obecność danych w `data/raw/` (pomijając `.gitkeep`), a jeśli katalog nie jest pusty, informuje o tym i pomija ponowne pobieranie.

### 2. Współdzielenie artefaktów i wag modeli (`artifact_sync.py`)

Katalog `models/` w korzeniu projektu służy do wymiany wag modeli `.pth`, metadanych oraz wyekstrahowanych embeddingów `.parquet`:

```bash
# Pobranie najnowszych modeli i artefaktów do folderu models/:
python src/utils/artifact_sync.py --download

# Wypchnięcie nowej wersji wytrenowanych modeli na Kaggle (zawsze po wcześniejszym --download!):
python src/utils/artifact_sync.py --upload -m "Wytrenowane wagi DenseNet-121 fold 0 (MCC: 0.74)"
```

> [!TIP]
> Przed każdym `--upload` uruchom najpierw `--download`, aby w katalogu `models/` mieć komplet aktualnych plików zespołu i nie nadpisać cudzych artefaktów.

Funkcje te można również importować bezpośrednio w kodzie Python:
```python
from src.utils.artifact_sync import download_artifacts, upload_artifacts

# Pobranie artefaktów do katalogu models/ w korzeniu projektu
download_artifacts()

# Upload nowej wersji po treningu
upload_artifacts(folder_to_upload="models/", version_notes="Nowe wagi DenseNet")
```


---

## 🧪 Uruchamianie testów jednostkowych

Pakiet **123 testów jednostkowych i integracyjnych** weryfikuje poprawność wszystkich modułów deterministycznie (bez konieczności pobierania pełnego zbioru ImageNet czy ISIC):
* Brak przecieku pacjentów w `StratifiedGroupKFold`, poprawność podziału `train_val`/`test`, imputację MNAR i obliczanie wag klas.
* Kształty tensorów `ISICDataset` (dopełnienie bez zniekształcania do wielokrotności 16), potoki augmentacji Albumentations oraz maskowanie U-Net.
* Propagację w przód (`forward pass`) dla `DenseNet-121` i `EfficientNet-B4`, ekstraktor cech OOF `.parquet`, dwuetapowy `Trainer` i `train.py --dry-run`.
* Metryki medyczne (`MCC`, `F1-macro`, `ROC-AUC`, `PR-AUC`, oficjalną `pAUC@80%TPR`), bezwyciekową kalibrację priora, Feature Fusion vs Late Fusion, Optunę, `TreeSHAP`, strict OOF Grad-CAM, mapowanie taksonomii PAD-UFES-20 oraz dwutrybowy panel Gradio z parserem 3D-TBP.

Aby uruchomić wszystkie testy:

```bash
pytest
```

Szczegółowy widok wykonania:

```bash
pytest -v
```

---

## 🚀 Przygotowanie podziałów, trening bazowy (`train.py`) i eksport OOF `.parquet`

### Krok 1: Przygotowanie podziałów `StratifiedGroupKFold` i wag klas (`prepare_splits.py`)

```bash
# Rekomendowany podział wieloklasowy ISIC 2024 (iddx_2 + klasa 'Benign (unspecified)' -> 7 klas, ~401 tys. zdjęć):
python src/data/prepare_splits.py --target-col iddx_2 --min-samples 50 --fill-missing-benign

# Alternatywnie podział 3-klasowy na kategoriach głównych iddx_1:
# python src/data/prepare_splits.py --target-col iddx_1 --min-samples 50
```

Skrypt zapisuje `data/processed/splits_metadata.csv` oraz `data/processed/class_weights.json`.

### Krok 2: Trening klasyfikatora bazowego DenseNet-121 (`train.py`)

Punkt wejścia `train.py` trenuje model `timm` (`densenet121`) z ochroną VRAM (`torch.amp.autocast`), ważoną funkcją straty `CrossEntropyLoss(weight=...)` (z `class_weights.json`) oraz logowaniem co epokę przez `CSVLogger`. Po zakończeniu treningu zapisuje model **`models/densenet121.pth`**, log **`metrics_history_fold_{k}.csv`**, macierz pomyłek **`confusion_matrix_fold_{k}.png`** oraz plik Out-Of-Fold **`oof_densenet121_fold_{k}.parquet`** (1024 cechy + prawdopodobieństwa + `image_id`).

#### 1. Rekomendowany trening foldu 0 (ISIC 2024 — `BalancedEpochSampler`, akceleracja `160×160` + szybka walidacja pośrednia + 100% pełny OOF):
```bash
# Świeża podpróbka Benign w każdej epoce (15:1 względem klas mniejszościowych) + 100% klas rzadkich
# + automatyczne wagi 1/sqrt(N_eff), label_smoothing=0.0, img-size=160 (natywna rozdzielczość ISIC 2024),
# szybka walidacja pośrednia (--val-max-majority 10000) oraz 100% pełny eksport OOF po treningu:
python train.py \
    --fold 0 \
    --metadata-path data/processed/splits_metadata.csv \
    --images-dir data/raw/ISIC_2024_Training_Input \
    --output-dir models \
    --max-majority-ratio 15.0 \
    --minority-repeat 2 \
    --img-size 160 \
    --val-max-majority 10000 \
    --batch-size 64 \
    --num-workers 6 \
    --warmup-epochs 3 \
    --finetune-epochs 12
```

#### 2. Szybka weryfikacja przepływu (Dry-Run / Smoke Test):
```bash
python train.py \
    --metadata-path data/processed/splits_metadata.csv \
    --images-dir data/raw/ISIC_2024_Training_Input \
    --output-dir models \
    --dry-run \
    --no-pretrained \
    --batch-size 4
```

### Segmentacja U-Net i porównanie klasyfikacji przed/po maskowaniu (Issue #13)

Skrypt wykorzystuje istniejący preprocessing Gauss + CLAHE z Issue #16, uczy U-Net
z encoderem ResNet-34 pretrenowanym na ImageNet (domyślnie 10 epok), generuje
dylatowane maski dla wszystkich obrazów z `splits_metadata.csv` — również dla
`split=test` — i uruchamia ten sam DenseNet-121 baseline osobno na obrazach
oryginalnych i wymaskowanych. Testowy split nie bierze udziału w treningu ani w
porównaniu CV.

Do treningu U-Net potrzebne są obrazy **oraz prawdziwe maski referencyjne** z
datasetu segmentacyjnego **ISIC 2018 Task 1** (pobierane komendą `python src/data/download_data.py --preset isic2018_task1`).
Nazwy obrazów i masek muszą mieć wspólny identyfikator; obsługiwane są m.in. maski `ISIC_..._segmentation.png`.

```bash
python -m src.models.unet_segmentation \
    --metadata-path data/processed/splits_metadata.csv \
    --images-dir data/raw/ISIC_2024_Training_Input \
    --segmentation-images-dir data/raw/isic2018_task1/ISIC2018_Task1-2_Training_Input \
    --segmentation-masks-dir data/raw/isic2018_task1/ISIC2018_Task1_Training_GroundTruth \
    --baseline-dir models \
    --img-size 160 \
    --unet-batch-size 64 \
    --device mps
```

Wyniki trafiają do `models/unet_segmentation/`, `unet_masks/`,
`figures/unet_segmentation_examples.png` oraz `reports/unet_cv_comparison.csv`.
CSV zawiera metryki każdego foldu i średnią/odchylenie standardowe dla baseline,
wariantu maskowanego oraz różnicy (`masked - baseline`). Przekazanie `--baseline-dir models`
pozwala ponownie wykorzystać już wytrenowane predykcje DenseNet-121 bez powtarzania 5 foldów baseline'u.
Istniejące maski w `unet_masks/` są domyślnie pomijane przy wznowieniu (`--overwrite-masks` wymusza nadpisanie).
Dla istniejącego, kompletnego checkpointu można pominąć trening U-Net przez
`--skip-unet-training --unet-checkpoint models/unet_segmentation/unet_segmentation.pth`.
Opcjonalny `--unet-checkpoint` bez `--skip-unet-training` inicjalizuje model przed
dostrojeniem na podanym zbiorze.

### Krok 3: Samodzielna ekstrakcja cech OOF lub generacja mocka `.parquet` (`extract_features.py`)

```bash
# Ekstrakcja 1024 cech i prawdopodobieństw OOF z gotowego checkpointu:
python -m src.models.extract_features \
    --weights-path models/densenet121.pth \
    --metadata-path data/processed/splits_metadata.csv \
    --images-dir data/raw/ISIC_2024_Training_Input \
    --fold 0 \
    --output-path models/oof_densenet121_fold_0.parquet

# Wygenerowanie pliku mock .parquet (odblokowuje pracę nad Late Fusion i XAI przed treningiem GPU):
python -m src.models.extract_features --mock --output-path models/oof_densenet121_mock.parquet
```

### Grad-CAM i ręczna analiza błędów (`gradcam_analysis.py`)

Po pobraniu lub wytrenowaniu wag oraz wygenerowaniu 5-foldowego pliku OOF można utworzyć
czytelne, ściśle bezwyciekowe (per-fold Out-Of-Fold) siatki poprawnych i błędnych diagnoz:

```bash
python -m src.models.gradcam_analysis \
    --weights-dir models \
    --metadata data/processed/splits_metadata.csv \
    --oof data/processed/oof_densenet121_all_folds.parquet \
    --images-dir data/raw/ISIC_2024_Training_Input \
    --architecture densenet121 \
    --img-size 160 \
    --device mps
```

Parametr `--weights-dir models` automatycznie dobiera właściwy checkpoint `DenseNet-121_fold{k}.pth`
dla każdego obrazu z foldu `k` (zero data leakage). Dla pojedynczego foldu użyj pary
`--weights models/DenseNet-121_fold0.pth --oof models/oof_densenet121_fold_0.parquet`.
Dla EfficientNet-B4 użyj `--architecture efficientnet_b4 --weights-dir models/efficientnet_b4`
(automatycznie wykrywa `models/efficientnet_b4/fold_{k}/EfficientNet-B4_fold{k}.pth`).
Skrypt zapisuje `figures/xai/gradcam_correct.png` (1 wiersz = 1 klasa), `figures/xai/gradcam_errors.png`
(20 par `Oryginał | Grad-CAM` z priorytetem `FN_MEL`) oraz raport `reports/error_analysis.md`
(flaga `--skip-report` pozwala odświeżyć same grafiki bez nadpisywania ręcznych wniosków).

### Krok 4: Porównanie Feature Fusion (Raw 1024 vs `PCA(16)`) i Late Fusion (`feature_fusion.py`)

Skrypt porównuje bezpośrednią konkatenację surowych 1024 cech CNN z metadanymi klinicznymi (ilustracja klątwy wymiarowości), redukcję `PCA(n_components=16)` w `ColumnTransformer` oraz Late Fusion na prawdopodobieństwach OOF dla klasyfikatorów **SVC** i **Random Forest** (walidacja `StratifiedGroupKFold` po `patient_id`):

```bash
python -m src.models.feature_fusion \
    --oof-path models/oof_densenet121_fold_0.parquet \
    --metadata-path data/processed/splits_metadata.csv \
    --output-report reports/feature_fusion_vs_late_fusion.md
```

Wyniki zapisywane są w tabeli Markdown w `reports/feature_fusion_vs_late_fusion.md`.

### Krok 5: Late Fusion (Stacking) + optymalizacja hiperparametrów Optuna (`late_fusion.py`)

Łączy prawdopodobieństwa OOF z CNN (`prob_*`) z przedbiopsyjnymi cechami klinicznymi, 32 cechami morfometrii 3D-TBP (`tbp_lv_*`) oraz bezwyciekowymi cechami wewnątrzpacjenckimi *Ugly Duckling* (`*_pat_z`, `patient_lesion_count`). Porównuje `LogisticRegression`, `SVC`, `RandomForestClassifier` i regularyzowany `HistGradientBoostingClassifier` (GBDT na 100% próbek) w trzech wariantach (**Tylko obraz**, **Tylko klinika** — ściśle bez pochodnych `prob_*`, **Fuzja**), optymalizuje najlepszy model w **Optunie** pod kątem `MCC` lub `f1_macro`, a w raporcie raportuje również oficjalną metrykę Kaggle ISIC 2024 **`pAUC@80%TPR`** oraz ewaluację 6-klasowego podzbioru po biopsji:

```bash
python -m src.models.late_fusion \
    --oof-path models/oof_densenet121_fold_0.parquet \
    --metadata-path data/processed/splits_metadata.csv \
    --metric mcc \
    --n-trials 30
```

Opcjonalne flagi ablacyjne: `--no-tbp-features`, `--no-ugly-duckling`, `--no-gbdt`. Skrypt generuje komplet artefaktów: `models/meta_classifier_best.joblib`, `reports/optuna_history.csv`, `reports/optuna_best_params.json` oraz tabelę `reports/fusion_comparison.md`.

### Krok 6: Analiza SHAP meta-klasyfikatora (`shap_analysis.py`)

Skrypt oblicza wieloklasowe wartości SHAP na **niezależnym zbiorze testowym** i zapisuje globalne wykresy MEL/BCC oraz dwa waterfall'y próbek, w których fuzja skorygowała błąd CNN:

```bash
python -m src.models.shap_analysis \
    --model-path models/meta_classifier_best.joblib \
    --test-path models/oof_densenet121_fold_0.parquet \
    --metadata-path data/processed/splits_metadata.csv \
    --max-shap-samples 5000
```

Skrypt domyślnie używa pozostałych plików `oof_<architektura>_fold_*.parquet` jako treningu i ponownie dopasowuje pipeline z hiperparametrami `reports/optuna_best_params.json`, pozostawiając wskazany fold poza treningiem. Do wykrycia wycieku pacjentów, poprawnego mapowania metadanych i rekonstrukcji cech *Ugly Duckling* wymagany jest `data/processed/splits_metadata.csv` wygenerowany przez `prepare_splits.py`. Dla `RandomForestClassifier` i `HistGradientBoostingClassifier` stosowany jest szybki `shap.TreeExplainer` (odpowiednio w przestrzeni prawdopodobieństw oraz log-odds); inne estymatory wymagają danych tła przez `--background-path` i używają `shap.Explainer`. Flaga `--max-shap-samples` (np. `5000`) zachowuje 100% wszystkich klas rzadkich oraz przypadków skorygowanych przez fuzję i stratyfikowanie podpróbkuje wyłącznie klasę dominującą (~12× szybciej). Wyniki trafiają do `figures/xai/` i `reports/shap_interpretation.md`. W taksonomii ISIC 2024 (`iddx_2`) klasa `Malignant adnexal epithelial proliferations - Follicular` odpowiada w 100% (163/163) rakowi podstawnokomórkowemu (BCC), dlatego jest używana dla wykresu `shap_summary_bcc.png`.

### Krok 7: Challenger EfficientNet-B4 (`efficientnet_b4.py`)

Przed porównaniem wymagane są predykcje DenseNet-121 z tych samych pięciu foldów, zapisane w `models/DenseNet-121_predykcje_fold_{0..4}.json`. Jeśli baseline nie został jeszcze wytrenowany dla wszystkich foldów, uruchom go na mocnym komputerze (z właściwymi ścieżkami danych):

```bash
for fold in 0 1 2 3 4; do
    python train.py \
        --architecture densenet121 \
        --fold "$fold" \
        --metadata-path data/processed/splits_metadata.csv \
        --images-dir data/raw/ISIC_2024_Training_Input \
        --output-dir models
done
```

Następnie uruchom kompletny eksperyment EfficientNet-B4. Na Apple Silicon (`mps`) skrypt automatycznie dobiera `--batch-size 64 --gradient-accumulation-steps 1` (pełna utylizacja Unified Memory bez narzutu akumulacji), a na GPU `cuda` domyślnie używa mikropartii `8` z `8` krokami akumulacji (efektywny batch `64`):

```bash
python -m src.models.efficientnet_b4 \
    --metadata-path data/processed/splits_metadata.csv \
    --images-dir data/raw/ISIC_2024_Training_Input \
    --densenet-output-dir models \
    --output-dir models/efficientnet_b4 \
    --img-size 160 \
    --val-max-majority 10000
```

Skrypt trenuje EfficientNet-B4 dla foldów 0–4, zapisuje checkpointy, logi CSV, predykcje JSON i embeddingi/prawdopodobieństwa OOF. Łączy OOF i uruchamia istniejący pipeline Late Fusion/Optuna na predykcjach EfficientNet. Wymaga pięciu predykcji DenseNet i wspólnych foldów, a nie uruchamia treningu podczas testów. Wyniki porównawcze zapisuje w `reports/architecture_comparison.csv` i `reports/architecture_comparison.md`; checkpointy i logi EfficientNet trafiają pod `models/efficientnet_b4/fold_{k}/`.

### Krok 8: Jednorazowa ewaluacja końcowa na zbiorze testowym (`evaluate_test_set.py`)

Po zamrożeniu architektur, hiperparametrów i progów na walidacji krzyżowej przeprowadza się jednorazową, bezwyciekową ocenę 5-foldowych zespołów CNN oraz finalnego meta-klasyfikatora Late Fusion na odłożonym zbiorze testowym ISIC 2024 (`split == 'test'`, `N = 80 199` obrazów, 207 niewidzianych pacjentów):

```bash
python src/models/evaluate_test_set.py --batch-size 128 --num-workers 4
```

Wyniki zapisywane są w `reports/test_set_evaluation.md`, `reports/test_set_metrics.csv`, `reports/test_set_predictions_summary.json` oraz na wykresie `figures/test_set_evaluation.png`.

### Krok 9: Ewaluacja Zero-Shot na zdjęciach ze smartfonów — PAD-UFES-20 (`pad_ufes_eval.py`)

Skrypt ocenia bez douczania (*zero-shot*) 5-foldowe zespoły `DenseNet-121` i `EfficientNet-B4` wytrenowane na ISIC 2024 na zewnętrznym zbiorze 2 298 zdjęć klinicznych ze smartfonów **PAD-UFES-20** (ilościowa analiza *Covariate / Domain Shift* do sekcji „Ograniczenia Modelu”):

```bash
# 1. Pobranie PAD-UFES-20 (jednorazowo):
python src/data/download_data.py --preset pad_ufes_20

# 2. Uruchomienie ewaluacji zero-shot (5-fold ensemble na MPS/CUDA/CPU):
python -m src.models.pad_ufes_eval --device mps --num-workers 6
```

Wyniki zapisywane są w `reports/pad_ufes_20_domain_shift.md`, `reports/pad_ufes_20_metrics.csv` oraz na wykresie 300 DPI `figures/pad_ufes_20_domain_shift.png`.

### Krok 10: Interaktywny panel diagnostyczny Gradio i wdrożenie na Hugging Face Spaces (`app.py`)

Aplikacja `app.py` udostępnia panel dla lekarza oparty o `gr.Blocks()` i `gr.Examples()`, łączący obraz dermatoskopowy z metadanymi klinicznymi (wiek, średnica zmiany, płeć, lokalizacja anatomiczna, liczba zmian pacjenta) w predykcję **Late Fusion** oraz wizualizację **Grad-CAM**.

Panel wspiera **dwa tryby fuzji Late Fusion** (przełączane automatycznie lub ręcznie w sekcji *Ustawienia modelu i wyjaśnialności*):
- **Tryb uproszczony (domyślny dla pojedynczego zdjęcia + 5 cech wywiadu):** wykorzystuje lekki, 14-cechowy meta-klasyfikator `models/meta_classifier_gui.joblib` (lub `models/efficientnet_b4/late_fusion/meta_classifier_gui.joblib`), trenowany na 5-foldowych predykcjach OOF wyłącznie na 7 prawdopodobieństwach CNN i 5 polach formularza — bez zniekształceń wynikających z imputacji 47 nieobserwowanych cech skanera 3D-TBP.
- **Tryb pełny 3D-TBP (61 cech):** aktywowany po wgraniu opcjonalnego pliku rekordu `.json` lub `.csv` z cechami morfometrycznymi `tbp_lv_*` oraz kontekstem wewnątrzpacjenckim `*_pat_z` (*Ugly Duckling*) — korzysta z pełnego modelu `models/meta_classifier_best.joblib`.

```bash
# (Jednorazowo po treningu OOF) Wygenerowanie uproszczonych meta-klasyfikatorów GUI:
python -m src.models.train_gui_meta --architecture both

# Uruchomienie lokalne (automatycznie wykrywa wagi w models/ lub startuje w trybie demonstracyjnym):
python app.py

# Uruchomienie z wymuszeniem CPU na wybranym porcie:
python app.py --device cpu --port 7860
```

- Jeśli w katalogu `models/` znajdują się pobrane artefakty (`DenseNet-121_fold0.pth`, `meta_classifier_gui.joblib` oraz `meta_classifier_best.joblib` — lub analogicznie dla `EfficientNet-B4`), panel korzysta z pełnego wytrenowanego potoku ISIC 2024 wraz z kalibracją progów (`models/gui_meta_params.json` / `reports/optuna_best_params.json`).
- W przypadku braku wag lokalnych można wskazać repozytorium na Hugging Face Hub zmienną `HF_MODEL_REPO_ID` oraz opcjonalnie `HF_MODEL_REVISION` (szczegóły w `docs/hf_spaces_deployment.md` oraz odchudzonym pliku CPU `requirements-hf.txt`).

### Dostępne parametry CLI (`train.py --help`):

| Parametr | Typ | Wartość domyślna | Opis |
| :--- | :--- | :--- | :--- |
| `--architecture` | `str` | `densenet121` | Architektura (`densenet121` lub `efficientnet_b4`) |
| `--fold` | `int` | `0` | Indeks foldu walidacji krzyżowej (0..4) |
| `--metadata-path` | `str` | `data/processed/splits_metadata.csv` | Ścieżka do przetworzonego pliku CSV z metadanymi |
| `--class-weights-path` | `str` | auto (`class_weights.json`) | Ścieżka do pliku `class_weights.json` (wykrywany automatycznie obok CSV) |
| `--weight-strategy` | `str` | `auto` | Strategia wag klas (`auto`, `json`, `json_sqrt`, `sqrt`, `balanced`, `none`) |
| `--label-smoothing` | `float` | `0.0` (ISIC 2024) / `0.1` (legacy) | Wygładzanie etykiet w `CrossEntropyLoss` |
| `--max-majority-ratio` | `float` | `None` | Aktywuje `BalancedEpochSampler`: maks. stosunek klasy dominującej do mniejszościowych w epoce (np. `15.0`) |
| `--minority-repeat` | `int` | `1` | Krotność powtórzenia klas mniejszościowych w epoce przy `--max-majority-ratio` |
| `--images-dir` | `str` | `data/raw/ISIC_2024_Training_Input` | Ścieżka do katalogu z obrazami |
| `--masks-dir` | `str` | `None` | Katalog masek wymagany do wariantu klasyfikacji po segmentacji |
| `--apply-mask` | `flag` | `False` | Zeruje piksele poza maską; używany z `--masks-dir` |
| `--output-dir` | `str` | `models` | Katalog zapisu `densenet121.pth`, logów CSV, OOF `.parquet` i JSON |
| `--img-size` | `int` | `160` | Rozmiar boku obrazu (dopełniany do wielokrotności 16; dopasowany do natywnej rozdzielczości kafelków ISIC 2024) |
| `--val-max-majority` | `int` | `10000` | Limit próbek klasy dominującej w szybkiej walidacji pośredniej (`<=0` = 100%); finałowy OOF zawsze obejmuje 100% foldu |
| `--normalize-illumination` | `flag` | `False` | Włącza opcjonalną normalizację RGB przez jasność (domyślnie wyłączona, aby zachować ciemność/pigmentację czerniaka) |
| `--batch-size` | `int` | `64` | Wielkość partii danych |
| `--gradient-accumulation-steps` | `int` | `1` | Liczba batchy akumulowanych przed krokiem optymalizatora |
| `--num-workers` | `int` | `2` | Liczba procesów ładujących DataLoader |
| `--warmup-epochs` | `int` | `10` | Liczba epok w etapie 1 (trening samej głowicy) |
| `--finetune-epochs` | `int` | `60` | Liczba epok w etapie 2 (dostrajanie głębokie) |
| `--warmup-lr` | `float` | `1e-3` | Współczynnik uczenia dla etapu 1 |
| `--finetune-lr` | `float` | `3e-5` | Współczynnik uczenia dla etapu 2 |
| `--warmup-patience` | `int` | `5` | Cierpliwość wczesnego zatrzymania (etap 1) |
| `--finetune-patience` | `int` | `12` | Cierpliwość wczesnego zatrzymania (etap 2) |
| `--weight-decay` | `float` | `1e-2` | Waga kary L2 optymalizatora AdamW |
| `--seed` | `int` | `42` | Ziarno losowości dla reprodukowalności |
| `--device` | `str` | `None` (auto) | Urządzenie obliczeniowe (`cuda`, `mps`, `cpu`) |
| `--no-pretrained` | `flag` | `False` | Inicjalizacja losowa zamiast wag ImageNet |
| `--dry-run` | `flag` | `False` | Uruchamia po 1 epoce testowej (max 2 batche) w celu weryfikacji pipeline'u |
| `--max-batches` | `int` | `None` | Opcjonalny limit batchy na epokę |
| `--skip-oof-parquet` | `flag` | `False` | Pomija eksport pliku OOF `.parquet` po treningu |

---

## 🔬 Metodologia badawcza

1. **EDA kliniczna i bezwyciekowy podział danych (`01_clinical_eda.ipynb`, `src/data/prepare_splits.py`):**
   * Analiza pełnego zbioru ISIC 2024 SLICE-3D (401 059 wycinków 3D-TBP od 1 042 pacjentów; testy $\chi^2$ i Kruskala-Wallisa; eksport do `figures/eda/` i `reports/clinical_eda_statistics.md`).
   * Wieloklasowa taksonomia 7 klas (`iddx_2` z kategorią `Benign (unspecified)`), twardy podział 80/20 na `train_val` ($N = 320\,786$) i odłożony zbiór testowy ($N = 80\,199$) oraz 5-foldowy `StratifiedGroupKFold` grupowany po `patient_id` (zero przecieku pacjentów).

2. **Dwuetapowe uczenie transferowe CNN i eksperyment U-Net (`src/models/trainer.py`, `efficientnet_b4.py`, `unet_segmentation.py`):**
   * Skalowanie z zachowaniem proporcji (`LongestMaxSize` + `PadIfNeeded(16)` do $160\times 160\text{ px}$), próbkowanie zbalansowane `BalancedEpochSampler` (15:1) oraz ważona funkcja straty `CrossEntropyLoss` ($w_c \propto 1/\sqrt{N_{\text{eff}}}$).
   * Porównanie **DenseNet-121** (baseline) vs **EfficientNet-B4** (challenger) oraz wariantu maskowanego **U-Net** (ResNet-34 trenowany na ISIC 2018 Task 1, `Val Dice = 0,8767`) — wykazano przewagę zwięzłego DenseNet-121 i znaczenie diagnostyczne otaczającej skóry.

3. **Fuzja multimodalna i optymalizacja Optuna (`src/models/feature_fusion.py`, `late_fusion.py`, `train_gui_meta.py`):**
   * Porównanie *Feature Fusion* (surowe 1024 cechy CNN vs `PCA(16)`) i *Late Fusion* (7 prawdopodobieństw OOF + 32 cechy morfometrii 3D-TBP + 15 cech wewnątrzpacjenckich *Ugly Duckling* `*_pat_z`).
   * Optymalizacja bayesowska hiperparametrów **Optuna TPE** dla `HistGradientBoostingClassifier` z bezwyciekową kalibracją progu klasy dominującej oraz trening lekkiego 14-cechowego wariantu dla trybu uproszczonego GUI.

4. **Wyjaśnialność (XAI), ewaluacja końcowa i przesunięcie domenowe (`shap_analysis.py`, `gradcam_analysis.py`, `evaluate_test_set.py`, `pad_ufes_eval.py`):**
   * Globalne i lokalne wyjaśnienia `TreeSHAP` (MEL, BCC, korekty błędów CNN przez metadane) oraz bezwyciekowe mapy uwagi `Grad-CAM` (strict OOF per-fold + analiza 20 przypadków `FN_MEL`).
   * Jednorazowa ewaluacja końcowa na zbiorze testowym ISIC 2024 ($N = 80\,199$) oraz ilościowy pomiar *Covariate / Domain Shift* metodą *zero-shot* na 2 298 zdjęciach ze smartfonów **PAD-UFES-20**.

---

## 👥 Autorzy

Projekt zrealizowany w ramach przedmiotu **Uczenie Maszynowe w Diagnostyce Medycznej** na **Politechnice Krakowskiej** (Wydział Informatyki i Matematyki, 2026):

* **Rafał Wodziński**
* **Anna Tokarz**
* **Julita Skorzycka**
* **Bartłomiej Piwowar**
* **Zuzanna Stajniak**
