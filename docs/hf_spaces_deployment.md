# Wdrożenie panelu Gradio na Hugging Face Spaces

Panel `app.py` został przygotowany do darmowego wdrożenia na **Hugging Face Spaces** (tier `CPU basic — 2 vCPU / 16 GB RAM`) bez przechowywania ciężkich plików wag bezpośrednio w historii GitHub. Plik `requirements-hf.txt` używa lekkich kół CPU PyTorcha (`https://download.pytorch.org/whl/cpu`), dzięki czemu obraz kontenera nie pobiera wielogigabajtowych bibliotek CUDA.

## 1. Przygotowanie repozytorium wag na Hugging Face Model Hub (zalecane)

1. Utwórz repozytorium modelu na Hugging Face (np. `<twoj-login>/skin-cancer-umwdm-weights`, publiczne lub prywatne).
2. Pobierz wytrenowane artefakty modeli lokalnie:
   ```bash
   python src/utils/artifact_sync.py --download
   ```
3. Wyślij na HF Model Hub wybrane pliki wag:
   - dla domyślnego potoku `DenseNet-121`: `DenseNet-121_fold0.pth` oraz `meta_classifier_best.joblib`
   - opcjonalnie dla `EfficientNet-B4`: `EfficientNet-B4_fold0.pth` oraz `efficientnet_b4/late_fusion/meta_classifier_best.joblib` (lub `meta_classifier_efficientnet_b4.joblib`)

## 2. Utworzenie Space (Gradio SDK)

1. Na [huggingface.co/new-space](https://huggingface.co/new-space) utwórz nowy Space:
   - **SDK:** `Gradio`
   - **Hardware:** `CPU basic (free)`
2. Wypchnij zawartość repozytorium (`app.py`, `src/`, `examples/`, `reports/optuna_best_params.json`, oraz `requirements-hf.txt` zapisany w Space jako `requirements.txt`).
3. W pliku `README.md` na Space umieść nagłówek YAML:
   ```yaml
   ---
   title: Skin Cancer Diagnostic Panel (ISIC 2024)
   emoji: 🩺
   colorFrom: blue
   colorTo: indigo
   sdk: gradio
   sdk_version: "5.50.0"
   app_file: app.py
   pinned: false
   ---
   ```
4. W **Settings → Variables and secrets** ustaw:
   - Variable: `HF_MODEL_REPO_ID=<twoj-login>/skin-cancer-umwdm-weights`
   - Variable (opcjonalnie, przypięcie commita wag): `HF_MODEL_REVISION=<commit-sha-lub-tag>`
   - Secret (jeśli repozytorium wag jest prywatne): `HF_TOKEN=hf_...`

## 3. Weryfikacja lokalna przed wdrożeniem

```bash
# Uruchomienie lokalne (z automatycznym wykrywaniem wag w models/ lub w trybie demo):
python app.py

# Wymuszenie CPU (symulacja środowiska HF Spaces):
python app.py --device cpu --port 7860
```
