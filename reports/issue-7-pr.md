# PR: Grad-CAM i analiza błędów MEL (Issue #7)

## Cel

Dodanie interpretowalności modelu wizyjnego oraz ręcznej struktury analizy 20 trudnych przypadków, ze szczególnym priorytetem dla False Negatives klasy MEL.

## Zakres implementacji

- Dodano moduł `src/models/gradcam_analysis.py` z reużywalną funkcją nakładania Grad-CAM.
- Dodano zwrotną denormalizację zgodną z `NORM_MEAN` i `NORM_STD`.
- Dodano obsługę checkpointów DenseNet-121 i EfficientNet-B4.
- Dla DenseNet-121 wybrano `model.features.norm5` jako ostatnią semantyczną mapę cech.
- Dodano wybór 5 poprawnych przypadków na klasę oraz listę 20 błędów z priorytetem FN_MEL.
- Dodano podpisy paneli `image_id`, `true`, `pred` i `confidence`.
- Dodano bibliotekę `grad-cam` do `requirements.txt` i `environment.yml`.
- Zaktualizowano instrukcję uruchomienia w `README.md`.
- Dodano testy jednostkowe dla denormalizacji i mapowania MEL.
- Wygenerowano:
  - `figures/xai/gradcam_correct.png`
  - `figures/xai/gradcam_errors.png`
  - `reports/error_analysis.md`

## Wyniki analizy

- Wszystkie 20 analizowanych błędów to FN_MEL.
- Najczęstsza pomyłka: `Benign (unspecified)` — 16/20.
- Pozostałe pomyłki: `Benign melanocytic proliferations` — 3/20 oraz `Malignant adnexal epithelial proliferations - Follicular` — 1/20.
- W wielu mapach aktywacja jest przesunięta na krawędzie zmiany, sąsiednie tło lub rozproszone obszary, co może wskazywać na błędną lokalizację cech.
- Testy potwierdziły 4/4 przypadki modułu Grad-CAM.

## Ograniczenie zgodności DoD

Model nie ma co najmniej 5 poprawnych przypadków OOF dla wszystkich klas:
- `Benign epidermal proliferations`: 3
- `Indeterminate melanocytic proliferations`: 1

Pozostałe klasy mają po 5 paneli lub więcej. Ograniczenie zapisano w raporcie zamiast wypełniania siatki przypadkami niepoprawnymi.

## Testy

```powershell
pytest -q tests/test_gradcam_analysis.py
python -m compileall -q src/models/gradcam_analysis.py tests/test_gradcam_analysis.py
```

## Pozostałe działania

Po merge można wykonać:
- ręczną weryfikację kliniczno-wizualną wszystkich 20 przypadków przez osoby z odpowiednim doświadczeniem,
- ponowny trening lub ewaluację z większą liczbą poprawnych przypadków rzadkich klas,
- dodanie augmentacji przeciwdziałających dominacji tła i artefaktów,
- dostosowanie progu decyzji z priorytetem unikania FN_MEL.
