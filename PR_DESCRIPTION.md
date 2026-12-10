# Grad-CAM i ręczna analiza błędów MEL

## Co zostało dodane

Ten PR realizuje issue **#7** i dodaje interpretowalność modelu klasyfikującego zmiany skórne:

- reużywalna funkcja nakładająca Grad-CAM na obraz pacjenta,
- denormalizacja obrazu zgodna z normalizacją wejścia modelu,
- obsługa architektur `DenseNet-121` i `EfficientNet-B4`,
- siatka przykładowych poprawnych diagnoz,
- siatka 20 błędów z priorytetem dla **False Negatives klasy MEL**,
- szablon i wyniki analizy błędów w [reports/error_analysis.md](reports/error_analysis.md).

## Implementacja

- Nowy moduł: `src/models/gradcam_analysis.py`
- Warstwa docelowa dla DenseNet-121: `model.features.norm5`
- Podpisy paneli zawierają `image_id`, `true`, `pred` i `confidence`
- Wszystkie błędne przypadki MEL oznaczono jako `FN_MEL`
- Zależność `grad-cam` dodano do `requirements.txt` i `environment.yml`
- Uruchomienie opisano w `README.md`
- Dodano testy jednostkowe mapowania MEL i denormalizacji obrazu

## Wyniki

Wygenerowane artefakty:

- [gradcam_correct.png](figures/xai/gradcam_correct.png) - 29 rzeczywistych poprawnych paneli
- [gradcam_errors.png](figures/xai/gradcam_errors.png) - 20 błędów, wszystkie jako `FN_MEL`
- [Analiza błędów](reports/error_analysis.md)

Najczęstszy wynik błędnej diagnozy:

| Prawdziwa klasa | Predykcja modelu | Liczba |
| --- | --- | ---: |
| MEL | Benign (unspecified) | 16 |
| MEL | Benign melanocytic proliferations | 3 |
| MEL | Malignant adnexal epithelial proliferations - Follicular | 1 |

Mapy wskazują na potencjalne problemy z lokalizacją uwagi modelu — w wielu przypadkach aktywacja skupia się na krawędzi zmiany, tle lub rozproszonych fragmentach obrazu.

## Ograniczenie danych

Model nie ma po 5 poprawnych przypadków OOF dla dwóch rzadkich klas:

- `Benign epidermal proliferations`: 3 dostępne przykłady,
- `Indeterminate melanocytic proliferations`: 1 dostępny przykład.

Dla pozostałych klas wygenerowano po 5 paneli. Nie uzupełniano brakujących miejsc błędnymi diagnozami.

## Checklist

- [x] Funkcja nakładająca Grad-CAM
- [x] Zwrotna denormalizacja obrazu
- [x] Poprawne diagnozy z opisami
- [x] 20 przypadków błędnych
- [x] Priorytet dla FN_MEL
- [x] Zapisany raport analizy błędów
- [x] Testy jednostkowe
- [x] Dokumentacja uruchomienia

## Testy

```powershell
pytest -q tests/test_gradcam_analysis.py
python -m compileall -q src/models/gradcam_analysis.py tests/test_gradcam_analysis.py
```

## Kolejne kroki

- Ręczna weryfikacja 20 paneli przez osoby z doświadczeniem klinicznym.
- Analiza przyczyn aktywacji na tle i artefaktach.
- Rozszerzenie danych treningowych dla rzadkich klas.
- Rozważenie dostosowania progu decyzji z priorytetem dla FN_MEL.
