# Analiza błędów — Grad-CAM (strict Out-Of-Fold)

## Podsumowanie eksperymentu

- **Architektura i protokół:** `DenseNet-121` (`160×160`, warstwa docelowa `model.features.norm5`), **strict Out-Of-Fold per-fold** (dla każdego zdjęcia z foldu `k ∈ {0..4}` mapę Grad-CAM wygenerowano wyłącznie odpowiadającym checkpointem `DenseNet-121_fold{k}.pth`, który nigdy nie widział danego pacjenta podczas treningu — **zero data leakage**).
- **Zakres wizualizacji:**
  - **Poprawne diagnozy** ([`gradcam_correct.png`](../figures/xai/gradcam_correct.png)): 29 paneli OOF w układzie `1 wiersz = 1 klasa` (po 5 przykładów dla `Benign (unspec.)`, `Benign melanocytic`, `Malignant (BCC)`, `Malignant (SCC)`, `Melanoma (MEL)`; dla rzadkich klas model uzyskał w całym 5-foldowym OOF odpowiednio 3/5 poprawnych dla `Benign epidermal` i 1/5 dla `Indeterminate melanocytic`).
  - **Trudne przypadki błędne** ([`gradcam_errors.png`](../figures/xai/gradcam_errors.png)): 20 par `Oryginał | Grad-CAM` — **wszystkie 20 to False Negatives dla czerniaka (`FN_MEL`)** o najwyższej pewności błędnej predykcji `p_pred` (16× zaklasyfikowane jako `Benign (unspec.)`, 3× jako `Benign melanocytic`, 1× jako `Malignant (BCC)`).

## Profil ilościowy: czerniaki wykryte (`TP`, n=28) vs przeoczone (`FN`, n=98)

Porównanie median przedbiopsyjnych cech klinicznych i morfometrycznych 3D-TBP w całym 5-foldowym OOF (`320 786` próbek) ujawnia systematyczną różnicę biologiczną między czerniakami rozpoznawanymi przez samą sieć CNN a czerniakami przeoczonymi:

| Cecha kliniczna / 3D-TBP | Mediana `TP MEL` (n=28) | Mediana `FN MEL` (n=98) | Interpretacja |
|---|---:|---:|---|
| Średnica `clin_size_long_diam_mm` | **11.40 mm** | **6.19 mm** | Przeoczone czerniaki są niemal 2× mniejsze (w top-20 aż 7 zmian ma 1.1–3.0 mm) |
| Nieregularność brzegu `tbp_lv_norm_border` | **4.41** | **2.65** | Przeoczone zmiany mają znacznie gładszy, regularny kontur |
| Zróżnicowanie koloru `tbp_lv_color_std_mean` | **2.73** | **2.03** | Bardziej jednorodne wybarwienie utrudnia ocenę bez dermatoskopu |
| Kontrast ze skórą `tbp_lv_deltaLBnorm` | **11.70** | **9.83** | W top-20 aż 12 zmian ma skrajnie niski kontrast (`dLB ≤ 6.8`) |
| Jasność `tbp_lv_L` | **34.76** | **37.90** | Częstszy udział jasnych/hipomelanotycznych zmian (`L > 42`) |
| Podobieństwo do znamienia `tbp_lv_nevi_confidence` | **4.13%** | **30.11%** | Zmiany naśladujące łagodne znamiona (*melanoma mimics*) |

## Ręczna analiza 20 najtrudniejszych przypadków błędnych (`FN_MEL`)

*(Uwaga metodologiczna: mapy Grad-CAM na [`gradcam_errors.png`](../figures/xai/gradcam_errors.png) pokazują aktywację klasy **przewidzianej** `pred` — dlatego dla błędów `pred = Benign (unspec.)` czerwone obszary na zdrowej skórze w rogach kadru odzwierciedlają cechy tła, które przekonały sieć o łagodnym charakterze obrazu.)*

| # | image_id | Fold | Podtyp (`iddx`) | Predykcja | p_pred | p_MEL | Kontekst kliniczny | Obserwacje kliniczno-wizualne (Oryginał + Grad-CAM) |
| ---: | --- | :---: | --- | --- | ---: | ---: | --- | --- |
| 1 | `ISIC_4867539` | F0 | Melanoma *in situ* | Benign (unspec.) | 0.997 | 0.001 | 60l, K, 2.7 mm, upper extremity | Bardzo rozmyta, jasnobrązowa plamka o słabym kontraście (`dLB=5.4`) na fotouszkodzonej skórze; Grad-CAM aktywuje tło w rogach kadru zamiast centrum zmiany. |
| 2 | `ISIC_2346081` | F0 | Melanoma, NOS | Benign (unspec.) | 0.996 | 0.000 | 65l, M, 1.4 mm, posterior torso | Mikro-zmiana (1.4 mm) o skrajnie niskim kontraście (`dLB=3.1`), praktycznie zlewająca się z kolorem skóry; aktywacja rozproszona na zdrowej skórze powyżej centrum. |
| 3 | `ISIC_3581982` | F4 | Melanoma *in situ* (w znamieniu) | Benign (unspec.) | 0.983 | 0.005 | 45l, M, 5.4 mm, posterior torso | Drobne ciemne ognisko pośród jasnej skóry z delikatnym owłosieniem; Grad-CAM aktywuje wyłącznie skórę otaczającą zmianę po obu bokach, pomijając centralny pigment. |
| 4 | `ISIC_9452490` | F1 | Lentigo maligna *in situ* | Benign (unspec.) | 0.961 | 0.009 | 50l, K, 1.8 mm, upper extremity | Bardzo mała (1.8 mm), słabo odgraniczona plamka (`dLB=5.0`) na piegowatej skórze z posłonecznym tłem; aktywacja przesunięta na sąsiednią skórę poniżej zmiany. |
| 5 | `ISIC_0275647` | F4 | Melanoma *in situ* | Benign (unspec.) | 0.958 | 0.002 | 45l, M, 5.6 mm, posterior torso | Symetryczna, jednorodna jasnobrązowa plama silnie przypominająca znamię (`nevi_conf=98.5%`); Grad-CAM wygasza centrum i skupia się na rogach skóry jako dowodzie na `Benign`. |
| 6 | `ISIC_3266736` | F4 | Invasive SSM | Benign (unspec.) | 0.956 | 0.002 | 60l, M, 3.0 mm, upper extremity | Mała (3.0 mm), ostro odgraniczona, regularna plamka z sąsiednim drobnym znamieniem przy prawej krawędzi; Grad-CAM ogniskuje się na prawym dolnym rogu kadru zamiast na zmianie centralnej. |
| 7 | `ISIC_4882116` | F2 | Invasive Melanoma | Benign (unspec.) | 0.946 | 0.008 | 50l, M, 1.3 mm, posterior torso | Skrajnie mała (1.3 mm) i bardzo jasna/hipomelanotyczna zmiana (`L=57.3`, `dLB=4.2`) niemal niewidoczna w rozdzielczości 3D-TBP; aktywacja wyłącznie w prawym dolnym rogu tła. |
| 8 | `ISIC_6177157` | F3 | Invasive lentigo maligna | Benign (unspec.) | 0.935 | 0.021 | 50l, M, 5.3 mm, head/neck | Jasnobrązowa zmiana przy krawędzi anatomicznej (ciemne tło kadru w prawym górnym rogu — wyraźny artefakt ujęcia); Grad-CAM skupia się na artefakcie tła zamiast na zmianie. |
| 9 | `ISIC_8521796` | F0 | Melanoma *in situ* | Benign (unspec.) | 0.924 | 0.004 | 60l, K, 4.6 mm, anterior torso | Niewielkie, słabo skontrastowane ognisko barwnikowe w centrum; Grad-CAM aktywuje wyłącznie górną i dolną krawędź zdrowej skóry, ignorując samą zmianę. |
| 10 | `ISIC_6561814` | F2 | Invasive SSM | Benign melanocytic | 0.923 | 0.021 | 45l, K, 5.1 mm, anterior torso | Klasyczny *melanoma mimic*: ciemna, owalna, symetryczna zmiana o gładkim konturze (`dLB=19.4`, `nevi_conf=100.0%`); Grad-CAM **poprawnie lokalizuje zmianę**, lecz bez dermatoskopii wygląda jak zwykłe znamię. |
| 11 | `ISIC_1257488` | F0 | Melanoma *in situ* | Benign (unspec.) | 0.922 | 0.027 | 60l, M, 7.1 mm, head/neck | Rozmyta, słabo skontrastowana zmiana (`dLB=6.8`) z widocznym owłosieniem w lewym dolnym rogu; Grad-CAM trafia punktowo w centrum, ale uznaje zmianę za niegroźne przebarwienie. |
| 12 | `ISIC_3964079` | F0 | Melanoma *in situ* | Benign (unspec.) | 0.922 | 0.000 | 80l, K, 1.1 mm, lower extremity | Najmniejsza (1.1 mm) i najjaśniejsza (`L=60.5`, `dLB=3.2`) zmiana w zestawie — na fotografii makro niemal niewidoczna na suchej skórze; aktywacja na przypadkowej teksturze skóry. |
| 13 | `ISIC_3398012` | F2 | Melanoma *in situ* | Benign (unspec.) | 0.912 | 0.067 | 85l, M, 2.3 mm, anterior torso | Mała (2.3 mm), blada różowo-brązowa plamka o rozmytej granicy (`dLB=5.3`); Grad-CAM aktywuje pas zdrowej skóry powyżej zmiany. |
| 14 | `ISIC_8487444` | F2 | SSM *in situ* | Benign melanocytic | 0.911 | 0.016 | 35l, K, 7.9 mm, posterior torso | Dobrze odgraniczona, jednolita brązowa zmiana o regularnym, owalnym kształcie (`nevi_conf=99.7%`); Grad-CAM zaznacza górną granicę zmiany, klasyfikując gładki brzeg jako łagodne znamię. |
| 15 | `ISIC_5624290` | F3 | Lentigo maligna *in situ* | Benign (unspec.) | 0.910 | 0.019 | 70l, M, 6.2 mm, head/neck | **Silny artefakt owłosienia:** zmiana w centrum jest gęsto przesłonięta przez liczne jasne włosy; Grad-CAM całkowicie omija zmianę i aktywuje krawędzie obrazu. |
| 16 | `ISIC_9735344` | F4 | Invasive SSM | Benign (unspec.) | 0.903 | 0.001 | 55l, K, 3.5 mm, lower extremity | Mała (3.5 mm), blada szarobrązowa grudka o słabym kontraście (`dLB=5.8`) na ciemniejszej skórze; aktywacja przesunięta na lewy fragment zdrowej skóry. |
| 17 | `ISIC_7703236` | F0 | Lentigo maligna *in situ* | Benign (unspec.) | 0.893 | 0.023 | 55l, M, 3.9 mm, head/neck | Słabo odgraniczona, jasna plamka o minimalnym kontraście barwnym (`dLB=6.1`); Grad-CAM aktywuje wyłącznie prawy dolny róg tła. |
| 18 | `ISIC_1621074` | F4 | Invasive SSM | Benign (unspec.) | 0.884 | 0.020 | 60l, M, 1.1 mm, upper extremity | Bardzo mała (1.1 mm), blada plamka (`dLB=4.8`); Grad-CAM celuje dokładnie w zmianę, lecz przy rozdzielczości 3D-TBP (kafelek ~133 px) brakuje widocznych struktur atypowych. |
| 19 | `ISIC_4629159` | F4 | Melanoma *in situ* | Benign melanocytic | 0.883 | 0.023 | 45l, M, 6.4 mm, upper extremity | Wyraźna, ciemna, jednorodna zmiana silnie naśladująca znamię barwnikowe (`nevi_conf=99.5%`); Grad-CAM **idealnie pokrywa zmianę**, lecz bez dermatoskopu nie widać atypowej siatki barwnikowej. |
| 20 | `ISIC_1186361` | F4 | Invasive Melanoma (w znamieniu) | Malignant (BCC) | 0.877 | 0.006 | 30l, K, 7.1 mm, lower extremity | Różowawa, bezbarwnikowa (amelanotyczna, `dLB=4.9`, `L=46.9`) zmiana; Grad-CAM **trafnie lokalizuje centrum** i sieć **poprawnie wykrywa złośliwość (`Malignant`)**, myląc jedynie podtyp amelanotyczny z BCC (niskie ryzyko kliniczne — pacjent i tak trafia na biopsję). |

## Wnioski końcowe

Przegląd wszystkich 20 map `FN_MEL` (oraz 29 poprawnych diagnoz z [`gradcam_correct.png`](../figures/xai/gradcam_correct.png)) wyłania **cztery wyraźne, powtarzalne mechanizmy błędów**:

1. **Wczesne mikro-czerniaki i niski kontrast barwny (12/20 przypadków: #1, #2, #4, #7, #9, #11, #12, #13, #16, #17, #18 oraz #3):** aż 12 z 20 błędów to wczesny *Melanoma in situ*, a 7 zmian ma średnicę zaledwie **1.1–3.0 mm** i skrajnie niski kontrast (`tbp_lv_deltaLBnorm = 3.1–6.8`). Na niskorozdzielczych fotografiach makro 3D-TBP (bez powiększenia dermatoskopowego) takie zmiany są niemal nieodróżnialne od otaczającej skóry — sieć opiera decyzję na rozległym tle zdrowej skóry i przypisuje `Benign (unspec.)` z pewnością `>0.90`.
2. **Klasyczne *melanoma mimics* — regularne, symetryczne zmiany naśladujące znamiona (4/20 przypadków: #5, #10, #14, #19):** dla przypadków #10, #14 i #19 mapa Grad-CAM **poprawnie ogniskuje się na samej zmianie**, jednak jej regularny kształt i jednorodny brązowy kolor zwodzą zarówno DenseNet-121, jak i zewnętrzny wskaźnik 3D-TBP (`tbp_lv_nevi_confidence = 98.5–100.0%`). W takich przypadkach decydujące znaczenie ma kontekst wewnątrzpacjencki (*Ugly Duckling*) oraz dane kliniczne w Late Fusion.
3. **Artefakty owłosienia i krawędzi kadru (3/20 przypadków: #8, #11, #15):** gęste jasne włosy w lokalizacji `head/neck` (#15) oraz ciemne tło za krzywizną anatomiczną (#8) przyciągają uwagę sieci lub całkowicie zasłaniają subtelną strukturę *Lentigo maligna*.
4. **Bezbarwnikowy (amelanotyczny) czerniak pomylony z BCC (1/20 przypadków: #20):** różowa, mało kontrastowa zmiana (`L=46.9`) została prawidłowo sklasyfikowana jako **nowotwór złośliwy**, ale przypisana do morfologicznie podobnego raka podstawnokomórkowego (`Malignant BCC`).
5. **Spójność z wynikami poprawnych diagnoz (`gradcam_correct.png`):** dla dobrze wykształconych zmian nowotworowych (`Malignant BCC`, `Malignant SCC` oraz wykrytych `Melanoma`, mediana średnicy `11.4 mm`) DenseNet-121 konsekwentnie i precyzyjnie lokalizuje właściwą zmianę skórną w centrum kadru.

## Zalecane kroki w dalszym rozwoju systemu

1. **Wykorzystanie fuzji multimodalnej i kontekstu pacjenta (*Ugly Duckling*):** wyniki Grad-CAM bezpośrednio tłumaczą, dlaczego nasz meta-klasyfikator **Late Fusion (`HistGradientBoosting` + 32 cechy 3D-TBP + z-score *Ugly Duckling*)** podniósł `Malignant ROC-AUC` z `0.9104` (samo CNN) do **`0.9513`** i niemal potroił `Malignant PR-AUC` (`0.0366 → 0.1049`) — informacje o wieku, lokalizacji oraz wyróżnianiu się zmiany na tle pozostałych znamion pacjenta pozwalają wyłapać wczesne i regularne czerniaki, których samo zdjęcie makro nie rozstrzyga.
2. **Kliniczna kalibracja progu decyzji dla `p_malignant`:** w zastosowaniu przesiewowym (GUI) zamiast surowego wieloklasowego `argmax` należy stosować osobny próg alarmowy na zsumowanym ryzyku złośliwości (`p_MEL + p_BCC + p_SCC`) dobrany pod wysoką czułość (≥80–90% TPR, zgodnie z metryką `pAUC@80%TPR`), aby minimalizować kosztowne błędy `FN_MEL`.
3. **Obsługa artefaktów (`head/neck`, owłosienie) i kontrola jakości ujęcia:** w aplikacji końcowej warto dodać ostrzeżenie jakościowe przy silnym owłosieniu lub ciemnych krawędziach tła poza konturem skóry oraz kierować niepewne, wczesne zmiany (<3 mm u pacjentów 50+) na klasyczne badanie dermatoskopowe.
4. **Ograniczenia rzadkich klas w 7-klasowym schemacie:** bardzo mała liczba poprawnych detekcji OOF dla `Indeterminate melanocytic` (1/5) i `Benign epidermal` (3/5) wynika ze skrajnej rzadkości tych podtypów w ISIC 2024; w przyszłych iteracjach warto rozważyć stratyfikowane pozyskiwanie dodatkowych przypadków lub hierarchiczną klasyfikację (złośliwe vs łagodne → podtyp).
