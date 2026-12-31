# Detektor promieniowania gamma – Filtracja GLS

Projekt implementuje cyfrowy algorytm filtracji sygnału z detektora promieniowania gamma (opartego na fotodiodzie i scyntylatorze) przy użyciu **uogólnionej metody najmniejszych kwadratów (GLS / DPLMS)**. 

Celem algorytmu jest redukcja szumu, poprawa rozdzielczości energetycznej (zmniejszenie FWHM) oraz ekstrakcja współczynników filtra gotowych do implementacji na mikrokontrolerze Raspberry Pi Pico.

Na stan obecny kod działa bazując na zapisanych plikach. Zostanie przekształcony na język C i zmieniony algorytm, by działał w czasie rzeczywistym.
##Struktura projektu

*   `gls_filter.py` – Główny skrypt filtracji. Wczytuje dane, buduje wzorzec impulsu, projektuje filtr GLS, wykrywa zdarzenia i zapisuje wyniki (współczynniki, amplitudy, podstawowe wykresy).
*   `gls_analysis.py` – Skrypt analityczny. Wczytuje wyniki z `gls_filter.py` i generuje zaawansowane widma (PSD, odpowiedź częstotliwościową, autokorelacje) oraz histogramy energii.
*   `test_gls_unit.py` – Testy jednostkowe (pytest) weryfikujące poprawność matematyczną algorytmu na danych syntetycznych.
*   `test_gls_visual.py` – Testy wizualne generujące obrazy z syntetycznymi danymi (dowód poprawności implementacji).
*   `test_gls_benchmark.py` – Skrypt porównawczy (benchmark). Zestawia filtr GLS z alternatywnymi metodami (brak filtracji, matched filter, filtr trapezowy) na tych samych danych.
*   `*.log` – Pliki wejściowe z surowymi danymi (pomiar Cs-137 oraz pomiar samego szumu).

##Wymagania i instalacja

Wymagany jest Python 3.8+ (używany 3.14) oraz biblioteki:
```bash
pip install numpy scipy matplotlib pytest

##Włączanie testów
Unit testy:
py -m pytest test_gls_unit.py -v

Testy wizualne (wykresy):
py test_gls_visual.py

Benchmark:
py test_gls_benchmark.py

##Filtracja i detekcja na danych
py gls_filter.py --cs 15-04-2026-cs137-time-all.log --noise noise-meas-2-time-all.log --out-prefix run1

* `run1_coeffs.py` – (Najważniejszy) Współczynniki filtra W do wgrania na Raspberry Pi Pico.
* `run1_meta.json` – Metryki (np. zysk SNR, liczba zdarzeń) do wpisania do tabeli w pracy.
* `run1_amplitudes.npz` – Plik z danymi (amplitudy), który jest wejściem dla Kroku 3. Nie otwieraj go ręcznie, po prostu zostaw w folderze.
* `run1_filter_basic.png` – Wykres podstawowy (kształt impulsu i histogramy). Otwórz go, aby sprawdzić, czy histogramy nie są puste.

##Analiza i widma
py gls_analysis.py --prefix run1

* `run1_analysis_spectra.png` – Odpowiedź częstotliwościowa, PSD szumu przed/po, autokorelacje.
* `run1_analysis_amplitudes.png` – Porównanie rozdzielczości (FWHM, boxplot).
* `run1_analysis_noise.png` – Charakterystyka szumu wejściowego (histogram + dopasowanie Gaussa).
* `run1_histogram_kev.png` - Histogramy z zaznaczoną energią 32 keV przed i po zastosowania filtracji GLS.
