# AI-gen-traiding

Eksperyment z algorytmem NEAT, w którym sieci neuronowe podejmują symulowane
decyzje kupna i sprzedaży na podstawie historycznych danych cenowych. Projekt
nie składa rzeczywistych zleceń i nie jest gotowym botem inwestycyjnym.

## Ważne: dane dostępowe

W komentarzu w `main.py` znajdują się dane dostępowe Binance. Komentarz nie
jest wykonywany, ale zostanie opublikowany razem z kodem. Przed wysłaniem
repozytorium usuń dane z pliku i unieważnij lub zmień klucze w Binance;
sprawdź również ewentualną historię Git.

## Jak działa

1. Skrypt wczytuje `frame.npy` i używa 30 kolejnych wartości jako wejścia sieci.
2. Dwa wyjścia sieci sterują decyzją kupna, sprzedaży lub braku działania.
3. Każdy osobnik zaczyna z symulowanym saldem 1000 USDT; wynik końcowy wpływa
   na jego ocenę fitness.
4. Po maksymalnie 10 pokoleniach zwycięski genom jest zapisywany jako
   `AI.pickle`, nadpisując istniejący plik o tej nazwie.

Parametry sieci i populacji znajdują się w `config-feedforward.txt`. Domyślna
populacja to **100 000 osobników**: uruchomienie może zużywać bardzo dużo
pamięci i czasu. Do prób można zmniejszyć `pop_size` w konfiguracji.

## Uruchomienie

Wymagany jest Python 3. Projekt nie ma pliku z przypiętymi wersjami
zależności; w PowerShell, z katalogu projektu:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy pandas neat-python python-binance
python main.py
```

`frame.npy` musi znajdować się w bieżącym katalogu i mieć format oraz rozmiar
oczekiwany przez skrypt. Starszy kod może wymagać dobrania zgodnych wersji
bibliotek.

## Pliki

- `main.py` — symulacja, funkcja oceny i trening.
- `config-feedforward.txt` — konfiguracja NEAT.
- `frame.npy`, `frame1.npy`, `data.txt` — dołączone dane; główny skrypt
  bezpośrednio wczytuje `frame.npy`.
- `AI.pickle` — zapisany genom; traktuj pliki pickle jak kod i nie otwieraj
  ich z niezaufanych źródeł.

Symulacja nie jest poradą inwestycyjną; wynik na danych historycznych nie
potwierdza skuteczności strategii.
