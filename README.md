# ML-in-MD: DermaMNIST-C

Klasyfikacja 7 klas zmian skórnych na DermaMNIST-C z własnym podziałem po `lesion_id` (bez przecieku
zdjęć tej samej zmiany między train / val / test). Plan projektu: `plan_projektu.md` / doc w Claude.

## Instalacja

Środowisko jest zablokowane w `uv.lock`: Python 3.12, torch 2.11 + CUDA 12.8 (koła PyTorcha `cu128`,
pod sterownik serwera 570 / CUDA 12.8).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # jeśli nie ma uv
uv sync --locked                                  # trening (sam pobierze Pythona 3.12, jeśli go nie ma)
uv sync --locked --group notebooks                # + notatniki (matplotlib, jupyter, ...)
```

Zmiana zależności: edycja `pyproject.toml`, potem `uv lock` i commit `uv.lock`.

## Uruchomienie

```bash
uv run scripts/prepare_data.py                                  # opcjonalnie: pobranie i przygotowanie danych
uv run scripts/run.py configs/experiments/e1_baseline.yaml      # jeden eksperyment
uv run scripts/run.py --all                                     # wszystkie eksperymenty
uv run scripts/run.py configs/experiments/e1_baseline.yaml \
    --set train.epochs=1 models=[resnet18] seeds=[0]            # szybki test
```

Wszystko pobiera się samo: dane z Zenodo do `data/dermamnist_c/`, wagi ImageNet do `$TORCH_HOME`
(domyślnie `~/.cache/torch`). Przerwany eksperyment wznawia się: przebiegi z gotowym `metrics.json` są pomijane.
Na Windowsie ustaw `--set data.num_workers=0`.

Zbiór testowy - tylko raz, na końcu, dla wybranych przebiegów:

```bash
uv run scripts/evaluate_test.py runs/e1_baseline/convnext_tiny_seed0 ...
```

## Struktura

```
configs/
  base.yaml                    domyślne ustawienia eksperymentu
  dataset.yaml                 źródło danych (Zenodo), klasy, statystyki normalizacji
  models.yaml                  modele z torchvision i ich warstwa wyjściowa
  experiments/*.yaml           eksperymenty - tylko różnice względem base
splits/                        podział po lesion_id (CSV z 02_eda_dermamnist_c.ipynb)
scripts/                       run.py, prepare_data.py, evaluate_test.py
src/dermamnist/
  paths.py                     katalog repo i configów
  config/                      modele Pydantic configów i wczytywanie YAML
  data/                        pobieranie, podział, preprocessing, augmentacje, DataLoadery
  models/                      budowa modelu, grupy parametrów dla optymalizatora
  training/                    fit, pętla epoki, straty, scheduler, zapis wyników przebiegu
  evaluation/                  metryki
  utils/                       seed, CSV z wynikami, commit gita
runs/<eksperyment>/<model>_seed<k>/   config, historia, wagi, predykcje val (poza gitem)
results/                       results.csv (val) i test_results.csv
eda/                           notatniki EDA
```

Nowy model = linijka w `configs/models.yaml`; nowy eksperyment = plik w `configs/experiments/`.
Skrypty można uruchamiać z dowolnego katalogu - ścieżki są liczone od katalogu repo.

## Eksperymenty

| | Config | Zmiana względem E1 |
|---|---|---|
| E1 | `e1_baseline` | punkt odniesienia; ResNet-18, EfficientNet-B0, ConvNeXt-T, Swin-T |
| E2 | `e2_abcd_lgbm` (do zrobienia) | cechy ABCD + LightGBM zamiast sieci |
| E3 | `e3_cnn_abcd` (do zrobienia) | obraz + wektor ABCD |
| E4 | `e4_shades_of_gray` | obrazy po Shades of Gray |
