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
uv run scripts/train_experiments.py configs/experiments/e1_baseline.yaml      # jeden eksperyment
uv run scripts/train_experiments.py --all                                     # wszystkie eksperymenty
uv run scripts/train_experiments.py configs/experiments/e1_baseline.yaml \
    --set train.epochs=1 models=[resnet18] seeds=[0]            # szybki test
```

Wszystko pobiera się samo: dane z Zenodo do `data/dermamnist_c/`, wagi ImageNet do `$TORCH_HOME`
(domyślnie `~/.cache/torch`). Przerwany eksperyment wznawia się: przebiegi z gotowym `metrics.json` są pomijane.
Na Windowsie ustaw `--set data.num_workers=0`.

Zbiór testowy - tylko raz, na końcu, dla wybranych przebiegów:

```bash
uv run scripts/evaluate_test_set.py runs/e1_baseline/convnext_tiny_seed0 ...
```

## Struktura

```
configs/
  base.yaml                         domyślne ustawienia eksperymentu
  dataset.yaml                      źródło danych (Zenodo), klasy, statystyki normalizacji
  models.yaml                       modele z torchvision i ich warstwa wyjściowa
  experiments/*.yaml                eksperymenty - tylko różnice względem base
splits/                             podział po lesion_id (CSV z 02_eda_dermamnist_c.ipynb)
scripts/
  prepare_data.py                   pobranie danych i przygotowanie wariantów
  train_experiments.py              trening eksperymentów z configs/experiments
  evaluate_test_set.py              ocena wybranych przebiegów na teście
src/dermamnist/
  project_paths.py                  ścieżki do repo i configów
  config/
    schemas/                        modele Pydantic: eksperyment, dataset, rejestr modeli
    loading/                        czytanie YAML, dziedziczenie base, nadpisania --set
  data/
    acquisition/                    pobieranie z Zenodo, budowa pliku podziału
    preprocessing/                  Shades of Gray, zmiana rozmiaru, warianty obrazów
    augmentation/                   augmentacje i normalizacja
    loading/                        SplitData, Dataset, DataLoadery, balansowanie klas
  models/
    model_factory.py                model z torchvision z nową warstwą wyjściową
    optimizer_param_groups.py       osobny learning rate dla głowy i reszty sieci
  training/
    experiment_runner.py            pętla model × seed, pomijanie gotowych przebiegów
    single_run.py                   trening jednego przebiegu z early stoppingiem
    epoch_loop.py                   jedna epoka treningu
    loss_functions.py               ważona CE, focal loss
    lr_schedule.py                  rozgrzewka + spadek kosinusowy
    run_artifacts.py                zapis configu, historii, wag i metryk przebiegu
  evaluation/
    inference.py                    predykcje modelu
    classification_metrics.py       macro-F1, balanced accuracy, AUC, per klasa, złośliwe vs reszta
    source_breakdown.py             metryki per źródło zdjęć
    test_set_evaluation.py          ocena zapisanego przebiegu na teście
  tracking/
    results_table.py                dopisywanie wierszy do results/*.csv
    code_version.py                 commit gita zapisywany przy każdym wyniku
  runtime/
    reproducibility.py              seedy
    device.py                       GPU/CPU, mixed precision
runs/<eksperyment>/<model>_seed<k>/  config, historia, wagi, predykcje val (poza gitem)
results/                            results.csv (val) i test_results.csv
eda/                                notatniki EDA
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
