# Deep Learning for Runoff Forecasting

A hands-on tutorial for hydrologists who know some Python and want to learn how
to build and evaluate runoff models. Start with regression and conceptual
calibration, then work up to PyTorch LSTMs, hydrological metrics, and uncertainty.

**Pilot release.** The core CAMELS-CH exercises simulate runoff with historical
meteorology, including the target day's inputs. The Nepal exercise implements a
one-day-ahead forecast with an explicit information cutoff and a persistence
baseline.

**[Read the tutorial online](https://hydrosolutions.github.io/dl_runoff_tutorial/)**.

[![Launch in Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/hydrosolutions/dl_runoff_tutorial/main?urlpath=runoff-intro%2F)

The badge opens the marimo editor for Notebook 01. You can also run the
three first-session notebooks directly on the tutorial site.
[Browser execution guide](https://hydrosolutions.github.io/dl_runoff_tutorial/binder/)

## Quick start

You need Python 3.12, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/),
and a [Rust toolchain](https://rustup.rs/) for the HBV dependency. Clone the
HydroSolutions repository and change into its directory:

```sh
git clone https://github.com/hydrosolutions/dl_runoff_tutorial.git
cd dl_runoff_tutorial
```

uv can fetch Python 3.12 when needed.
The first installation downloads model libraries and builds the HBV dependency.

**macOS or Linux**

```sh
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --python 3.12
uv run --locked marimo edit notebooks/01_introduction.py
```

**Windows PowerShell**

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
uv sync --locked --python 3.12
uv run --locked marimo edit notebooks/01_introduction.py
```

The Git LFS setting skips the HBV package's bundled test data. On Windows,
complete the Rust installer's C++ build-tools step if prompted.

For a short CPU-only session, do [Notebook 02](notebooks/02_from_regression_to_nn.py)
for modelling intuition and then run the **one-basin Nepal exercise**. The
exercise generates a synthetic record and fits a small model offline after
installation. The linked notebook explains how to bring your own daily discharge
data. With a scoped reviewer key, you can also inspect provisional discharge
that SAPPHIRE Flow derives from water levels.

```sh
uv run --locked marimo edit notebooks/16_nepal_transfer_exercise.py
```

To try the LSTM training loop in a shorter session, set
`RUNOFF_TUTORIAL_QUICK=1` before launching Notebook 06. It limits epochs and
uses up to two basins for the regional section. On PowerShell use
`$env:RUNOFF_TUTORIAL_QUICK = "1"`. The quick run writes to
`outputs/quick_predictions/` so you can inspect it alongside a full run.

## Learning paths

| Path | Notebooks |
|---|---|
| First session | [01 Introduction](notebooks/01_introduction.py), [02 Regression to neural networks](notebooks/02_from_regression_to_nn.py), [16 Nepal exercise](notebooks/16_nepal_transfer_exercise.py) |
| Core modelling | [03 Data preparation](notebooks/03_data_preparation.py), [04 HBV-Light](notebooks/04_conceptual_model_baseline.py), [05 XGBoost](notebooks/05_xgboost_baseline.py), [06 LSTM](notebooks/06_lstm_from_scratch.py), [07 Evaluation](notebooks/07_evaluation_deep_dive.py) |
| Alternative architectures | [08 TFT and TiDE](notebooks/08_tft_and_tide.py), [09 TSMixer and Mamba](notebooks/09_tsmixer_and_mamba.py) |
| Physics and uncertainty | [10 Physics-informed deep learning](notebooks/10_physics_informed_dl.py), [11 Probabilistic forecasting](notebooks/11_probabilistic_forecasting.py), [12 Differentiable models](notebooks/12_differentiable_models.py) |
| Synthesis | [13 Non-stationarity](notebooks/13_nonstationarity.py), [14 Model comparison](notebooks/14_grand_comparison.py), [15 Practical guide](notebooks/15_practical_guide.py) |

Allow about 2½ hours for the first session and 9 hours for Notebooks 01–07
including reading and experimentation. Regional training can take substantially
longer on CPU. The architecture, physics and uncertainty chapters are extensions.

At the end of the first session, you should have seen a successful PyTorch
setup check, fitted a small neural network, and compared two forecasts on the
same held-out Nepal exercise dates. Use the hydrograph and seasonal score table
to explain where persistence performs well and when peak timing matters.

## Data and comparison

Notebook 03 downloads the original CAMELS-CH v0.9 archive (about 247 MB), explores
the 331 Swiss-region catchments, and prepares a subset for later notebooks.
It also has a synthetic fallback. The physics and differentiable modelling
chapters use their own synthetic catchments.
[Höge et al. (2023), CAMELS-CH data paper](https://doi.org/10.5194/essd-15-5755-2023) ·
[CAMELS-CH dataset v0.9](https://doi.org/10.5281/zenodo.15025258)

For a same-day model comparison, run Notebooks 03–06 on CAMELS-CH and open
Notebook 14. It compares saved point predictions on shared test basin–dates
for the selected dataset and lead. Rerun the notebooks that produced your saved
predictions after a modelling change or when the outputs lack provenance. Use
Notebook 16 for the day-ahead exercise with synthetic data or a
provider-confirmed daily discharge record.
The short-window SAPPHIRE preview shows rating-curve provenance and quality
warnings for provisional estimates at native timestamps.

## Contributing

Use the notebook sequence to reproduce issues. Generated data, predictions and
checkpoints live in `data/`, `outputs/` and `models/saved/`. To check a change:

```sh
uv run --locked pytest -q
uv run --locked marimo check notebooks/*.py
```

See the [implementation plan](planning/IMPLEMENTATION_PLAN.md) for pilot status
and open work. The tutorial code is available under the [MIT License](LICENSE).

The tutorial builds on CAMELS-CH and the open-source marimo, PyTorch, XGBoost,
SHAP, pydrology and contextily projects.
