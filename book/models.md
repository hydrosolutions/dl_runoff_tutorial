# Train HBV-Light, XGBoost and LSTM

The three modelling chapters use different approaches to the same daily
runoff problem. Work through them in sequence. Keep track of each run's
inputs, gauges, time split and whether it used real or synthetic data.

| Notebook | What it does | What to inspect |
| --- | --- | --- |
| [04 · HBV-Light](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/04_conceptual_model_baseline.py) | Calibrates a conceptual model with snow, soil, runoff and routing routines | Parameter bounds, seasonal timing and water balance |
| [05 · XGBoost](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/05_xgboost_baseline.py) | Learns from lagged and rolling meteorology features | Validation error and the booster selected by early stopping |
| [06 · LSTM](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/06_lstm_from_scratch.py) | Learns from daily sequences and compares catchment-specific and regional training | Loss curves, sequence length and the effect of training across gauges |

Run each notebook from the repository directory.

```sh
uv run --locked marimo edit notebooks/04_conceptual_model_baseline.py
uv run --locked marimo edit notebooks/05_xgboost_baseline.py
uv run --locked marimo edit notebooks/06_lstm_from_scratch.py
```

## Run a short LSTM experiment

Set `RUNOFF_TUTORIAL_QUICK=1` before starting Notebook 06. The preset runs
fewer epochs and uses up to two gauges for the regional section. It writes
predictions to `outputs/quick_predictions/`. Use the full runs to populate
the standard comparison directory.

```sh
RUNOFF_TUTORIAL_QUICK=1 uv run --locked marimo edit notebooks/06_lstm_from_scratch.py
```

In PowerShell, set `$env:RUNOFF_TUTORIAL_QUICK = "1"` before using the usual
launch command.

## Compare what the models learn

Pick a gauge common to your runs. Find one event where peak timing differs
across models, and look at the rain or temperature recorded beforehand.
Think about what HBV stores explicitly, what XGBoost sees through engineered
features, and what the LSTM needs to infer from its input history. Regional
training gives a model examples from other catchments. Inspect which
gauges and dates are shared before judging whether it improves your case.
[Seibert and Vis (2012) · HBV-Light](https://doi.org/10.5194/hess-16-3315-2012) · [Kratzert et al. (2019) · Regional LSTM modelling](https://doi.org/10.5194/hess-23-5089-2019)

Next, [evaluate predictions on common records](evaluation.md).
