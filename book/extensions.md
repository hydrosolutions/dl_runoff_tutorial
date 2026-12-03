# Explore architectures, physics and uncertainty

Choose an extension once you can explain the inputs, target date, reference
record and baseline for a core run. Open the linked notebook in marimo using
the same command pattern as the previous chapters.

| If you want to explore | Notebook | What to compare |
| --- | --- | --- |
| Attention and dense encoders | [08 · TFT and TiDE](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/08_tft_and_tide.py) | The default PyTorch demonstrations and what the notebook says about the full architectures |
| MLP mixing and state-space models | [09 · TSMixer and Mamba](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/09_tsmixer_and_mamba.py) | Which input windows and dates each implementation scores |
| Physical constraints | [10 · Physics-informed deep learning](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/10_physics_informed_dl.py) | How the example represents or penalizes water-balance errors |
| Quantile prediction | [11 · Probabilistic forecasting](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/11_probabilistic_forecasting.py) | Observed frequency below each predicted quantile, interval coverage and width |
| Conceptual processes in a trainable model | [12 · Differentiable models](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/12_differentiable_models.py) | A differentiable HBV-style example and the processes or parameters it represents |

## Read a central prediction interval

Q10 and Q90 form a nominal 80% interval. For a continuous target with
well-calibrated quantiles, roughly 10% of outcomes fall below Q10 and 90%
below Q90. Compare those frequencies and the width of the interval.
Group days by predicted Q50 if you want to check coverage when the model
expects low or high flow. Three quantiles let you check three levels.
A full-distribution score or PIT histogram requires more information.
[Klotz et al. (2022) · Hydrological uncertainty estimation](https://doi.org/10.5194/hess-26-1673-2022) · [Gneiting and Raftery (2007) · Proper scoring rules](https://doi.org/10.1198/016214506000001437)
