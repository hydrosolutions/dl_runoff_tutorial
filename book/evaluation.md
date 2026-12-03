# Evaluate predictions

Good daily scores can coexist with late peaks, biased low flows or a poor
water balance. Inspect hydrographs as well as summary metrics, and match
the test records before comparing models.

```sh
uv run --locked marimo edit notebooks/07_evaluation_deep_dive.py
uv run --locked marimo edit notebooks/14_grand_comparison.py
```

## Make comparisons on shared support

1. Check the dataset, lead and units in every prediction file. Compare
   predictions for the same gauges, dates and reference observations.
2. Start with a hydrograph. Examine a high-flow event and a recession.
   Note any timing offset and change in magnitude.
3. Read NSE alongside KGE and its correlation, variability and bias
   components. Add peak or low-flow diagnostics that answer your question.
   Report how many gauges and test days support each result.

An NSE of zero matches the observed-mean benchmark for its evaluation
series. KGE has a different interpretation. Use the benchmark that makes
sense for the exercise, such as persistence for a day-ahead forecast.
[Nash and Sutcliffe (1970) · NSE](https://doi.org/10.1016/0022-1694%2870%2990255-6) · [Gupta et al. (2009) · KGE components](https://doi.org/10.1016/j.jhydrol.2009.08.003) · [Knoben et al. (2019) · Interpreting KGE](https://doi.org/10.5194/hess-23-4323-2019)

## Estimate uncertainty in an NSE difference

Notebook 07 subtracts the baseline's NSE from the candidate's within each
gauge, then averages the differences. The two models and all gauges use the
same resampled blocks of consecutive dates. The intervals describe variation
across time at those fixed gauges. Try the two block lengths and see whether
the conclusion changes. If the shared record covers one gauge, report the
result for that gauge. [Künsch (1989) · Block bootstrap](https://doi.org/10.1214/aos/1176347265)

Notebook 14 loads compatible saved point predictions and reports the size
of the matched test records. Recreate prediction files after changing a
model, then reopen the notebook. [Notebook 07 · Evaluation](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/07_evaluation_deep_dive.py) · [Notebook 14 · Model comparison](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/14_grand_comparison.py)
