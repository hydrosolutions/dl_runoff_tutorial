# Test how skill changes over time

Gauge changes, catchment management and the mix of events can all affect
a comparison across years. Notebook 13 applies one early/late cutoff on
test dates shared by the models. It also illustrates how to train on older
windows while keeping the test window fixed.

```sh
uv run --locked marimo edit notebooks/13_nonstationarity.py
uv run --locked marimo edit notebooks/15_practical_guide.py
```

## Investigate a change in skill

1. Read the reported gauges, basin–dates and cutoff. Compare the errors
   within those shared periods.
2. Pick an event or flow regime that could explain the score change.
   Check station records for changes to the gauge, datum or rating curve.
3. Repeat the comparison across several periods before making a claim
   about model robustness. Record whether the training or evaluation used
   synthetic data and whether model selection used the test period.

## Report what another hydrologist needs

Document the gauge and area, input availability, prediction lead, time
split, reference data and how discharge was derived. Include your baseline
and the sizes of the shared evaluation records. Describe the magnitude
and timing errors relevant to the intended use.
[Notebook 13 · Nonstationarity](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/13_nonstationarity.py) · [Notebook 15 · Practical guide](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/15_practical_guide.py)
