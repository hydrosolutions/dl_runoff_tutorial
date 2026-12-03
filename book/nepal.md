# Forecast runoff at a Nepal gauge

Make a one-day-ahead forecast and compare it with a simple baseline. Start
with the synthetic monsoon-fed catchment included in Notebook 16. It runs
on CPU in seconds after setup.

[Launch the synthetic exercise in Binder](https://mybinder.org/v2/gh/hydrosolutions/dl_runoff_tutorial/main?urlpath=runoff-nepal%2F),
or run it locally from the repository directory.

```sh
uv run --locked marimo edit notebooks/16_nepal_transfer_exercise.py
```

## Define the forecast

Issue it at the end of day t and predict mean runoff for day t+1. The exercise
assumes the daily mean for day t is available at issue time. If your gauge
publishes daily means later, use only the values available at the actual
cutoff. Persistence repeats the last available daily mean. The Ridge model
uses runoff one, two and seven calendar days before the target and the target
day of year.

Build lags on a complete daily calendar so a missing date stays a gap.
Train on the earlier record and compare both models on the same valid days
in the last calendar year. To convert mean discharge in m³/s to specific
runoff in mm/day, multiply it by 86.4 and divide by the upstream catchment
area in km². [Notebook 16 · Nepal transfer exercise](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/16_nepal_transfer_exercise.py)

## Interpret the forecast

1. Pick the largest held-out monsoon event. Compare peak magnitude and timing
   for both models, then repeat the comparison during dry-season recession.
2. Check the number of scored days and compare the seasonal scores. Ask how
   missing dates, event timing and a seasonal signal affect persistence.
3. List additional inputs for a gauge you work with. For each one, record
   its reporting time so you can decide whether it belongs in a forecast.

## Use a real daily record

Set `RUNOFF_NEPAL_SOURCE=csv`, `RUNOFF_NEPAL_CSV` to a file you have permission
to use, and `RUNOFF_NEPAL_AREA_KM2` to the upstream area. Use these columns.

| Column | Meaning |
| --- | --- |
| `date` | Nepal local calendar date in `YYYY-MM-DD` format |
| `discharge_m3s` | Daily mean discharge in m³/s. Leave missing values blank. |

Choose a record with at least 60 complete training rows before the final
calendar year and 30 complete test rows in it. For rating-derived discharge,
retain the rating-curve versions, stage quality flags and aggregation
method. The Langtang Khola record is a candidate source. Review its timestamps
and temporal support before deriving daily means.
[ICIMOD and Utrecht University · Langtang Khola discharge](https://rds.icimod.org/metadata/9d26e03d-2a55-425d-bdb7-9e2b8e2d5d0e) · [DHM data requests](https://dhm.gov.np/request-data)

## Inspect rating-derived discharge in SAPPHIRE Flow

The optional rating preview in Notebook 16 reads a short window of
provisional discharge estimates. A rating curve converts stage, or water
level relative to the gauge datum, to discharge. Inspect the curve validity,
datum assumptions and source quality flags alongside the reported values.
Use a personal scoped reviewer key and keep it in your organization's
approved secret store. The notebook lists the environment variables.
For training and scoring, use a longer, provider-approved daily mean record.
[Notebook 16 · SAPPHIRE setup and quality warnings](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/16_nepal_transfer_exercise.py)
