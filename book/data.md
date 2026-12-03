# Prepare catchment data

Notebook 03 uses CAMELS-CH, a collection of daily time series and catchment
attributes for 331 catchments in hydrologic Switzerland. The notebook
downloads the v0.9 archive, explores the raw series and prepares a subset
for the later models. Allow for a download of about 247 MB. A synthetic
fallback lets you practise the preparation steps when the archive is
unavailable. [Höge et al. (2023) · CAMELS-CH](https://doi.org/10.5194/essd-15-5755-2023) · [Dataset v0.9](https://doi.org/10.5281/zenodo.15025258)

```sh
uv run --locked marimo edit notebooks/03_data_preparation.py
```

## Check the record before training

1. Identify the discharge target, its units and the upstream catchment
   area. Check that meteorological variables use the expected units.
2. Plot the daily calendar and inspect missing values. A row removed from
   a table represents a missing date. Preserve that gap when you build lags
   and input sequences.
3. Split by date. The default training period runs through 2005, followed
   by validation through 2010 and then test. Fit scaling on the training
   period. Use validation for model choices and reserve test for reporting.
4. Check what time each input represents. The default CAMELS-CH comparison
   uses target-day historical forcing. A forecast would need inputs known
   or forecast by its issue time.

## Try a snow-related feature

CAMELS-CH provides daily snow water equivalent (SWE) for eligible catchments
from September 1998. The tutorial's default inputs omit it, so earlier days
with complete meteorology and discharge are still usable. If you add SWE,
compare runs with and without it on the same eligible gauges and dates.
Check when the SWE input would be available in a forecast.
[Höge et al. (2023)](https://doi.org/10.5194/essd-15-5755-2023) · [Notebook 03 · Data preparation](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/03_data_preparation.py)

Use your prepared record to [train the comparison models](models.md).
