import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Notebook 16 · From Swiss catchments to a Nepal gauge

    Train a small one-day-ahead runoff model on CPU and compare it with persistence.
    The default record is a fictional monsoon-fed catchment. It runs offline in
    seconds. With SAPPHIRE Flow access, you can also inspect how water-level
    readings become provisional discharge estimates at a Nepal gauge.

    Think about a gauge you work with. How would monsoon peaks, dry-season
    recession, snowmelt, diversions or a change in the rating curve affect this
    exercise? The questions matter when transferring a method from CAMELS-CH to
    Nepal. The example fits the model on the chosen catchment's own history.

    ### Choose your activity

    - **Synthetic** runs by default. The generator adds seasonal variation,
      catchment storage, and a few missing days.
    - **Daily CSV** uses a file you have permission to use. Set
      `RUNOFF_NEPAL_SOURCE=csv`, `RUNOFF_NEPAL_CSV` to its path, and
      `RUNOFF_NEPAL_AREA_KM2` to the upstream area at the gauge. Use the columns
      `date` (Nepal local calendar day, YYYY-MM-DD) and `discharge_m3s`
      (daily mean). Leave missing values blank. For rating-derived daily means,
      keep the curve versions, quality flags and aggregation method with the record.
      [DHM data requests](https://dhm.gov.np/request-data)
    - **SAPPHIRE rating history** uses `RUNOFF_NEPAL_SOURCE=rating` to inspect
      a short window of provisional discharge at native timestamps.
    - **SAPPHIRE stored daily discharge** uses `RUNOFF_NEPAL_SOURCE=api` when
      your deployment provides a daily record whose temporal support the provider
      has confirmed.

    ### Inspect rating-derived discharge through SAPPHIRE Flow

    Stage is water level in metres relative to the gauge datum. A rating
    curve converts that stage to discharge in m³/s. A datum shift, an expired
    curve or extrapolation beyond measured stages can alter the estimated
    discharge and the apparent forecast error.

    Ask your administrator for the deployment URL ending in `/api/v1` and a
    personal reviewer or administrator key scoped to the gauge for rating
    history. Set these variables before launching marimo:

    | Variable | Value |
    |---|---|
    | `SAPPHIRE_API_BASE` | HTTPS base URL including `/api/v1` |
    | `SAPPHIRE_API_KEY` | Personal key loaded using your organization's secret-handling procedure |
    | `SAPPHIRE_STATION_ID` | Station UUID from `GET /stations?kind=river` |
    | `RUNOFF_NEPAL_START`, `RUNOFF_NEPAL_END` | ISO 8601 timestamps with a UTC offset, inclusive start and exclusive end. Choose a past window of at most seven days for rating history. |

    The preview sends a bearer-authenticated GET to
    `/stations/{station_id}/observation-history` with `parameter=discharge`,
    `resolution=native` and `data_use=provisional_rating`. It displays
    the stored conversions and their provenance. View the curve validity,
    warnings and held or rejected readings. Source QC describes the water level
    used for the conversion. An accepted number can still be provisional.

    Three warnings to check are `qc_unassessed` for a water level without a QC
    assessment, `rating_expired_at_measurement` for a curve past its validity at
    the reading time, and `owner_assumed_same_zero_unverified` for an assumed
    match between the gauge zero and the curve's reference datum.

    For one-day-ahead training and scoring, use a longer series of daily mean
    discharge. Use a provider-approved CSV when the API offers short-window
    provisional estimates. Ask the provider how gaps, subdaily sampling and
    curve changes were handled when producing the daily means.

    If your deployment provides stored daily discharge via `/observations`,
    choose `RUNOFF_NEPAL_SOURCE=api` and set `RUNOFF_NEPAL_AREA_KM2` plus
    `RUNOFF_NEPAL_API_DAILY=1` after the provider confirms that each value is
    the mean for the Nepal calendar day represented by its timestamp.

    The API also documents `GET /stations/{station_id}/forecasts`. To verify an
    archived forecast, check its issue time and lead, match its valid time and
    temporal support to the observed daily mean, and compare on the shared dates.
    Record the observation source and how it was derived when reporting skill.
    [SAPPHIRE Flow](https://github.com/hydrosolutions/SAPPHIRE_flow)
    """)
    return


@app.cell
def _():
    import os

    import numpy as np
    import pandas as pd
    from sklearn.linear_model import Ridge

    from src.metrics import kge, nse, rmse
    from src.nepal import (
        prepare_daily_discharge,
        read_sapphire_discharge,
        read_sapphire_rating_history,
        sapphire_daily_discharge,
    )

    source = os.getenv("RUNOFF_NEPAL_SOURCE", "synthetic").lower()
    return (
        Ridge,
        kge,
        np,
        nse,
        os,
        pd,
        prepare_daily_discharge,
        read_sapphire_discharge,
        read_sapphire_rating_history,
        rmse,
        sapphire_daily_discharge,
        source,
    )


@app.cell
def _(mo, os, read_sapphire_rating_history, source):
    _preview = None
    if source == "rating":
        try:
            _points, _curves, _availability = read_sapphire_rating_history(
                os.environ["SAPPHIRE_API_BASE"],
                os.environ["SAPPHIRE_API_KEY"],
                os.environ["SAPPHIRE_STATION_ID"],
                os.environ["RUNOFF_NEPAL_START"],
                os.environ["RUNOFF_NEPAL_END"],
            )
        except KeyError as _error:
            mo.stop(True, mo.callout(f"Set the required launch environment variable {_error}.", kind="warn"))
        except (OSError, ValueError) as _error:
            mo.stop(True, mo.callout(f"Could not read provisional discharge: {_error}", kind="warn"))

        _items = [mo.md(f"### Provisional discharge from water level\n\nAPI availability `{_availability}`.")]
        if _points.empty:
            _items.append(mo.callout("No native records in this window. Try another window or station.", kind="info"))
        else:
            _view = _points.copy()
            _view["time_nepal"] = _view["timestamp"].dt.tz_convert("Asia/Kathmandu").dt.tz_localize(None)
            _accepted = _view[_view["outcome"].eq("accepted")]
            _items.append(mo.md(f"{len(_accepted):,} numeric estimates and {len(_view) - len(_accepted):,} held or rejected records."))
            if not _accepted.empty:
                _ax = _accepted.plot.scatter(
                    x="time_nepal", y="discharge_m3s", figsize=(11, 4),
                    xlabel="Nepal local time", ylabel="Provisional discharge (m³/s)",
                )
                _items.append(_ax.figure)
            for _column in ("warnings", "reasons", "curve_refs"):
                _view[_column] = _view[_column].str.join(", ")
            _items.append(mo.ui.table(_view.drop(columns="timestamp"), page_size=12, selection=None))
        if not _curves.empty:
            _items.extend([mo.md("#### Rating curves"), mo.ui.table(_curves, page_size=6, selection=None)])
        _items.append(mo.md(
            "Check whether each curve was valid when the water level was recorded. "
            "Which warnings would affect your confidence in a high-flow estimate?"
        ))
        _preview = mo.vstack(_items)
    _preview
    return


@app.cell
def _(mo, np, os, pd, prepare_daily_discharge, read_sapphire_discharge, sapphire_daily_discharge, source):
    mo.stop(source == "rating")
    try:
        if source == "synthetic":
            _dates = pd.date_range("2018-01-01", "2022-12-31")
            _rng = np.random.default_rng(42)
            _monsoon = _dates.month.isin([6, 7, 8, 9])
            _rain = _rng.gamma(shape=0.5 + 1.8 * _monsoon, scale=4.0)
            _discharge = np.empty(len(_dates))
            _discharge[0] = 4.0
            for _i in range(1, len(_dates)):
                _discharge[_i] = 0.87 * _discharge[_i - 1] + 0.7 * _rain[_i]
            _discharge[_rng.choice(len(_dates), 12, replace=False)] = np.nan
            _frame = pd.DataFrame({"date": _dates.strftime("%Y-%m-%d"), "discharge_m3s": _discharge})
            area_km2 = 325.0
        elif source == "csv":
            _frame = pd.read_csv(os.environ["RUNOFF_NEPAL_CSV"])
            area_km2 = float(os.environ["RUNOFF_NEPAL_AREA_KM2"])
        elif source == "api":
            if os.getenv("RUNOFF_NEPAL_API_DAILY") != "1":
                raise ValueError("Confirm daily-mean temporal support before enabling API analysis.")
            area_km2 = float(os.environ["RUNOFF_NEPAL_AREA_KM2"])
            _observations = read_sapphire_discharge(
                os.environ["SAPPHIRE_API_BASE"],
                os.environ["SAPPHIRE_API_KEY"],
                os.environ["SAPPHIRE_STATION_ID"],
                os.environ["RUNOFF_NEPAL_START"],
                os.environ["RUNOFF_NEPAL_END"],
            )
            print(_observations["qc_status"].value_counts().to_string())
            _frame = sapphire_daily_discharge(_observations)
        else:
            raise ValueError("Choose synthetic, csv, rating, or api for RUNOFF_NEPAL_SOURCE.")
        runoff = prepare_daily_discharge(_frame, area_km2)
    except KeyError as _error:
        mo.stop(True, mo.callout(f"Set the required launch environment variable {_error}.", kind="warn"))
    except (OSError, ValueError) as _error:
        mo.stop(True, mo.callout(f"Could not use the selected data: {_error}", kind="warn"))

    print(f"Source: {source}. Area: {area_km2:g} km².")
    print(f"{runoff.notna().sum():,} daily values and {runoff.isna().sum():,} gaps.")
    return (runoff,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Define the forecast before training

    Convert daily mean discharge $Q$ in m³/s to mm/day over the upstream catchment
    using $86.4 Q / A$, with $A$ in km².

    Set the issue time at the end of day $t$. In this exercise the daily mean
    for day $t$ is available by then. Predict the mean runoff for day $t+1$.
    Persistence copies day $t$. Ridge regression
    uses runoff one, two and seven calendar days before the target, plus the
    known day of year. Build the lags on the complete daily calendar so missing
    dates cannot turn a one-day lag into a longer lag. Fit on earlier dates and
    hold out the latest calendar year. When a gauge reports late, move the input
    cutoff back to reflect that delay before claiming forecast skill.
    """)
    return


@app.cell
def _(Ridge, mo, np, pd, runoff):
    features = runoff.to_frame()
    for _lag in (1, 2, 7):
        features[f"lag_{_lag}"] = runoff.shift(_lag)
    _season = 2 * np.pi * features.index.dayofyear / 365.25
    features["doy_sin"] = np.sin(_season)
    features["doy_cos"] = np.cos(_season)
    _columns = ["lag_1", "lag_2", "lag_7", "doy_sin", "doy_cos"]
    _test_start = pd.Timestamp(year=features.index[-1].year, month=1, day=1)
    _complete = features.dropna()
    _train = _complete[_complete.index < _test_start]
    _test = _complete[_complete.index >= _test_start]
    mo.stop(
        len(_train) < 60 or len(_test) < 30,
        mo.callout(
            "For this exercise choose a longer record with at least 60 complete "
            "training rows before the final calendar year and 30 held-out rows in it.",
            kind="warn",
        ),
    )

    _model = Ridge(alpha=1.0).fit(_train[_columns], _train["runoff_mm_day"])
    results = pd.DataFrame(
        {
            "Reference": _test["runoff_mm_day"],
            "Persistence": _test["lag_1"],
            "Ridge": np.maximum(_model.predict(_test[_columns]), 0),
        },
        index=_test.index,
    )
    print(f"Training dates: {_train.index.min():%Y-%m-%d} to {_train.index.max():%Y-%m-%d}")
    print(f"Held-out dates: {results.index.min():%Y-%m-%d} to {results.index.max():%Y-%m-%d}")
    return (results,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Compare the same days

    Both models use the same held-out dates. The June–September and
    December–February groups are starting points for comparing the monsoon and
    dry seasons. Adjust them for the catchment and question you care about.
    Scores against rating-derived daily runoff inherit uncertainty from the
    stage measurement, rating curve and daily aggregation.
    """)
    return


@app.cell
def _(kge, mo, nse, pd, results, rmse):
    _periods = {
        "All test dates": results,
        "Monsoon (Jun–Sep)": results[results.index.month.isin([6, 7, 8, 9])],
        "Dry season (Dec–Feb)": results[results.index.month.isin([12, 1, 2])],
    }
    _scores = []
    for _period, _rows in _periods.items():
        for _model in ("Persistence", "Ridge"):
            _obs, _pred = _rows["Reference"].to_numpy(), _rows[_model].to_numpy()
            _scores.append(
                {
                    "Period": _period,
                    "Model": _model,
                    "Days": len(_rows),
                    "RMSE (mm/day)": rmse(_obs, _pred) if len(_rows) else None,
                    "NSE": nse(_obs, _pred) if len(_rows) >= 2 else None,
                    "KGE": kge(_obs, _pred)["kge"] if len(_rows) >= 2 else None,
                }
            )
    mo.Html(pd.DataFrame(_scores).round(3).to_html(index=False, na_rep="—"))
    return


@app.cell
def _(results):
    import matplotlib.pyplot as _plt

    _ax = results.asfreq("D").plot(figsize=(11, 4), ylabel="Specific runoff (mm/day)")
    _ax.set_title("Held-out one-day-ahead predictions")
    _plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Try it on your catchment

    1. Find the largest held-out monsoon event. Which model gets closer to
       the peak, and how many days early or late is it? Then compare dry-season
       recession. Explain each result using the information available at issue time.
    2. Check gauge metadata, upstream area, daily reporting times, missing dates
       and any rating-curve changes before repeating the experiment on real data.
       Retain the same day-ahead persistence baseline and test dates.
    3. List the inputs you would add for your catchment. Consider monsoon rainfall
       forecasts, temperature and snow indicators at higher elevations, and
       known reservoir operations where relevant. For each, write down when it
       actually becomes available.

    Read the [Langtang water-cycle study](https://lib.icimod.org/records/131tz-9vc64)
    for a Himalayan example of the roles of rain, snow and glacier processes.
    For a CSV exercise, ICIMOD and Utrecht University catalogue a multi-year
    Langtang Khola discharge record under CC BY 4.0. The discharge is derived
    from water levels using a rating curve. Check the timestamps, aggregation
    and gaps before preparing daily means. [Langtang Khola discharge record](https://rds.icimod.org/metadata/9d26e03d-2a55-425d-bdb7-9e2b8e2d5d0e)

    For an operational perspective, see this
    [forecast-verification study in the Hindu Kush Himalaya](https://link.springer.com/article/10.1007/s11069-021-05014-y).
    """)
    return


if __name__ == "__main__":
    app.run()
