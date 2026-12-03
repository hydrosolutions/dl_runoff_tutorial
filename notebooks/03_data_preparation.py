import marimo

__generated_with = "0.18.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Notebook 03: Data Preparation with CAMELS-CH

    In this notebook, we move from synthetic toy examples to **real hydrological data**.
    We will download, explore, clean, and prepare the CAMELS-CH dataset for training deep
    learning models in the notebooks that follow.

    ## Learning Objectives

    After completing this notebook, you will:

    1. **Understand CAMELS datasets**: Know what large-sample hydrology datasets are and why they matter
    2. **Load and explore data**: Work with catchment attributes and hydro-meteorological time series
    3. **Assess data quality**: Identify missing values, outliers, and gaps
    4. **Split data correctly**: Understand why random splits fail for time series and implement temporal and spatial splits
    5. **Normalize features**: Apply z-score and log-transforms appropriate for hydrological variables
    6. **Prepare a clean dataset**: Select well-observed basins and save processed data for modeling

    ## Why This Matters

    The single most common source of error in applied machine learning is **data leakage** --
    accidentally giving the model access to information it should not have during training. In
    hydrology, this often happens through naive random train/test splits that ignore temporal
    autocorrelation. Getting the data preparation right is not glamorous, but it is the
    foundation that every subsequent notebook depends on.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. Introduction to CAMELS Datasets

    ### What is CAMELS?

    **CAMELS** stands for **Catchment Attributes and MEteorology for Large-sample Studies**.
    These are standardized datasets that provide:

    - **Catchment attributes**: Physical, climatic, land cover, soil, and geological
      properties for each basin (static features)
    - **Meteorological forcing data**: Daily precipitation, temperature, potential
      evapotranspiration, and other variables (dynamic inputs)
    - **Observed streamflow**: Daily discharge measurements (our prediction target)

    ### The CAMELS Family

    The concept started in the US and has since been replicated worldwide:

    | Dataset | Country | Basins | Period | Reference |
    |---------|---------|--------|--------|-----------|
    | **CAMELS** | USA | 671 | 1980-2014 | Newman et al. (2015), Addor et al. (2017) |
    | **CAMELS-GB** | Great Britain | 671 | 1970-2015 | Coxon et al. (2020) |
    | **CAMELS-CL** | Chile | 516 | 1913-2018 | Alvarez-Garreton et al. (2018) |
    | **CAMELS-BR** | Brazil | 897 | 1980-2018 | Chagas et al. (2020) |
    | **CAMELS-AUS** | Australia | 222 | 1975-2018 | Fowler et al. (2021) |
    | **CAMELS-CH** | Switzerland | 331 | 1981-2020 | Hoege et al. (2023) |

    ### Why Large-Sample Hydrology?

    Traditional hydrological studies often focus on a handful of well-instrumented catchments.
    Large-sample datasets enable:

    1. **Regional modeling**: Train one model that works across diverse catchments
    2. **Transfer learning**: Apply knowledge from gauged to ungauged basins
    3. **Robust evaluation**: Test on hundreds of basins, not just a few
    4. **Deep learning**: These models are data-hungry; they need many basin-years

    ### Why CAMELS-CH?

    We use the Swiss dataset because:
    - It is publicly available on Zenodo (no registration required)
    - 331 catchments spanning Alpine to lowland conditions -- hydrologically diverse
    - High-quality observations with good temporal coverage
    - The original CAMELS-CH archive is about 247 MB

    > Hoege, M., et al. (2023). *CAMELS-CH: hydro-meteorological time series and landscape
    > attributes for 331 catchments in hydrologic Switzerland*.
    > [CAMELS-CH data paper](https://doi.org/10.5194/essd-15-5755-2023) · [Dataset v0.9](https://doi.org/10.5281/zenodo.15025258)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 2. Setup and Imports
    """)
    return


@app.cell
def _():
    import sys
    import warnings
    from pathlib import Path

    import camelsch
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Resolve project root so we can import from src/
    _project_root = Path(__file__).parent.parent
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))

    # Import our data loading utilities (splitting, normalization, constants)
    from src.data_loader import (
        temporal_split,
        spatial_split,
        Normalizer,
        DEFAULT_FORCING_VARS,
        DEFAULT_TARGET,
        DEFAULT_TRAIN_END,
        DEFAULT_VAL_END,
    )

    # Plotting defaults
    plt.rcParams["figure.figsize"] = (12, 5)
    plt.rcParams["figure.dpi"] = 100
    sns.set_style("whitegrid")
    warnings.filterwarnings("ignore", category=FutureWarning)

    # Data directories
    RAW_DIR = _project_root / "data" / "raw"
    CAMELS_DIR = RAW_DIR / "CAMELS_CH"
    PROCESSED_ROOT = _project_root / "data" / "processed"

    print("All imports successful.")
    print(f"Project root : {_project_root}")
    print(f"Raw data dir : {RAW_DIR}")
    print(f"CAMELS-CH dir: {CAMELS_DIR}")
    print(f"Processed data root: {PROCESSED_ROOT}")
    return (
        CAMELS_DIR,
        DEFAULT_FORCING_VARS,
        DEFAULT_TARGET,
        DEFAULT_TRAIN_END,
        DEFAULT_VAL_END,
        Normalizer,
        Path,
        PROCESSED_ROOT,
        RAW_DIR,
        camelsch,
        np,
        pd,
        plt,
        sns,
        spatial_split,
        temporal_split,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. Download / Load CAMELS-CH (with Synthetic Fallback)

    ### The `camelsch` Python package

    We use the **[camelsch](https://github.com/hydrosolutions/camelsch)** package to
    download and load CAMELS-CH data. It provides a clean Python API and a CLI,
    saving us from writing custom CSV-parsing code.

    **CLI quick reference** (from your terminal):

    ```bash
    # Download the dataset
    camelsch download --dest data/raw/CAMELS_CH

    # List available basins and variables
    camelsch list-basins data/raw/CAMELS_CH
    camelsch list-variables data/raw/CAMELS_CH
    ```

    **Python API** (what we use in this notebook):

    ```python
    import camelsch

    # Download & extract
    data_dir = camelsch.download_camels_ch(dest="data/raw/CAMELS_CH")

    # Explore what's available
    basins    = camelsch.list_basins(data_dir)
    variables = camelsch.list_variables(data_dir)

    # Load data
    attributes = camelsch.load_attributes(data_dir)
    timeseries = camelsch.load_timeseries(data_dir, basin_ids=["2004", "2034"])
    ```

    The cell below attempts to download the real CAMELS-CH dataset. If the download
    fails (e.g. no internet, CI environment, Zenodo is down), we **generate realistic
    synthetic data** so that every subsequent cell still runs.

    > In your own work you would always use the real data. The fallback exists purely so
    > that this tutorial notebook can run in any environment.
    """)
    return


@app.cell
def _(
    CAMELS_DIR,
    camelsch,
    np,
    pd,
):
    # =========================================================================
    # Helper: generate synthetic CAMELS-like data
    # =========================================================================

    def _generate_synthetic_data(n_basins: int = 331, seed: int = 42):
        """
        Create synthetic catchment attributes and daily time series that
        resemble the CAMELS-CH dataset closely enough for the tutorial to
        work end-to-end.

        Returns
        -------
        attributes : pd.DataFrame   (indexed by basin_id)
        timeseries : dict[str, pd.DataFrame]  (basin_id -> DataFrame)
        """
        rng = np.random.RandomState(seed)

        # -- Static attributes ------------------------------------------------
        basin_ids = [f"CH_{i:04d}" for i in range(n_basins)]

        # Plausible Swiss catchment attributes
        area_km2 = rng.lognormal(mean=4.5, sigma=1.0, size=n_basins)  # median ~90 km2
        elev_mean = rng.uniform(400, 3000, n_basins)                   # metres a.s.l.
        slope_mean = rng.uniform(5, 45, n_basins)                      # degrees
        forest_frac = rng.beta(3, 2, n_basins)                         # fraction
        glacier_frac = np.where(
            elev_mean > 2200,
            rng.beta(1.5, 10, n_basins),
            0.0,
        )
        p_mean = 800 + 0.4 * elev_mean + rng.normal(0, 100, n_basins)  # mm/yr
        t_mean = 15 - 0.006 * elev_mean + rng.normal(0, 1, n_basins)   # degC
        aridity = rng.uniform(0.3, 2.0, n_basins)

        # Approximate longitude / latitude for Swiss basins
        lon = rng.uniform(6.0, 10.5, n_basins)
        lat = rng.uniform(46.0, 47.8, n_basins)

        attributes = pd.DataFrame(
            {
                "area_km2": area_km2,
                "elev_mean": elev_mean,
                "slope_mean": slope_mean,
                "forest_frac": forest_frac,
                "glacier_frac": glacier_frac,
                "p_mean": p_mean,
                "t_mean": t_mean,
                "aridity": aridity,
                "lon": lon,
                "lat": lat,
            },
            index=pd.Index(basin_ids, name="basin_id"),
        )

        # -- Time series -------------------------------------------------------
        dates = pd.date_range("1981-01-01", "2020-12-31", freq="D")
        n_days = len(dates)
        day_of_year = dates.dayofyear.values.astype(float)

        timeseries = {}
        for i, bid in enumerate(basin_ids):
            # Seasonal temperature cycle (cold winters, warm summers)
            t_amplitude = 10 + rng.uniform(-2, 2)
            t_base = t_mean[i]
            temperature_mean = (
                t_base
                + t_amplitude * np.sin(2 * np.pi * (day_of_year - 100) / 365.25)
                + rng.normal(0, 2, n_days)
            )
            temperature_min = temperature_mean - rng.uniform(3, 6) + rng.normal(0, 1, n_days)
            temperature_max = temperature_mean + rng.uniform(3, 6) + rng.normal(0, 1, n_days)

            # Precipitation: higher in summer for Alpine basins, random events
            p_seasonal = 1.0 + 0.3 * np.sin(2 * np.pi * (day_of_year - 170) / 365.25)
            p_events = rng.exponential(scale=p_mean[i] / 365.25, size=n_days)
            p_occur = (rng.random(n_days) < 0.45).astype(float)  # ~45 % wet days
            precipitation = np.maximum(0, p_events * p_occur * p_seasonal)

            # PET: Hamon-style approximation (temperature-based)
            pet = np.maximum(0, 0.15 * (temperature_mean + 5)) * (
                1 + 0.3 * np.sin(2 * np.pi * (day_of_year - 170) / 365.25)
            )

            # Simple rainfall-runoff with memory (exponential filter)
            # Mimics slow + fast flow components
            alpha_fast = 0.3 + rng.uniform(-0.1, 0.1)
            alpha_slow = 0.02 + rng.uniform(-0.005, 0.005)
            runoff_coeff = 0.4 + 0.3 * (p_mean[i] / 2000)  # wetter basins -> more runoff
            effective_p = np.maximum(0, precipitation * runoff_coeff - pet * 0.3)

            q_fast = np.zeros(n_days)
            q_slow = np.zeros(n_days)
            for t in range(1, n_days):
                q_fast[t] = alpha_fast * effective_p[t] + (1 - alpha_fast) * q_fast[t - 1]
                q_slow[t] = alpha_slow * effective_p[t] + (1 - alpha_slow) * q_slow[t - 1]

            discharge_spec = np.maximum(0, q_fast + q_slow + rng.normal(0, 0.05, n_days))

            # Introduce ~2 % missing values (realistic)
            mask = rng.random(n_days) < 0.02
            discharge_spec_with_gaps = discharge_spec.copy()
            discharge_spec_with_gaps[mask] = np.nan

            ts_df = pd.DataFrame(
                {
                    "precipitation": precipitation,
                    "temperature_mean": temperature_mean,
                    "temperature_min": temperature_min,
                    "temperature_max": temperature_max,
                    "pet": pet,
                    "discharge_spec": discharge_spec_with_gaps,
                },
                index=dates,
            )
            ts_df.index.name = "date"
            timeseries[bid] = ts_df

        return attributes, timeseries

    # =========================================================================
    # Try to load real CAMELS-CH; fall back to synthetic data
    # =========================================================================

    USE_SYNTHETIC = False

    try:
        # Download (or reuse existing) CAMELS-CH via the camelsch package
        camels_dir = camelsch.download_camels_ch(dest=CAMELS_DIR)

        # Explore what's available
        available_basins = camelsch.list_basins(camels_dir)
        available_vars = camelsch.list_variables(camels_dir)
        print(f"Available basins   : {len(available_basins)}")
        print(f"Available variables: {available_vars}")

        # Load attributes and time series
        attributes = camelsch.load_attributes(camels_dir)
        attributes.index.name = "basin_id"  # normalize from "gauge_id"
        timeseries = camelsch.load_timeseries(camels_dir)
        print(f"\nLoaded REAL CAMELS-CH data: {len(attributes)} basins, "
              f"{len(timeseries)} time series")
    except Exception as exc:
        print(f"Could not load real CAMELS-CH data: {exc}")
        print("Generating synthetic CAMELS-like data for tutorial purposes...")
        attributes, timeseries = _generate_synthetic_data()
        USE_SYNTHETIC = True
        print(f"Generated SYNTHETIC data: {len(attributes)} basins, "
              f"{len(timeseries)} time series")

    # Quick overview
    all_basin_ids = sorted(timeseries.keys())
    n_basins = len(all_basin_ids)

    # Pick an example basin that actually has discharge observations
    example_basin = all_basin_ids[0]
    for _bid in all_basin_ids:
        if timeseries[_bid]["discharge_spec"].notna().any():
            example_basin = _bid
            break
    print(f"\nBasin count : {n_basins}")
    print(f"Example ID  : {example_basin}")
    print(f"Time range  : {timeseries[example_basin].index.min().date()} to "
          f"{timeseries[example_basin].index.max().date()}")
    return (
        USE_SYNTHETIC,
        all_basin_ids,
        attributes,
        example_basin,
        n_basins,
        timeseries,
    )


@app.cell(hide_code=True)
def _(USE_SYNTHETIC, mo):
    _note = (
        "> **Note**: Running with **synthetic data**. Results are illustrative only. "
        "To use the real CAMELS-CH dataset, ensure you have internet access and re-run "
        "the download cell above."
        if USE_SYNTHETIC
        else "> **Note**: Running with the **real CAMELS-CH** dataset."
    )
    mo.md(_note)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. Explore Catchment Attributes

    Static catchment attributes describe the *time-invariant* properties of each basin.
    In deep learning, these serve as **static inputs** that help the model distinguish
    between basins (e.g. "this is a steep Alpine catchment" vs "this is a flat lowland basin").

    Let's look at the distributions of key attributes.
    """)
    return


@app.cell
def _(attributes, pd):
    # Show a summary of the attribute table (numeric columns only)
    print(f"Attribute table shape: {attributes.shape}")
    num_attrs = attributes.select_dtypes(include="number")
    print(f"Numeric columns: {num_attrs.shape[1]}, non-numeric: {attributes.shape[1] - num_attrs.shape[1]}\n")
    num_attrs.describe().round(2)
    return


@app.cell
def _(attributes, np, plt, sns):
    # =========================================================================
    # Histograms of key catchment attributes
    # =========================================================================

    # Select columns that exist in the data for plotting
    _plot_cols = [
        c for c in [
            "area_km2", "elev_mean", "slope_mean",
            "forest_frac", "p_mean", "t_mean", "aridity",
        ]
        if c in attributes.columns
    ]
    _n_plots = len(_plot_cols)
    _ncols = min(4, _n_plots)
    _nrows = int(np.ceil(_n_plots / _ncols))

    _fig, _axes = plt.subplots(_nrows, _ncols, figsize=(4 * _ncols, 3.5 * _nrows))
    _axes = np.atleast_1d(_axes).flatten()

    for idx, col in enumerate(_plot_cols):
        _ax = _axes[idx]
        data = attributes[col].dropna()
        sns.histplot(data, bins=30, ax=_ax, color="steelblue", edgecolor="white")
        _ax.set_title(col.replace("_", " ").title(), fontsize=11)
        _ax.set_xlabel("")
        # Add median line
        med = data.median()
        _ax.axvline(med, color="tomato", linestyle="--", linewidth=1.5,
                    label=f"median = {med:.1f}")
        _ax.legend(fontsize=8)

    # Hide unused axes
    for idx in range(_n_plots, len(_axes)):
        _axes[idx].set_visible(False)

    _fig.suptitle("Distribution of Catchment Attributes", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()

    print("These distributions give a first impression of the hydrological diversity")
    print("in the dataset. Note the wide range of elevations and catchment sizes.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Catchment Locations on a Map

    If you have **geopandas** and **contextily** installed, the cell below plots the
    catchment centroids on a basemap. If those packages are not available it will fall
    back to a simple scatter plot -- the tutorial continues either way.
    """)
    return


@app.cell
def _(attributes, plt):
    # =========================================================================
    # Map of catchment locations
    # =========================================================================

    # We need lon/lat columns. Try known names in order of preference.
    _lon_col = None
    _lat_col = None
    _known_pairs = [
        ("gauge_lon", "gauge_lat"),       # CAMELS-CH
        ("lon", "lat"),                    # synthetic / generic
        ("longitude", "latitude"),         # alternative naming
    ]
    for _lon_name, _lat_name in _known_pairs:
        if _lon_name in attributes.columns and _lat_name in attributes.columns:
            _lon_col, _lat_col = _lon_name, _lat_name
            break

    if _lon_col and _lat_col:
        _lons = attributes[_lon_col].dropna()
        _lats = attributes[_lat_col].dropna()
        _common = _lons.index.intersection(_lats.index)
        _lons = _lons.loc[_common]
        _lats = _lats.loc[_common]

        _use_basemap = False
        try:
            import geopandas as gpd
            import contextily as ctx
            from shapely.geometry import Point

            _geometry = [Point(xy) for xy in zip(_lons, _lats)]
            _gdf = gpd.GeoDataFrame(
                attributes.loc[_common],
                geometry=_geometry,
                crs="EPSG:4326",
            )
            _gdf_web = _gdf.to_crs(epsg=3857)

            _fig, _ax = plt.subplots(figsize=(14, 7))
            _gdf_web.plot(
                ax=_ax,
                column="elev_mean" if "elev_mean" in _gdf_web.columns else None,
                cmap="terrain",
                markersize=25,
                alpha=0.7,
                legend=True,
                legend_kwds={"label": "Mean elevation (m)", "shrink": 0.6},
            )
            # swisstopo national map (free WMTS, EPSG:3857 tiles)
            _swisstopo_url = (
                "https://wmts.geo.admin.ch/1.0.0/"
                "ch.swisstopo.pixelkarte-farbe/default/current/3857/{z}/{x}/{y}.jpeg"
            )
            ctx.add_basemap(_ax, source=_swisstopo_url, zoom=8)
            # Pad extent by 10% so points aren't at the edges
            _xmin, _xmax = _gdf_web.total_bounds[0], _gdf_web.total_bounds[2]
            _ymin, _ymax = _gdf_web.total_bounds[1], _gdf_web.total_bounds[3]
            _dx = (_xmax - _xmin) * 0.10
            _dy = (_ymax - _ymin) * 0.10
            _ax.set_xlim(_xmin - _dx, _xmax + _dx)
            _ax.set_ylim(_ymin - _dy, _ymax + _dy)
            _ax.set_title("CAMELS-CH Catchment Locations", fontsize=14)
            _ax.set_axis_off()
            plt.tight_layout()
            plt.show()
            _use_basemap = True
        except Exception:
            pass

        if not _use_basemap:
            # Simple scatter fallback (no geopandas / contextily)
            # Use cos(mean lat) to correct aspect ratio for longitude vs latitude
            import math
            _mean_lat = _lats.mean()
            _aspect = 1.0 / math.cos(math.radians(_mean_lat))

            _fig, _ax = plt.subplots(figsize=(14, 7))
            _sc = _ax.scatter(
                _lons, _lats,
                c=attributes.loc[_common, "elev_mean"] if "elev_mean" in attributes.columns else "steelblue",
                cmap="terrain",
                s=25,
                alpha=0.7,
            )
            if "elev_mean" in attributes.columns:
                plt.colorbar(_sc, ax=_ax, label="Mean elevation (m)", shrink=0.7)
            _ax.set_xlabel("Longitude")
            _ax.set_ylabel("Latitude")
            _ax.set_title("CAMELS-CH Catchment Locations (simple scatter)", fontsize=14)
            _ax.set_aspect(_aspect)
            plt.tight_layout()
            plt.show()
    else:
        print("No longitude/latitude columns found in attributes -- skipping map.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 5. Forcing Data and Streamflow Exploration

    Let's examine the **time series** for a few example basins. These dynamic variables
    are the inputs (forcings) and target (discharge) for our models.

    | Variable | Description | Role |
    |----------|-------------|------|
    | `precipitation` | Daily precipitation (mm/day) | Model input |
    | `temperature_mean` | Daily mean temperature (deg C) | Model input |
    | `temperature_min` | Daily minimum temperature (deg C) | Model input |
    | `temperature_max` | Daily maximum temperature (deg C) | Model input |
    | `pet` | Potential evapotranspiration (mm/day) | Model input |
    | `discharge_spec` | Specific discharge (mm/day) | **Prediction target** |

    #### What about snow?

    Snow stores winter precipitation and releases it later as melt. CAMELS-CH
    provides daily **snow water equivalent (SWE)** from 2 September 1998 for
    eligible catchments. The default model inputs omit SWE so the exercises can
    use earlier periods with complete meteorology and discharge.
    [Höge et al. (2023)](https://doi.org/10.5194/essd-15-5755-2023)

    Temperature helps distinguish conditions for snowfall and melt. Kratzert and
    colleagues showed how an LSTM cell rose in winter and declined around spring
    warming in one snow-influenced catchment. Their model used precipitation,
    temperature, radiation and humidity.
    [Kratzert et al. (2018)](https://doi.org/10.5194/hess-22-6005-2018)

    Lees and colleagues recovered information about snow depth from LSTM states
    trained on precipitation, temperature, potential evapotranspiration and
    static catchment attributes. Whether the tutorial's models encode snow
    dynamics can be tested against an independent snow record.
    [Lees et al. (2022)](https://doi.org/10.5194/hess-26-3079-2022)

    To test SWE as an input, compare models with and without it on the same
    catchments and dates, and check when SWE is available if you use it in a
    forecast. Notebook 10 explores how to encode physical constraints directly.
    """)
    return


@app.cell
def _(all_basin_ids, np, plt, timeseries):
    # =========================================================================
    # Time series plots for 3 example basins
    # =========================================================================

    _rng = np.random.RandomState(0)
    _example_ids = sorted(_rng.choice(all_basin_ids, size=min(3, len(all_basin_ids)), replace=False))

    _fig, _axes = plt.subplots(len(_example_ids), 1, figsize=(14, 4 * len(_example_ids)),
                                sharex=True)
    if len(_example_ids) == 1:
        _axes = [_axes]

    for _ax, _bid in zip(_axes, _example_ids):
        _df = timeseries[_bid]

        # Plot precipitation on inverted secondary axis
        _ax2 = _ax.twinx()
        if "precipitation" in _df.columns:
            _ax2.bar(_df.index, _df["precipitation"], color="steelblue", alpha=0.35,
                    width=1, label="Precipitation")
            _ax2.set_ylabel("Precipitation (mm/day)", color="steelblue")
            _ax2.invert_yaxis()
            _ax2.set_ylim(_ax2.get_ylim()[0], 0)

        # Plot discharge
        if "discharge_spec" in _df.columns:
            _ax.plot(_df.index, _df["discharge_spec"], color="darkorange", linewidth=0.6,
                    label="Discharge (mm/day)")
            _ax.set_ylabel("Discharge (mm/day)", color="darkorange")

        _ax.set_title(f"Basin {_bid}", fontsize=11, fontweight="bold")
        _ax.legend(loc="upper left", fontsize=8)
        _ax2.legend(loc="upper right", fontsize=8)

    _axes[-1].set_xlabel("Date")
    _fig.suptitle("Forcing & Discharge Time Series for Example Basins",
                   fontsize=14, y=1.01)
    plt.tight_layout()
    plt.show()

    print("Precipitation is shown inverted (bars, top-down) and discharge as a line.")
    print("Notice how discharge responds to precipitation events with a lag.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Seasonal Patterns

    Hydrology is inherently seasonal. Let's compute the **mean monthly discharge** across
    all basins and visualize the regime.
    """)
    return


@app.cell
def _(np, pd, plt, timeseries):
    # =========================================================================
    # Monthly regime: aggregate all basins
    # =========================================================================

    _monthly_frames = []
    for _bid, _df in timeseries.items():
        if "discharge_spec" not in _df.columns:
            continue
        monthly = _df["discharge_spec"].resample("ME").mean()
        monthly = monthly.to_frame()
        monthly["month"] = monthly.index.month
        monthly["basin_id"] = _bid
        _monthly_frames.append(monthly)

    if _monthly_frames:
        _monthly_all = pd.concat(_monthly_frames)

        _fig, _axes = plt.subplots(1, 2, figsize=(14, 5))

        # Left: boxplot by month
        _monthly_all.boxplot(column="discharge_spec", by="month", ax=_axes[0],
                             grid=False, showfliers=False, patch_artist=True,
                             boxprops=dict(facecolor="lightskyblue", alpha=0.6))
        _axes[0].set_xlabel("Month")
        _axes[0].set_ylabel("Mean Monthly Discharge (mm/day)")
        _axes[0].set_title("Seasonal Discharge Regime (all basins)", fontsize=12)
        plt.sca(_axes[0])
        plt.title("Seasonal Discharge Regime (all basins)", fontsize=12)

        # Right: mean monthly P, PET, Q across all basins
        _mean_monthly = {}
        for var in ["precipitation", "pet", "discharge_spec"]:
            vals_by_month = {m: [] for m in range(1, 13)}
            for _bid, _df in timeseries.items():
                if var not in _df.columns:
                    continue
                for m in range(1, 13):
                    vals_by_month[m].append(_df.loc[_df.index.month == m, var].mean())
            _mean_monthly[var] = [np.nanmean(vals_by_month[m]) for m in range(1, 13)]

        months = np.arange(1, 13)
        if "precipitation" in _mean_monthly:
            _axes[1].bar(months - 0.2, _mean_monthly["precipitation"], width=0.4,
                         color="steelblue", alpha=0.7, label="Precipitation")
        if "pet" in _mean_monthly:
            _axes[1].bar(months + 0.2, _mean_monthly["pet"], width=0.4,
                         color="salmon", alpha=0.7, label="PET")
        if "discharge_spec" in _mean_monthly:
            _axes[1].plot(months, _mean_monthly["discharge_spec"], "ko-",
                          linewidth=2, markersize=5, label="Discharge")
        _axes[1].set_xlabel("Month")
        _axes[1].set_ylabel("mm/day")
        _axes[1].set_title("Mean Monthly Water Balance Components", fontsize=12)
        _axes[1].set_xticks(months)
        _axes[1].legend()
        _axes[1].grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.show()

        print("The seasonal cycle is a strong signal that our models should capture.")
        print("Alpine basins typically show peak discharge in late spring / early summer")
        print("driven by snowmelt, while lowland basins peak in winter from frontal rainfall.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Correlation Between Variables

    Understanding how forcing variables relate to discharge helps us anticipate
    what our models should learn. Let's compute correlations for a sample basin.
    """)
    return


@app.cell
def _(DEFAULT_FORCING_VARS, DEFAULT_TARGET, example_basin, plt, sns, timeseries):
    # =========================================================================
    # Correlation matrix for one example basin
    # =========================================================================

    # Only correlate the forcing + target columns we actually use for modeling
    _corr_cols = [c for c in DEFAULT_FORCING_VARS + [DEFAULT_TARGET]
                  if c in timeseries[example_basin].columns]
    _df_corr = timeseries[example_basin][_corr_cols].dropna()

    _corr = _df_corr.corr()

    _fig, _ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        _corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        ax=_ax,
        square=True,
    )
    _ax.set_title(f"Variable Correlations -- Basin {example_basin}", fontsize=12)
    plt.tight_layout()
    plt.show()

    print("Key observations:")
    print("  - Precipitation and discharge are positively correlated (as expected)")
    print("  - Temperature and PET are strongly correlated")
    print("  - Temperature-discharge correlation varies with basin type")
    print("    (positive in snow-dominated basins due to melt, negative in rain-dominated)")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. Data Quality Checks

    Before training any model, we must understand the quality of our data.
    Common issues include:

    - **Missing values**: Sensor failures, data gaps
    - **Outliers**: Instrument errors, ice jams
    - **Gaps**: Entire periods with no observations

    #### A note on PET provenance

    The `pet` (potential evapotranspiration) variable in CAMELS-CH is not directly
    measured. It comes from the **PREVAH** hydrological modelling system
    (Viviroli et al., 2009), which simulates PET using the Penman-Monteith equation
    driven by MeteoSwiss gridded climate data. This means PET is itself a model
    output, not an independent observation.

    Why does this matter?

    - PET inherits any biases from the PREVAH parameterisation and input grids.
    - In a strict sense, using model-derived PET to train another model is a form
      of "information leakage" -- though this is standard practice in large-sample
      hydrology studies (Addor et al., 2017).
    - If you apply the models from this tutorial to a different region, you will
      need a comparable PET product. Common alternatives include Hargreaves (needs
      only temperature) or ERA5 reanalysis PET.

    Ignoring these can silently degrade model performance.
    """)
    return


@app.cell
def _(DEFAULT_TARGET, np, pd, plt, timeseries):
    # =========================================================================
    # Missing data analysis across all basins
    # =========================================================================

    _missing_stats = []
    for _bid, _df in timeseries.items():
        total = len(_df)
        if DEFAULT_TARGET in _df.columns:
            n_miss = _df[DEFAULT_TARGET].isna().sum()
            frac_miss = n_miss / total * 100
            # Longest gap
            is_missing = _df[DEFAULT_TARGET].isna()
            if is_missing.any():
                _groups = (is_missing != is_missing.shift()).cumsum()
                _gap_lengths = is_missing.groupby(_groups).sum()
                longest_gap = _gap_lengths.max()
            else:
                longest_gap = 0
        else:
            n_miss = total
            frac_miss = 100.0
            longest_gap = total

        _missing_stats.append({
            "basin_id": _bid,
            "n_days": total,
            "n_missing": n_miss,
            "pct_missing": frac_miss,
            "longest_gap_days": longest_gap,
        })

    missing_df = pd.DataFrame(_missing_stats).set_index("basin_id")

    # Plot
    _fig, _axes = plt.subplots(1, 3, figsize=(15, 4))

    _axes[0].hist(missing_df["pct_missing"], bins=30, color="tomato", edgecolor="white")
    _axes[0].set_xlabel("% Missing Discharge")
    _axes[0].set_ylabel("Number of Basins")
    _axes[0].set_title("Missing Data Distribution")
    _axes[0].axvline(5, color="black", linestyle="--", label="5% threshold")
    _axes[0].legend()

    _axes[1].hist(missing_df["longest_gap_days"], bins=30, color="goldenrod", edgecolor="white")
    _axes[1].set_xlabel("Longest Continuous Gap (days)")
    _axes[1].set_ylabel("Number of Basins")
    _axes[1].set_title("Longest Data Gap")

    # Completeness over time for a subset
    _sample = sorted(timeseries.keys())[:50]
    _yearly_complete = []
    for _bid in _sample:
        _df = timeseries[_bid]
        if DEFAULT_TARGET not in _df.columns:
            continue
        yearly = _df[DEFAULT_TARGET].notna().resample("YE").mean() * 100
        for _year, _val in yearly.items():
            _yearly_complete.append({"year": _year.year, "basin_id": _bid, "completeness": _val})

    if _yearly_complete:
        _yc_df = pd.DataFrame(_yearly_complete)
        _yc_pivot = _yc_df.pivot(index="basin_id", columns="year", values="completeness")
        _yc_mean = _yc_pivot.mean()
        _axes[2].plot(_yc_mean.index, _yc_mean.values, "b-", linewidth=2)
        _axes[2].fill_between(_yc_mean.index, _yc_mean.values, alpha=0.2)
        _axes[2].set_xlabel("Year")
        _axes[2].set_ylabel("Mean Completeness (%)")
        _axes[2].set_title("Data Completeness Over Time")
        _axes[2].set_ylim(0, 105)

    plt.tight_layout()
    plt.show()

    # Summary statistics
    print(f"Total basins: {len(missing_df)}")
    print(f"Basins with < 5% missing : {(missing_df['pct_missing'] < 5).sum()}")
    print(f"Basins with < 10% missing: {(missing_df['pct_missing'] < 10).sum()}")
    print(f"Median missing: {missing_df['pct_missing'].median():.1f}%")
    print(f"Max missing   : {missing_df['pct_missing'].max():.1f}%")
    return (missing_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Outlier Detection

    For discharge, extreme values are common (floods!), so we need to be careful
    not to remove real events. A simple approach: flag values exceeding a multiple
    of the interquartile range (IQR) as *potential* outliers for manual review.
    """)
    return


@app.cell
def _(DEFAULT_TARGET, np, plt, timeseries):
    # =========================================================================
    # Simple outlier screening based on IQR
    # =========================================================================

    _iqr_mult = 5.0  # Flag values > Q3 + 5*IQR (generous for discharge)

    _outlier_counts = {}
    _all_q_values = []

    for _bid, _df in timeseries.items():
        if DEFAULT_TARGET not in _df.columns:
            continue
        q = _df[DEFAULT_TARGET].dropna()
        if len(q) == 0:
            continue

        q1 = q.quantile(0.25)
        q3 = q.quantile(0.75)
        iqr = q3 - q1
        upper = q3 + _iqr_mult * iqr

        n_outliers = (q > upper).sum()
        _outlier_counts[_bid] = n_outliers
        _all_q_values.extend(q.values.tolist())

    _all_q = np.array(_all_q_values)
    _all_q = _all_q[np.isfinite(_all_q)]

    _fig, _axes = plt.subplots(1, 2, figsize=(13, 4))

    # Left: overall discharge distribution (log scale)
    _axes[0].hist(_all_q[_all_q > 0], bins=100, color="darkorange", edgecolor="white",
                  log=True)
    _axes[0].set_xlabel("Discharge (mm/day)")
    _axes[0].set_ylabel("Count (log scale)")
    _axes[0].set_title("Distribution of All Discharge Values")

    # Right: outlier counts per basin
    _oc = np.array(list(_outlier_counts.values()))
    _axes[1].hist(_oc, bins=30, color="crimson", edgecolor="white")
    _axes[1].set_xlabel(f"Flagged values (> Q3 + {_iqr_mult}*IQR)")
    _axes[1].set_ylabel("Number of Basins")
    _axes[1].set_title("Potential Outliers per Basin")

    plt.tight_layout()
    plt.show()

    print(f"Using IQR multiplier = {_iqr_mult} (generous, to avoid removing real floods)")
    print(f"Total values flagged across all basins: {sum(_outlier_counts.values())}")
    print(f"Basins with zero flagged values: {sum(1 for v in _outlier_counts.values() if v == 0)}")
    print("\nFor this tutorial, we keep all values. In practice, investigate flagged events")
    print("against station metadata to distinguish real extremes from sensor errors.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. Train / Validation / Test Splitting

    This is one of the **most important steps** in any machine learning project, and
    one where hydrologists need to be especially careful.

    ### Why Random Splits Fail for Time Series

    In a typical ML workflow, you might shuffle your data and randomly assign 80% to
    training and 20% to testing. **This is wrong for time series** because of
    **temporal autocorrelation**: today's discharge is highly correlated with yesterday's.

    ```
    Random split (WRONG for time series):

    Train: --|--|-|---|--|---|-|--|---|---|-|--
    Test:  -|--|-|--|---|-|--|---|-|---|--|----

    The model "sees" data from both sides of each test point!
    This causes data leakage and inflated performance metrics.
    ```

    ### Temporal Split (Correct)

    Split by **time**: train on the past, validate on the middle, test on the future.

    ```
    Temporal split (CORRECT):

    |========= TRAIN =========|=== VAL ===|==== TEST ====|
    1981                      2006        2011           2020
    ```

    This mirrors real-world forecasting: you only have past data when making predictions.

    ### Spatial Split (Also Important)

    For regional models trained on multiple basins, we can also test generalization to
    **unseen basins** by holding out entire catchments:

    ```
    Spatial split (leave-basin-out):

    Train basins: [B001, B002, B003, ..., B264]   (70%)
    Val basins:   [B265, B266, ..., B297]          (10%)
    Test basins:  [B298, B299, ..., B331]          (20%)
    ```

    This tests the model's ability to predict in ungauged catchments.
    """)
    return


@app.cell
def _(
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    example_basin,
    pd,
    plt,
    temporal_split,
    timeseries,
):
    # =========================================================================
    # Demonstrate temporal split on one basin
    # =========================================================================

    _df_example = timeseries[example_basin].copy()

    _splits = temporal_split(
        _df_example,
        train_end=DEFAULT_TRAIN_END,
        val_end=DEFAULT_VAL_END,
    )

    print(f"Basin: {example_basin}")
    print(f"Train : {len(_splits['train']):>6d} days  "
          f"({_splits['train'].index.min().date()} to {_splits['train'].index.max().date()})")
    print(f"Val   : {len(_splits['val']):>6d} days  "
          f"({_splits['val'].index.min().date()} to {_splits['val'].index.max().date()})")
    print(f"Test  : {len(_splits['test']):>6d} days  "
          f"({_splits['test'].index.min().date()} to {_splits['test'].index.max().date()})")

    # Visualize the split
    _fig, _ax = plt.subplots(figsize=(14, 4))

    _colors = {"train": "steelblue", "val": "seagreen", "test": "tomato"}
    for split_name, split_df in _splits.items():
        if "discharge_spec" in split_df.columns:
            _ax.plot(split_df.index, split_df["discharge_spec"],
                     color=_colors[split_name], linewidth=0.5,
                     label=f"{split_name} ({len(split_df)} days)")

    _ax.axvline(pd.Timestamp(DEFAULT_TRAIN_END), color="black", linestyle="--",
                linewidth=1.5, alpha=0.7)
    _ax.axvline(pd.Timestamp(DEFAULT_VAL_END), color="black", linestyle="--",
                linewidth=1.5, alpha=0.7)
    _ax.set_xlabel("Date")
    _ax.set_ylabel("Discharge (mm/day)")
    _ax.set_title(f"Temporal Split -- Basin {example_basin}", fontsize=12)
    _ax.legend(fontsize=9)
    plt.tight_layout()
    plt.show()

    print(f"\nSplit boundaries: train_end={DEFAULT_TRAIN_END}, val_end={DEFAULT_VAL_END}")
    print("Everything before train_end is used for training (fitting model parameters).")
    print("Validation period is used for hyperparameter tuning and early stopping.")
    print("Test period is held out until final evaluation -- never used during training.")
    return


@app.cell
def _(all_basin_ids, n_basins, spatial_split):
    # =========================================================================
    # Demonstrate spatial split
    # =========================================================================

    _spatial_splits = spatial_split(
        all_basin_ids,
        test_fraction=0.2,
        val_fraction=0.1,
        seed=42,
    )

    print("Spatial split (leave-basin-out):")
    print(f"  Train basins: {len(_spatial_splits['train'])} "
          f"({len(_spatial_splits['train'])/n_basins*100:.0f}%)")
    print(f"  Val basins  : {len(_spatial_splits['val'])} "
          f"({len(_spatial_splits['val'])/n_basins*100:.0f}%)")
    print(f"  Test basins : {len(_spatial_splits['test'])} "
          f"({len(_spatial_splits['test'])/n_basins*100:.0f}%)")
    print(f"\n  Example train basins: {_spatial_splits['train'][:5]}")
    print(f"  Example test basins : {_spatial_splits['test'][:5]}")
    print("\nSpatial splits test generalization to UNSEEN catchments.")
    print("This is critical for assessing prediction in ungauged basins (PUB).")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 8. Normalization Strategies

    Neural networks train more efficiently when input features have similar scales.
    Without normalization, a variable measured in mm/day (0-100) would dominate one
    measured in degrees C (-10 to 30) simply due to magnitude differences.

    ### Common Approaches

    | Method | Formula | When to use |
    |--------|---------|-------------|
    | **Z-score** | $(x - \mu) / \sigma$ | General purpose; preserves shape |
    | **Min-max** | $(x - x_{\min}) / (x_{\max} - x_{\min})$ | When you need bounded [0,1] output |
    | **Log + z-score** | $(\log(1+x) - \mu_{\log}) / \sigma_{\log}$ | Right-skewed variables like discharge |

    ### Why Log-Transform Discharge?

    Discharge is heavily right-skewed: most days have low flow, with rare but very
    large flood peaks. A raw z-score would be dominated by these extremes. The
    log-transform compresses the range and makes the distribution more symmetric,
    helping the model learn patterns across the entire flow range (low, medium, high).

    ### Important: Fit on Training Data Only!

    Normalization statistics (mean, std) must be computed from the **training set only**.
    Using the full dataset would leak information from the validation/test periods.
    """)
    return


@app.cell
def _(DEFAULT_FORCING_VARS, DEFAULT_TARGET, Normalizer, example_basin, np, plt, timeseries):
    # =========================================================================
    # Demonstrate normalization with the Normalizer class
    # =========================================================================

    _df = timeseries[example_basin].dropna().copy()

    # --- Z-score normalization for forcing variables ---
    _forcing_cols = [c for c in DEFAULT_FORCING_VARS if c in _df.columns]
    _forcing_data = _df[_forcing_cols].values

    forcing_normalizer = Normalizer(method="zscore")
    _forcing_normalized = forcing_normalizer.fit_transform(_forcing_data)

    # --- Log + z-score for discharge ---
    _target_data = _df[[DEFAULT_TARGET]].values

    target_normalizer = Normalizer(method="log_zscore")
    _target_normalized = target_normalizer.fit_transform(_target_data)

    # --- Visualization ---
    _fig, _axes = plt.subplots(2, 2, figsize=(14, 8))

    # Top-left: Raw discharge distribution
    _raw_q = _df[DEFAULT_TARGET].values
    _axes[0, 0].hist(_raw_q[_raw_q > 0], bins=80, color="darkorange", edgecolor="white")
    _axes[0, 0].set_title("Raw Discharge Distribution", fontsize=11)
    _axes[0, 0].set_xlabel("Discharge (mm/day)")
    _axes[0, 0].set_ylabel("Count")

    # Top-right: Log-transformed discharge
    _axes[0, 1].hist(_target_normalized.flatten(), bins=80, color="seagreen", edgecolor="white")
    _axes[0, 1].set_title("After log + z-score Normalization", fontsize=11)
    _axes[0, 1].set_xlabel("Normalized discharge")
    _axes[0, 1].set_ylabel("Count")

    # Bottom-left: Raw forcing distributions (boxplot)
    _axes[1, 0].boxplot(
        [_df[c].dropna().values for c in _forcing_cols],
        labels=[c.replace("temperature_", "T_") for c in _forcing_cols],
        patch_artist=True,
        boxprops=dict(facecolor="lightskyblue", alpha=0.6),
    )
    _axes[1, 0].set_title("Raw Forcing Variables", fontsize=11)
    _axes[1, 0].set_ylabel("Value (mixed units)")
    _axes[1, 0].tick_params(axis="x", rotation=30)

    # Bottom-right: Normalized forcing distributions
    _axes[1, 1].boxplot(
        [_forcing_normalized[:, i] for i in range(len(_forcing_cols))],
        labels=[c.replace("temperature_", "T_") for c in _forcing_cols],
        patch_artist=True,
        boxprops=dict(facecolor="lightsalmon", alpha=0.6),
    )
    _axes[1, 1].set_title("After z-score Normalization", fontsize=11)
    _axes[1, 1].set_ylabel("Normalized value")
    _axes[1, 1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.show()

    # Demonstrate inverse transform (round-trip check)
    _q_reconstructed = target_normalizer.inverse_transform(_target_normalized)
    _reconstruction_error = np.max(np.abs(_q_reconstructed.flatten() - _target_data.flatten()))
    print(f"Normalizer round-trip max error: {_reconstruction_error:.2e}")
    print("(Should be near machine precision -- confirms the transform is invertible)")
    print(f"\nForcing normalizer stats: mean = {forcing_normalizer.mean_}")
    print(f"                         std  = {forcing_normalizer.std_}")
    return (forcing_normalizer, target_normalizer)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 9. Select Basins and Save Processed Data

    For the remainder of the tutorial, we will work with a curated subset of basins
    that have **good data coverage**. This avoids complications from excessive missing
    data while keeping a diverse set of catchments.

    **Selection criteria:**
    - Less than 10% missing discharge data
    - At least 25 years of record
    - All required forcing variables present
    - **Near-natural flow regime**: no reservoirs, no hydropower installations, and
      less than 10% urban land cover. This is important because deep learning models
      trained on natural rainfall-runoff processes will struggle with basins whose
      hydrology is dominated by reservoir operations or diversions.

    We then save:
    1. The selected basin IDs
    2. Catchment attributes for selected basins
    3. Pre-computed normalization statistics (fit on training period only)
    4. The temporal and spatial split definitions

    This processed data will be loaded directly in the modeling notebooks (NB04+).
    """)
    return


@app.cell
def _(PROCESSED_ROOT, USE_SYNTHETIC):
    PROCESSED_DIR = PROCESSED_ROOT / "synthetic" if USE_SYNTHETIC else PROCESSED_ROOT
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Saving this data preparation run to {PROCESSED_DIR}")
    return (PROCESSED_DIR,)


@app.cell
def _(
    DEFAULT_FORCING_VARS,
    DEFAULT_TARGET,
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    Normalizer,
    PROCESSED_DIR,
    USE_SYNTHETIC,
    all_basin_ids,
    attributes,
    missing_df,
    np,
    pd,
    spatial_split,
    temporal_split,
    timeseries,
):
    # =========================================================================
    # Basin selection
    # =========================================================================

    # Criteria
    MAX_MISSING_PCT = 10.0
    MIN_RECORD_YEARS = 25  # be slightly lenient for synthetic data
    MAX_URBAN_PCT = 10.0

    _good_basins = missing_df[
        (missing_df["pct_missing"] < MAX_MISSING_PCT)
        & (missing_df["n_days"] >= MIN_RECORD_YEARS * 365)
    ].index.tolist()

    # Further filter: forcing variables present + near-natural flow regime
    _selected_basins = []
    _n_rejected_human = 0
    for _bid in _good_basins:
        if _bid not in timeseries:
            continue
        _df = timeseries[_bid]
        has_target = DEFAULT_TARGET in _df.columns
        has_forcings = all(v in _df.columns for v in DEFAULT_FORCING_VARS)
        if not (has_target and has_forcings):
            continue

        # Near-natural check: no reservoirs, no hydropower, low urbanization
        if _bid in attributes.index:
            _attrs = attributes.loc[_bid]
            _has_reservoir = _attrs.get("num_reservoir", 0) > 0
            _has_hydropower = _attrs.get("hp_count", 0) > 0
            _too_urban = _attrs.get("urban_perc", 0) >= MAX_URBAN_PCT
            if _has_reservoir or _has_hydropower or _too_urban:
                _n_rejected_human += 1
                continue

        _selected_basins.append(_bid)

    # Cap at ~100 basins if we have many more (keeps tutorial fast)
    if len(_selected_basins) > 100:
        _rng = np.random.RandomState(42)
        _selected_basins = sorted(_rng.choice(_selected_basins, 100, replace=False))

    selected_basins = sorted(_selected_basins)
    n_selected = len(selected_basins)
    print(f"Selected {n_selected} basins out of {len(all_basin_ids)} total")
    print(f"  Max missing < {MAX_MISSING_PCT}%, min record >= {MIN_RECORD_YEARS} years")
    print(f"  Near-natural only (no reservoirs, no HP, urban < {MAX_URBAN_PCT}%)")
    print(f"  Rejected {_n_rejected_human} basins due to human impacts")
    print(f"  Example IDs: {selected_basins[:5]}")

    # =========================================================================
    # Compute normalization statistics on TRAINING data only
    # =========================================================================

    _forcing_cols = DEFAULT_FORCING_VARS
    _all_train_forcings = []
    _all_train_targets = []

    for _bid in selected_basins:
        _df = timeseries[_bid]
        _splits_i = temporal_split(_df, train_end=DEFAULT_TRAIN_END, val_end=DEFAULT_VAL_END)
        _train_df = _splits_i["train"].dropna(subset=[DEFAULT_TARGET])
        _all_train_forcings.append(_train_df[_forcing_cols].values)
        _all_train_targets.append(_train_df[[DEFAULT_TARGET]].values)

    _combined_forcings = np.concatenate(_all_train_forcings, axis=0)
    _combined_targets = np.concatenate(_all_train_targets, axis=0)

    # Fit normalizers on training data
    final_forcing_normalizer = Normalizer(method="zscore")
    final_forcing_normalizer.fit(_combined_forcings)

    final_target_normalizer = Normalizer(method="log_zscore")
    final_target_normalizer.fit(_combined_targets)

    print(f"\nNormalization statistics (from training data of {n_selected} basins):")
    print(f"  Forcing means: {dict(zip(_forcing_cols, final_forcing_normalizer.mean_.round(3)))}")
    print(f"  Forcing stds : {dict(zip(_forcing_cols, final_forcing_normalizer.std_.round(3)))}")
    print(f"  Target (log-zscore) mean: {final_target_normalizer.mean_[0]:.4f}")
    print(f"  Target (log-zscore) std : {final_target_normalizer.std_[0]:.4f}")

    # =========================================================================
    # Spatial split on selected basins
    # =========================================================================

    final_spatial_splits = spatial_split(
        selected_basins,
        test_fraction=0.2,
        val_fraction=0.1,
        seed=42,
    )

    print(f"\nSpatial split:")
    print(f"  Train: {len(final_spatial_splits['train'])} basins")
    print(f"  Val  : {len(final_spatial_splits['val'])} basins")
    print(f"  Test : {len(final_spatial_splits['test'])} basins")

    # =========================================================================
    # Save everything to data/processed/
    # =========================================================================

    # 1. Selected basin IDs
    pd.Series(selected_basins, name="basin_id").to_csv(
        PROCESSED_DIR / "selected_basins.csv", index=False
    )

    # 2. Attributes for selected basins
    _sel_attrs = attributes.loc[attributes.index.isin(selected_basins)]
    _sel_attrs.to_csv(PROCESSED_DIR / "catchment_attributes.csv")

    # 3. Normalization statistics
    np.savez(
        PROCESSED_DIR / "normalization_stats.npz",
        forcing_mean=final_forcing_normalizer.mean_,
        forcing_std=final_forcing_normalizer.std_,
        target_mean=final_target_normalizer.mean_,
        target_std=final_target_normalizer.std_,
        forcing_vars=np.array(_forcing_cols),
        target_var=np.array([DEFAULT_TARGET]),
        forcing_method="zscore",
        target_method="log_zscore",
    )

    # 4. Split definitions
    _split_info = {
        "train_end": DEFAULT_TRAIN_END,
        "val_end": DEFAULT_VAL_END,
        "spatial_train": final_spatial_splits["train"],
        "spatial_val": final_spatial_splits["val"],
        "spatial_test": final_spatial_splits["test"],
    }
    pd.to_pickle(_split_info, PROCESSED_DIR / "split_definitions.pkl")

    # 5. Save time series for selected basins as parquet files (fast I/O)
    _ts_dir = PROCESSED_DIR / "timeseries"
    _ts_dir.mkdir(exist_ok=True)
    for _bid in selected_basins:
        _series = timeseries[_bid].copy(deep=False)
        _series.attrs["dataset"] = "NB03 synthetic" if USE_SYNTHETIC else "CAMELS-CH v0.9"
        _series.to_parquet(_ts_dir / f"{_bid}.parquet")

    print(f"\nAll processed data saved to: {PROCESSED_DIR}")
    print(f"  selected_basins.csv          ({n_selected} basin IDs)")
    print(f"  catchment_attributes.csv     ({_sel_attrs.shape[0]} x {_sel_attrs.shape[1]})")
    print(f"  normalization_stats.npz      (forcing + target stats)")
    print(f"  split_definitions.pkl        (temporal + spatial)")
    print(f"  timeseries/                  ({n_selected} parquet files)")
    return (
        final_forcing_normalizer,
        final_spatial_splits,
        final_target_normalizer,
        n_selected,
        selected_basins,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Verify the Saved Data

    Let's do a quick sanity check by reloading and inspecting the processed files.
    """)
    return


@app.cell
def _(PROCESSED_DIR, np, pd):
    # =========================================================================
    # Reload and verify
    # =========================================================================

    _basins_reloaded = pd.read_csv(PROCESSED_DIR / "selected_basins.csv")
    _attrs_reloaded = pd.read_csv(PROCESSED_DIR / "catchment_attributes.csv", index_col=0)
    _norm_reloaded = np.load(PROCESSED_DIR / "normalization_stats.npz", allow_pickle=True)
    _splits_reloaded = pd.read_pickle(PROCESSED_DIR / "split_definitions.pkl")

    _ts_files = sorted((PROCESSED_DIR / "timeseries").glob("*.parquet"))
    _sample_ts = pd.read_parquet(_ts_files[0])

    print("Verification of saved data:")
    print(f"  Basins loaded    : {len(_basins_reloaded)}")
    print(f"  Attributes shape : {_attrs_reloaded.shape}")
    print(f"  Norm forcing vars: {list(_norm_reloaded['forcing_vars'])}")
    print(f"  Train end        : {_splits_reloaded['train_end']}")
    print(f"  Val end          : {_splits_reloaded['val_end']}")
    print(f"  Spatial train    : {len(_splits_reloaded['spatial_train'])} basins")
    print(f"  TS files         : {len(_ts_files)}")
    print(f"  Sample TS shape  : {_sample_ts.shape}")
    print(f"  Sample TS cols   : {list(_sample_ts.columns)}")
    print(f"\nAll data verified successfully.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 10. Summary of Processed Dataset

    Let's create a final overview of what we have prepared.
    """)
    return


@app.cell
def _(
    DEFAULT_FORCING_VARS,
    DEFAULT_TARGET,
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    USE_SYNTHETIC,
    attributes,
    final_spatial_splits,
    n_selected,
    np,
    plt,
    selected_basins,
    timeseries,
):
    # =========================================================================
    # Summary visualization
    # =========================================================================

    _fig, _axes = plt.subplots(1, 3, figsize=(16, 5))

    # Left: Selected vs. rejected basins (by attribute if available)
    if "elev_mean" in attributes.columns and "area_km2" in attributes.columns:
        _sel_mask = attributes.index.isin(selected_basins)
        _axes[0].scatter(
            attributes.loc[~_sel_mask, "area_km2"],
            attributes.loc[~_sel_mask, "elev_mean"],
            c="lightgray", s=15, alpha=0.6, label="Excluded",
        )
        _axes[0].scatter(
            attributes.loc[_sel_mask, "area_km2"],
            attributes.loc[_sel_mask, "elev_mean"],
            c="steelblue", s=15, alpha=0.7, label="Selected",
        )
        _axes[0].set_xlabel("Catchment Area (km2)")
        _axes[0].set_ylabel("Mean Elevation (m)")
        _axes[0].set_xscale("log")
        _axes[0].set_title(f"Selected Basins ({n_selected})")
        _axes[0].legend(fontsize=9)
    else:
        _axes[0].text(0.5, 0.5, f"{n_selected} basins\nselected",
                       ha="center", va="center", fontsize=16,
                       transform=_axes[0].transAxes)
        _axes[0].set_title("Basin Selection")

    # Middle: temporal split bar chart
    _split_sizes = {
        "Train\n(..2005)": 0,
        "Val\n(2006-2010)": 0,
        "Test\n(2011..)": 0,
    }
    _sample_bid = selected_basins[0]
    _sample_df = timeseries[_sample_bid]
    from src.data_loader import temporal_split as _ts
    _sample_splits = _ts(_sample_df, train_end=DEFAULT_TRAIN_END, val_end=DEFAULT_VAL_END)
    _split_sizes["Train\n(..2005)"] = len(_sample_splits["train"])
    _split_sizes["Val\n(2006-2010)"] = len(_sample_splits["val"])
    _split_sizes["Test\n(2011..)"] = len(_sample_splits["test"])

    _bars = _axes[1].bar(
        _split_sizes.keys(),
        _split_sizes.values(),
        color=["steelblue", "seagreen", "tomato"],
        edgecolor="white",
    )
    for _bar, _val in zip(_bars, _split_sizes.values()):
        _axes[1].text(_bar.get_x() + _bar.get_width() / 2, _bar.get_height() + 50,
                       f"{_val} days", ha="center", fontsize=9)
    _axes[1].set_ylabel("Number of Days")
    _axes[1].set_title("Temporal Split Sizes (per basin)")

    # Right: spatial split pie chart
    _sp_sizes = [
        len(final_spatial_splits["train"]),
        len(final_spatial_splits["val"]),
        len(final_spatial_splits["test"]),
    ]
    _sp_labels = [f"Train ({_sp_sizes[0]})", f"Val ({_sp_sizes[1]})", f"Test ({_sp_sizes[2]})"]
    _axes[2].pie(
        _sp_sizes,
        labels=_sp_labels,
        colors=["steelblue", "seagreen", "tomato"],
        autopct="%1.0f%%",
        startangle=90,
    )
    _axes[2].set_title("Spatial Split (basin count)")

    _fig.suptitle("Processed Dataset Overview", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()

    # Print final summary
    _data_tag = "SYNTHETIC" if USE_SYNTHETIC else "REAL CAMELS-CH"
    print(f"{'='*60}")
    print(f"  PROCESSED DATASET SUMMARY ({_data_tag})")
    print(f"{'='*60}")
    print(f"  Basins selected     : {n_selected}")
    print(f"  Forcing variables   : {DEFAULT_FORCING_VARS}")
    print(f"  Target variable     : {DEFAULT_TARGET}")
    print(f"  Temporal split      : train ..{DEFAULT_TRAIN_END} | "
          f"val ..{DEFAULT_VAL_END} | test ..")
    print(f"  Spatial split       : {_sp_sizes[0]} train / "
          f"{_sp_sizes[1]} val / {_sp_sizes[2]} test basins")
    print(f"  Forcing normalization: z-score")
    print(f"  Target normalization : log + z-score")
    print(f"{'='*60}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 11. What's Next?

    We now have a **clean, well-structured dataset** ready for modeling. In the next
    notebooks we will put it to use:

    **Notebook 04: Conceptual Model Baseline** -- Before we touch data-driven
    approaches, we will calibrate HBV-Light as the hydrological baseline. Then in
    **Notebook 05: XGBoost Baseline** we will train a gradient-boosted tree model as
    a strong machine learning baseline. Together these give us the performance floor:
    any deep learning model worth its complexity should at least match them.

    The data pipeline we built here -- temporal splits, normalization statistics fit on
    training data, spatial splits for generalization testing -- will be reused in every
    subsequent notebook. Getting this foundation right means we can trust our model
    comparisons later.

    ---

    ## Key Takeaways

    1. **CAMELS datasets** provide standardized data for large-sample hydrology and DL research
    2. **Data quality** must be assessed before modeling -- missing values and outliers matter
    3. **Temporal splits** are essential for time series: never use random train/test splits
    4. **Spatial splits** test generalization to ungauged basins (prediction in ungauged basins, PUB)
    5. **Normalization** (z-score for forcings, log+z-score for discharge) improves training
    6. **Fit statistics on training data only** to avoid data leakage

    ---

    ## References

    - Addor, N., et al. (2017). The CAMELS data set. *Hydrology and Earth System Sciences*, 21(10).
    - Hoege, M., et al. (2023). CAMELS-CH: hydro-meteorological time series and landscape attributes
      for 331 catchments in hydrologic Switzerland. [CAMELS-CH data paper](https://doi.org/10.5194/essd-15-5755-2023) · [Dataset v0.9](https://doi.org/10.5281/zenodo.15025258)
    - Kratzert, F., et al. (2019). Toward improved predictions in ungauged basins. *WRR*, 55(12).
    - Gupta, H. V., et al. (2009). Decomposition of the mean squared error and NSE performance
      criteria. *Journal of Hydrology*, 377(1-2), 80-91.
    """)
    return


if __name__ == "__main__":
    app.run()
