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
    # Notebook 04: Conceptual Model Baseline (HBV-Light)

    Before we explore any data-driven approach -- whether tree-based (XGBoost) or deep
    learning (LSTM, Transformer) -- we need a **proper hydrological baseline**. In the
    hydrology literature, the standard benchmark is a **calibrated conceptual
    rainfall-runoff model** such as HBV, GR4J, or SAC-SMA.

    This is the fundamental question we're building towards:

    > **Can deep learning outperform traditional hydrological models?**

    This is the question Kratzert et al. (2019) asked when they compared an LSTM against
    the Sacramento Soil Moisture Accounting Model (SAC-SMA) on 531 US catchments. To
    answer it meaningfully, we first need to see how well a traditional model performs on
    our Swiss catchments.

    ## Why Not Just Use XGBoost as the Baseline?

    XGBoost (Notebook 05) is a **machine learning** baseline -- it tells us whether
    deep learning adds value over generic pattern recognition. But a calibrated HBV model
    is a **hydrological** baseline -- it encodes decades of process understanding about
    snow, soil moisture, and groundwater dynamics. These are fundamentally different
    comparisons:

    | Comparison | Question |
    |-----------|---------|
    | DL vs. HBV | Does DL outperform **hydrological knowledge**? |
    | DL vs. XGBoost | Does DL outperform **generic pattern recognition**? |

    Both are important. We start with HBV because it is the more meaningful scientific
    comparison.

    ## What is HBV?

    **HBV** (Hydrologiska Byrans Vattenbalansmodell) was developed at the Swedish
    Meteorological and Hydrological Institute in the 1970s. HBV-Light is a simplified,
    lumped version with **14 parameters** organized into four routines:

    ```
    Precipitation (P) + Temperature (T)
            |
            v
    [Snow Routine] -----> Snow melt (degree-day method)
            |               5 parameters: TT, CFMAX, SFCF, CWH, CFR
            v
    [Soil Routine] -----> Actual ET, recharge to groundwater
            |               3 parameters: FC, LP, BETA
            v
    [Response Routine] -> Surface, inter-, and baseflow
            |               5 parameters: K0, K1, K2, PERC, UZL
            v
    [Routing] ----------> Triangular unit hydrograph
                            1 parameter: MAXBAS
    ```

    These 14 parameters have **physical interpretations** -- you can inspect them and
    ask "does this make sense for this catchment?" This is a major advantage of conceptual
    models over black-box approaches.

    ## Learning Objectives

    After completing this notebook, you will:

    1. **Calibrate HBV-Light** on Swiss catchments using `pydrology`
    2. **Evaluate** a conceptual model with standard hydrological metrics
    3. **Inspect internal states** (snow, soil moisture, reservoirs) -- something
       impossible with pure ML models
    4. **Understand per-basin calibration** and parameter variability
    5. **Have a baseline** to compare all subsequent models against

    ## Prerequisites

    - Notebook 02 (concepts of regression and neural networks)
    - Notebook 03 (data preparation) -- but we provide a **synthetic data fallback**
      so you can run this notebook even without the CAMELS-CH data
    """)
    return


@app.cell
def _():
    # =========================================================================
    # Setup: Imports and path configuration
    # =========================================================================
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Add project root to Python path so we can import from src/
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))

    from src import data_loader, metrics

    # Set plotting defaults for consistency
    plt.rcParams["figure.figsize"] = (12, 5)
    plt.rcParams["figure.dpi"] = 100
    sns.set_style("whitegrid")

    # Reproducibility
    RANDOM_SEED = 42
    np.random.seed(RANDOM_SEED)

    # Try to import pydrology
    HAS_PYDROLOGY = False
    try:
        from pydrology import (
            ForcingData,
            ObservedData,
            Resolution,
            get_model,
            calibrate,
        )
        HAS_PYDROLOGY = True
        print("pydrology imported successfully.")
    except ImportError:
        print("pydrology not installed. Install with:")
        print("  uv add 'pydrology @ git+https://github.com/CooperBigFoot/pydrology.git'")
        print("Falling back to synthetic demonstrations.")

    print(f"Project root: {project_root}")
    return (
        ForcingData,
        HAS_PYDROLOGY,
        ObservedData,
        RANDOM_SEED,
        Resolution,
        calibrate,
        data_loader,
        get_model,
        metrics,
        np,
        pd,
        plt,
        project_root,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. HBV-Light Parameter Overview

    The 14 parameters of HBV-Light, grouped by routine:

    | Routine | Parameter | Description | Unit | Typical Range |
    |---------|-----------|-------------|------|--------------|
    | **Snow** | `TT` | Rain/snow threshold temperature | C | [-2.5, 2.5] |
    | | `CFMAX` | Degree-day snowmelt factor | mm/C/d | [0.5, 10.0] |
    | | `SFCF` | Snowfall correction factor | - | [0.4, 1.4] |
    | | `CWH` | Water holding capacity of snowpack | - | [0.0, 0.2] |
    | | `CFR` | Refreezing coefficient | - | [0.0, 0.2] |
    | **Soil** | `FC` | Maximum soil moisture (field capacity) | mm | [50, 700] |
    | | `LP` | ET reduction threshold (fraction of FC) | - | [0.3, 1.0] |
    | | `BETA` | Shape coefficient for recharge | - | [1.0, 6.0] |
    | **Response** | `K0` | Surface flow recession coefficient | 1/d | [0.05, 0.99] |
    | | `K1` | Interflow recession coefficient | 1/d | [0.01, 0.5] |
    | | `K2` | Baseflow recession coefficient | 1/d | [0.001, 0.2] |
    | | `PERC` | Maximum percolation rate | mm/d | [0.0, 6.0] |
    | | `UZL` | Upper zone threshold for surface flow | mm | [0.0, 100.0] |
    | **Routing** | `MAXBAS` | Triangular unit hydrograph length | d | [1.0, 7.0] |

    **Key insight**: You already understand this model -- what's new here is using it as
    a benchmark. Later, in Notebook 12 (Differentiable Models), we will implement HBV
    *in PyTorch* and calibrate it with gradient descent instead of evolutionary algorithms.
    That creates a powerful pedagogical arc: **traditional calibration (this notebook) ->
    differentiable calibration (NB12)**.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 2. Data Loading (with Synthetic Fallback)

    We use the same data loading pattern as all other notebooks: try to load real
    CAMELS-CH data from Notebook 03, fall back to synthetic data if unavailable.
    """)
    return


@app.cell
def _(RANDOM_SEED, data_loader, np, pd, project_root):
    # =========================================================================
    # Data loading with synthetic fallback
    # =========================================================================

    def generate_synthetic_basin(
        basin_id: str,
        n_years: int = 15,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Generate synthetic hydrological time series for one basin.

        Creates realistic-looking daily precipitation, temperature, PET, and
        discharge data with appropriate seasonal cycles, autocorrelation, and
        rainfall-runoff dynamics.
        """
        rng = np.random.RandomState(seed)
        n_days = n_years * 365

        dates = pd.date_range("1990-01-01", periods=n_days, freq="D")
        doy = dates.dayofyear.values

        # --- Precipitation ---
        precip_prob = 0.35 + 0.15 * np.sin(2 * np.pi * (doy - 90) / 365.25)
        precip_occurs = rng.random(n_days) < precip_prob
        precip_intensity = rng.exponential(scale=8.0, size=n_days)
        precipitation = precip_occurs * precip_intensity

        # --- Temperature ---
        temp_mean = 10 + 12 * np.sin(2 * np.pi * (doy - 100) / 365.25)
        temp_mean += rng.normal(0, 2.5, n_days)
        temperature_min = temp_mean - rng.uniform(2, 6, n_days)
        temperature_max = temp_mean + rng.uniform(2, 6, n_days)

        # --- PET (potential evapotranspiration) ---
        pet = np.maximum(
            0, 0.15 * (temp_mean + 5) * np.sqrt(np.maximum(temperature_max - temperature_min, 0))
        )

        # --- Discharge (synthetic rainfall-runoff model) ---
        discharge = np.zeros(n_days)
        storage_fast = 5.0
        storage_slow = 50.0

        for i in range(n_days):
            if temp_mean[i] < 0:
                infiltration = 0.0
                surface_runoff = 0.0
            else:
                saturation_frac = min(storage_fast / 30.0, 1.0)
                surface_runoff = precipitation[i] * saturation_frac * 0.3
                infiltration = precipitation[i] - surface_runoff

            storage_fast += infiltration - pet[i] * 0.6
            storage_fast = max(storage_fast, 0.0)
            fast_release = storage_fast * 0.15
            storage_fast -= fast_release

            storage_slow += infiltration * 0.3
            slow_release = storage_slow * 0.02
            storage_slow -= slow_release
            storage_slow = max(storage_slow, 0.0)

            discharge[i] = surface_runoff + fast_release + slow_release
            discharge[i] = max(0, discharge[i] + rng.normal(0, 0.1))

        df = pd.DataFrame(
            {
                "precipitation": precipitation,
                "temperature_mean": temp_mean,
                "temperature_min": temperature_min,
                "temperature_max": temperature_max,
                "pet": pet,
                "discharge_spec": discharge,
            },
            index=dates,
        )
        df.index.name = "date"
        return df

    # =========================================================================
    # Try to load real data; fall back to synthetic if not available
    # =========================================================================
    USE_SYNTHETIC = False

    raw_data_dir = project_root / "data" / "raw" / "CAMELS_CH"

    # Basin IDs we will work with (a manageable subset)
    BASIN_IDS = ["2034", "2044", "2085", "2104", "2126"]

    basin_timeseries = {}

    try:
        basin_timeseries = data_loader.load_camels_ch_timeseries(
            raw_data_dir, basin_ids=BASIN_IDS
        )
        if len(basin_timeseries) == 0:
            raise FileNotFoundError("No basins loaded")
        print(f"Loaded real data for {len(basin_timeseries)} basins.")

    except Exception as e:
        print(f"Could not load real CAMELS-CH data: {e}")
        print("Generating synthetic data for demonstration...")
        USE_SYNTHETIC = True

        for _i, _bid in enumerate(BASIN_IDS):
            basin_timeseries[_bid] = generate_synthetic_basin(
                _bid, n_years=15, seed=RANDOM_SEED + _i
            )
        print(f"Generated synthetic data for {len(basin_timeseries)} basins.")

    # Quick summary
    example_bid = list(basin_timeseries.keys())[0]
    example_df = basin_timeseries[example_bid]
    print(f"\nExample basin '{example_bid}': {len(example_df)} days, "
          f"columns: {list(example_df.columns)}")
    print(f"Date range: {example_df.index.min()} to {example_df.index.max()}")
    return USE_SYNTHETIC, basin_timeseries, example_bid


@app.cell(hide_code=True)
def _(USE_SYNTHETIC, mo):
    _data_note = (
        "**Note:** Using **synthetic data** for demonstration. Results are illustrative "
        "only. Run Notebook 03 first to use real CAMELS-CH data."
        if USE_SYNTHETIC
        else "**Using real CAMELS-CH data.** Results reflect actual hydrological performance."
    )
    mo.md(f"""
    {_data_note}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. Mapping CAMELS-CH Data to pydrology

    `pydrology` expects input data as a `ForcingData` object with specific field names.
    We need to map our CAMELS-CH columns:

    | CAMELS-CH column | pydrology field | Unit |
    |-----------------|-----------------|------|
    | `precipitation` | `precip` | mm/day |
    | `pet` | `pet` | mm/day |
    | `temperature_mean` | `temp` | C |
    | `discharge_spec` | (observed target) | mm/day |

    We also need to define a **warm-up period** (365 days). During warm-up, the model
    runs but its output is discarded -- this allows internal states (snow pack, soil
    moisture, groundwater) to reach realistic values from arbitrary initial conditions.
    This is exactly like spinning up a distributed model before using its output.
    """)
    return


@app.cell
def _(ForcingData, HAS_PYDROLOGY, ObservedData, Resolution, pd):
    # =========================================================================
    # Helper functions to convert CAMELS-CH DataFrames to pydrology objects
    # =========================================================================

    WARMUP_DAYS = 365

    def df_to_forcing(df: pd.DataFrame) -> "ForcingData | None":
        """Convert a CAMELS-CH DataFrame to a pydrology ForcingData object."""
        if not HAS_PYDROLOGY:
            return None

        # Ensure no NaN values (pydrology rejects them)
        clean = df[["precipitation", "pet", "temperature_mean"]].copy()
        clean = clean.fillna(0.0)

        return ForcingData(
            time=clean.index.to_numpy(),
            precip=clean["precipitation"].to_numpy(),
            pet=clean["pet"].to_numpy(),
            temp=clean["temperature_mean"].to_numpy(),
            resolution=Resolution.daily,
        )

    def df_to_observed(
        df: pd.DataFrame, warmup: int = WARMUP_DAYS
    ) -> "ObservedData | None":
        """
        Convert discharge column to pydrology ObservedData.

        Skips the warm-up period so calibration ignores spin-up errors.
        """
        if not HAS_PYDROLOGY:
            return None

        obs_df = df.iloc[warmup:]
        clean_q = obs_df["discharge_spec"].fillna(0.0).to_numpy()

        return ObservedData(
            time=obs_df.index.to_numpy(),
            streamflow=clean_q,
        )

    print(f"Warm-up period: {WARMUP_DAYS} days")
    print("Helper functions defined: df_to_forcing(), df_to_observed()")
    return WARMUP_DAYS, df_to_forcing, df_to_observed


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. Single-Basin Calibration

    Let's calibrate HBV-Light on our first basin. The calibration uses an
    **evolutionary algorithm** (genetic algorithm) to search the 14-dimensional
    parameter space and maximize NSE.

    **Important**: We calibrate only on the **training period** (up to 2005-12-31),
    so that validation and test metrics are truly out-of-sample. This is the standard
    **split-sample test** approach in hydrology (Klemes, 1986).

    This is the traditional approach: **one basin, one calibration**. Unlike an LSTM
    which can learn from many basins simultaneously, HBV must be calibrated separately
    for each catchment.
    """)
    return


@app.cell
def _(
    HAS_PYDROLOGY,
    RANDOM_SEED,
    WARMUP_DAYS,
    basin_timeseries,
    calibrate,
    df_to_forcing,
    df_to_observed,
    example_bid,
    get_model,
):
    # =========================================================================
    # Single-basin HBV-Light calibration
    # =========================================================================

    _bid = example_bid
    _df = basin_timeseries[_bid]

    if HAS_PYDROLOGY:
        # IMPORTANT: Calibrate ONLY on training data (up to 2005-12-31).
        # This ensures validation and test metrics are truly out-of-sample.
        _train_end = "2005-12-31"
        _df_train = _df.loc[:_train_end]

        print(f"Calibrating HBV-Light on basin {_bid}...")
        print(f"  Full data: {len(_df)} days ({_df.index.min().date()} to {_df.index.max().date()})")
        print(f"  Training data: {len(_df_train)} days (up to {_train_end})")
        print(f"  Warm-up: {WARMUP_DAYS} days (discarded during calibration)")

        _forcing_train = df_to_forcing(_df_train)
        _observed_train = df_to_observed(_df_train, warmup=WARMUP_DAYS)

        # Calibrate using NSE as the objective
        calibration_result = calibrate(
            model="hbv_light",
            forcing=_forcing_train,
            observed=_observed_train,
            objectives=["nse"],
            use_default_bounds=True,
            warmup=WARMUP_DAYS,
            population_size=100,
            generations=200,
            seed=RANDOM_SEED,
            progress=True,
        )

        # Extract calibrated parameters
        calibrated_params = calibration_result.parameters
        calibration_score = calibration_result.score

        print(f"\nCalibration complete!")
        print(f"  Training-period NSE: {calibration_score['nse']:.4f} (calibration objective)")
        print(f"\nCalibrated parameters:")

        # Get the HBV model module for parameter info
        hbv_model = get_model("hbv_light")

        # Display parameters with their values
        param_names = hbv_model.PARAM_NAMES
        param_bounds = hbv_model.DEFAULT_BOUNDS
        param_values = [getattr(calibrated_params, name) for name in param_names]

        for _name, _val, (_lo, _hi) in zip(param_names, param_values, param_bounds.values()):
            _pct = (_val - _lo) / (_hi - _lo) * 100 if _hi > _lo else 50
            print(f"  {_name:<8} = {_val:>8.3f}  (range: [{_lo:.2f}, {_hi:.2f}], at {_pct:.0f}%)")

    else:
        # Synthetic fallback: simulate what calibration results would look like
        print(f"pydrology not available. Demonstrating with synthetic calibration results.")
        hbv_model = None
        calibrated_params = None
        calibration_score = {"nse": 0.72}

        param_names = [
            "tt", "cfmax", "sfcf", "cwh", "cfr",
            "fc", "lp", "beta",
            "k0", "k1", "k2", "perc", "uzl", "maxbas",
        ]
        # Synthetic "calibrated" values near typical Alpine ranges
        param_values = [0.5, 4.2, 0.85, 0.08, 0.03, 320.0, 0.65, 2.8, 0.25, 0.12, 0.03, 1.8, 35.0, 2.5]
        param_bounds = {
            "tt": (-2.5, 2.5), "cfmax": (0.5, 10.0), "sfcf": (0.4, 1.4),
            "cwh": (0.0, 0.2), "cfr": (0.0, 0.2),
            "fc": (50, 700), "lp": (0.3, 1.0), "beta": (1.0, 6.0),
            "k0": (0.05, 0.99), "k1": (0.01, 0.5), "k2": (0.001, 0.2),
            "perc": (0.0, 6.0), "uzl": (0.0, 100.0), "maxbas": (1.0, 7.0),
        }

        print(f"  Synthetic calibration NSE: {calibration_score['nse']:.4f}")
        for _name, _val, (_lo, _hi) in zip(param_names, param_values, param_bounds.values()):
            _pct = (_val - _lo) / (_hi - _lo) * 100 if _hi > _lo else 50
            print(f"  {_name:<8} = {_val:>8.3f}  (range: [{_lo:.2f}, {_hi:.2f}], at {_pct:.0f}%)")
    return (
        calibrated_params,
        hbv_model,
        param_bounds,
        param_names,
        param_values,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 5. Calibration Diagnostics

    Let's visualize where each calibrated parameter sits within its feasible range.
    Parameters at the bounds may indicate identifiability issues -- the optimizer
    wanted to go further but was constrained.
    """)
    return


@app.cell
def _(example_bid, np, param_bounds, param_names, param_values, plt):
    # =========================================================================
    # Visualize calibrated parameter values vs bounds
    # =========================================================================

    _n_params = len(param_names)

    # Compute normalized position (0-1) within bounds
    _norm_values = []
    for _val, _name in zip(param_values, param_names):
        _lo, _hi = param_bounds[_name] if isinstance(param_bounds, dict) else param_bounds[_name]
        _norm_values.append((_val - _lo) / (_hi - _lo) if _hi > _lo else 0.5)

    # Color by routine
    _routine_colors = {
        "Snow": "#2196F3",
        "Soil": "#4CAF50",
        "Response": "#FF9800",
        "Routing": "#9C27B0",
    }
    _param_routines = (
        ["Snow"] * 5 + ["Soil"] * 3 + ["Response"] * 5 + ["Routing"] * 1
    )
    _colors = [_routine_colors[r] for r in _param_routines]

    _fig, _ax = plt.subplots(figsize=(10, 7))
    _y_pos = np.arange(_n_params)

    # Background bars showing full range (0-1)
    _ax.barh(_y_pos, [1.0] * _n_params, color="lightgray", edgecolor="none", height=0.6)

    # Calibrated values
    _ax.barh(_y_pos, _norm_values, color=_colors, edgecolor="white", height=0.6)

    _ax.set_yticks(_y_pos)
    _ax.set_yticklabels(
        [f"{_n} = {_v:.3f}" for _n, _v in zip(param_names, param_values)],
        fontsize=9,
    )
    _ax.invert_yaxis()
    _ax.set_xlabel("Normalized position within feasible range (0 = lower bound, 1 = upper bound)")
    _ax.set_title(f"HBV-Light Calibrated Parameters (Basin {example_bid})")
    _ax.set_xlim(0, 1)
    _ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.3)

    # Legend for routines
    from matplotlib.patches import Patch
    _legend_elements = [
        Patch(facecolor=c, label=r) for r, c in _routine_colors.items()
    ]
    _ax.legend(handles=_legend_elements, loc="lower right", fontsize=9)
    _ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("Parameters near the bounds (0% or 100%) may indicate:")
    print("  - The parameter is poorly constrained (equifinality)")
    print("  - The bounds are too narrow for this catchment")
    print("  - The parameter has limited sensitivity")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. Simulation and Evaluation (Split-Sample Test)

    The model was calibrated on **training data only** (up to 2005-12-31). Now we run
    the calibrated parameters on the **full time series** and evaluate performance on
    train, validation, and test splits.

    - **Train** (up to 2005): The calibration period -- should be the best performance
    - **Validation** (2006-2010): Truly out-of-sample -- parameters were NOT optimized on this data
    - **Test** (2011+): Also truly out-of-sample -- the definitive performance measure

    This **split-sample test** is the standard approach in hydrology (Klemes, 1986).
    """)
    return


@app.cell
def _(
    HAS_PYDROLOGY,
    WARMUP_DAYS,
    basin_timeseries,
    calibrated_params,
    data_loader,
    df_to_forcing,
    example_bid,
    hbv_model,
    metrics,
    np,
    pd,
):
    # =========================================================================
    # Run calibrated HBV-Light and evaluate on train/val/test
    # =========================================================================

    _bid = example_bid
    _df = basin_timeseries[_bid]

    if HAS_PYDROLOGY and hbv_model is not None:
        # Run simulation with calibrated parameters
        _forcing = df_to_forcing(_df)
        _output = hbv_model.run(calibrated_params, _forcing)

        # Get simulated streamflow
        _sim_q = _output.streamflow

        # Create a DataFrame with observed and simulated
        _result_df = pd.DataFrame(
            {
                "discharge_spec": _df["discharge_spec"].values,
                "simulated": _sim_q,
            },
            index=_df.index,
        )
    else:
        # Synthetic fallback: generate noisy version of discharge as "simulated"
        _obs_q = _df["discharge_spec"].values
        rng_sim = np.random.RandomState(123)
        _sim_q = _obs_q * (1 + rng_sim.normal(0, 0.15, len(_obs_q)))
        _sim_q = np.maximum(_sim_q, 0)

        _result_df = pd.DataFrame(
            {
                "discharge_spec": _obs_q,
                "simulated": _sim_q,
            },
            index=_df.index,
        )

    # Skip warm-up period for evaluation
    _result_df = _result_df.iloc[WARMUP_DAYS:]

    # Temporal split
    _splits = data_loader.temporal_split(_result_df)
    _train_df = _splits["train"]
    _val_df = _splits["val"]
    _test_df = _splits["test"]

    print(f"Basin: {_bid}")
    print(f"  Train: {_train_df.index.min()} to {_train_df.index.max()} ({len(_train_df)} days)")
    print(f"  Val:   {_val_df.index.min()} to {_val_df.index.max()} ({len(_val_df)} days)")
    print(f"  Test:  {_test_df.index.min()} to {_test_df.index.max()} ({len(_test_df)} days)")

    # Compute metrics for each split
    metrics_train_hbv = metrics.compute_all_metrics(
        _train_df["discharge_spec"].values, _train_df["simulated"].values
    )
    metrics_val_hbv = metrics.compute_all_metrics(
        _val_df["discharge_spec"].values, _val_df["simulated"].values
    )
    metrics_test_hbv = metrics.compute_all_metrics(
        _test_df["discharge_spec"].values, _test_df["simulated"].values
    )

    print(f"\n  Evaluation Metrics (Basin {_bid}):")
    print(f"  {'Metric':<12} {'Train (calib)':>14} {'Val (OOS)':>12} {'Test (OOS)':>12}")
    print(f"  {'-'*52}")
    for _metric_name in ["nse", "kge", "rmse", "pbias"]:
        print(f"  {_metric_name:<12} {metrics_train_hbv[_metric_name]:>14.3f} "
              f"{metrics_val_hbv[_metric_name]:>12.3f} {metrics_test_hbv[_metric_name]:>12.3f}")
    print(f"\n  OOS = Out-of-Sample (not used during calibration)")

    # Store for later use
    y_obs_val = _val_df["discharge_spec"].values
    y_sim_val = _val_df["simulated"].values
    y_obs_test = _test_df["discharge_spec"].values
    y_sim_test = _test_df["simulated"].values
    dates_val = _val_df.index
    dates_test = _test_df.index

    return (
        dates_test,
        dates_val,
        metrics_test_hbv,
        metrics_val_hbv,
        y_obs_test,
        y_obs_val,
        y_sim_test,
        y_sim_val,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. Hydrograph Plots

    The standard visualization in hydrology: observed vs. simulated discharge as time
    series and scatter plots. Same 2x2 layout we will use in every subsequent notebook
    for consistent comparison.
    """)
    return


@app.cell
def _(
    dates_test,
    dates_val,
    example_bid,
    metrics_test_hbv,
    metrics_val_hbv,
    np,
    plt,
    y_obs_test,
    y_obs_val,
    y_sim_test,
    y_sim_val,
):
    # =========================================================================
    # 2x2 hydrograph plot: val/test time series + scatter plots
    # =========================================================================

    _fig, _axes = plt.subplots(2, 2, figsize=(16, 10))

    # --- Top-left: Validation period time series ---
    _axes[0, 0].plot(dates_val, y_obs_val, "b-", alpha=0.7, linewidth=0.8, label="Observed")
    _axes[0, 0].plot(dates_val, y_sim_val, "r-", alpha=0.7, linewidth=0.8, label="HBV-Light")
    _axes[0, 0].set_xlabel("Date")
    _axes[0, 0].set_ylabel("Discharge (mm/day)")
    _axes[0, 0].set_title(f"Validation Period (NSE={metrics_val_hbv['nse']:.3f})")
    _axes[0, 0].legend()
    _axes[0, 0].grid(True, alpha=0.3)

    # --- Top-right: Test period time series ---
    _axes[0, 1].plot(dates_test, y_obs_test, "b-", alpha=0.7, linewidth=0.8, label="Observed")
    _axes[0, 1].plot(dates_test, y_sim_test, "r-", alpha=0.7, linewidth=0.8, label="HBV-Light")
    _axes[0, 1].set_xlabel("Date")
    _axes[0, 1].set_ylabel("Discharge (mm/day)")
    _axes[0, 1].set_title(f"Test Period (NSE={metrics_test_hbv['nse']:.3f})")
    _axes[0, 1].legend()
    _axes[0, 1].grid(True, alpha=0.3)

    # --- Bottom-left: Scatter plot (validation) ---
    _max_val = max(np.max(y_obs_val), np.max(y_sim_val)) * 1.1
    _axes[1, 0].scatter(y_obs_val, y_sim_val, alpha=0.3, s=10, color="steelblue")
    _axes[1, 0].plot([0, _max_val], [0, _max_val], "k--", linewidth=1, label="1:1 line")
    _axes[1, 0].set_xlabel("Observed Discharge (mm/day)")
    _axes[1, 0].set_ylabel("Simulated Discharge (mm/day)")
    _axes[1, 0].set_title("Scatter: Validation")
    _axes[1, 0].set_xlim(0, _max_val)
    _axes[1, 0].set_ylim(0, _max_val)
    _axes[1, 0].set_aspect("equal")
    _axes[1, 0].legend()
    _axes[1, 0].grid(True, alpha=0.3)

    # --- Bottom-right: Scatter plot (test) ---
    _max_test = max(np.max(y_obs_test), np.max(y_sim_test)) * 1.1
    _axes[1, 1].scatter(y_obs_test, y_sim_test, alpha=0.3, s=10, color="steelblue")
    _axes[1, 1].plot([0, _max_test], [0, _max_test], "k--", linewidth=1, label="1:1 line")
    _axes[1, 1].set_xlabel("Observed Discharge (mm/day)")
    _axes[1, 1].set_ylabel("Simulated Discharge (mm/day)")
    _axes[1, 1].set_title("Scatter: Test")
    _axes[1, 1].set_xlim(0, _max_test)
    _axes[1, 1].set_ylim(0, _max_test)
    _axes[1, 1].set_aspect("equal")
    _axes[1, 1].legend()
    _axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle(f"HBV-Light Single-Basin Results (Basin {example_bid})", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()

    print("Compare these hydrographs with the XGBoost results in NB05 and the LSTM in NB06.")
    print("Key things to look for:")
    print("  - Peak flow timing and magnitude")
    print("  - Recession curve shape")
    print("  - Low flow performance")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7b. Forecast Skill by Lead Time (1-10 Days)

    An important question in operational hydrology: **how does forecast skill degrade
    with lead time?**

    A conceptual model like HBV runs in **simulation mode** -- it uses only forcing
    inputs (precipitation, temperature, PET), never observed discharge as feedback.
    This means the simulation at day $t+k$ is equally a "forecast" regardless of $k$,
    *given perfect forcing*.

    To evaluate forecast skill meaningfully, we compare against a **persistence
    baseline** -- the naive forecast that tomorrow's discharge equals today's:

    $$Q_{forecast}(t+k) = Q_{observed}(t)$$

    Persistence is a surprisingly strong baseline for short lead times (1-2 days)
    because streamflow is highly autocorrelated. But it degrades quickly at longer
    horizons, while a process-based model maintains skill as long as forcing is accurate.
    """)
    return


@app.cell
def _(
    example_bid,
    metrics,
    np,
    plt,
    y_obs_test,
    y_sim_test,
):
    # =========================================================================
    # Forecast skill by lead time: HBV-Light vs persistence baseline
    # =========================================================================

    _max_lead = 10  # days

    # Use test-period data for forecast skill evaluation
    _obs = y_obs_test
    _sim = y_sim_test

    _lead_times = list(range(1, _max_lead + 1))
    _nse_model = []
    _nse_persist = []
    _rmse_model = []
    _rmse_persist = []
    _corr_model = []
    _corr_persist = []

    for _k in _lead_times:
        # Target: observed discharge at time t+k
        _target = _obs[_k:]

        # Model "forecast": simulated discharge at t+k (uses perfect forcing)
        _model_fc = _sim[_k:]

        # Persistence "forecast": observed discharge at time t
        _persist_fc = _obs[:-_k]

        # Compute metrics
        _nse_model.append(metrics.nse(_target, _model_fc))
        _nse_persist.append(metrics.nse(_target, _persist_fc))
        _rmse_model.append(metrics.rmse(_target, _model_fc))
        _rmse_persist.append(metrics.rmse(_target, _persist_fc))

        # Correlation
        _corr_model.append(np.corrcoef(_target, _model_fc)[0, 1])
        _corr_persist.append(np.corrcoef(_target, _persist_fc)[0, 1])

    # --- Plot ---
    _fig, _axes = plt.subplots(1, 3, figsize=(16, 5))

    # NSE vs lead time
    _axes[0].plot(_lead_times, _nse_model, "o-", color="#E53935",
                  linewidth=2, markersize=6, label="HBV-Light")
    _axes[0].plot(_lead_times, _nse_persist, "s--", color="#757575",
                  linewidth=2, markersize=6, label="Persistence")
    _axes[0].set_xlabel("Lead Time (days)")
    _axes[0].set_ylabel("NSE")
    _axes[0].set_title("Nash-Sutcliffe Efficiency vs Lead Time")
    _axes[0].legend()
    _axes[0].grid(True, alpha=0.3)
    _axes[0].set_xticks(_lead_times)
    _axes[0].axhline(y=0, color="gray", linestyle=":", alpha=0.5)

    # RMSE vs lead time
    _axes[1].plot(_lead_times, _rmse_model, "o-", color="#E53935",
                  linewidth=2, markersize=6, label="HBV-Light")
    _axes[1].plot(_lead_times, _rmse_persist, "s--", color="#757575",
                  linewidth=2, markersize=6, label="Persistence")
    _axes[1].set_xlabel("Lead Time (days)")
    _axes[1].set_ylabel("RMSE (mm/day)")
    _axes[1].set_title("RMSE vs Lead Time")
    _axes[1].legend()
    _axes[1].grid(True, alpha=0.3)
    _axes[1].set_xticks(_lead_times)

    # Correlation vs lead time
    _axes[2].plot(_lead_times, _corr_model, "o-", color="#E53935",
                  linewidth=2, markersize=6, label="HBV-Light")
    _axes[2].plot(_lead_times, _corr_persist, "s--", color="#757575",
                  linewidth=2, markersize=6, label="Persistence")
    _axes[2].set_xlabel("Lead Time (days)")
    _axes[2].set_ylabel("Correlation (r)")
    _axes[2].set_title("Correlation vs Lead Time")
    _axes[2].legend()
    _axes[2].grid(True, alpha=0.3)
    _axes[2].set_xticks(_lead_times)

    plt.suptitle(f"Forecast Skill by Lead Time (Test Period, Basin {example_bid})", fontsize=13)
    plt.tight_layout()
    plt.show()

    # Print summary table
    print(f"\n  Forecast Skill Summary (Test Period, Basin {example_bid}):")
    print(f"  {'Lead (d)':<10} {'NSE (HBV)':>10} {'NSE (Pers)':>12} {'RMSE (HBV)':>12} {'RMSE (Pers)':>12}")
    print(f"  {'-'*58}")
    for _i, _k in enumerate(_lead_times):
        print(f"  {_k:<10} {_nse_model[_i]:>10.3f} {_nse_persist[_i]:>12.3f} "
              f"{_rmse_model[_i]:>12.3f} {_rmse_persist[_i]:>12.3f}")

    print(f"\n  Key insight: HBV-Light maintains ~constant skill across lead times")
    print(f"  (it uses forcing, not lagged discharge). Persistence degrades rapidly")
    print(f"  because streamflow autocorrelation weakens at longer lags.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 8. Internal States -- Unique to Conceptual Models

    This is something **no ML model can give you**: physically meaningful internal state
    variables. HBV-Light tracks snow storage, soil moisture, and upper/lower groundwater
    reservoirs through time. These states let you diagnose *why* the model gets a prediction
    right or wrong.

    For example:
    - If the model over-predicts spring discharge, check if snowmelt timing (`TT`, `CFMAX`)
      is off
    - If baseflow is too low in summer, the lower zone (`K2`, `SLZ`) may drain too fast
    - If flood peaks are missed, surface flow parameters (`K0`, `UZL`) may need adjustment

    This diagnostic capability is what differentiable models (Notebook 12) try to
    preserve while gaining the flexibility of neural networks.
    """)
    return


@app.cell
def _(
    HAS_PYDROLOGY,
    WARMUP_DAYS,
    basin_timeseries,
    calibrated_params,
    df_to_forcing,
    example_bid,
    hbv_model,
    np,
    pd,
    plt,
):
    # =========================================================================
    # Plot HBV-Light internal states
    # =========================================================================

    _bid = example_bid
    _df = basin_timeseries[_bid]

    if HAS_PYDROLOGY and hbv_model is not None:
        # Run the model to get fluxes (includes all internal states)
        _forcing = df_to_forcing(_df)
        _output = hbv_model.run(calibrated_params, _forcing)

        _dates = _df.index[WARMUP_DAYS:]
        _precip = _df["precipitation"].values[WARMUP_DAYS:]
        _discharge = _df["discharge_spec"].values[WARMUP_DAYS:]
        _sim_q = _output.streamflow[WARMUP_DAYS:]

        # pydrology exposes internal states via output.fluxes:
        #   snow_pack, soil_moisture, upper_zone, lower_zone
        _available_states = {
            "SP": _output.fluxes.snow_pack[WARMUP_DAYS:],
            "SM": _output.fluxes.soil_moisture[WARMUP_DAYS:],
            "SUZ": _output.fluxes.upper_zone[WARMUP_DAYS:],
            "SLZ": _output.fluxes.lower_zone[WARMUP_DAYS:],
        }
        _has_states = True

    else:
        # Synthetic state demonstration
        _has_states = True
        _n = len(_df) - WARMUP_DAYS
        _dates = _df.index[WARMUP_DAYS:]
        _precip = _df["precipitation"].values[WARMUP_DAYS:]
        _discharge = _df["discharge_spec"].values[WARMUP_DAYS:]
        rng_state = np.random.RandomState(99)
        _doy = pd.to_datetime(_dates).dayofyear

        # Synthetic snow: peaks in winter, zero in summer
        _snow = np.maximum(0, 50 * np.sin(2 * np.pi * (_doy - 60) / 365.25)
                           + rng_state.normal(0, 5, _n))
        _snow = np.maximum(_snow, 0)

        # Synthetic soil moisture: inverse of PET cycle
        _sm = 200 + 80 * np.sin(2 * np.pi * (_doy - 300) / 365.25) + rng_state.normal(0, 10, _n)
        _sm = np.clip(_sm, 50, 400)

        # Synthetic upper zone: spiky, follows precipitation events
        _suz = np.convolve(_precip, np.exp(-np.arange(30) / 5), mode="full")[:_n] * 0.3
        _suz = np.maximum(_suz, 0)

        # Synthetic lower zone: slow, smooth
        _slz = np.convolve(_precip, np.exp(-np.arange(90) / 30), mode="full")[:_n] * 0.5
        _slz = np.maximum(_slz, 10)

        _sim_q = _discharge * (1 + rng_state.normal(0, 0.1, _n))

        _available_states = {
            "SP": _snow,
            "SM": _sm,
            "SUZ": _suz,
            "SLZ": _slz,
        }

    if _has_states or not HAS_PYDROLOGY:
        # Plot: 3-year window for clarity
        _plot_days = min(365 * 3, len(_dates))
        _sl = slice(0, _plot_days)

        _fig, _axes = plt.subplots(5, 1, figsize=(14, 14), sharex=True)

        # Panel 1: Precipitation (inverted, top)
        _axes[0].bar(_dates[_sl], _precip[_sl], color="#2196F3", alpha=0.7, width=1)
        _axes[0].invert_yaxis()
        _axes[0].set_ylabel("Precip (mm/d)")
        _axes[0].set_title(f"HBV-Light Internal States (Basin {_bid}, first 3 years after warm-up)")

        # Panel 2: Snow storage (SP)
        if "SP" in _available_states:
            _axes[1].fill_between(_dates[_sl], 0, _available_states["SP"][_sl],
                                  color="#90CAF9", alpha=0.8)
            _axes[1].set_ylabel("Snow (mm)")

        # Panel 3: Soil moisture (SM)
        if "SM" in _available_states:
            _axes[2].fill_between(_dates[_sl], 0, _available_states["SM"][_sl],
                                  color="#A5D6A7", alpha=0.8)
            _axes[2].set_ylabel("Soil Moist. (mm)")

        # Panel 4: Upper + Lower zone storage
        if "SUZ" in _available_states and "SLZ" in _available_states:
            _axes[3].fill_between(_dates[_sl], 0, _available_states["SLZ"][_sl],
                                  color="#FFCC80", alpha=0.8, label="Lower zone (SLZ)")
            _axes[3].fill_between(_dates[_sl], 0, _available_states["SUZ"][_sl],
                                  color="#FF9800", alpha=0.8, label="Upper zone (SUZ)")
            _axes[3].set_ylabel("Storage (mm)")
            _axes[3].legend(fontsize=8)

        # Panel 5: Discharge (observed + simulated)
        _axes[4].plot(_dates[_sl], _discharge[_sl], "b-", alpha=0.7, linewidth=0.8, label="Observed")
        _axes[4].plot(_dates[_sl], _sim_q[_sl], "r-", alpha=0.7, linewidth=0.8, label="HBV-Light")
        _axes[4].set_ylabel("Q (mm/d)")
        _axes[4].set_xlabel("Date")
        _axes[4].legend(fontsize=8)

        for _ax in _axes:
            _ax.grid(True, alpha=0.2)

        plt.tight_layout()
        plt.show()

        print("Reading the state plot from top to bottom:")
        print("  1. Precipitation input (inverted) -- the 'driver'")
        print("  2. Snow storage -- builds in winter, melts in spring")
        print("  3. Soil moisture -- responds to P and ET cycles")
        print("  4. Groundwater reservoirs -- upper (fast) and lower (slow)")
        print("  5. Discharge -- the result of all internal processes")
    else:
        print("Internal states not available from pydrology output.")
        print("The model ran successfully but state extraction requires step-by-step simulation.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 9. Multi-Basin Calibration

    A key difference between conceptual models and data-driven approaches:

    - **HBV**: Must be calibrated **separately for each basin**. Each basin gets its
      own set of 14 parameters. There is no cross-basin learning.
    - **LSTM/Transformer**: Can be trained on **all basins at once** (regional model).
      The network learns shared hydrological patterns and uses static attributes to
      adapt to individual basins.

    This difference is fundamental. Let's calibrate HBV-Light on all 5 basins and see
    how parameter values vary.
    """)
    return


@app.cell
def _(
    HAS_PYDROLOGY,
    RANDOM_SEED,
    WARMUP_DAYS,
    basin_timeseries,
    calibrate,
    df_to_forcing,
    df_to_observed,
    get_model,
    metrics,
    np,
):
    # =========================================================================
    # Multi-basin HBV-Light calibration
    # =========================================================================

    multi_basin_results = {}  # basin_id -> {params, score, sim_q, obs_q, dates}

    _train_end = "2005-12-31"

    for _i, (_bid, ts_df) in enumerate(basin_timeseries.items()):
        print(f"Basin {_bid} ({_i+1}/{len(basin_timeseries)})... ", end="")

        if HAS_PYDROLOGY:
            # Calibrate ONLY on training data (up to 2005-12-31)
            _df_train = ts_df.loc[:_train_end]
            _forcing_train = df_to_forcing(_df_train)
            _observed_train = df_to_observed(_df_train, warmup=WARMUP_DAYS)

            _result = calibrate(
                model="hbv_light",
                forcing=_forcing_train,
                observed=_observed_train,
                objectives=["nse"],
                use_default_bounds=True,
                warmup=WARMUP_DAYS,
                population_size=100,
                generations=200,
                seed=RANDOM_SEED + _i,
                progress=False,
            )

            # Run simulation on FULL time series for evaluation
            _hbv = get_model("hbv_light")
            _forcing_full = df_to_forcing(ts_df)
            _output = _hbv.run(_result.parameters, _forcing_full)
            _sim_q = _output.streamflow[WARMUP_DAYS:]

            _param_vals = [getattr(_result.parameters, n) for n in _hbv.PARAM_NAMES]

            multi_basin_results[_bid] = {
                "params": _result.parameters,
                "param_values": _param_vals,
                "score": _result.score,
                "sim_q": _sim_q,
                "obs_q": ts_df["discharge_spec"].values[WARMUP_DAYS:],
                "dates": ts_df.index[WARMUP_DAYS:],
            }
            print(f"NSE = {_result.score['nse']:.3f}")

        else:
            # Synthetic fallback
            rng_multi = np.random.RandomState(RANDOM_SEED + _i)
            _obs_q = ts_df["discharge_spec"].values[WARMUP_DAYS:]
            _sim_q = _obs_q * (1 + rng_multi.normal(0, 0.15, len(_obs_q)))
            _sim_q = np.maximum(_sim_q, 0)

            _nse = metrics.nse(_obs_q, _sim_q)

            # Synthetic parameter values
            _base_params = [0.5, 4.2, 0.85, 0.08, 0.03, 320.0, 0.65, 2.8,
                            0.25, 0.12, 0.03, 1.8, 35.0, 2.5]
            _param_vals = [v * (1 + rng_multi.normal(0, 0.15)) for v in _base_params]

            multi_basin_results[_bid] = {
                "params": None,
                "param_values": _param_vals,
                "score": {"nse": _nse},
                "sim_q": _sim_q,
                "obs_q": _obs_q,
                "dates": ts_df.index[WARMUP_DAYS:],
            }
            print(f"NSE = {_nse:.3f} (synthetic)")

    print(f"\nCalibrated {len(multi_basin_results)} basins.")
    return (multi_basin_results,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 10. Per-Basin Performance Comparison

    Same NSE/KGE bar chart format as all other notebooks, making it easy to compare
    across modeling approaches.
    """)
    return


@app.cell
def _(data_loader, metrics, multi_basin_results, np, pd, plt):
    # =========================================================================
    # Per-basin evaluation (on test split)
    # =========================================================================

    _basin_metrics_hbv = {}

    for _bid, _res in multi_basin_results.items():
        # Create a DataFrame for temporal splitting
        _eval_df = pd.DataFrame(
            {"discharge_spec": _res["obs_q"], "simulated": _res["sim_q"]},
            index=_res["dates"],
        )
        _splits = data_loader.temporal_split(_eval_df)
        _test = _splits["test"]

        if len(_test) > 0:
            _basin_metrics_hbv[_bid] = metrics.compute_all_metrics(
                _test["discharge_spec"].values, _test["simulated"].values
            )
        else:
            _basin_metrics_hbv[_bid] = {"nse": np.nan, "kge": np.nan, "rmse": np.nan, "pbias": np.nan}

    # Display table
    _unique_basins = list(_basin_metrics_hbv.keys())
    print("Per-Basin Test Metrics (HBV-Light):")
    print(f"  {'Basin':<10} {'NSE':>8} {'KGE':>8} {'RMSE':>8} {'PBIAS':>8}")
    print(f"  {'-'*44}")
    for _bid in _unique_basins:
        m = _basin_metrics_hbv[_bid]
        print(f"  {_bid:<10} {m['nse']:>8.3f} {m['kge']:>8.3f} "
              f"{m['rmse']:>8.3f} {m['pbias']:>8.1f}%")

    # Bar charts
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 5))

    _nse_vals = [_basin_metrics_hbv[b]["nse"] for b in _unique_basins]
    _kge_vals = [_basin_metrics_hbv[b]["kge"] for b in _unique_basins]

    _colors_nse = ["#4CAF50" if v > 0.5 else "#FF9800" if v > 0 else "#F44336" for v in _nse_vals]
    _colors_kge = ["#4CAF50" if v > 0.5 else "#FF9800" if v > 0 else "#F44336" for v in _kge_vals]

    _axes[0].bar(range(len(_unique_basins)), _nse_vals, color=_colors_nse, edgecolor="white")
    _axes[0].set_xticks(range(len(_unique_basins)))
    _axes[0].set_xticklabels(_unique_basins, fontsize=9)
    _axes[0].set_ylabel("NSE")
    _axes[0].set_title("Nash-Sutcliffe Efficiency per Basin (HBV-Light)")
    _axes[0].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    _axes[0].axhline(y=0.5, color="green", linestyle=":", alpha=0.3, label="NSE=0.5")
    _axes[0].set_xlabel("Basin ID")
    _axes[0].legend()
    _axes[0].grid(axis="y", alpha=0.3)

    _axes[1].bar(range(len(_unique_basins)), _kge_vals, color=_colors_kge, edgecolor="white")
    _axes[1].set_xticks(range(len(_unique_basins)))
    _axes[1].set_xticklabels(_unique_basins, fontsize=9)
    _axes[1].set_ylabel("KGE")
    _axes[1].set_title("Kling-Gupta Efficiency per Basin (HBV-Light)")
    _axes[1].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    _axes[1].axhline(y=0.5, color="green", linestyle=":", alpha=0.3, label="KGE=0.5")
    _axes[1].set_xlabel("Basin ID")
    _axes[1].legend()
    _axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle("HBV-Light: Per-Basin Performance on Test Period", fontsize=13)
    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 11. Parameter Variability Across Basins

    One of the most informative analyses for conceptual models: how do calibrated
    parameters differ across catchments? The variation tells us about the physical
    differences between basins.

    For example:
    - **High CFMAX** (snowmelt factor) in high-elevation basins: more aggressive snowmelt
    - **Large FC** (field capacity) in basins with deep soils: more soil water storage
    - **Low K2** (baseflow recession) in basins with slow groundwater: sustained baseflow
    """)
    return


@app.cell
def _(multi_basin_results, np, param_names, plt):
    # =========================================================================
    # Parameter variability heatmap across basins
    # =========================================================================

    _bids = list(multi_basin_results.keys())

    # Build parameter matrix (basins x parameters)
    _param_matrix = np.array([multi_basin_results[b]["param_values"] for b in _bids])

    # Normalize each parameter to [0, 1] for visualization
    _param_min = _param_matrix.min(axis=0)
    _param_max = _param_matrix.max(axis=0)
    _param_range = _param_max - _param_min
    _param_range[_param_range == 0] = 1  # avoid division by zero
    _param_normalized = (_param_matrix - _param_min) / _param_range

    _fig, _axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Heatmap of absolute parameter values
    _im0 = _axes[0].imshow(_param_matrix.T, aspect="auto", cmap="viridis")
    _axes[0].set_xticks(range(len(_bids)))
    _axes[0].set_xticklabels(_bids, fontsize=9)
    _axes[0].set_yticks(range(len(param_names)))
    _axes[0].set_yticklabels(param_names, fontsize=9)
    _axes[0].set_xlabel("Basin ID")
    _axes[0].set_title("Calibrated Parameter Values")
    plt.colorbar(_im0, ax=_axes[0], shrink=0.8)

    # Right: Normalized heatmap (0-1 per parameter)
    _im1 = _axes[1].imshow(_param_normalized.T, aspect="auto", cmap="RdYlBu_r",
                            vmin=0, vmax=1)
    _axes[1].set_xticks(range(len(_bids)))
    _axes[1].set_xticklabels(_bids, fontsize=9)
    _axes[1].set_yticks(range(len(param_names)))
    _axes[1].set_yticklabels(param_names, fontsize=9)
    _axes[1].set_xlabel("Basin ID")
    _axes[1].set_title("Normalized Parameter Values (0 = min, 1 = max across basins)")
    plt.colorbar(_im1, ax=_axes[1], shrink=0.8)

    plt.suptitle("How HBV-Light Parameters Vary Across Basins", fontsize=13)
    plt.tight_layout()
    plt.show()

    print("Each basin requires its own calibration -- there is no transfer learning.")
    print("An LSTM trained on all basins would implicitly learn a mapping from catchment")
    print("attributes to these parameter-like internal representations.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 12. Brief Comparison: GR6J-CemaNeige (Optional)

    For completeness, let's briefly calibrate the **GR6J-CemaNeige** model on one basin.
    GR6J is a French 6-parameter model augmented with CemaNeige (2 snow parameters),
    totaling 8 parameters. It has a different internal structure from HBV but serves the
    same purpose.

    Comparing two conceptual models shows that **model structure matters** -- different
    process representations lead to different strengths and weaknesses.
    """)
    return


@app.cell
def _(
    HAS_PYDROLOGY,
    RANDOM_SEED,
    WARMUP_DAYS,
    basin_timeseries,
    calibrate,
    calibrated_params,
    data_loader,
    df_to_forcing,
    df_to_observed,
    example_bid,
    get_model,
    hbv_model,
    metrics,
    np,
    pd,
    plt,
):
    # =========================================================================
    # Optional: GR6J-CemaNeige calibration + comparison with HBV-Light
    # =========================================================================

    _bid = example_bid
    _df = basin_timeseries[_bid]

    if HAS_PYDROLOGY:
        try:
            from pydrology import Catchment

            print(f"Calibrating GR6J-CemaNeige on basin {_bid}...")

            # Calibrate on training data only (same approach as HBV-Light)
            _train_end = "2005-12-31"
            _df_train = _df.loc[:_train_end]

            _forcing_train = df_to_forcing(_df_train)
            _observed_train = df_to_observed(_df_train, warmup=WARMUP_DAYS)

            # GR6J-CemaNeige needs a Catchment object for snow modelling.
            # Estimate mean annual solid precip from temperature and precip.
            _temp = _df["temperature_mean"].values
            _precip = _df["precipitation"].values
            _solid_mask = _temp < 1.0  # assume precip below 1C is snow
            _mean_annual_solid = np.sum(_precip[_solid_mask]) / (len(_df) / 365.25)

            _catchment = Catchment(mean_annual_solid_precip=max(_mean_annual_solid, 10.0))

            _gr6j_result = calibrate(
                model="gr6j_cemaneige",
                forcing=_forcing_train,
                observed=_observed_train,
                objectives=["nse"],
                use_default_bounds=True,
                warmup=WARMUP_DAYS,
                catchment=_catchment,
                population_size=100,
                generations=200,
                seed=RANDOM_SEED,
                progress=True,
            )

            # Run simulation on FULL time series for evaluation
            _gr6j_model = get_model("gr6j_cemaneige")
            _forcing_full = df_to_forcing(_df)
            _gr6j_output = _gr6j_model.run(
                _gr6j_result.parameters, _forcing_full, catchment=_catchment
            )
            _gr6j_sim = _gr6j_output.streamflow[WARMUP_DAYS:]

            # Also run HBV-Light on the same basin for side-by-side comparison
            _hbv_output = hbv_model.run(calibrated_params, _forcing_full)
            _hbv_sim = _hbv_output.streamflow[WARMUP_DAYS:]

            _obs_q = _df["discharge_spec"].values[WARMUP_DAYS:]
            _dates = _df.index[WARMUP_DAYS:]

            # Temporal split
            _eval_df = pd.DataFrame(
                {
                    "discharge_spec": _obs_q,
                    "gr6j": _gr6j_sim,
                    "hbv": _hbv_sim,
                },
                index=_dates,
            )
            _splits = data_loader.temporal_split(_eval_df)
            _val = _splits["val"]
            _test = _splits["test"]

            _gr6j_val_m = metrics.compute_all_metrics(
                _val["discharge_spec"].values, _val["gr6j"].values
            )
            _gr6j_test_m = metrics.compute_all_metrics(
                _test["discharge_spec"].values, _test["gr6j"].values
            )
            _hbv_val_m = metrics.compute_all_metrics(
                _val["discharge_spec"].values, _val["hbv"].values
            )
            _hbv_test_m = metrics.compute_all_metrics(
                _test["discharge_spec"].values, _test["hbv"].values
            )

            print(f"\nGR6J-CemaNeige Calibration NSE: {_gr6j_result.score['nse']:.4f}")
            print(f"\nTest Metrics Comparison (Basin {_bid}):")
            print(f"  {'Metric':<12} {'HBV-Light':>12} {'GR6J-CN':>12}")
            print(f"  {'-'*36}")
            for _mn in ["nse", "kge", "rmse", "pbias"]:
                print(f"  {_mn:<12} {_hbv_test_m[_mn]:>12.3f} {_gr6j_test_m[_mn]:>12.3f}")

            # ----- Hydrograph comparison: 2x2 (val + test) x (time series + scatter) -----
            _fig, _axes = plt.subplots(2, 2, figsize=(16, 10))

            # --- Top-left: Validation time series ---
            _axes[0, 0].plot(_val.index, _val["discharge_spec"], "k-",
                             alpha=0.7, linewidth=0.8, label="Observed")
            _axes[0, 0].plot(_val.index, _val["hbv"], "-",
                             color="#E53935", alpha=0.7, linewidth=0.8, label="HBV-Light")
            _axes[0, 0].plot(_val.index, _val["gr6j"], "-",
                             color="#1E88E5", alpha=0.7, linewidth=0.8, label="GR6J-CN")
            _axes[0, 0].set_ylabel("Discharge (mm/day)")
            _axes[0, 0].set_title(
                f"Validation  (HBV NSE={_hbv_val_m['nse']:.3f},  "
                f"GR6J NSE={_gr6j_val_m['nse']:.3f})"
            )
            _axes[0, 0].legend(fontsize=8)
            _axes[0, 0].grid(True, alpha=0.3)

            # --- Top-right: Test time series ---
            _axes[0, 1].plot(_test.index, _test["discharge_spec"], "k-",
                             alpha=0.7, linewidth=0.8, label="Observed")
            _axes[0, 1].plot(_test.index, _test["hbv"], "-",
                             color="#E53935", alpha=0.7, linewidth=0.8, label="HBV-Light")
            _axes[0, 1].plot(_test.index, _test["gr6j"], "-",
                             color="#1E88E5", alpha=0.7, linewidth=0.8, label="GR6J-CN")
            _axes[0, 1].set_ylabel("Discharge (mm/day)")
            _axes[0, 1].set_title(
                f"Test  (HBV NSE={_hbv_test_m['nse']:.3f},  "
                f"GR6J NSE={_gr6j_test_m['nse']:.3f})"
            )
            _axes[0, 1].legend(fontsize=8)
            _axes[0, 1].grid(True, alpha=0.3)

            # --- Bottom-left: Scatter — Validation ---
            _max_val = max(
                np.nanmax(_val["discharge_spec"]),
                np.nanmax(_val["hbv"]),
                np.nanmax(_val["gr6j"]),
            ) * 1.1
            _axes[1, 0].scatter(_val["discharge_spec"], _val["hbv"],
                                alpha=0.3, s=10, color="#E53935", label="HBV-Light")
            _axes[1, 0].scatter(_val["discharge_spec"], _val["gr6j"],
                                alpha=0.3, s=10, color="#1E88E5", label="GR6J-CN")
            _axes[1, 0].plot([0, _max_val], [0, _max_val], "k--", linewidth=1)
            _axes[1, 0].set_xlabel("Observed (mm/day)")
            _axes[1, 0].set_ylabel("Simulated (mm/day)")
            _axes[1, 0].set_title("Scatter: Validation")
            _axes[1, 0].set_xlim(0, _max_val)
            _axes[1, 0].set_ylim(0, _max_val)
            _axes[1, 0].set_aspect("equal")
            _axes[1, 0].legend(fontsize=8)
            _axes[1, 0].grid(True, alpha=0.3)

            # --- Bottom-right: Scatter — Test ---
            _max_test = max(
                np.nanmax(_test["discharge_spec"]),
                np.nanmax(_test["hbv"]),
                np.nanmax(_test["gr6j"]),
            ) * 1.1
            _axes[1, 1].scatter(_test["discharge_spec"], _test["hbv"],
                                alpha=0.3, s=10, color="#E53935", label="HBV-Light")
            _axes[1, 1].scatter(_test["discharge_spec"], _test["gr6j"],
                                alpha=0.3, s=10, color="#1E88E5", label="GR6J-CN")
            _axes[1, 1].plot([0, _max_test], [0, _max_test], "k--", linewidth=1)
            _axes[1, 1].set_xlabel("Observed (mm/day)")
            _axes[1, 1].set_ylabel("Simulated (mm/day)")
            _axes[1, 1].set_title("Scatter: Test")
            _axes[1, 1].set_xlim(0, _max_test)
            _axes[1, 1].set_ylim(0, _max_test)
            _axes[1, 1].set_aspect("equal")
            _axes[1, 1].legend(fontsize=8)
            _axes[1, 1].grid(True, alpha=0.3)

            plt.suptitle(
                f"Conceptual Model Comparison — Basin {_bid}\n"
                "HBV-Light (14 params) vs GR6J-CemaNeige (8 params)",
                fontsize=13,
            )
            plt.tight_layout()
            plt.show()

            print("\nNote: Different model structures capture different aspects of")
            print("catchment behavior. Neither is universally better -- the choice")
            print("depends on the catchment and the application.")

        except Exception as e:
            print(f"GR6J-CemaNeige calibration failed: {e}")
            print("This is optional -- HBV-Light results above are the primary baseline.")
    else:
        print("pydrology not available -- skipping GR6J-CemaNeige comparison.")
        print("This section is optional. HBV-Light results above are the primary baseline.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 13. Save Predictions

    We save HBV-Light predictions in the standard parquet format so they are
    automatically discovered by the grand comparison notebook (NB14).
    """)
    return


@app.cell
def _(data_loader, multi_basin_results, np, pd, project_root):
    # =========================================================================
    # Save predictions in standard format
    # =========================================================================

    _output_dir = project_root / "outputs" / "predictions"

    # Collect all test-period predictions across basins
    _all_bids = []
    _all_dates = []
    _all_obs = []
    _all_sim = []
    _all_splits = []

    for _bid, _res in multi_basin_results.items():
        _eval_df_save = pd.DataFrame(
            {"discharge_spec": _res["obs_q"], "simulated": _res["sim_q"]},
            index=_res["dates"],
        )
        _splits_save = data_loader.temporal_split(_eval_df_save)

        for split_name, split_df in _splits_save.items():
            if len(split_df) > 0:
                _all_bids.extend([_bid] * len(split_df))
                _all_dates.extend(split_df.index.values)
                _all_obs.extend(split_df["discharge_spec"].values)
                _all_sim.extend(split_df["simulated"].values)
                _all_splits.extend([split_name] * len(split_df))

    _hbv_path = data_loader.save_predictions(
        basin_ids=np.array(_all_bids),
        dates=np.array(_all_dates),
        observed=np.array(_all_obs),
        predicted=np.array(_all_sim),
        split=np.array(_all_splits),
        model_name="hbv_light",
        output_dir=_output_dir,
    )

    print(f"\nHBV-Light predictions saved to: {_hbv_path}")
    print(f"  Total records: {len(_all_bids)}")
    print(f"  Basins: {sorted(set(_all_bids))}")
    print(f"\nThis file will be automatically discovered by the grand comparison (NB14).")
    return


@app.cell(hide_code=True)
def _(metrics_test_hbv, mo):
    mo.md(rf"""
    ---

    ## 14. Summary and Key Findings

    ### HBV-Light Performance Summary (Example Basin)

    | Metric | Test |
    |--------|------|
    | **NSE** | {metrics_test_hbv['nse']:.3f} |
    | **KGE** | {metrics_test_hbv['kge']:.3f} |
    | **RMSE** | {metrics_test_hbv['rmse']:.3f} |
    | **PBIAS** | {metrics_test_hbv['pbias']:.1f}% |

    ### What We Learned

    1. **Conceptual models are the proper hydrological baseline.** HBV-Light encodes
       decades of process understanding about snow, soil moisture, and groundwater.
       This is the benchmark that deep learning must beat to justify its complexity.

    2. **Parameters have physical meaning.** Unlike ML models, we can inspect each
       parameter and ask "does this value make physical sense for this catchment?"

    3. **Internal states are transparent.** We can visualize snow storage, soil moisture,
       and groundwater dynamics. This diagnostic capability is unique to process-based
       models.

    4. **Per-basin calibration is required.** Each basin needs its own parameter set --
       there is no cross-basin learning. This is a fundamental limitation that
       data-driven models can overcome.

    5. **Fixed model structure.** HBV uses the same equations for every catchment. It
       cannot discover new processes or adapt its structure to unusual catchment behavior.

    ### Limitations of Conceptual Models

    - **No cross-basin learning**: Every basin is calibrated independently. Knowledge
      gained from 100 basins does not help with the 101st.
    - **Equifinality**: Different parameter combinations can produce similar outputs,
      making parameters uncertain.
    - **Fixed structure**: The model equations are predetermined. If reality deviates
      from the assumed process representation, the model cannot adapt.
    - **Manual calibration effort**: Calibrating hundreds of basins is time-consuming,
      even with automatic optimization.

    ### What's Next

    | Next Notebook | What We'll Learn |
    |--------------|-----------------|
    | **NB05: XGBoost** | Can generic pattern recognition match hydrological knowledge? |
    | **NB06: LSTM** | Can sequence learning outperform both HBV and XGBoost? |
    | **NB12: Differentiable HBV** | Can we get the best of both worlds? (HBV structure + DL calibration) |
    | **NB14: Grand Comparison** | Head-to-head comparison of all approaches |

    ---

    ## References

    - **HBV model**: Bergstrom, S. (1995). "The HBV model." *Computer Models of
      Watershed Hydrology*, V.P. Singh (Ed.), pp. 443-476.
    - **HBV-Light**: Seibert, J. & Vis, M.J.P. (2012). "Teaching hydrological modeling
      with a user-friendly catchment-runoff-model software package." *HESS*, 16(9).
    - **DL vs. conceptual models**: Kratzert, F. et al. (2019). "Towards learning
      universal, regional, and local hydrological behaviors via machine learning applied
      to large-sample datasets." *HESS*, 23(12), 5089-5110.
    - **CAMELS-CH**: Hoege, M. et al. (2023). "CAMELS-CH: hydro-meteorological time
      series and landscape attributes for 331 catchments in hydrologic Switzerland."
    - **pydrology**: https://github.com/CooperBigFoot/pydrology
    """)
    return


if __name__ == "__main__":
    app.run()
