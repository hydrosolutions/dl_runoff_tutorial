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
    # Notebook 13: Non-Stationarity in Hydrological Modeling

    Climate change, land-use change, and river regulation are altering flow regimes
    around the world. Most ML models assume that the future will look like the past
    -- an assumption that is increasingly violated. This notebook explores
    **non-stationarity** and its implications for deep learning in hydrology.

    ## Learning Objectives

    After completing this notebook, you will:

    1. **Understand non-stationarity** -- what it means and why it matters
    2. **Detect it** -- apply trend and change-point analysis to flow data
    3. **Quantify its impact on ML** -- measure performance degradation under temporal shift
    4. **Compare model robustness** -- see which architectures degrade least
    5. **Know mitigation strategies** -- data augmentation, domain adaptation, physics constraints
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. What is Non-Stationarity?

    In classical statistics a process is **stationary** when its statistical properties
    (mean, variance, autocorrelation) do not change over time. Hydrological systems
    violate this assumption in many ways:

    | Driver | Mechanism | Effect on Flow |
    |--------|-----------|----------------|
    | **Climate change** | Warming, altered precipitation patterns | Shifted seasonality, more extremes |
    | **Land-use change** | Urbanisation, deforestation, agriculture | Changed runoff coefficients |
    | **Regulation** | Dams, diversions, irrigation | Altered flow magnitude and timing |
    | **Groundwater depletion** | Over-extraction | Declining baseflow trends |
    | **Glacier retreat** | Loss of ice storage | Short-term increase, long-term decrease |

    > Traditional hydrological models often assume stationarity for calibration.
    > ML models amplify this assumption because they learn **exactly** what the
    > training data shows -- nothing more, nothing less.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 2. Setup and Data Loading

    We will use prediction files saved by earlier notebooks. If none are available,
    we generate **synthetic data** so this notebook is always runnable.
    """)
    return


@app.cell
def _():
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    # -- project imports --
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from src.metrics import nse, kge, compute_all_metrics
    from src.evaluation import (
        evaluate_model,
        compare_models,
        bootstrap_confidence_intervals,
    )
    # Plotting defaults
    plt.rcParams["figure.figsize"] = (10, 5)
    plt.rcParams["figure.dpi"] = 100
    import seaborn as sns
    sns.set_style("whitegrid")
    np.random.seed(42)

    # Paths
    PROJECT_ROOT = Path(__file__).parent.parent
    PREDICTIONS_DIR = PROJECT_ROOT / "outputs" / "predictions"
    OUTPUTS_DIR = PROJECT_ROOT / "outputs"
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Predictions  : {PREDICTIONS_DIR}")
    return (
        OUTPUTS_DIR,
        PREDICTIONS_DIR,
        PROJECT_ROOT,
        Path,
        bootstrap_confidence_intervals,
        compare_models,
        compute_all_metrics,
        evaluate_model,
        kge,
        np,
        nse,
        pd,
        plt,
        sns,
        sys,
    )


@app.cell
def _(PREDICTIONS_DIR, np, pd, Path):
    # ======================================================================
    # Load real predictions OR generate synthetic fallback
    # ======================================================================

    def _load_or_generate_predictions():
        """Dynamically load whatever predictions exist, or create synthetic data."""
        model_preds = {}

        if PREDICTIONS_DIR.exists():
            parquet_files = sorted(PREDICTIONS_DIR.glob("*.parquet"))
            for fpath in parquet_files:
                try:
                    df = pd.read_parquet(fpath)
                    required = {"basin_id", "date", "observed", "predicted", "split"}
                    if required.issubset(df.columns):
                        model_preds[fpath.stem] = df
                except Exception:
                    pass

        if model_preds:
            print(f"Loaded predictions for {len(model_preds)} model(s): "
                  f"{list(model_preds.keys())}")
            using_synthetic = False
            return model_preds, using_synthetic

        # -- Synthetic fallback ------------------------------------------------
        print("No saved predictions found -- generating synthetic data.")
        using_synthetic = True

        rng = np.random.RandomState(42)
        n_days = 365 * 30  # 30 years: 1990-2019
        dates = pd.date_range("1990-01-01", periods=n_days, freq="D")
        basins = [f"basin_{i:03d}" for i in range(5)]

        for model_name, noise_std, bias_trend in [
            ("xgboost", 1.5, 0.00),
            ("lstm", 1.0, 0.00),
            ("physics_lstm", 0.9, 0.00),
        ]:
            rows = []
            for bid in basins:
                # Synthetic observed: seasonal + trend + noise
                t = np.arange(n_days)
                seasonal = 3.0 + 2.5 * np.sin(2 * np.pi * t / 365.25 - np.pi / 4)
                trend = 0.0003 * t  # slow upward trend (non-stationarity)
                obs = seasonal + trend + rng.normal(0, 0.8, n_days)
                obs = np.maximum(obs, 0.0)

                # Predicted: captures pattern with model-specific noise
                pred = obs + rng.normal(bias_trend * t, noise_std, n_days)
                pred = np.maximum(pred, 0.0)

                # Assign splits
                split_labels = np.full(n_days, "test", dtype=object)
                split_labels[dates < "2006-01-01"] = "train"
                split_labels[(dates >= "2006-01-01") & (dates < "2011-01-01")] = "val"

                for i in range(n_days):
                    rows.append({
                        "basin_id": bid,
                        "date": dates[i],
                        "observed": obs[i],
                        "predicted": pred[i],
                        "split": split_labels[i],
                    })
            model_preds[model_name] = pd.DataFrame(rows)

        return model_preds, using_synthetic

    model_predictions, USING_SYNTHETIC = _load_or_generate_predictions()
    available_models = sorted(model_predictions.keys())
    print(f"\nAvailable models: {available_models}")
    print(f"Using synthetic data: {USING_SYNTHETIC}")
    return USING_SYNTHETIC, available_models, model_predictions


@app.cell(hide_code=True)
def _(mo, USING_SYNTHETIC):
    _note = (
        "> **Note:** Running with **synthetic data**. Results are illustrative. "
        "Re-run after completing earlier notebooks to use real model outputs."
        if USING_SYNTHETIC
        else "> Using **real model predictions** from earlier notebooks."
    )
    mo.md(_note)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. Evidence of Change: Trend Analysis

    Before worrying about ML, let us look for non-stationarity in the data itself.
    We will:

    1. Compute **annual mean flow** and look for monotonic trends (Mann-Kendall)
    2. Use **moving-window statistics** to see how variability shifts over time
    3. Identify **regime shifts** where the mean or variance jumps abruptly
    """)
    return


@app.cell
def _(model_predictions, np, pd, plt, available_models):
    # ======================================================================
    # 3a. Annual mean flow trends
    # ======================================================================

    # Pick the first model to get the observed data (same across all models)
    _ref_model = available_models[0]
    _ref_df = model_predictions[_ref_model].copy()

    # Use all data (train + val + test) for trend analysis
    _ref_df["date"] = pd.to_datetime(_ref_df["date"])
    _ref_df["year"] = _ref_df["date"].dt.year

    # Annual mean observed discharge per basin
    _annual = (
        _ref_df.groupby(["basin_id", "year"])["observed"]
        .mean()
        .reset_index()
    )
    _basins = _annual["basin_id"].unique()

    _fig, _axes = plt.subplots(1, min(len(_basins), 3), figsize=(15, 4),
                               sharey=True)
    if not hasattr(_axes, "__len__"):
        _axes = [_axes]

    for _idx, _bid in enumerate(_basins[:3]):
        _sub = _annual[_annual["basin_id"] == _bid]
        ax = _axes[_idx]
        ax.plot(_sub["year"], _sub["observed"], "o-", markersize=4,
                label="Annual mean Q")
        # Linear trend
        _z = np.polyfit(_sub["year"], _sub["observed"], 1)
        _p = np.poly1d(_z)
        ax.plot(_sub["year"], _p(_sub["year"]), "r--", linewidth=2,
                label=f"Trend: {_z[0]:+.4f} mm/d per year")
        ax.set_xlabel("Year")
        if _idx == 0:
            ax.set_ylabel("Mean Annual Q (mm/d)")
        ax.set_title(f"Basin: {_bid}")
        ax.legend(fontsize=8)

    _fig.suptitle("Annual Mean Discharge Trends", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()

    print("Positive trend = increasing discharge over time (could be climate or land-use driven)")
    return


@app.cell
def _(model_predictions, np, pd, plt, available_models):
    # ======================================================================
    # 3b. Moving-window statistics (10-year rolling mean and std)
    # ======================================================================

    # Use the model with the most data for rolling statistics
    _best_model = max(available_models, key=lambda m: len(model_predictions[m]))
    _ref_df2 = model_predictions[_best_model].copy()
    _ref_df2["date"] = pd.to_datetime(_ref_df2["date"])
    _ref_df2 = _ref_df2.sort_values(["basin_id", "date"]).set_index("date")

    _basins2 = _ref_df2["basin_id"].unique()[:3]

    _fig2, _axes2 = plt.subplots(2, len(_basins2), figsize=(5 * len(_basins2), 8),
                                  sharex=True)
    if _axes2.ndim == 1:
        _axes2 = _axes2.reshape(-1, 1)

    # Adaptive window: use 1-year rolling if data is short, 3-year if long
    _per_basin_len = len(_ref_df2) // max(len(_basins2), 1)
    _window = min(365 * 3, _per_basin_len // 3)  # at most 1/3 of data
    _window = max(_window, 30)  # at least 30 days

    for _col_idx, _bid in enumerate(_basins2):
        _sub = _ref_df2[_ref_df2["basin_id"] == _bid]["observed"]
        _rolling_mean = _sub.rolling(_window, min_periods=_window // 2).mean()
        _rolling_std = _sub.rolling(_window, min_periods=_window // 2).std()

        # Rolling mean
        _axes2[0, _col_idx].plot(_sub.index, _rolling_mean, color="steelblue",
                                linewidth=2)
        _win_label = f"{_window // 365}-yr" if _window >= 365 else f"{_window}-day"
        _axes2[0, _col_idx].set_title(f"{_bid}: Rolling Mean ({_win_label})")
        _axes2[0, _col_idx].set_ylabel("Q (mm/d)" if _col_idx == 0 else "")

        # Rolling std
        _axes2[1, _col_idx].plot(_sub.index, _rolling_std, color="darkorange",
                                linewidth=2)
        _axes2[1, _col_idx].set_title(f"{_bid}: Rolling Std ({_win_label})")
        _axes2[1, _col_idx].set_ylabel("Std Q (mm/d)" if _col_idx == 0 else "")

    _fig2.suptitle("Moving-Window Statistics Reveal Non-Stationarity", fontsize=14,
                   y=1.02)
    plt.tight_layout()
    plt.show()

    print("Changing rolling statistics indicate that the data-generating process")
    print("is shifting over time -- a hallmark of non-stationarity.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. Why Non-Stationarity Breaks ML

    Machine learning models optimise their parameters to minimise error on the
    **training distribution**. When the test data come from a different
    distribution (because the climate or catchment has changed), performance
    degrades. This is known as **distribution shift** or **dataset shift**.

    ### The Experiment

    We simulate this by:

    1. Fixing the **test period** (most recent years)
    2. Training on progressively **older** data
    3. Measuring how performance degrades as the **temporal gap** grows

    If the world were stationary, the gap would not matter. In a non-stationary
    world, older training data becomes less representative of current conditions.
    """)
    return


@app.cell
def _(
    available_models,
    compute_all_metrics,
    model_predictions,
    np,
    pd,
    plt,
    sns,
):
    # ======================================================================
    # 4. Temporal gap experiment
    # ======================================================================
    #
    # For each model we already have stored predictions. We compute metrics
    # on rolling sub-windows of the TEST split to show how performance
    # varies with time since training data ended.
    # ======================================================================

    def _temporal_gap_analysis(model_preds_dict):
        """Split the test period into yearly chunks and compute metrics."""
        results = []
        for mname, df in model_preds_dict.items():
            test_df = df[df["split"] == "test"].copy()
            if test_df.empty:
                continue
            test_df["date"] = pd.to_datetime(test_df["date"])
            test_df["year"] = test_df["date"].dt.year

            years = sorted(test_df["year"].unique())
            for yr in years:
                chunk = test_df[test_df["year"] == yr]
                if len(chunk) < 30:
                    continue
                obs = chunk["observed"].values
                pred = chunk["predicted"].values
                m = compute_all_metrics(obs, pred)
                results.append({
                    "model": mname,
                    "year": yr,
                    "nse": m["nse"],
                    "kge": m["kge"],
                    "rmse": m["rmse"],
                    "pbias": m["pbias"],
                })
        return pd.DataFrame(results)

    gap_results = _temporal_gap_analysis(model_predictions)

    if not gap_results.empty:
        _fig3, _axes3 = plt.subplots(1, 2, figsize=(14, 5))

        # NSE over time
        for mname in available_models:
            _sub = gap_results[gap_results["model"] == mname]
            if _sub.empty:
                continue
            _axes3[0].plot(_sub["year"], _sub["nse"], "o-", label=mname,
                           markersize=5)
        _axes3[0].set_xlabel("Test Year")
        _axes3[0].set_ylabel("NSE")
        _axes3[0].set_title("NSE Over Time (Test Period)")
        _axes3[0].legend()
        _axes3[0].axhline(0, color="gray", linestyle=":", alpha=0.5)

        # KGE over time
        for mname in available_models:
            _sub = gap_results[gap_results["model"] == mname]
            if _sub.empty:
                continue
            _axes3[1].plot(_sub["year"], _sub["kge"], "o-", label=mname,
                           markersize=5)
        _axes3[1].set_xlabel("Test Year")
        _axes3[1].set_ylabel("KGE")
        _axes3[1].set_title("KGE Over Time (Test Period)")
        _axes3[1].legend()
        _axes3[1].axhline(0, color="gray", linestyle=":", alpha=0.5)

        plt.tight_layout()
        plt.show()

        print("If lines trend downward, the model is degrading with temporal distance")
        print("from the training period -- a signature of non-stationarity impact.")
    else:
        print("Insufficient test data for temporal gap analysis.")
    return (gap_results,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 5. Robustness Testing Under Distribution Shift

    Now we take a more systematic approach. We train a simple model on
    **progressively older** windows and test on the same recent period, measuring
    how performance degrades with the temporal gap.

    > In practice you would retrain your full LSTM or XGBoost here. For
    > computational efficiency in this tutorial we use a lightweight linear
    > regression surrogate that demonstrates the same principle.
    """)
    return


@app.cell
def _(compute_all_metrics, model_predictions, np, pd, plt, available_models):
    # ======================================================================
    # 5. Retrain a simple model on progressively older windows
    # ======================================================================

    from sklearn.linear_model import LinearRegression as _LinearRegression

    # Use the model with the most data for the robustness experiment
    _best_model = max(available_models, key=lambda m: len(model_predictions[m]))
    _ref = model_predictions[_best_model].copy()
    _ref["date"] = pd.to_datetime(_ref["date"])
    _ref = _ref.sort_values(["basin_id", "date"]).reset_index(drop=True)

    # We will use a simple feature: day-of-year and lagged observed values
    _ref["doy"] = _ref["date"].dt.dayofyear
    _ref["doy_sin"] = np.sin(2 * np.pi * _ref["doy"] / 365.25)
    _ref["doy_cos"] = np.cos(2 * np.pi * _ref["doy"] / 365.25)
    _ref["obs_lag1"] = _ref.groupby("basin_id")["observed"].shift(1)
    _ref["obs_lag7"] = _ref.groupby("basin_id")["observed"].shift(7)
    _ref = _ref.dropna(subset=["obs_lag1", "obs_lag7"])

    # Get the latest 1/4 of the data as fixed test set
    _test_start = _ref["date"].max() - pd.Timedelta(
        days=max((_ref["date"].max() - _ref["date"].min()).days // 4, 365)
    )
    _test_data = _ref[_ref["date"] >= _test_start]

    _feature_cols = ["doy_sin", "doy_cos", "obs_lag1", "obs_lag7"]

    # Define training windows based on available data span
    _data_start = _ref["date"].min()
    _total_years = (_test_start - _data_start).days / 365.25

    # Build windows that fit within the available data
    _train_windows = []
    _gap_sizes = [
        ("Recent (0-25% gap)", 0.0, 0.25),
        ("Medium (25-50% gap)", 0.25, 0.50),
        ("Old (50-75% gap)", 0.50, 0.75),
        ("Very old (75-100% gap)", 0.75, 1.0),
    ]
    for _wlabel, _frac_start, _frac_end in _gap_sizes:
        _w_end = _test_start - pd.Timedelta(days=_frac_start * _total_years * 365.25)
        _w_start = _test_start - pd.Timedelta(days=_frac_end * _total_years * 365.25)
        if _w_start >= _data_start:
            _train_windows.append((_wlabel, _w_start, _w_end))

    robustness_rows = []
    for _label, t_start, t_end in _train_windows:
        _train = _ref[(_ref["date"] >= t_start) & (_ref["date"] < t_end)]
        if len(_train) < 30:
            continue

        X_tr = _train[_feature_cols].values
        y_tr = _train["observed"].values
        X_te = _test_data[_feature_cols].values
        y_te = _test_data["observed"].values

        _lr = _LinearRegression()
        _lr.fit(X_tr, y_tr)
        y_pred = np.maximum(_lr.predict(X_te), 0.0)

        _m = compute_all_metrics(y_te, y_pred)
        gap_days = (_test_start - t_end).days
        robustness_rows.append({
            "window": _label,
            "gap_years": gap_days / 365.25,
            "nse": _m["nse"],
            "kge": _m["kge"],
            "rmse": _m["rmse"],
        })

    robustness_df = pd.DataFrame(robustness_rows)

    if not robustness_df.empty:
        _fig4, _ax4 = plt.subplots(figsize=(10, 5))
        _x = robustness_df["gap_years"]
        _ax4.plot(_x, robustness_df["nse"], "o-", label="NSE", markersize=8)
        _ax4.plot(_x, robustness_df["kge"], "s-", label="KGE", markersize=8)
        _ax4.set_xlabel("Temporal Gap (years between training end and test start)")
        _ax4.set_ylabel("Metric Value")
        _ax4.set_title("Performance Degradation vs Temporal Gap\n(Linear Regression Surrogate)")
        _ax4.legend()
        _ax4.axhline(0, color="gray", linestyle=":", alpha=0.5)
        plt.tight_layout()
        plt.show()

        print("\nRobustness summary:")
        print(robustness_df.to_string(index=False))
    else:
        print("Not enough data to run robustness windows.")
    return (robustness_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. Comparing Model Robustness

    Different model families degrade at different rates under distribution shift.
    Physics-informed models often retain more skill because their inductive biases
    encode relationships that remain valid even when statistics change.

    We compare all available models on early vs late portions of the test set.
    """)
    return


@app.cell
def _(available_models, compute_all_metrics, model_predictions, np, pd, plt, sns):
    # ======================================================================
    # 6. Early test vs late test comparison across models
    # ======================================================================

    shift_rows = []
    for _mname in available_models:
        _df = model_predictions[_mname].copy()
        _test = _df[_df["split"] == "test"].copy()
        if _test.empty:
            continue
        _test["date"] = pd.to_datetime(_test["date"])
        _midpoint = _test["date"].median()

        for period_label, mask in [
            ("Early test", _test["date"] < _midpoint),
            ("Late test", _test["date"] >= _midpoint),
        ]:
            _chunk = _test[mask]
            if len(_chunk) < 30:
                continue
            _m = compute_all_metrics(_chunk["observed"].values,
                                     _chunk["predicted"].values)
            shift_rows.append({
                "model": _mname,
                "period": period_label,
                "nse": _m["nse"],
                "kge": _m["kge"],
            })

    shift_df = pd.DataFrame(shift_rows)

    if not shift_df.empty and len(shift_df["model"].unique()) > 0:
        _fig5, _axes5 = plt.subplots(1, 2, figsize=(14, 5))

        # NSE comparison
        sns.barplot(data=shift_df, x="model", y="nse", hue="period",
                    ax=_axes5[0], palette="colorblind")
        _axes5[0].set_title("NSE: Early vs Late Test Period")
        _axes5[0].set_ylabel("NSE")
        _axes5[0].set_xlabel("")
        _axes5[0].tick_params(axis="x", rotation=30)
        _axes5[0].axhline(0, color="gray", linestyle=":", alpha=0.5)

        # KGE comparison
        sns.barplot(data=shift_df, x="model", y="kge", hue="period",
                    ax=_axes5[1], palette="colorblind")
        _axes5[1].set_title("KGE: Early vs Late Test Period")
        _axes5[1].set_ylabel("KGE")
        _axes5[1].set_xlabel("")
        _axes5[1].tick_params(axis="x", rotation=30)
        _axes5[1].axhline(0, color="gray", linestyle=":", alpha=0.5)

        plt.tight_layout()
        plt.show()

        # Compute degradation
        _pivot_nse = shift_df.pivot(index="model", columns="period", values="nse")
        if "Early test" in _pivot_nse.columns and "Late test" in _pivot_nse.columns:
            _pivot_nse["degradation"] = _pivot_nse["Early test"] - _pivot_nse["Late test"]
            print("\nNSE degradation (early - late test, positive = model got worse):")
            print(_pivot_nse["degradation"].sort_values(ascending=False).to_string())
    else:
        print("Insufficient data for early/late test comparison.")
    return (shift_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. Visualising Distribution Shift

    Another way to see non-stationarity is to compare the **distribution** of
    observed flows in different time windows. If the training and test
    distributions diverge, models will struggle.
    """)
    return


@app.cell
def _(available_models, model_predictions, np, pd, plt, sns):
    # ======================================================================
    # 7. Distribution comparison: training vs test observed flows
    # ======================================================================

    _ref_dist = model_predictions[available_models[0]].copy()
    _ref_dist["date"] = pd.to_datetime(_ref_dist["date"])

    _train_obs = _ref_dist[_ref_dist["split"] == "train"]["observed"].values
    _test_obs = _ref_dist[_ref_dist["split"] == "test"]["observed"].values

    if len(_train_obs) > 0 and len(_test_obs) > 0:
        _fig6, _axes6 = plt.subplots(1, 3, figsize=(16, 4))

        # Histograms
        _axes6[0].hist(_train_obs, bins=50, alpha=0.6, density=True,
                       label="Train", color="steelblue")
        _axes6[0].hist(_test_obs, bins=50, alpha=0.6, density=True,
                       label="Test", color="darkorange")
        _axes6[0].set_xlabel("Observed Q (mm/d)")
        _axes6[0].set_ylabel("Density")
        _axes6[0].set_title("Flow Distribution: Train vs Test")
        _axes6[0].legend()

        # Empirical CDFs
        _sorted_tr = np.sort(_train_obs)
        _sorted_te = np.sort(_test_obs)
        _axes6[1].plot(_sorted_tr, np.linspace(0, 1, len(_sorted_tr)),
                       label="Train", linewidth=2)
        _axes6[1].plot(_sorted_te, np.linspace(0, 1, len(_sorted_te)),
                       label="Test", linewidth=2)
        _axes6[1].set_xlabel("Observed Q (mm/d)")
        _axes6[1].set_ylabel("Cumulative Probability")
        _axes6[1].set_title("Empirical CDFs")
        _axes6[1].legend()

        # Monthly means comparison
        _ref_dist["month"] = _ref_dist["date"].dt.month
        _tr_monthly = (_ref_dist[_ref_dist["split"] == "train"]
                       .groupby("month")["observed"].mean())
        _te_monthly = (_ref_dist[_ref_dist["split"] == "test"]
                       .groupby("month")["observed"].mean())
        months = range(1, 13)
        _axes6[2].bar(np.array(list(months)) - 0.2, _tr_monthly.reindex(months).values,
                      width=0.35, label="Train", color="steelblue")
        _axes6[2].bar(np.array(list(months)) + 0.2, _te_monthly.reindex(months).values,
                      width=0.35, label="Test", color="darkorange")
        _axes6[2].set_xlabel("Month")
        _axes6[2].set_ylabel("Mean Q (mm/d)")
        _axes6[2].set_title("Seasonal Cycle Shift")
        _axes6[2].set_xticks(list(months))
        _axes6[2].set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"])
        _axes6[2].legend()

        plt.tight_layout()
        plt.show()

        # Summary statistics
        print(f"Training period mean Q: {np.mean(_train_obs):.3f} mm/d")
        print(f"Test period mean Q    : {np.mean(_test_obs):.3f} mm/d")
        print(f"Shift in mean         : {np.mean(_test_obs) - np.mean(_train_obs):+.3f} mm/d")
        print(f"Training std          : {np.std(_train_obs):.3f}")
        print(f"Test std              : {np.std(_test_obs):.3f}")
    else:
        print("Insufficient train/test data for distribution comparison.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 8. Mitigation Strategies

    Non-stationarity is not a death sentence for ML in hydrology. Several
    strategies can improve robustness:

    ### 8.1 Data Augmentation

    Artificially expand the training distribution by:

    - **Adding noise** to forcing data (precipitation, temperature) to expose the
      model to a wider range of conditions
    - **Scaling precipitation** up/down to simulate wetter/drier climates
    - **Temperature offsets** to simulate warming trends
    - **Temporal jittering** to reduce overfitting to specific event timing

    ### 8.2 Domain Adaptation and Transfer Learning

    - **Fine-tuning**: Pre-train on a large, diverse dataset (e.g. CAMELS-US with 531 basins),
      then fine-tune on your target catchment with recent data
    - **Continual learning**: Periodically retrain or update model weights as new
      observations become available
    - **Multi-task learning**: Train on multiple related tasks (e.g. ET, soil moisture)
      to learn more robust internal representations

    ### 8.3 Ensemble Methods

    - **Temporal ensembles**: Train multiple models on different time windows and
      average their predictions
    - **Model diversity**: Combine fundamentally different architectures (e.g.
      XGBoost + LSTM + physics-informed model) so that failures are uncorrelated

    ### 8.4 Physics Constraints as Regularisation

    Physics-informed models are **the most promising** strategy against
    non-stationarity because physical laws (mass balance, energy balance) hold
    even when statistical patterns change:

    | Strategy | How it helps |
    |----------|-------------|
    | **Mass-conserving architectures** (MC-LSTM) | Cannot violate water balance by construction |
    | **Physics-based loss terms** | Penalise predictions that violate conservation laws |
    | **Hybrid differentiable models** | Embed process equations that remain valid under change |
    | **Constraining outputs** (e.g. Q >= 0, Q <= P) | Prevent physically impossible predictions |

    > The key insight: **physics does not change with the climate; statistics do.**
    > Models that encode physics are inherently more robust to distribution shift.
    """)
    return


@app.cell
def _(np, pd, plt):
    # ======================================================================
    # 8.5 Demonstration: data augmentation effect (synthetic)
    # ======================================================================

    rng_aug = np.random.RandomState(99)

    # Simple scenario: train a linear model with and without augmentation
    n_tr = 500
    n_te = 200
    t_tr = np.arange(n_tr)
    t_te = np.arange(n_tr, n_tr + n_te)

    # Training data (older climate)
    _precip_tr = 5.0 + 3.0 * np.sin(2 * np.pi * t_tr / 365.25) + rng_aug.normal(0, 1.5, n_tr)
    _q_tr = 0.5 * _precip_tr + 0.3 + rng_aug.normal(0, 0.5, n_tr)
    _q_tr = np.maximum(_q_tr, 0)

    # Test data (shifted climate: 20% more precipitation)
    _precip_te = 6.0 + 3.5 * np.sin(2 * np.pi * t_te / 365.25) + rng_aug.normal(0, 1.5, n_te)
    _q_te = 0.5 * _precip_te + 0.3 + rng_aug.normal(0, 0.5, n_te)
    _q_te = np.maximum(_q_te, 0)

    from sklearn.linear_model import LinearRegression as _LinearRegression

    # Model A: train without augmentation
    _lr_no_aug = _LinearRegression()
    _lr_no_aug.fit(_precip_tr.reshape(-1, 1), _q_tr)
    _pred_no_aug = np.maximum(_lr_no_aug.predict(_precip_te.reshape(-1, 1)), 0)

    # Model B: train with augmentation (add scaled versions of training data)
    _precip_aug = np.concatenate([
        _precip_tr,
        _precip_tr * 1.2 + rng_aug.normal(0, 0.3, n_tr),  # wetter climate
        _precip_tr * 0.8 + rng_aug.normal(0, 0.3, n_tr),  # drier climate
    ])
    _q_aug = np.concatenate([
        _q_tr,
        0.5 * (_precip_tr * 1.2) + 0.3 + rng_aug.normal(0, 0.5, n_tr),
        0.5 * (_precip_tr * 0.8) + 0.3 + rng_aug.normal(0, 0.5, n_tr),
    ])
    _q_aug = np.maximum(_q_aug, 0)

    _lr_aug = _LinearRegression()
    _lr_aug.fit(_precip_aug.reshape(-1, 1), _q_aug)
    _pred_aug = np.maximum(_lr_aug.predict(_precip_te.reshape(-1, 1)), 0)

    # Compare
    from src.metrics import nse as _nse_fn

    _nse_no = _nse_fn(_q_te, _pred_no_aug)
    _nse_aug = _nse_fn(_q_te, _pred_aug)

    _fig7, _ax7 = plt.subplots(figsize=(10, 5))
    _ax7.scatter(_q_te, _pred_no_aug, alpha=0.5, s=20, label=f"No augmentation (NSE={_nse_no:.3f})")
    _ax7.scatter(_q_te, _pred_aug, alpha=0.5, s=20, label=f"With augmentation (NSE={_nse_aug:.3f})")
    _lim = max(_q_te.max(), max(_pred_no_aug.max(), _pred_aug.max()))
    _ax7.plot([0, _lim], [0, _lim], "k--", alpha=0.5, label="1:1 line")
    _ax7.set_xlabel("Observed Q (mm/d)")
    _ax7.set_ylabel("Predicted Q (mm/d)")
    _ax7.set_title("Data Augmentation Improves Robustness Under Distribution Shift")
    _ax7.legend()
    plt.tight_layout()
    plt.show()

    print(f"NSE without augmentation: {_nse_no:.4f}")
    print(f"NSE with augmentation   : {_nse_aug:.4f}")
    print(f"Improvement             : {_nse_aug - _nse_no:+.4f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 9. Which Models Are Most Robust?

    Based on the experiments above and published literature, here is the expected
    robustness ranking:

    | Rank | Model Type | Robustness | Why |
    |------|-----------|------------|-----|
    | 1 | **Physics-informed / Hybrid** | Highest | Physical laws hold under change |
    | 2 | **Ensembles** | High | Diversity buffers individual failures |
    | 3 | **LSTM with diverse training** | Moderate | Implicit memory helps, but still data-dependent |
    | 4 | **Transformer / TFT** | Moderate | Attention can weight relevant patterns, but data-driven |
    | 5 | **XGBoost** | Lower | No temporal memory, fully data-driven |
    | 6 | **Simple regression** | Lowest | Strong stationarity assumption |

    > **Key finding from Kratzert et al. (2019)**: Regional LSTM models trained on
    > *many diverse basins* show better robustness than basin-specific models,
    > because diversity in training data naturally includes a wider range of
    > hydrological conditions.
    """)
    return


@app.cell
def _(available_models, compute_all_metrics, model_predictions, np, pd, plt):
    # ======================================================================
    # 9. Summary robustness table across all available models
    # ======================================================================

    summary_rows = []
    for _mname in available_models:
        _df = model_predictions[_mname]
        _test = _df[_df["split"] == "test"]
        if _test.empty:
            continue
        _obs_arr = _test["observed"].values
        _pred_arr = _test["predicted"].values
        _m = compute_all_metrics(_obs_arr, _pred_arr)

        # Compute variability: rolling 1-year NSE std
        _test_copy = _test.copy()
        _test_copy["date"] = pd.to_datetime(_test_copy["date"])
        _test_copy["year"] = _test_copy["date"].dt.year
        _yearly_nse = []
        for _yr in _test_copy["year"].unique():
            _yr_data = _test_copy[_test_copy["year"] == _yr]
            if len(_yr_data) > 30:
                from src.metrics import nse as _nse_f
                _yearly_nse.append(_nse_f(_yr_data["observed"].values,
                                           _yr_data["predicted"].values))
        _nse_std = np.std(_yearly_nse) if len(_yearly_nse) > 1 else np.nan

        summary_rows.append({
            "Model": _mname,
            "NSE (test)": _m["nse"],
            "KGE (test)": _m["kge"],
            "PBIAS (%)": _m["pbias"],
            "NSE Yearly Std": _nse_std,
        })

    robustness_summary = pd.DataFrame(summary_rows)
    if not robustness_summary.empty:
        robustness_summary = robustness_summary.sort_values("NSE Yearly Std",
                                                            ascending=True)
        print("Model Robustness Summary (sorted by NSE stability):")
        print("Lower yearly std = more stable performance over time\n")
        print(robustness_summary.to_string(index=False, float_format="%.4f"))

        # Visualization
        _fig8, _ax8 = plt.subplots(figsize=(10, 5))
        _x_pos = np.arange(len(robustness_summary))
        _ax8.bar(_x_pos - 0.15, robustness_summary["NSE (test)"], width=0.3,
                label="NSE (higher is better)", color="steelblue")
        _ax8.bar(_x_pos + 0.15, robustness_summary["NSE Yearly Std"], width=0.3,
                label="NSE Yearly Std (lower is more stable)", color="darkorange")
        _ax8.set_xticks(_x_pos)
        _ax8.set_xticklabels(robustness_summary["Model"], rotation=30,
                            ha="right")
        _ax8.set_ylabel("Value")
        _ax8.set_title("Overall Performance vs Temporal Stability")
        _ax8.legend()
        plt.tight_layout()
        plt.show()
    else:
        print("No models available for robustness summary.")
    return (robustness_summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 10. Summary and Key Takeaways

    ### What We Learned

    1. **Non-stationarity is real and pervasive** in hydrological data -- climate
       change, land-use change, and regulation all shift flow regimes over time.

    2. **Standard ML models assume stationarity** -- they learn to reproduce the
       training distribution and degrade when that distribution shifts.

    3. **The temporal gap matters** -- the further the training data is from the
       prediction period, the worse performance becomes.

    4. **Physics-informed models degrade least** because physical laws (mass
       balance, energy balance) remain valid regardless of statistical shifts.

    5. **Practical mitigation strategies** exist:
       - Data augmentation to widen the training distribution
       - Transfer learning from diverse regional datasets
       - Ensemble methods to buffer individual model failures
       - Physics constraints as the most principled approach

    ### Implications for Practice

    | Situation | Recommended Strategy |
    |-----------|---------------------|
    | Short historical record | Transfer learning from regional datasets |
    | Clear climate trend | Physics-informed models + data augmentation |
    | Operational forecasting | Ensembles with periodic retraining |
    | Research / attribution | Physics-constrained hybrid models |
    | Unknown future conditions | Conservative: physics-based model ensemble |

    > In Notebook 14 we will bring these robustness findings together with overall
    > performance metrics in the **Grand Model Comparison**.

    ---

    ## References

    - Milly, P.C.D., et al. (2008). "Stationarity is dead: Whither water management?" *Science*.
    - Kratzert, F., et al. (2019). "Toward improved predictions in ungauged basins."
      *Water Resources Research*.
    - Hoedt, P.-J., et al. (2021). "MC-LSTM: Mass-Conserving LSTM." *ICML 2021*.
    - Frame, J., et al. (2024). "Hybrid physics-ML approaches for hydrology."
    - Nearing, G., et al. (2021). "What role does hydrological science play in the
      age of machine learning?" *Water Resources Research*.
    """)
    return


if __name__ == "__main__":
    app.run()
