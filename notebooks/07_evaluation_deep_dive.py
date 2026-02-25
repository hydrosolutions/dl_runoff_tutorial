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
    # Notebook 07: Evaluation Deep Dive

    **A model with great MSE can still produce terrible hydrographs.**

    This is perhaps the most important lesson in hydrological modeling: standard
    machine learning metrics like MSE or R-squared tell you almost nothing about
    whether a model is *hydrologically useful*. A model can minimize squared errors
    by getting the average flow right while completely missing flood peaks. Another
    model might nail the timing of events but systematically overestimate baseflow.

    In this notebook, we establish the **evaluation framework** that will be used
    throughout the rest of this tutorial. We will:

    1. Understand why standard ML metrics fail for hydrology
    2. Decompose performance using hydrologically meaningful metrics (NSE, KGE, PBIAS, log-NSE)
    3. Build diagnostic visualizations that reveal *how* models fail
    4. Compare XGBoost and LSTM predictions systematically
    5. Test whether performance differences are statistically significant
    6. Create a reusable evaluation template for all subsequent notebooks

    ## Learning Objectives

    After completing this notebook, you will be able to:

    - **Interpret** NSE, KGE (and its decomposition), PBIAS, log-NSE, and FDC errors
    - **Diagnose** model failures using residual analysis, seasonal patterns, and flow regime analysis
    - **Compare** models fairly using per-basin metrics and statistical tests
    - **Apply** this evaluation framework to any model you build later in the tutorial
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Setup and Imports
    """)
    return


@app.cell
def _():
    import sys
    from pathlib import Path

    # Allow imports from the project src/ directory
    sys.path.insert(0, str(Path(__file__).parent.parent))

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import seaborn as sns
    from scipy import stats

    # Project modules
    from src.metrics import (
        nse, nse_log, kge, pbias, rmse, mae,
        peak_flow_error, flow_duration_curve, fdc_error,
        water_balance_error, compute_all_metrics,
    )
    from src.evaluation import (
        evaluate_model, compare_models,
        bootstrap_confidence_intervals, wilcoxon_test,
        best_model_per_basin,
    )
    from src.data_loader import list_available_predictions, load_predictions

    # Plotting defaults
    plt.rcParams["figure.figsize"] = (12, 5)
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    sns.set_palette("colorblind")

    print("All imports successful.")
    return (
        Path, bootstrap_confidence_intervals, compare_models,
        compute_all_metrics, evaluate_model, fdc_error,
        flow_duration_curve, kge, list_available_predictions,
        load_predictions, mae, mdates, nse, nse_log, np,
        pbias, pd, peak_flow_error, plt, rmse, sns, stats,
        water_balance_error, wilcoxon_test, best_model_per_basin,
    )


# ---------------------------------------------------------------------------
# Section 1: Load (or generate) model predictions
# ---------------------------------------------------------------------------


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. Loading Model Predictions

    We first try to load predictions saved by NB05 (XGBoost) and NB06 (LSTM) using
    the standard prediction format. If those files do not exist yet (perhaps you
    jumped ahead), we fall back to **synthetic predictions** that mimic three common
    failure modes:

    | Synthetic Model | Behaviour | What It Teaches |
    |---|---|---|
    | `xgboost_synth` | Slight high-flow bias, misses some peaks | Typical tree-model behaviour |
    | `lstm_synth` | Good overall, but timing offsets on events | Typical sequence model behaviour |
    | `biased_model` | Systematic wet bias (+15 %) | What pure volume error looks like |

    This way the notebook is **always runnable**, even before you train real models.
    """)
    return


@app.cell
def _(list_available_predictions, load_predictions, np, pd, Path):
    # ------------------------------------------------------------------
    # Try to load real predictions from NB05 / NB06
    # ------------------------------------------------------------------
    project_root = Path(__file__).parent.parent
    pred_dir = project_root / "outputs" / "predictions"

    available_models = list_available_predictions(pred_dir)
    print(f"Available saved predictions: {available_models}")

    USE_SYNTHETIC = len(available_models) == 0

    if not USE_SYNTHETIC:
        # Load whatever is available
        all_predictions = {}
        for model_name in available_models:
            try:
                all_predictions[model_name] = load_predictions(model_name, pred_dir)
                print(f"  Loaded {model_name}: {len(all_predictions[model_name]):,} rows")
            except Exception as e:
                print(f"  Could not load {model_name}: {e}")
        if len(all_predictions) == 0:
            USE_SYNTHETIC = True

    if USE_SYNTHETIC:
        print("\nNo saved predictions found. Generating synthetic data for demonstration.")
        print("(Run NB05 and NB06 first to use real model outputs.)\n")

        # -----------------------------------------------------------
        # Generate synthetic observed discharge + model predictions
        # for 8 basins, 5 years of daily data
        # -----------------------------------------------------------
        rng = np.random.RandomState(42)
        n_basins = 8
        basin_ids_list = [f"CH_{_i:04d}" for _i in range(1, n_basins + 1)]
        dates = pd.date_range("2011-01-01", "2015-12-31", freq="D")
        n_days = len(dates)

        records = []
        for bid in basin_ids_list:
            t = np.arange(n_days, dtype=float)

            # Realistic-looking discharge: seasonal cycle + events + noise
            seasonal = 2.0 + 1.5 * np.sin(2 * np.pi * (t - 80) / 365.25)
            events = np.zeros(n_days)
            event_starts = rng.choice(n_days - 10, size=25, replace=False)
            for es in event_starts:
                magnitude = rng.uniform(2, 10)
                decay = np.exp(-np.arange(10) / 2.0)
                events[es : es + 10] += magnitude * decay
            noise = rng.normal(0, 0.3, n_days)
            observed = np.maximum(seasonal + events + noise, 0.05)

            # Basin-specific scaling
            scale = rng.uniform(0.5, 3.0)
            observed *= scale

            # --- xgboost_synth: slight peak underestimation, small bias ---
            xgb_pred = observed * (1.0 + rng.normal(0.02, 0.08, n_days))
            # Dampen peaks
            high_mask = observed > np.percentile(observed, 90)
            xgb_pred[high_mask] *= rng.uniform(0.75, 0.92)
            xgb_pred = np.maximum(xgb_pred, 0.0)

            # --- lstm_synth: good overall, but 1-day timing shifts on events ---
            lstm_pred = observed * (1.0 + rng.normal(0.0, 0.06, n_days))
            # Shift some events by 1 day
            for es in event_starts[:15]:
                if es + 1 < n_days:
                    lstm_pred[es], lstm_pred[es + 1] = lstm_pred[es + 1], lstm_pred[es]
            lstm_pred = np.maximum(lstm_pred, 0.0)

            # --- biased_model: systematic +15% wet bias ---
            biased_pred = observed * (1.15 + rng.normal(0.0, 0.07, n_days))
            biased_pred = np.maximum(biased_pred, 0.0)

            # Assign test split to last 2 years, validation to year before that
            split_labels = np.where(
                dates >= "2014-01-01", "test",
                np.where(dates >= "2013-01-01", "val", "train"),
            )

            for _pred_vals, model_name in [
                (xgb_pred, "xgboost_synth"),
                (lstm_pred, "lstm_synth"),
                (biased_pred, "biased_model"),
            ]:
                for _i in range(n_days):
                    records.append({
                        "basin_id": bid,
                        "date": dates[_i],
                        "observed": observed[_i],
                        "predicted": _pred_vals[_i],
                        "split": split_labels[_i],
                        "model": model_name,
                    })

        synth_df = pd.DataFrame(records)
        all_predictions = {}
        for _m in ["xgboost_synth", "lstm_synth", "biased_model"]:
            all_predictions[_m] = synth_df[synth_df["model"] == _m].drop(columns=["model"]).reset_index(drop=True)
            print(f"  Generated {_m}: {len(all_predictions[_m]):,} rows, "
                  f"{all_predictions[_m]['basin_id'].nunique()} basins")

    model_names = list(all_predictions.keys())
    print(f"\nModels available for evaluation: {model_names}")
    return all_predictions, model_names, USE_SYNTHETIC, pred_dir, project_root


# ---------------------------------------------------------------------------
# Section 2: Metrics Deep Dive
# ---------------------------------------------------------------------------


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 2. Hydrological Metrics Deep Dive

    Standard machine learning uses MSE, RMSE, or R-squared. These are *necessary*
    but **not sufficient** for hydrology. Here is why, and what to use instead.

    ### 2.1 Nash-Sutcliffe Efficiency (NSE) -- The Workhorse

    $$\text{NSE} = 1 - \frac{\sum (Q_{obs} - Q_{pred})^2}{\sum (Q_{obs} - \overline{Q_{obs}})^2}$$

    **Interpretation:**

    | NSE Range | Meaning |
    |---|---|
    | NSE = 1.0 | Perfect prediction |
    | NSE > 0.7 | Generally considered "good" in hydrology |
    | NSE = 0.0 | No better than predicting the long-term mean |
    | NSE < 0.0 | Worse than the mean -- the model is harmful |

    **Limitations:** NSE is dominated by high flows because it uses *squared* errors.
    A model can have NSE = 0.85 while completely failing during low-flow periods.
    This is a problem if you care about drought assessment or environmental flows.
    """)
    return


@app.cell
def _(all_predictions, compute_all_metrics, model_names, np, pd):
    # Compute overall test-set metrics for each model
    summary_rows = []
    for _m in model_names:
        _df_m = all_predictions[_m]
        _test_m = _df_m[_df_m["split"] == "test"]
        _obs = _test_m["observed"].values
        _pred = _test_m["predicted"].values
        metrics = compute_all_metrics(_obs, _pred)
        metrics["model"] = _m
        summary_rows.append(metrics)

    summary_df = pd.DataFrame(summary_rows).set_index("model")

    # Display a nicely formatted table
    display_cols = ["nse", "nse_log", "kge", "kge_r", "kge_alpha", "kge_beta",
                    "pbias", "rmse", "mae", "peak_error_top10", "water_balance_error"]
    summary_display = summary_df[display_cols].round(3)
    print("=== Overall Test-Set Metrics ===\n")
    print(summary_display.to_string())
    return summary_df, summary_display


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 KGE Decomposition -- Understanding *Why* a Model Fails

    The Kling-Gupta Efficiency decomposes performance into three interpretable
    components:

    $$\text{KGE} = 1 - \sqrt{(r - 1)^2 + (\alpha - 1)^2 + (\beta - 1)^2}$$

    Where:

    | Component | Formula | What It Tells You |
    |---|---|---|
    | **r** (correlation) | Pearson correlation | Timing and shape of hydrograph |
    | **alpha** (variability) | $\sigma_{pred} / \sigma_{obs}$ | Does the model capture flow variability? alpha < 1 = too smooth |
    | **beta** (bias) | $\mu_{pred} / \mu_{obs}$ | Volume bias. beta > 1 = wet bias |

    This decomposition is extremely powerful for diagnosis. For example:
    - **r = 0.95, alpha = 0.7, beta = 1.0** tells you the model has good timing and
      no bias but is *too smooth* -- it is underestimating variability (damping peaks).
    - **r = 0.80, alpha = 1.0, beta = 1.15** tells you the model captures variability
      but has a 15% wet bias and imperfect timing.
    """)
    return


@app.cell
def _(all_predictions, kge, model_names, np, plt):
    # KGE decomposition bar chart
    fig_kge, axes_kge = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)

    components = ["r", "alpha", "beta"]
    component_labels = ["r (correlation)", "alpha (variability)", "beta (bias)"]
    component_ideals = [1.0, 1.0, 1.0]

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for _ax, comp, label, ideal in zip(axes_kge, components, component_labels, component_ideals):
        _values = []
        for _m in model_names:
            _df_m = all_predictions[_m]
            _test_m = _df_m[_df_m["split"] == "test"]
            kge_result = kge(_test_m["observed"].values, _test_m["predicted"].values)
            _values.append(kge_result[comp])

        _bars = _ax.bar(model_names, _values, color=colors[: len(model_names)], edgecolor="black", linewidth=0.5)
        _ax.axhline(ideal, color="black", linestyle="--", linewidth=1, label=f"Ideal = {ideal}")
        _ax.set_title(label, fontsize=12, fontweight="bold")
        _ax.set_ylabel(comp)
        _ax.tick_params(axis="x", rotation=30)
        _ax.legend(fontsize=9)

    fig_kge.suptitle("KGE Decomposition: What Each Model Gets Right (and Wrong)",
                     fontsize=13, fontweight="bold", y=1.02)
    fig_kge.tight_layout()
    plt.show()
    return (fig_kge,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.3 Percent Bias (PBIAS) -- Volume Error Direction

    $$\text{PBIAS} = 100 \times \frac{\sum (Q_{pred} - Q_{obs})}{\sum Q_{obs}}$$

    - **PBIAS > 0**: The model overestimates total volume (wet bias).
    - **PBIAS < 0**: The model underestimates total volume (dry bias).
    - **PBIAS = 0**: Perfect volume balance.

    A model with NSE = 0.9 but PBIAS = +20% is producing too much water. In water
    resource management, this matters enormously -- overestimating yield leads to
    over-allocation.

    ### 2.4 Log-NSE -- Caring About Low Flows

    $$\text{log-NSE} = 1 - \frac{\sum (\log Q_{obs} - \log Q_{pred})^2}{\sum (\log Q_{obs} - \overline{\log Q_{obs}})^2}$$

    By applying a log transform before computing NSE, low flows receive much more
    weight. This metric is essential when you care about:

    - **Environmental flows** (minimum flows for aquatic ecosystems)
    - **Drought assessment** (water scarcity planning)
    - **Baseflow estimation** (groundwater recharge)
    """)
    return


@app.cell
def _(all_predictions, model_names, nse, nse_log, np, plt):
    # Side-by-side: NSE vs log-NSE to show the difference
    fig_nse, ax_nse = plt.subplots(figsize=(8, 5))

    _nse_vals = []
    log_nse_vals = []
    for _m in model_names:
        _df_m = all_predictions[_m]
        _test_m = _df_m[_df_m["split"] == "test"]
        _obs = _test_m["observed"].values
        _pred = _test_m["predicted"].values
        _nse_vals.append(nse(_obs, _pred))
        log_nse_vals.append(nse_log(_obs, _pred))

    _x = np.arange(len(model_names))
    _width = 0.35

    bars1 = ax_nse.bar(_x - _width / 2, _nse_vals, _width, label="NSE (emphasizes high flows)",
                       color="#4C72B0", edgecolor="black", linewidth=0.5)
    bars2 = ax_nse.bar(_x + _width / 2, log_nse_vals, _width, label="log-NSE (emphasizes low flows)",
                       color="#DD8452", edgecolor="black", linewidth=0.5)

    ax_nse.set_xticks(_x)
    ax_nse.set_xticklabels(model_names, rotation=20)
    ax_nse.set_ylabel("Metric Value")
    ax_nse.set_title("NSE vs log-NSE: Different Metrics Tell Different Stories",
                     fontsize=12, fontweight="bold")
    ax_nse.legend(fontsize=10)
    ax_nse.axhline(0.0, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)

    # Add value labels on _bars
    for bar in list(bars1) + list(bars2):
        height = bar.get_height()
        ax_nse.annotate(f"{height:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)

    fig_nse.tight_layout()
    plt.show()
    return (fig_nse,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.5 Peak Flow Errors -- Critical for Flood Forecasting

    For flood warning, the top 10 or top 20 highest flow days are what matter most.
    A model with great overall NSE can still badly miss the biggest events:

    $$\text{Peak Error} = \frac{1}{N} \sum_{i=1}^{N} \frac{|Q_{pred,i} - Q_{obs,i}|}{Q_{obs,i}} \times 100\%$$

    (computed only for the N largest observed flow events)

    ### 2.6 Flow Duration Curves -- The Full Flow Regime

    A Flow Duration Curve (FDC) plots streamflow against exceedance probability. It
    captures the *entire distribution* of flows, not just summary statistics. Comparing
    the observed and predicted FDCs reveals:

    - Whether the model captures the frequency of high flows (left tail)
    - Whether mid-range flows are reproduced correctly
    - Whether low flows / baseflow are realistic (right tail)

    ### 2.7 Water Balance Error -- Does the Model Conserve Mass?

    Water in should (approximately) equal water out. If the model predicts
    significantly more or less total discharge than observed, something fundamental
    is wrong. This is equivalent to PBIAS but framed as a physical constraint.

    ### 2.8 Rating Curve Uncertainty -- How Accurate Is "Observed" Discharge?

    A critical but often overlooked point: **observed discharge is itself uncertain.**
    Stream gauges measure water level (stage), not discharge directly. The conversion
    uses a **rating curve** -- an empirical relationship between stage and discharge
    that is calibrated from occasional manual flow measurements.

    Sources of rating curve uncertainty include:

    - **Extrapolation beyond measured flows**: Rating curves are typically calibrated
      up to moderate floods. Extreme peaks are extrapolated, sometimes with errors
      of 20-50% or more.
    - **Temporal instability**: Channel geometry changes over time (erosion,
      vegetation, ice), shifting the stage-discharge relationship.
    - **Backwater effects**: Downstream obstructions (ice jams, confluences,
      vegetation) can alter the relationship locally.
    - **Low-flow measurement**: At very low flows, measurement uncertainty is high
      relative to the flow magnitude.

    **What does this mean for evaluation?**

    - An NSE of 1.0 is not physically achievable -- even a "perfect" model cannot
      reproduce errors in the observed data.
    - McMillan et al. (2012) found typical rating curve uncertainties of 10-25% for
      medium flows and up to 40-50% for high flows.
    - When comparing models, differences in NSE of less than ~0.02-0.05 may be
      within observational uncertainty and should not be over-interpreted.
    - Consider reporting confidence intervals (see `bootstrap_confidence_intervals`
      in `src/evaluation.py`) and statistical tests (see the Wilcoxon test in
      Notebook 14) rather than single-point metric values.
    """)
    return


@app.cell
def _(all_predictions, flow_duration_curve, model_names, np, plt):
    # Flow Duration Curve comparison
    fig_fdc, ax_fdc = plt.subplots(figsize=(10, 6))

    colors_fdc = ["black", "#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    # Use data from one representative basin for a cleaner plot
    first_model = model_names[0]
    test_data = all_predictions[first_model]
    test_data = test_data[test_data["split"] == "test"]
    first_basin = test_data["basin_id"].unique()[0]

    # Observed FDC
    obs_basin = test_data[test_data["basin_id"] == first_basin]["observed"].values
    exc_obs, fdc_obs = flow_duration_curve(obs_basin)
    ax_fdc.semilogy(exc_obs * 100, fdc_obs, color="black", linewidth=2.5,
                    label="Observed", zorder=5)

    # Predicted FDCs for each model
    for _idx, _m in enumerate(model_names):
        _df_m = all_predictions[_m]
        _test_m = _df_m[(_df_m["split"] == "test") & (_df_m["basin_id"] == first_basin)]
        _pred_vals = _test_m["predicted"].values
        exc_pred, fdc_pred = flow_duration_curve(_pred_vals)
        ax_fdc.semilogy(exc_pred * 100, fdc_pred, linewidth=1.5,
                        label=_m, color=colors_fdc[(_idx % (len(colors_fdc) - 1)) + 1], linestyle="--")

    ax_fdc.set_xlabel("Exceedance Probability (%)", fontsize=11)
    ax_fdc.set_ylabel("Discharge (mm/day)", fontsize=11)
    ax_fdc.set_title(f"Flow Duration Curves -- Basin {first_basin} (Test Period)",
                     fontsize=12, fontweight="bold")
    ax_fdc.legend(fontsize=10)
    ax_fdc.set_xlim(0, 100)

    # Annotate flow regimes
    ax_fdc.axvspan(0, 10, alpha=0.08, color="red", label="_nolegend_")
    ax_fdc.axvspan(90, 100, alpha=0.08, color="blue", label="_nolegend_")
    ax_fdc.text(5, ax_fdc.get_ylim()[1] * 0.5, "High\nflows", ha="center",
                fontsize=9, color="red", alpha=0.7)
    ax_fdc.text(95, ax_fdc.get_ylim()[0] * 2, "Low\nflows", ha="center",
                fontsize=9, color="blue", alpha=0.7)

    fig_fdc.tight_layout()
    plt.show()
    return (fig_fdc, first_basin)


# ---------------------------------------------------------------------------
# Section 3: Diagnostic Visualizations
# ---------------------------------------------------------------------------


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. Diagnostic Visualizations

    Numbers alone do not tell the full story. Visualizations reveal *patterns*
    in model errors that metrics can miss. We build four key diagnostic plots:

    1. **Hydrograph comparison** -- observed vs predicted time series
    2. **Scatter plots with density** -- predicted vs observed, coloured by point density
    3. **Residual analysis** -- are errors random or systematic?
    4. **Seasonal error patterns** -- monthly box plots of residuals
    """)
    return


@app.cell
def _(all_predictions, first_basin, mdates, model_names, nse, np, plt):
    # ---- 3.1 Hydrograph comparison (one basin, test period) ----
    n_models = len(model_names)
    fig_hydro, axes_hydro = plt.subplots(n_models, 1, figsize=(14, 3.5 * n_models),
                                          sharex=True, sharey=True)
    if n_models == 1:
        axes_hydro = [axes_hydro]

    colors_hydro = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    for _idx, _m in enumerate(model_names):
        _ax = axes_hydro[_idx]
        _df_m = all_predictions[_m]
        basin_test = _df_m[(_df_m["split"] == "test") & (_df_m["basin_id"] == first_basin)].copy()
        basin_test = basin_test.sort_values("date")

        _ax.plot(basin_test["date"], basin_test["observed"], color="black",
                linewidth=1.0, label="Observed", alpha=0.85)
        _ax.fill_between(basin_test["date"], 0, basin_test["observed"],
                        color="black", alpha=0.08)
        _ax.plot(basin_test["date"], basin_test["predicted"],
                color=colors_hydro[_idx % len(colors_hydro)],
                linewidth=0.9, label=_m, alpha=0.85)

        # Compute NSE for this basin + model
        basin_nse = nse(basin_test["observed"].values, basin_test["predicted"].values)
        _ax.set_title(f"{_m}  |  NSE = {basin_nse:.3f}", fontsize=11, fontweight="bold")
        _ax.set_ylabel("Q (mm/day)")
        _ax.legend(loc="upper right", fontsize=9)
        _ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%_m"))
        _ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))

    axes_hydro[-1].set_xlabel("Date")
    fig_hydro.suptitle(f"Hydrograph Comparison -- Basin {first_basin}",
                       fontsize=13, fontweight="bold", y=1.01)
    fig_hydro.tight_layout()
    plt.show()
    return (fig_hydro,)


@app.cell
def _(all_predictions, first_basin, model_names, np, plt, sns):
    # ---- 3.2 Scatter plots with density colouring ----
    n_models_sc = len(model_names)
    fig_scatter, axes_scatter = plt.subplots(1, n_models_sc,
                                              figsize=(5 * n_models_sc, 5),
                                              sharey=True)
    if n_models_sc == 1:
        axes_scatter = [axes_scatter]

    for _idx, _m in enumerate(model_names):
        _ax = axes_scatter[_idx]
        _df_m = all_predictions[_m]
        _test_m = _df_m[_df_m["split"] == "test"]
        _obs = _test_m["observed"].values
        _pred = _test_m["predicted"].values

        # Hexbin for density colouring
        hb = _ax.hexbin(_obs, _pred, gridsize=40, cmap="YlOrRd", mincnt=1,
                        linewidths=0.1)

        # 1:1 line
        _lims = [0, max(np.percentile(_obs, 99.5), np.percentile(_pred, 99.5))]
        _ax.plot(_lims, _lims, "k--", linewidth=1, label="1:1 line")

        _ax.set_xlim(0, _lims[1])
        _ax.set_ylim(0, _lims[1])
        _ax.set_xlabel("Observed Q (mm/day)")
        if _idx == 0:
            _ax.set_ylabel("Predicted Q (mm/day)")
        _ax.set_title(_m, fontsize=11, fontweight="bold")
        _ax.legend(fontsize=9)
        _ax.set_aspect("equal")

    fig_scatter.suptitle("Scatter Plots: Predicted vs Observed (All Basins, Test Period)",
                         fontsize=13, fontweight="bold", y=1.02)
    fig_scatter.tight_layout()
    plt.show()
    return (fig_scatter,)


@app.cell
def _(all_predictions, model_names, np, pd, plt, sns):
    # ---- 3.3 Residual analysis ----
    fig_resid, axes_resid = plt.subplots(1, len(model_names),
                                          figsize=(5 * len(model_names), 4.5),
                                          sharey=True)
    if len(model_names) == 1:
        axes_resid = [axes_resid]

    for _idx, _m in enumerate(model_names):
        _ax = axes_resid[_idx]
        _df_m = all_predictions[_m]
        _test_m = _df_m[_df_m["split"] == "test"]
        _obs = _test_m["observed"].values
        _pred = _test_m["predicted"].values
        residuals = _pred - _obs

        _ax.scatter(_obs, residuals, alpha=0.15, s=3, color="#4C72B0")
        _ax.axhline(0, color="black", linestyle="--", linewidth=1)

        # Add a LOWESS smoother to reveal systematic patterns
        # Use a simple binned mean instead for speed
        bins = np.percentile(_obs[~np.isnan(_obs)], np.linspace(0, 100, 30))
        bin_centers = []
        bin_means = []
        for _i in range(len(bins) - 1):
            _mask = (_obs >= bins[_i]) & (_obs < bins[_i + 1])
            if _mask.sum() > 5:
                bin_centers.append((bins[_i] + bins[_i + 1]) / 2)
                bin_means.append(np.mean(residuals[_mask]))
        _ax.plot(bin_centers, bin_means, color="red", linewidth=2, label="Binned mean")

        _ax.set_xlabel("Observed Q (mm/day)")
        if _idx == 0:
            _ax.set_ylabel("Residual (Pred - Obs)")
        _ax.set_title(_m, fontsize=11, fontweight="bold")
        _ax.legend(fontsize=9)

    fig_resid.suptitle("Residual Analysis: Are Errors Random or Systematic?",
                       fontsize=13, fontweight="bold", y=1.02)
    fig_resid.tight_layout()
    plt.show()
    return (fig_resid,)


@app.cell
def _(all_predictions, model_names, np, pd, plt, sns):
    # ---- 3.4 Seasonal error patterns (monthly box plots) ----
    fig_seasonal, axes_seasonal = plt.subplots(1, len(model_names),
                                                figsize=(5 * len(model_names), 5),
                                                sharey=True)
    if len(model_names) == 1:
        axes_seasonal = [axes_seasonal]

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for _idx, _m in enumerate(model_names):
        _ax = axes_seasonal[_idx]
        _df_m = all_predictions[_m].copy()
        _test_m = _df_m[_df_m["split"] == "test"].copy()
        _test_m["date"] = pd.to_datetime(_test_m["date"])
        _test_m["month"] = _test_m["date"].dt.month
        _test_m["residual"] = _test_m["predicted"] - _test_m["observed"]

        sns.boxplot(data=_test_m, x="month", y="residual", ax=_ax,
                    fliersize=1, linewidth=0.8, color="#4C72B0", flierprops=dict(alpha=0.3))
        _ax.axhline(0, color="red", linestyle="--", linewidth=1)
        _ax.set_xticklabels(month_names, fontsize=8)
        _ax.set_xlabel("Month")
        if _idx == 0:
            _ax.set_ylabel("Residual (Pred - Obs)")
        _ax.set_title(_m, fontsize=11, fontweight="bold")

    fig_seasonal.suptitle("Seasonal Error Patterns: Monthly Residual Box Plots (Test Period)",
                          fontsize=13, fontweight="bold", y=1.02)
    fig_seasonal.tight_layout()
    plt.show()
    return (fig_seasonal,)


# ---------------------------------------------------------------------------
# Section 4: Error Decomposition by Flow Regime
# ---------------------------------------------------------------------------


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. Error Decomposition -- When and Where Does Each Model Fail?

    A single metric hides the diversity of model behaviour across flow conditions.
    Here we partition the test data into flow regimes and evaluate each model
    separately on:

    - **High flows** (above the 90th percentile) -- flood events
    - **Mid flows** (10th--90th percentile) -- normal conditions
    - **Low flows** (below the 10th percentile) -- drought / baseflow

    We also examine:

    - **Rising limbs** vs **falling limbs** (timing errors)
    - **Seasonal performance** (summer vs winter)
    """)
    return


@app.cell
def _(all_predictions, compute_all_metrics, model_names, np, pd, plt):
    # Compute metrics by flow regime for each model
    regime_results = []

    for _m in model_names:
        _df_m = all_predictions[_m]
        _test_m = _df_m[_df_m["split"] == "test"]
        _obs = _test_m["observed"].values
        _pred = _test_m["predicted"].values

        # Define thresholds
        p10 = np.percentile(_obs[~np.isnan(_obs)], 10)
        p90 = np.percentile(_obs[~np.isnan(_obs)], 90)

        regimes = {
            "Low (< P10)": _obs < p10,
            "Mid (P10-P90)": (_obs >= p10) & (_obs <= p90),
            "High (> P90)": _obs > p90,
        }

        for regime_name, _mask in regimes.items():
            if _mask.sum() > 10:
                _m_dict = compute_all_metrics(_obs[_mask], _pred[_mask])
                _m_dict["model"] = _m
                _m_dict["regime"] = regime_name
                _m_dict["n_samples"] = int(_mask.sum())
                regime_results.append(_m_dict)

    regime_df = pd.DataFrame(regime_results)

    # Display as a pivot table
    for metric_name in ["nse", "pbias", "rmse"]:
        pivot = regime_df.pivot(index="model", columns="regime", values=metric_name)
        # Reorder columns
        col_order = ["Low (< P10)", "Mid (P10-P90)", "High (> P90)"]
        pivot = pivot[[c for c in col_order if c in pivot.columns]]
        print(f"\n{metric_name.upper()} by Flow Regime:")
        print(pivot.round(3).to_string())

    return (regime_df,)


@app.cell
def _(regime_df, model_names, np, plt):
    # Visualize regime performance
    fig_regime, axes_regime = plt.subplots(1, 3, figsize=(15, 5), sharey=False)

    metrics_to_plot = [("nse", "NSE"), ("pbias", "PBIAS (%)"), ("rmse", "RMSE")]
    regime_order = ["Low (< P10)", "Mid (P10-P90)", "High (> P90)"]

    for _ax, (_metric_key, _metric_label) in zip(axes_regime, metrics_to_plot):
        _x = np.arange(len(regime_order))
        _width = 0.8 / len(model_names)

        for _i, _m in enumerate(model_names):
            _model_data = regime_df[regime_df["model"] == _m]
            _values = []
            for regime in regime_order:
                _row = _model_data[_model_data["regime"] == regime]
                _values.append(_row[_metric_key].values[0] if len(_row) > 0 else np.nan)

            _bars = _ax.bar(_x + _i * _width - 0.4 + _width / 2, _values, _width,
                         label=_m, edgecolor="black", linewidth=0.3)

        _ax.set_xticks(_x)
        _ax.set_xticklabels(regime_order, fontsize=9, rotation=15)
        _ax.set_ylabel(_metric_label)
        _ax.set_title(_metric_label, fontsize=11, fontweight="bold")
        if _metric_key == "nse":
            _ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)
        if _metric_key == "pbias":
            _ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)
        _ax.legend(fontsize=8)

    fig_regime.suptitle("Performance by Flow Regime (Test Period)",
                        fontsize=13, fontweight="bold", y=1.02)
    fig_regime.tight_layout()
    plt.show()
    return (fig_regime,)


@app.cell
def _(all_predictions, compute_all_metrics, model_names, np, pd, plt):
    # Rising vs falling limb analysis
    limb_results = []

    for _m in model_names:
        _df_m = all_predictions[_m]
        _test_m = _df_m[_df_m["split"] == "test"].copy()
        _test_m = _test_m.sort_values(["basin_id", "date"])

        _obs = _test_m["observed"].values
        _pred = _test_m["predicted"].values

        # Compute daily change in observed flow
        delta_q = np.diff(_obs, prepend=_obs[0])
        rising = delta_q > 0
        falling = delta_q <= 0

        for limb_name, _mask in [("Rising limb", rising), ("Falling limb", falling)]:
            if _mask.sum() > 10:
                _m_dict = compute_all_metrics(_obs[_mask], _pred[_mask])
                _m_dict["model"] = _m
                _m_dict["limb"] = limb_name
                limb_results.append(_m_dict)

    limb_df = pd.DataFrame(limb_results)

    print("\nNSE by Hydrograph Limb:")
    pivot_limb = limb_df.pivot(index="model", columns="limb", values="nse")
    print(pivot_limb.round(3).to_string())

    print("\nRMSE by Hydrograph Limb:")
    pivot_limb_rmse = limb_df.pivot(index="model", columns="limb", values="rmse")
    print(pivot_limb_rmse.round(3).to_string())
    return (limb_df,)


@app.cell
def _(all_predictions, compute_all_metrics, model_names, np, pd, plt, sns):
    # Seasonal performance: summer (Apr-Sep) vs winter (Oct-Mar)
    seasonal_results = []

    for _m in model_names:
        _df_m = all_predictions[_m]
        _test_m = _df_m[_df_m["split"] == "test"].copy()
        _test_m["date"] = pd.to_datetime(_test_m["date"])
        _test_m["month"] = _test_m["date"].dt.month

        _obs = _test_m["observed"].values
        _pred = _test_m["predicted"].values
        months = _test_m["month"].values

        seasons = {
            "Summer (Apr-Sep)": (months >= 4) & (months <= 9),
            "Winter (Oct-Mar)": (months < 4) | (months > 9),
        }

        for season_name, _mask in seasons.items():
            if _mask.sum() > 10:
                _m_dict = compute_all_metrics(_obs[_mask], _pred[_mask])
                _m_dict["model"] = _m
                _m_dict["season"] = season_name
                seasonal_results.append(_m_dict)

    seasonal_df = pd.DataFrame(seasonal_results)

    # Plot seasonal NSE and PBIAS
    fig_season, (ax_s1, ax_s2) = plt.subplots(1, 2, figsize=(12, 5))

    season_order = ["Summer (Apr-Sep)", "Winter (Oct-Mar)"]

    for _metric_key, _metric_label, _ax in [("nse", "NSE", ax_s1), ("pbias", "PBIAS (%)", ax_s2)]:
        _x = np.arange(len(season_order))
        _width = 0.8 / len(model_names)

        for _i, _m in enumerate(model_names):
            _model_data = seasonal_df[seasonal_df["model"] == _m]
            _values = []
            for s in season_order:
                _row = _model_data[_model_data["season"] == s]
                _values.append(_row[_metric_key].values[0] if len(_row) > 0 else np.nan)
            _ax.bar(_x + _i * _width - 0.4 + _width / 2, _values, _width,
                   label=_m, edgecolor="black", linewidth=0.3)

        _ax.set_xticks(_x)
        _ax.set_xticklabels(season_order, fontsize=10)
        _ax.set_ylabel(_metric_label)
        _ax.set_title(f"Seasonal {_metric_label}", fontsize=11, fontweight="bold")
        _ax.legend(fontsize=9)
        _ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)

    fig_season.suptitle("Seasonal Performance Comparison (Test Period)",
                        fontsize=13, fontweight="bold", y=1.02)
    fig_season.tight_layout()
    plt.show()
    return (fig_season, seasonal_df)


# ---------------------------------------------------------------------------
# Section 5: Spatial Performance Analysis
# ---------------------------------------------------------------------------


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 5. Spatial Performance Analysis

    Models rarely perform equally well across all basins. Understanding *where*
    a model succeeds and fails is crucial for deciding whether it is appropriate for
    a given application.

    We compute per-basin metrics and look for patterns:

    - Which basins are easy/hard for each model?
    - Do XGBoost and LSTM struggle on the same basins?
    - What basin characteristics (aridity, size, snow fraction) correlate with performance?
    """)
    return


@app.cell
def _(all_predictions, evaluate_model, model_names, np, pd, plt, sns):
    # Compute per-basin metrics for each model
    per_basin_metrics = {}

    for _m in model_names:
        _df_m = all_predictions[_m]
        _test_m = _df_m[_df_m["split"] == "test"]
        basin_metrics = evaluate_model(
            _test_m["observed"].values,
            _test_m["predicted"].values,
            _test_m["basin_id"].values,
        )
        per_basin_metrics[_m] = basin_metrics

    # Build a combined table: basins _x models for NSE
    nse_comparison = pd.DataFrame()
    for _m in model_names:
        nse_comparison[_m] = per_basin_metrics[_m]["nse"]

    nse_comparison = nse_comparison.sort_values(model_names[0], ascending=False)

    print("=== Per-Basin NSE (sorted by first model) ===\n")
    print(nse_comparison.round(3).to_string())
    return per_basin_metrics, nse_comparison


@app.cell
def _(model_names, nse_comparison, np, plt, sns):
    # Heatmap of per-basin NSE across models
    fig_heat, ax_heat = plt.subplots(figsize=(max(6, len(model_names) * 2), max(4, len(nse_comparison) * 0.5 + 1)))

    sns.heatmap(nse_comparison.round(2), annot=True, cmap="RdYlGn", center=0.5,
                vmin=0, vmax=1, linewidths=0.5, fmt=".2f", ax=ax_heat,
                cbar_kws={"label": "NSE"})

    ax_heat.set_title("Per-Basin NSE Across Models (Test Period)",
                      fontsize=12, fontweight="bold")
    ax_heat.set_ylabel("Basin ID")
    ax_heat.set_xlabel("Model")
    fig_heat.tight_layout()
    plt.show()
    return (fig_heat,)


@app.cell
def _(model_names, nse_comparison, np, plt):
    # Per-basin comparison: scatter plot of Model A vs Model B NSE
    if len(model_names) >= 2:
        _m_a = model_names[0]
        _m_b = model_names[1]

        fig_basin_scatter, ax_bs = plt.subplots(figsize=(6, 6))

        _nse_a = nse_comparison[_m_a].values
        _nse_b = nse_comparison[_m_b].values

        ax_bs.scatter(_nse_a, _nse_b, s=60, c="#4C72B0", edgecolors="black",
                      linewidth=0.5, zorder=5)

        # 1:1 line
        _lims = [min(min(_nse_a), min(_nse_b)) - 0.05, 1.0]
        ax_bs.plot(_lims, _lims, "k--", linewidth=1, label="1:1 line")

        # Label each point with basin ID
        for _i, basin_id in enumerate(nse_comparison.index):
            ax_bs.annotate(basin_id, (_nse_a[_i], _nse_b[_i]),
                          fontsize=7, textcoords="offset points",
                          xytext=(4, 4), alpha=0.7)

        # Count wins
        n_a_better = (_nse_a > _nse_b).sum()
        n_b_better = (_nse_b > _nse_a).sum()
        ax_bs.fill_between(_lims, _lims, _lims[1], alpha=0.06, color="blue",
                          label=f"{_m_b} better: {n_b_better} basins")
        ax_bs.fill_between(_lims, _lims[0], _lims, alpha=0.06, color="red",
                          label=f"{_m_a} better: {n_a_better} basins")

        ax_bs.set_xlabel(f"{_m_a} NSE", fontsize=11)
        ax_bs.set_ylabel(f"{_m_b} NSE", fontsize=11)
        ax_bs.set_title(f"Per-Basin NSE: {_m_a} vs {_m_b}", fontsize=12, fontweight="bold")
        ax_bs.legend(fontsize=9)
        ax_bs.set_aspect("equal")
        ax_bs.set_xlim(_lims)
        ax_bs.set_ylim(_lims)

        fig_basin_scatter.tight_layout()
        plt.show()
    else:
        print("Need at least 2 models for per-basin scatter comparison.")
    return


@app.cell
def _(all_predictions, model_names, np, pd, per_basin_metrics, plt, sns):
    # Synthetic basin characteristics for correlation analysis
    # (In a real scenario, these come from CAMELS-CH attribute files)
    basins = per_basin_metrics[model_names[0]].index.tolist()
    rng_attr = np.random.RandomState(123)

    basin_attrs = pd.DataFrame({
        "basin_id": basins,
        "aridity_index": rng_attr.uniform(0.3, 2.5, len(basins)),
        "area_km2": rng_attr.uniform(10, 500, len(basins)),
        "mean_elevation_m": rng_attr.uniform(400, 2500, len(basins)),
        "snow_fraction": rng_attr.uniform(0.0, 0.6, len(basins)),
    }).set_index("basin_id")

    # Correlate basin attributes with model performance (NSE)
    print("=== Correlation Between Basin Attributes and Model NSE ===\n")
    for _m in model_names:
        _nse_vals = per_basin_metrics[_m]["nse"]
        joined = basin_attrs.join(_nse_vals.rename("nse"), how="inner")
        print(f"\n{_m}:")
        for attr in ["aridity_index", "area_km2", "mean_elevation_m", "snow_fraction"]:
            if len(joined) > 3:
                corr = joined[attr].corr(joined["nse"])
                print(f"  {attr:25s}  r = {corr:+.3f}")
            else:
                print(f"  {attr:25s}  insufficient data")

    return (basin_attrs,)


# ---------------------------------------------------------------------------
# Section 6: Statistical Significance
# ---------------------------------------------------------------------------


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. Statistical Significance Testing

    When we see that LSTM has NSE = 0.82 and XGBoost has NSE = 0.78, is the
    difference **real** or could it be due to chance? Two tools help us answer this:

    ### Bootstrap Confidence Intervals

    We resample the test data with replacement many times, computing NSE/KGE for
    each resample. This gives us a distribution of metric values and a confidence
    interval. If the confidence intervals of two models do not overlap, the
    difference is likely real.

    ### Wilcoxon Signed-Rank Test

    A non-parametric test for paired data. We compute per-basin NSE for both
    models and test whether the distribution of differences is significantly
    different from zero. This is more appropriate than a t-test because metric
    distributions are often skewed.

    **Important caveat:** Statistical significance is not the same as practical
    significance. A model that is "significantly" better by 0.01 NSE may not
    justify the extra complexity in an operational setting.
    """)
    return


@app.cell
def _(all_predictions, bootstrap_confidence_intervals, model_names, np, pd, plt):
    # Bootstrap confidence intervals for each model
    ci_results = {}
    print("=== Bootstrap 95% Confidence Intervals (1000 resamples) ===\n")

    for _m in model_names:
        _df_m = all_predictions[_m]
        _test_m = _df_m[_df_m["split"] == "test"]
        ci = bootstrap_confidence_intervals(
            _test_m["observed"].values,
            _test_m["predicted"].values,
            n_bootstrap=1000,
            ci=0.95,
            seed=42,
        )
        ci_results[_m] = ci
        print(f"{_m}:")
        print(f"  NSE = {ci['nse_mean']:.3f}  [{ci['nse_lower']:.3f}, {ci['nse_upper']:.3f}]")
        print(f"  KGE = {ci['kge_mean']:.3f}  [{ci['kge_lower']:.3f}, {ci['kge_upper']:.3f}]")
        print()

    # Visualize confidence intervals
    fig_ci, (ax_ci1, ax_ci2) = plt.subplots(1, 2, figsize=(12, 5))

    y_pos = np.arange(len(model_names))

    for _ax, metric_prefix, _metric_label in [
        (ax_ci1, "nse", "NSE"),
        (ax_ci2, "kge", "KGE"),
    ]:
        means = [ci_results[_m][f"{metric_prefix}_mean"] for _m in model_names]
        lowers = [ci_results[_m][f"{metric_prefix}_lower"] for _m in model_names]
        uppers = [ci_results[_m][f"{metric_prefix}_upper"] for _m in model_names]

        errors_low = [_m - l for _m, l in zip(means, lowers)]
        errors_high = [u - _m for _m, u in zip(means, uppers)]

        _ax.barh(y_pos, means, xerr=[errors_low, errors_high],
                color="#4C72B0", edgecolor="black", linewidth=0.5,
                capsize=4, error_kw={"linewidth": 1.5})
        _ax.set_yticks(y_pos)
        _ax.set_yticklabels(model_names)
        _ax.set_xlabel(_metric_label)
        _ax.set_title(f"{_metric_label} with 95% CI", fontsize=11, fontweight="bold")

        # Add value labels
        for _i, mean in enumerate(means):
            _ax.text(mean + 0.005, _i, f"{mean:.3f}", va="center", fontsize=9)

    fig_ci.suptitle("Bootstrap Confidence Intervals (Test Period)",
                    fontsize=13, fontweight="bold", y=1.02)
    fig_ci.tight_layout()
    plt.show()
    return (ci_results, fig_ci)


@app.cell
def _(model_names, np, per_basin_metrics, plt, wilcoxon_test):
    # Wilcoxon signed-rank test: pairwise model comparisons
    print("=== Wilcoxon Signed-Rank Test (Per-Basin NSE) ===\n")

    if len(model_names) >= 2:
        # Get the common set of basins across all models
        common_basins = set(per_basin_metrics[model_names[0]].index)
        for _m in model_names[1:]:
            common_basins &= set(per_basin_metrics[_m].index)
        common_basins = sorted(common_basins)

        print(f"Number of basins in common: {len(common_basins)}\n")

        # Pairwise comparisons
        comparisons = []
        for _i in range(len(model_names)):
            for j in range(_i + 1, len(model_names)):
                _m_a = model_names[_i]
                _m_b = model_names[j]

                _nse_a = per_basin_metrics[_m_a].loc[common_basins, "nse"].values
                _nse_b = per_basin_metrics[_m_b].loc[common_basins, "nse"].values

                try:
                    result = wilcoxon_test(_nse_a, _nse_b, alpha=0.05)
                    median_diff = np.median(_nse_b - _nse_a)
                    sig_str = "YES" if result["significant"] else "NO"

                    print(f"{_m_a} vs {_m_b}:")
                    print(f"  Wilcoxon statistic = {result['statistic']:.1f}")
                    print(f"  p-value = {result['p_value']:.4f}")
                    print(f"  Significant at alpha=0.05? {sig_str}")
                    print(f"  Median NSE difference ({_m_b} - {_m_a}) = {median_diff:+.4f}")
                    print()
                except ValueError as e:
                    print(f"{_m_a} vs {_m_b}: Could not perform test -- {e}\n")
    else:
        print("Need at least 2 models for Wilcoxon test.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Interpreting the Wilcoxon test:**

    - **p < 0.05**: There is statistically significant evidence that the two models
      perform differently across basins. But check the *magnitude* of the difference
      -- a median NSE improvement of 0.005 is statistically significant with enough
      basins but hydrologically meaningless.

    - **p >= 0.05**: We cannot conclude the models are different. This does not mean
      they are the same -- we may simply lack statistical power (too few basins).

    **Practical significance rule of thumb:** An NSE improvement of less than 0.02--0.03
    is generally not operationally meaningful, regardless of the p-value.
    """)
    return


# ---------------------------------------------------------------------------
# Section 7: Systematic XGBoost vs LSTM Comparison
# ---------------------------------------------------------------------------


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. Systematic Model Comparison

    We now bring all pieces together into a comprehensive comparison table.

    The question is not simply "which model has the highest NSE?" but rather:

    - Which model is best *overall*?
    - Which model is best for *high flows* vs *low flows*?
    - Which model is best for *each basin*?
    - When is the complexity of deep learning justified over simpler tree-based methods?
    """)
    return


@app.cell
def _(all_predictions, compute_all_metrics, model_names, np, pd):
    # Build comprehensive comparison table
    comparison_rows = []

    for _m in model_names:
        _df_m = all_predictions[_m]
        _test_m = _df_m[_df_m["split"] == "test"]
        _obs = _test_m["observed"].values
        _pred = _test_m["predicted"].values

        _row = compute_all_metrics(_obs, _pred)
        _row["model"] = _m

        # Add some extra summary stats
        _row["n_test_days"] = len(_test_m)
        _row["n_basins"] = _test_m["basin_id"].nunique()

        comparison_rows.append(_row)

    comparison_table = pd.DataFrame(comparison_rows).set_index("model")

    # Reorder columns for readability
    priority_cols = [
        "nse", "nse_log", "kge", "kge_r", "kge_alpha", "kge_beta",
        "pbias", "rmse", "mae", "peak_error_top10",
        "water_balance_error",
        "fdc_0.0_0.1", "fdc_0.1_0.9", "fdc_0.9_1.0",
        "n_basins", "n_test_days",
    ]
    available_cols = [c for c in priority_cols if c in comparison_table.columns]
    comparison_table = comparison_table[available_cols]

    print("=== Comprehensive Model Comparison (Test Period) ===\n")
    print(comparison_table.round(3).to_string())
    return (comparison_table,)


@app.cell
def _(comparison_table, model_names, np, plt):
    # Radar chart of key metrics (normalized to [0, 1])
    metrics_radar = ["nse", "nse_log", "kge", "kge_r", "kge_alpha"]
    labels = ["NSE", "log-NSE", "KGE", "KGE-r", "KGE-alpha"]

    # Get _values and normalize to 0-1 range (using min=0, max=1 for most metrics)
    values_dict = {}
    for _m in model_names:
        vals = []
        for metric in metrics_radar:
            v = comparison_table.loc[_m, metric]
            # Clip to [0, 1] for display
            vals.append(max(0, min(1, v)))
        values_dict[_m] = vals

    # Create radar chart
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig_radar, ax_radar = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    colors_radar = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    for _idx, _m in enumerate(model_names):
        vals = values_dict[_m] + values_dict[_m][:1]
        ax_radar.plot(angles, vals, "o-", linewidth=2, label=_m,
                     color=colors_radar[_idx % len(colors_radar)])
        ax_radar.fill(angles, vals, alpha=0.1,
                     color=colors_radar[_idx % len(colors_radar)])

    ax_radar.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=10)
    ax_radar.set_ylim(0, 1)
    ax_radar.set_title("Model Performance Radar Chart\n(Closer to edge = better)",
                       fontsize=12, fontweight="bold", pad=20)
    ax_radar.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)

    fig_radar.tight_layout()
    plt.show()
    return (fig_radar,)


@app.cell
def _(model_names, np, per_basin_metrics, pd):
    # Best model per basin analysis
    if len(model_names) >= 2:
        nse_per_basin = pd.DataFrame()
        for _m in model_names:
            nse_per_basin[_m] = per_basin_metrics[_m]["nse"]

        best_model_col = nse_per_basin.idxmax(axis=1)
        best_value_col = nse_per_basin.max(axis=1)

        best_per_basin = pd.DataFrame({
            "best_model": best_model_col,
            "best_nse": best_value_col,
        })

        # Add each model's NSE for reference
        for _m in model_names:
            best_per_basin[f"nse_{_m}"] = nse_per_basin[_m]

        print("=== Best Model Per Basin (by NSE) ===\n")
        print(best_per_basin.round(3).to_string())

        print("\n--- Summary ---")
        for _m in model_names:
            count = (best_model_col == _m).sum()
            print(f"  {_m}: best in {count}/{len(best_model_col)} basins")
    else:
        print("Need at least 2 models for best-per-basin analysis.")
        best_per_basin = pd.DataFrame()
    return (best_per_basin,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Model Selection Guide

    Based on our analysis, here is a practical framework for choosing between
    XGBoost and LSTM (or similar models):

    | Criterion | Prefer XGBoost | Prefer LSTM |
    |---|---|---|
    | **Data availability** | Small datasets (<5 years) | Large datasets (>10 years, multiple basins) |
    | **Temporal patterns** | Weak memory effects (arid basins) | Strong memory (snow, groundwater) |
    | **Interpretability** | Need SHAP / feature importance | Accuracy is the priority |
    | **Training time** | Minutes | Hours to days (GPU recommended) |
    | **Target flow regime** | Baseflow / low flows | Flood peaks / events |
    | **Operational context** | Quick prototyping, frequent retraining | Long-term forecasting system |

    **Key insight from the literature (Kratzert et al., 2019):** LSTMs tend to
    outperform traditional and tree-based models most strongly when trained on
    *many basins simultaneously* -- they can transfer hydrological knowledge
    between catchments. On single-basin problems with limited data, the advantage
    often disappears.
    """)
    return


# ---------------------------------------------------------------------------
# Section 8: Reusable Evaluation Framework
# ---------------------------------------------------------------------------


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 8. Reusable Evaluation Framework

    Every model in this tutorial series produces predictions in the **same standard
    format**. This allows us to use the exact same evaluation code everywhere.

    ### Standard Prediction Format

    All prediction files are saved as parquet files with these columns:

    | Column | Type | Description |
    |---|---|---|
    | `basin_id` | str | Catchment identifier |
    | `date` | datetime | Date of the prediction |
    | `observed` | float | Observed discharge (mm/day) |
    | `predicted` | float | Model-predicted discharge (mm/day) |
    | `split` | str | One of `"train"`, `"val"`, `"test"` |

    Files are saved to `outputs/predictions/{model_name}.parquet`.

    ### How to Use This in Later Notebooks

    In any future notebook, after generating predictions, you can evaluate them with
    just a few lines:

    ```python
    from src.data_loader import save_predictions, load_predictions
    from src.evaluation import evaluate_model, compare_models
    from src.metrics import compute_all_metrics

    # Save predictions
    save_predictions(basin_ids, dates, obs, pred, splits,
                     model_name="my_new_model")

    # Quick evaluation
    metrics = compute_all_metrics(obs_test, pred_test)
    print(f"NSE = {metrics['nse']:.3f}, KGE = {metrics['kge']:.3f}")

    # Per-basin evaluation
    basin_metrics = evaluate_model(obs, pred, basin_ids)

    # Compare ALL models saved so far
    comparison = compare_models("outputs/predictions/")
    ```

    In **NB14 (Grand Comparison)**, we will load predictions from *every* model
    notebook (NB04 through NB13) and produce a unified comparison across all
    architectures.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Demonstration: the evaluate-and-compare workflow

    Below we show how `compare_models()` and `evaluate_model()` work with the
    predictions we have loaded (or generated) in this notebook:
    """)
    return


@app.cell
def _(all_predictions, evaluate_model, model_names, np, pd):
    # Demonstrate the reusable evaluation workflow
    print("--- Step 1: Per-basin evaluation for one model ---\n")

    example_model = model_names[0]
    df_ex = all_predictions[example_model]
    test_ex = df_ex[df_ex["split"] == "test"]

    basin_metrics_demo = evaluate_model(
        test_ex["observed"].values,
        test_ex["predicted"].values,
        test_ex["basin_id"].values,
    )
    print(basin_metrics_demo[["nse", "kge", "pbias", "rmse"]].round(3).to_string())

    print(f"\n--- Step 2: Median NSE across basins = {basin_metrics_demo['nse'].median():.3f} ---")
    print(f"--- Step 2: Mean KGE across basins = {basin_metrics_demo['kge'].mean():.3f} ---")

    print("\n--- Step 3: This same workflow applies to NB08, NB09, NB10, ... NB14 ---")
    return (basin_metrics_demo,)


# ---------------------------------------------------------------------------
# Section 9: Summary
# ---------------------------------------------------------------------------


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 9. Summary and Key Takeaways

    ### What We Learned

    1. **Standard ML metrics (MSE, R-squared) are insufficient for hydrology.**
       NSE, KGE, PBIAS, log-NSE, and FDC analysis each reveal different aspects of
       model performance. Always use multiple metrics.

    2. **KGE decomposition is your diagnostic superpower.**
       When a model performs poorly, the KGE components (r, alpha, beta) tell you
       *why*: is it a timing issue, a variability issue, or a bias issue?

    3. **Visualizations reveal what numbers hide.**
       Hydrographs, scatter plots, residual analysis, and seasonal patterns show
       systematic errors that aggregate metrics can mask.

    4. **Performance varies across flow regimes.**
       A model can be excellent for mid-flows but terrible for peaks or baseflow.
       Evaluate across regimes, not just overall.

    5. **Statistical significance is not practical significance.**
       Use bootstrap CIs and Wilcoxon tests, but always interpret in the context of
       how much the improvement matters for your application.

    6. **The evaluation framework is reusable.**
       The standard prediction format and evaluation functions established here will
       be used in every subsequent notebook, culminating in NB14's grand comparison.

    ### Evaluation Checklist for Any Hydrological Model

    Use this checklist every time you evaluate a new model:

    - [ ] Compute NSE, KGE (with decomposition), PBIAS, log-NSE
    - [ ] Check peak flow errors (top-10 or top-20 events)
    - [ ] Compare flow duration curves (observed vs predicted)
    - [ ] Plot hydrographs for representative basins
    - [ ] Check residuals for systematic patterns
    - [ ] Evaluate seasonal and flow-regime-specific performance
    - [ ] Compute per-basin metrics and check spatial patterns
    - [ ] If comparing models: bootstrap CIs + Wilcoxon test
    - [ ] Save predictions in the standard parquet format

    ### What's Next

    In **Phase 3**, we move to modern architectures:

    - **NB08 (Optional):** Temporal Fusion Transformer (TFT) and TiDE -- attention
      mechanisms for time series
    - **NB09 (Optional):** TSMixer and Mamba -- the latest in efficient sequence
      modeling
    - **NB10 (Core):** Physics-Informed Deep Learning -- incorporating conservation
      laws and process knowledge into neural networks

    The evaluation framework from this notebook will be applied to every new
    architecture, ensuring a fair and consistent comparison.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## References

    - **Nash, J.E. and Sutcliffe, J.V.** (1970). "River flow forecasting through
      conceptual models. Part I -- A discussion of principles." *Journal of
      Hydrology*, 10(3), 282--290.

    - **Gupta, H.V., Kling, H., Yilmaz, K.K. and Martinez, G.F.** (2009).
      "Decomposition of the mean squared error and NSE performance criteria:
      Implications for improving hydrological modelling." *Journal of Hydrology*,
      377(1-2), 80--91.

    - **Kling, H., Fuchs, M. and Paulin, M.** (2012). "Runoff conditions in the
      upper Danube basin under an ensemble of climate change scenarios." *Journal
      of Hydrology*, 424--425, 264--277.

    - **Kratzert, F., Klotz, D., Brenner, C., Schulz, K. and Herrnegger, M.**
      (2018). "Rainfall-runoff modelling using Long Short-Term Memory (LSTM)
      networks." *Hydrology and Earth System Sciences*, 22(11), 6005--6022.

    - **Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S. and
      Nearing, G.** (2019). "Towards learning universal, regional, and local
      hydrological behaviors via machine learning applied to large-sample
      datasets." *Hydrology and Earth System Sciences*, 23(12), 5089--5110.
    """)
    return


if __name__ == "__main__":
    app.run()
