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
    # Notebook 14: Grand Model Comparison

    Compare saved predictions for a dataset and verification lead on shared
    test dates. Use the metrics and hydrographs to find where a model changes
    performance across catchments and flow regimes. A synthetic demonstration
    is available before you train any models.

    ## Learning Objectives

    After completing this notebook, you will:

    1. **Compare eligible models** across hydrological metrics
    2. **Assess statistical significance** of performance differences
    3. **Understand regime-dependent behaviour** (high, mid, low flows)
    4. **Build a decision framework** for choosing the right model
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. Setup and Dynamic Model Loading
    """)
    return


@app.cell
def _():
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import seaborn as sns
    from scipy import stats

    # -- project imports --
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from src.metrics import (
        nse, kge, rmse, mae, pbias, peak_flow_error,
        flow_duration_curve, compute_all_metrics,
    )
    from src.evaluation import (
        evaluate_model,
        compare_models,
        paired_nse_block_bootstrap,
        best_model_per_basin,
    )
    from src.visualization import (
        plot_hydrograph_comparison,
        plot_fdc_comparison,
        plot_scatter,
        plot_radar_chart,
        plot_metric_boxplots,
    )

    # Plotting defaults
    plt.rcParams["figure.figsize"] = (10, 5)
    plt.rcParams["figure.dpi"] = 100
    import seaborn as sns
    sns.set_style("whitegrid")
    np.random.seed(42)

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
        paired_nse_block_bootstrap,
        compare_models,
        compute_all_metrics,
        evaluate_model,
        best_model_per_basin,
        flow_duration_curve,
        kge,
        mae,
        mcolors,
        np,
        nse,
        pbias,
        pd,
        peak_flow_error,
        plot_fdc_comparison,
        plot_hydrograph_comparison,
        plot_metric_boxplots,
        plot_radar_chart,
        plot_scatter,
        plt,
        rmse,
        sns,
        stats,
        sys,
    )


@app.cell
def _(PREDICTIONS_DIR, np, pd):
    from src.data_loader import load_predictions as _load_predictions
    from src.evaluation import align_test_predictions as _align_test_predictions

    cohorts = {}
    for _path in sorted(PREDICTIONS_DIR.glob("*.parquet")):
        try:
            _frame = _load_predictions(_path.stem, PREDICTIONS_DIR)
            _dataset = _frame.attrs.get("dataset")
            _lead = _frame.attrs.get("lead_days")
            if not isinstance(_dataset, str) or not _dataset or type(_lead) is not int or _lead < 0:
                print(f"Skipping {_path.name}: rerun its notebook to record dataset and lead.")
                continue
            _valid = _align_test_predictions({_path.stem: _frame})
            if not _valid or len(_valid[_path.stem]) < 30:
                print(f"Skipping {_path.name}: fewer than 30 usable test basin–dates.")
                continue
            _label = f"{_dataset} · {_lead} day lead"
            cohorts.setdefault(_label, {}).update(_valid)
        except (OSError, ValueError) as _error:
            print(f"Skipping {_path.name}: {_error}")

    # Use exactly the same generated observations for every demo model.
    _rng = np.random.default_rng(42)
    _dates = pd.date_range("2000-01-01", "2014-12-31")
    _index = pd.MultiIndex.from_product(
        [[f"demo_{i:02d}" for i in range(8)], _dates], names=["basin_id", "date"]
    )
    _demo = _index.to_frame(index=False)
    _season = 3.0 + 2.5 * np.sin(2 * np.pi * _demo["date"].dt.dayofyear / 365.25)
    _demo["observed"] = np.maximum(
        _season + _rng.exponential(0.7, len(_demo)) + _rng.normal(0, 0.6, len(_demo)), 0
    )
    _demo["split"] = np.where(_demo["date"] < "2010-01-01", "train", "test")
    _demo.loc[_demo["date"].between("2010-01-01", "2011-12-31"), "split"] = "val"
    cohorts["Synthetic demonstration · 0 day lead"] = {
        f"demo_model_{i}": _demo.assign(
            predicted=np.maximum(_demo["observed"] + _rng.normal(0, noise, len(_demo)), 0)
        )
        for i, noise in enumerate((0.6, 0.9, 1.3), start=1)
    }
    return (cohorts,)


@app.cell
def _(cohorts, mo):
    _options = sorted(cohorts)
    cohort_choice = mo.ui.dropdown(_options, value=_options[0], label="Dataset and lead")
    cohort_choice
    return (cohort_choice,)


@app.cell
def _(cohort_choice, cohorts, mo):
    from src.evaluation import select_aligned_predictions as _select_aligned_predictions

    _name = cohort_choice.value
    _models = cohorts[_name]
    _core = ["hbv_light", "xgboost_regional", "lstm_regional", "xgboost_single", "lstm_single"]
    _order = [name for name in _core if name in _models] + sorted(_models.keys() - set(_core))
    all_predictions = _select_aligned_predictions({name: _models[name] for name in _order})
    _excluded = sorted(_models.keys() - all_predictions.keys())
    MODEL_NAMES = sorted(all_predictions)
    N_MODELS = len(MODEL_NAMES)
    _support = next(iter(all_predictions.values()))
    _status = (
        f"**{_name}**. {N_MODELS} model(s) on {_support['basin_id'].nunique()} "
        f"shared basins and {len(_support):,} shared test basin–dates."
    )
    if _excluded:
        _status += " Fewer than 30 shared test basin–dates for: " + ", ".join(_excluded) + "."
    mo.md(_status)
    return MODEL_NAMES, N_MODELS, all_predictions


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 2. Comprehensive Metrics Table

    Each score uses the same test basin–dates and observed values for the selected
    dataset and lead. Lead 0 describes same-day prediction using historical
    forcing. Legacy files without that provenance can be refreshed by rerunning
    their notebooks. The generated demo illustrates metrics with artificial
    prediction errors. The table gives the core baselines first priority when
    finding shared dates; the message above reports omitted models.
    """)
    return


@app.cell
def _(MODEL_NAMES, all_predictions, compute_all_metrics, np, pd):
    # ======================================================================
    # 2. Compute metrics for all models
    # ======================================================================

    metrics_rows = []
    per_basin_metrics = {}  # model -> DataFrame indexed by basin_id

    for _mname in MODEL_NAMES:
        df = all_predictions[_mname]
        test = df[df["split"] == "test"]
        if test.empty:
            continue

        # Overall metrics
        _obs = test["observed"].values
        _pred = test["predicted"].values
        _m = compute_all_metrics(_obs, _pred)
        _m["model"] = _mname
        _m["n_basins"] = test["basin_id"].nunique()
        _m["n_test_samples"] = len(test)
        metrics_rows.append(_m)

        # Per-basin metrics
        basin_rows = []
        for _bid in test["basin_id"].unique():
            _bdf = test[test["basin_id"] == _bid]
            if len(_bdf) < 30:
                continue
            bm = compute_all_metrics(_bdf["observed"].values, _bdf["predicted"].values)
            bm["basin_id"] = _bid
            bm["model"] = _mname
            basin_rows.append(bm)
        if basin_rows:
            per_basin_metrics[_mname] = pd.DataFrame(basin_rows)

    metrics_table = pd.DataFrame(metrics_rows).set_index("model")

    # Reorder columns for readability
    _priority = ["nse", "kge", "rmse", "mae", "pbias", "peak_error_top10",
                 "water_balance_error", "nse_log", "n_basins", "n_test_samples"]
    _existing = [c for c in _priority if c in metrics_table.columns]
    _remaining = [c for c in metrics_table.columns if c not in _existing]
    metrics_table = metrics_table[_existing + _remaining]

    print("=" * 80)
    print("COMPREHENSIVE MODEL METRICS (Test Split)")
    print("=" * 80)
    print(metrics_table[_existing].round(4).to_string())
    return metrics_table, per_basin_metrics


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. Uncertainty in a paired comparison

    As in Notebook 07, we use the same test dates for both models and resample
    consecutive dates together. This 30-day block interval describes the mean
    per-basin NSE difference across time for the matched gauges. Use Notebook
    07 to check sensitivity to block length.
    """)
    return


@app.cell
def _(MODEL_NAMES, all_predictions, mo, paired_nse_block_bootstrap):
    mo.stop(len(MODEL_NAMES) < 2, mo.md("This cohort needs two models for a paired interval."))

    _regional_pair = ("xgboost_regional", "lstm_regional")
    _baseline, _candidate = _regional_pair if set(_regional_pair) <= set(MODEL_NAMES) else MODEL_NAMES[:2]
    try:
        _ci = paired_nse_block_bootstrap(all_predictions[_baseline], all_predictions[_candidate])
    except ValueError as _error:
        print(_error)
    else:
        print(f"{_candidate} minus {_baseline}, mean per-basin NSE gain: {_ci['gain']:+.4f}")
        print(f"95% interval: [{_ci['lower']:+.4f}, {_ci['upper']:+.4f}]")
        print(f"{_ci['basins']} shared gauges and {_ci['days']:,} days in complete 30-day blocks")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. Per-Basin Analysis

    Which model is best for each basin? And what catchment characteristics
    predict which model wins?
    """)
    return


@app.cell
def _(MODEL_NAMES, np, pd, per_basin_metrics, plt, sns):
    # ======================================================================
    # 4. Best model per basin
    # ======================================================================

    if len(per_basin_metrics) >= 2:
        # Build basin x model NSE matrix
        # Use dropna(thresh=2) to keep basins with at least 2 models
        _basin_nse = {}
        for _mname, _bdf in per_basin_metrics.items():
            _basin_nse[_mname] = _bdf.set_index("basin_id")["nse"]
        _basin_df = pd.DataFrame(_basin_nse).dropna(thresh=2)

        if not _basin_df.empty:
            _basin_df["best_model"] = _basin_df.idxmax(axis=1)
            _basin_df["best_nse"] = _basin_df.max(axis=1, numeric_only=True)

            # Count how often each model wins
            _win_counts = _basin_df["best_model"].value_counts()

            _fig_wins, _axes_wins = plt.subplots(1, 2, figsize=(14, 5))

            # Pie chart of wins
            _axes_wins[0].pie(
                _win_counts.values,
                labels=_win_counts.index,
                autopct="%1.0f%%",
                colors=sns.color_palette("colorblind", len(_win_counts)),
            )
            _axes_wins[0].set_title("Best Model per Basin (NSE)")

            # Box plot of per-basin NSE by model
            _models_in_df = [m for m in MODEL_NAMES if m in _basin_df.columns]
            _melted = _basin_df[_models_in_df].melt(var_name="Model", value_name="NSE")
            _melted = _melted.dropna()
            sns.boxplot(data=_melted, x="Model", y="NSE", ax=_axes_wins[1],
                        palette="colorblind")
            _axes_wins[1].set_title("Per-Basin NSE Distribution")
            _axes_wins[1].tick_params(axis="x", rotation=30)
            _axes_wins[1].axhline(0, color="gray", linestyle=":", alpha=0.5)

            plt.tight_layout()
            plt.show()

            print("Best model counts:")
            print(_win_counts.to_string())
        else:
            print("No overlapping basins across models.")
    else:
        print("Need at least 2 models for per-basin comparison.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 5. Regime-Dependent Analysis

    Model performance often varies dramatically between flow regimes. We split
    observations into high, mid, and low flows and compute metrics for each.
    """)
    return


@app.cell
def _(MODEL_NAMES, all_predictions, compute_all_metrics, np, pd, plt, sns):
    # ======================================================================
    # 5. Regime-dependent performance
    # ======================================================================

    regime_rows = []
    for _mname in MODEL_NAMES:
        _test = all_predictions[_mname]
        _test = _test[_test["split"] == "test"]
        if _test.empty:
            continue
        _obs = _test["observed"].values
        _pred = _test["predicted"].values

        # Define flow thresholds based on observed percentiles
        q10 = np.percentile(_obs, 10)
        q90 = np.percentile(_obs, 90)

        for regime_name, mask in [
            ("Low flow (<P10)", _obs <= q10),
            ("Mid flow (P10-P90)", (_obs > q10) & (_obs <= q90)),
            ("High flow (>P90)", _obs > q90),
        ]:
            if mask.sum() < 10:
                continue
            _m = compute_all_metrics(_obs[mask], _pred[mask])
            regime_rows.append({
                "model": _mname,
                "regime": regime_name,
                "nse": _m["nse"],
                "kge": _m["kge"],
                "rmse": _m["rmse"],
                "pbias": _m["pbias"],
            })

    regime_df = pd.DataFrame(regime_rows)

    if not regime_df.empty:
        _fig_regime, _axes_regime = plt.subplots(1, 3, figsize=(16, 5))

        for idx, metric in enumerate(["nse", "kge", "rmse"]):
            sns.barplot(
                data=regime_df,
                x="regime",
                y=metric,
                hue="model",
                ax=_axes_regime[idx],
                palette="colorblind",
            )
            _axes_regime[idx].set_title(f"{metric.upper()} by Flow Regime")
            _axes_regime[idx].set_xlabel("")
            _axes_regime[idx].tick_params(axis="x", rotation=20)
            if metric in ("nse", "kge"):
                _axes_regime[idx].axhline(0, color="gray", linestyle=":",
                                          alpha=0.5)
            _axes_regime[idx].legend(fontsize=8)

        plt.tight_layout()
        plt.show()

        print("Flow regime analysis complete.")
        print("Most models struggle most with LOW flows (baseflow recession dynamics).")
    else:
        print("Insufficient data for regime analysis.")
    return (regime_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. Non-Stationarity Robustness

    Drawing on the findings from Notebook 13, we show how each model handles the
    early vs late test period split (a proxy for distribution shift).
    """)
    return


@app.cell
def _(MODEL_NAMES, all_predictions, compute_all_metrics, np, pd, plt, sns):
    # ======================================================================
    # 6. Non-stationarity: early vs late test performance
    # ======================================================================

    nonstat_rows = []
    for _mname in MODEL_NAMES:
        _test = all_predictions[_mname]
        _test = _test[_test["split"] == "test"].copy()
        if _test.empty:
            continue
        _test["date"] = pd.to_datetime(_test["date"])
        _mid = _test["date"].median()

        for label, date_mask in [
            ("Early test", _test["date"] < _mid),
            ("Late test", _test["date"] >= _mid),
        ]:
            _chunk = _test[date_mask]
            if len(_chunk) < 30:
                continue
            _m = compute_all_metrics(_chunk["observed"].values,
                                     _chunk["predicted"].values)
            nonstat_rows.append({
                "model": _mname,
                "period": label,
                "nse": _m["nse"],
                "kge": _m["kge"],
            })

    nonstat_df = pd.DataFrame(nonstat_rows)

    if not nonstat_df.empty:
        _fig_ns, _ax_ns = plt.subplots(figsize=(10, 5))

        # Compute degradation for each model
        _pivot = nonstat_df.pivot(index="model", columns="period", values="nse")
        if "Early test" in _pivot.columns and "Late test" in _pivot.columns:
            _pivot["degradation"] = _pivot["Early test"] - _pivot["Late test"]
            _pivot = _pivot.sort_values("degradation", ascending=True)

            colors = ["#d62728" if d > 0 else "#2ca02c"
                      for d in _pivot["degradation"]]
            _ax_ns.barh(_pivot.index, _pivot["degradation"], color=colors)
            _ax_ns.set_xlabel("NSE Degradation (Early - Late Test)")
            _ax_ns.set_title("Temporal Robustness: NSE Degradation\n"
                            "(Positive = got worse, Negative = got better)")
            _ax_ns.axvline(0, color="black", linewidth=0.8)
            plt.tight_layout()
            plt.show()

            print("Models sorted by robustness (least degradation first):")
            print(_pivot[["Early test", "Late test", "degradation"]].round(4).to_string())
    else:
        print("Insufficient data for non-stationarity comparison.")
    return (nonstat_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. Visualisation Gallery

    A comprehensive set of diagnostic plots for cross-model comparison.
    """)
    return


@app.cell
def _(MODEL_NAMES, N_MODELS, metrics_table, np, plt, plot_radar_chart):
    # ======================================================================
    # 7a. Radar chart
    # ======================================================================

    # Select metrics that are meaningful for radar comparison
    # Normalise so that higher = better and all are on [0, 1] scale
    _radar_metrics = ["nse", "kge", "nse_log"]
    _available_radar = [m for m in _radar_metrics if m in metrics_table.columns]

    if len(_available_radar) >= 3 and N_MODELS >= 2:
        # Also add inverted RMSE and |PBIAS| as "lower is better" metrics
        _radar_data = {}
        _metric_labels = list(_available_radar)

        # Add inverted error metrics if available
        if "rmse" in metrics_table.columns:
            _metric_labels.append("1-norm(RMSE)")
        if "pbias" in metrics_table.columns:
            _metric_labels.append("1-norm(|PBIAS|)")

        for _mname in MODEL_NAMES:
            if _mname not in metrics_table.index:
                continue
            vals = []
            for _m in _available_radar:
                v = metrics_table.loc[_mname, _m]
                # Clip to [0, 1] for radar display
                vals.append(max(0, min(1, v)))

            if "rmse" in metrics_table.columns:
                _rmse_vals = metrics_table["rmse"]
                _norm_rmse = (metrics_table.loc[_mname, "rmse"] - _rmse_vals.min()) / (
                    _rmse_vals.max() - _rmse_vals.min() + 1e-8)
                vals.append(max(0, 1 - _norm_rmse))

            if "pbias" in metrics_table.columns:
                _pbias_vals = metrics_table["pbias"].abs()
                _norm_pbias = (abs(metrics_table.loc[_mname, "pbias"]) - _pbias_vals.min()) / (
                    _pbias_vals.max() - _pbias_vals.min() + 1e-8)
                vals.append(max(0, 1 - _norm_pbias))

            _radar_data[_mname] = vals

        fig_radar, ax_radar = plot_radar_chart(
            _radar_data,
            metric_names=_metric_labels,
        )
        ax_radar.set_title("Multi-Metric Radar Comparison\n(higher = better)", y=1.1)
        plt.show()
    else:
        print("Need >= 3 metrics and >= 2 models for radar chart.")
    return


@app.cell
def _(MODEL_NAMES, all_predictions, np, pd, plt, sns):
    # ======================================================================
    # 7b. Metric heatmap
    # ======================================================================

    # Per-basin NSE heatmap: basins (rows) x models (columns)
    _heatmap_data = {}
    for _mname in MODEL_NAMES:
        _test = all_predictions[_mname]
        _test = _test[_test["split"] == "test"]
        _basin_nse_list = {}
        for _bid in sorted(_test["basin_id"].unique()):
            _bdf = _test[_test["basin_id"] == _bid]
            if len(_bdf) > 30:
                from src.metrics import nse as _nse_fn
                _basin_nse_list[_bid] = _nse_fn(_bdf["observed"].values,
                                                 _bdf["predicted"].values)
        _heatmap_data[_mname] = _basin_nse_list

    _heatmap_df = pd.DataFrame(_heatmap_data)

    if not _heatmap_df.empty and len(_heatmap_df.columns) >= 2:
        _fig_hm, _ax_hm = plt.subplots(figsize=(max(8, 2 * len(MODEL_NAMES)), 6))
        sns.heatmap(
            _heatmap_df,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            center=0.5,
            vmin=0,
            vmax=1,
            linewidths=0.5,
            ax=_ax_hm,
        )
        _ax_hm.set_title("Per-Basin NSE Heatmap")
        _ax_hm.set_xlabel("Model")
        _ax_hm.set_ylabel("Basin")
        plt.tight_layout()
        plt.show()
    else:
        print("Need >= 2 models for heatmap.")
    return


@app.cell
def _(MODEL_NAMES, all_predictions, np, pd, plt, plot_fdc_comparison):
    # ======================================================================
    # 7c. Flow duration curve comparison
    # ======================================================================

    # Use first basin for FDC demonstration
    _first_model = MODEL_NAMES[0]
    _test_fdc = all_predictions[_first_model]
    _test_fdc = _test_fdc[_test_fdc["split"] == "test"]
    _first_basin = sorted(_test_fdc["basin_id"].unique())[0]

    _obs_fdc = _test_fdc[_test_fdc["basin_id"] == _first_basin]["observed"].values

    _pred_dict_fdc = {}
    for _mname in MODEL_NAMES:
        _mdf = all_predictions[_mname]
        _mdf = _mdf[(_mdf["split"] == "test") & (_mdf["basin_id"] == _first_basin)]
        if not _mdf.empty:
            _pred_dict_fdc[_mname] = _mdf["predicted"].values

    if _pred_dict_fdc:
        fig_fdc, ax_fdc = plot_fdc_comparison(_obs_fdc, _pred_dict_fdc)
        ax_fdc.set_title(f"Flow Duration Curve Comparison -- Basin: {_first_basin}")
        plt.show()
    return


@app.cell
def _(MODEL_NAMES, all_predictions, np, pd, plt, plot_hydrograph_comparison):
    # ======================================================================
    # 7d. Hydrograph comparison (one high-flow event)
    # ======================================================================

    _first_m = MODEL_NAMES[0]
    _test_hg = all_predictions[_first_m]
    _test_hg = _test_hg[_test_hg["split"] == "test"].copy()
    _test_hg["date"] = pd.to_datetime(_test_hg["date"])
    _first_b = sorted(_test_hg["basin_id"].unique())[0]
    _basin_hg = _test_hg[_test_hg["basin_id"] == _first_b].sort_values("date")

    _dates_hg = _basin_hg["date"].values
    _obs_hg = _basin_hg["observed"].values

    _preds_hg = {}
    for _mname in MODEL_NAMES:
        _mdf_hg = all_predictions[_mname]
        _mdf_hg = _mdf_hg[(_mdf_hg["split"] == "test") &
                           (_mdf_hg["basin_id"] == _first_b)].copy()
        _mdf_hg["date"] = pd.to_datetime(_mdf_hg["date"])
        _mdf_hg = _mdf_hg.sort_values("date")
        if len(_mdf_hg) == len(_obs_hg):
            _preds_hg[_mname] = _mdf_hg["predicted"].values

    if _preds_hg:
        fig_hg, ax_hg = plot_hydrograph_comparison(
            _dates_hg, _obs_hg, _preds_hg,
            title=f"Hydrograph Comparison -- Basin: {_first_b}",
        )
        plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 8. Decision Tree: Which Model Should I Use?

    Based on the analysis above, here is a practical decision framework:

    ```
    START
      |
      v
    Do you have > 10 years of daily data for many (>50) basins?
      |                                    |
      YES                                  NO
      |                                    |
      v                                    v
    Is GPU available and are you          Use XGBoost baseline
    comfortable with PyTorch?             (strong, interpretable)
      |               |                        |
      YES             NO                       v
      |               |                    Consider transfer learning
      v               v                    from a pre-trained regional
    Need physical     Use XGBoost          LSTM (e.g. NeuralHydrology)
    consistency?      (still excellent!)
      |         |
      YES       NO
      |         |
      v         v
    Physics-   Standard LSTM
    informed   or Transformer
    model
    ```

    ### Quick Reference Table

    | Your Situation | Recommended Model | Why |
    |---------------|-------------------|-----|
    | Limited data, need interpretability | **XGBoost** | Strong baseline, SHAP explains predictions |
    | Abundant data, temporal sequences | **LSTM** | Best general-purpose DL for hydrology |
    | Multi-horizon forecasting | **TFT / Transformer** | Attention handles variable-length forecasts |
    | Physical consistency required | **Physics-informed LSTM** | Conservation laws built in |
    | Non-stationary conditions | **Physics-informed + ensemble** | Physics holds under change |
    | Operational system | **LSTM ensemble** | Robustness + uncertainty quantification |
    | Research exploration | Start with **XGBoost**, add **LSTM** | Scientific comparison baseline |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 9. Summary Table

    Ranks summarise the current dataset, lead and shared test dates. The
    average gives NSE, KGE, RMSE and absolute volume bias equal weight.
    """)
    return


@app.cell
def _(MODEL_NAMES, metrics_table, pd):
    # ======================================================================
    # 9. Summary table
    # ======================================================================

    _summary_cols = ["nse", "kge", "rmse", "pbias"]
    _available_summary = [c for c in _summary_cols if c in metrics_table.columns]

    if _available_summary:
        summary_final = metrics_table[_available_summary].copy()
        # Add ranking columns
        for col in _available_summary:
            if col in ("nse", "kge"):
                summary_final[f"{col}_rank"] = summary_final[col].rank(ascending=False)
            elif col in ("rmse",):
                summary_final[f"{col}_rank"] = summary_final[col].rank(ascending=True)
            elif col == "pbias":
                summary_final[f"{col}_rank"] = summary_final[col].abs().rank(ascending=True)

        print("=" * 80)
        print("FINAL MODEL RANKINGS")
        print("=" * 80)
        print(summary_final.round(4).to_string())
        print()

        # Overall ranking (average of ranks)
        _rank_cols = [c for c in summary_final.columns if c.endswith("_rank")]
        if _rank_cols:
            summary_final["avg_rank"] = summary_final[_rank_cols].mean(axis=1, skipna=False)
            _average_ranks = summary_final["avg_rank"].dropna().sort_values()
            if not _average_ranks.empty:
                print(f"Average ranks on these shared test dates:\n{_average_ranks.to_string()}")
    else:
        print("No metrics available for summary.")
    return (summary_final,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 10. Key Findings and Conclusions

    Use the NSE and KGE table alongside the hydrographs and flow-duration curves.
    A score on the shared test support only describes the selected dataset,
    period and lead. Shorter windows can give a different picture, especially
    when they contain a different mix of events.

    Start with an appropriate benchmark for the task. HBV or XGBoost provides a
    useful comparison for same-day simulation. Use issue-time persistence for
    the day-ahead exercise in Notebook 16. Inspect peak timing, low flows and
    volume bias before choosing a model for a local application.

    ---

    ## References

    - Kratzert, F., et al. (2019). "Toward improved predictions in ungauged basins."
      *Water Resources Research*.
    - Nearing, G., et al. (2021). "What role does hydrological science play in the
      age of machine learning?" *Water Resources Research*.
    - Lim, B., et al. (2021). "Temporal Fusion Transformers for interpretable
      multi-horizon time series forecasting." *International Journal of Forecasting*.
    - Hoedt, P.-J., et al. (2021). "MC-LSTM: Mass-Conserving LSTM." *ICML 2021*.
    - [Frame et al. (2022), Deep learning rainfall–runoff predictions of extreme events](https://doi.org/10.5194/hess-26-3377-2022).
    """)
    return


if __name__ == "__main__":
    app.run()
