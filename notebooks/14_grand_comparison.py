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

    This is the **synthesis notebook** of the tutorial. We bring together every
    model trained in the preceding notebooks and compare them rigorously on the
    same test data using hydrological metrics, statistical significance tests,
    and a range of diagnostic visualisations.

    > **Dynamic loading**: This notebook automatically discovers whatever prediction
    > files exist in `outputs/predictions/`. It works with a single model or with
    > all ten -- the analysis adapts accordingly.

    ## Learning Objectives

    After completing this notebook, you will:

    1. **See every model side-by-side** across multiple evaluation metrics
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
        bootstrap_confidence_intervals,
        wilcoxon_test,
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
        bootstrap_confidence_intervals,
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
        wilcoxon_test,
    )


@app.cell
def _(PREDICTIONS_DIR, np, pd, Path):
    # ======================================================================
    # Dynamic model loading with synthetic fallback
    # ======================================================================

    def _load_all_predictions():
        """Load real predictions or generate synthetic data for demonstration."""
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
            print(f"Loaded {len(model_preds)} model(s) from disk: "
                  f"{sorted(model_preds.keys())}")
            return model_preds, False

        # -- Synthetic fallback ------------------------------------------------
        print("No saved predictions found -- generating synthetic data for demonstration.")
        rng = np.random.RandomState(42)
        n_days = 365 * 15  # 15 years
        dates = pd.date_range("2000-01-01", periods=n_days, freq="D")
        basins = [f"basin_{i:03d}" for i in range(8)]

        # Each synthetic model has different strengths/weaknesses
        model_configs = {
            "xgboost": {"noise": 1.8, "peak_bias": -0.15, "low_bias": 0.10, "params": 150},
            "lstm": {"noise": 1.0, "peak_bias": -0.08, "low_bias": 0.05, "params": 50000},
            "tft": {"noise": 0.95, "peak_bias": -0.05, "low_bias": 0.04, "params": 500000},
            "physics_lstm": {"noise": 1.1, "peak_bias": -0.03, "low_bias": 0.02, "params": 55000},
        }

        for mname, cfg in model_configs.items():
            rows = []
            for bid in basins:
                t = np.arange(n_days)
                seasonal = 3.0 + 2.5 * np.sin(2 * np.pi * t / 365.25 - np.pi / 4)
                events = rng.exponential(0.5, n_days) * (rng.random(n_days) > 0.85)
                obs = seasonal + events + rng.normal(0, 0.6, n_days)
                obs = np.maximum(obs, 0.0)

                pred = obs.copy()
                pred += rng.normal(0, cfg["noise"], n_days)
                # Peak bias: under/over-predict high flows
                high_mask = obs > np.percentile(obs, 90)
                pred[high_mask] += cfg["peak_bias"] * obs[high_mask]
                # Low-flow bias
                low_mask = obs < np.percentile(obs, 10)
                pred[low_mask] += cfg["low_bias"]
                pred = np.maximum(pred, 0.0)

                splits = np.full(n_days, "test", dtype=object)
                splits[dates < "2008-01-01"] = "train"
                splits[(dates >= "2008-01-01") & (dates < "2012-01-01")] = "val"

                for i in range(n_days):
                    rows.append({
                        "basin_id": bid,
                        "date": dates[i],
                        "observed": obs[i],
                        "predicted": pred[i],
                        "split": splits[i],
                    })
            model_preds[mname] = pd.DataFrame(rows)

        return model_preds, True

    all_predictions, USING_SYNTHETIC = _load_all_predictions()
    MODEL_NAMES = sorted(all_predictions.keys())
    N_MODELS = len(MODEL_NAMES)
    print(f"\nModels available ({N_MODELS}): {MODEL_NAMES}")
    print(f"Synthetic data: {USING_SYNTHETIC}")
    return MODEL_NAMES, N_MODELS, USING_SYNTHETIC, all_predictions


@app.cell(hide_code=True)
def _(mo, USING_SYNTHETIC, N_MODELS):
    _status = (
        f"> Running with **{N_MODELS} model(s)** using "
        + ("**synthetic data** (for demonstration)." if USING_SYNTHETIC
           else "**real predictions** from earlier notebooks.")
    )
    mo.md(_status)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 2. Comprehensive Metrics Table

    We compute a full battery of hydrological metrics for every model on the
    **test split**.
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

    ## 3. Statistical Significance Testing

    Good performance differences could be due to chance. We use:

    1. **Bootstrap confidence intervals** for each model's NSE and KGE
    2. **Wilcoxon signed-rank tests** between all model pairs on per-basin NSE
    """)
    return


@app.cell
def _(
    MODEL_NAMES,
    N_MODELS,
    all_predictions,
    bootstrap_confidence_intervals,
    np,
    pd,
    plt,
    per_basin_metrics,
    sns,
    wilcoxon_test,
):
    # ======================================================================
    # 3a. Bootstrap confidence intervals
    # ======================================================================

    ci_rows = []
    for _mname in MODEL_NAMES:
        _test = all_predictions[_mname]
        _test = _test[_test["split"] == "test"]
        if _test.empty:
            continue
        ci = bootstrap_confidence_intervals(
            _test["observed"].values,
            _test["predicted"].values,
            n_bootstrap=500,
            ci=0.95,
        )
        ci_rows.append({
            "Model": _mname,
            "NSE": f"{ci['nse_mean']:.3f} [{ci['nse_lower']:.3f}, {ci['nse_upper']:.3f}]",
            "KGE": f"{ci['kge_mean']:.3f} [{ci['kge_lower']:.3f}, {ci['kge_upper']:.3f}]",
        })

    ci_table = pd.DataFrame(ci_rows)
    print("Bootstrap 95% Confidence Intervals:")
    print(ci_table.to_string(index=False))

    # ======================================================================
    # 3b. Pairwise Wilcoxon tests on per-basin NSE
    # ======================================================================

    if N_MODELS >= 2 and len(per_basin_metrics) >= 2:
        # Build a matrix: basin x model NSE
        _all_basin_nse = {}
        for _mname, _bdf in per_basin_metrics.items():
            _all_basin_nse[_mname] = _bdf.set_index("basin_id")["nse"]
        _nse_matrix = pd.DataFrame(_all_basin_nse).dropna(thresh=2)

        if len(_nse_matrix) >= 3:
            # Pairwise Wilcoxon p-value matrix
            _models_for_test = list(_nse_matrix.columns)
            _n = len(_models_for_test)
            p_value_matrix = pd.DataFrame(
                np.ones((_n, _n)),
                index=_models_for_test,
                columns=_models_for_test,
            )

            for i in range(_n):
                for j in range(i + 1, _n):
                    try:
                        # Only compare on basins where both models have values
                        _pair = _nse_matrix[[_models_for_test[i],
                                             _models_for_test[j]]].dropna()
                        if len(_pair) >= 3:
                            result = wilcoxon_test(
                                _pair.iloc[:, 0].values,
                                _pair.iloc[:, 1].values,
                            )
                            p_value_matrix.iloc[i, j] = result["p_value"]
                            p_value_matrix.iloc[j, i] = result["p_value"]
                    except ValueError:
                        pass  # Insufficient non-tied pairs

            _fig_pval, _ax_pval = plt.subplots(figsize=(8, 6))
            _mask = np.triu(np.ones_like(p_value_matrix, dtype=bool), k=0)
            sns.heatmap(
                p_value_matrix,
                annot=True,
                fmt=".4f",
                mask=_mask,
                cmap="RdYlGn_r",
                vmin=0,
                vmax=0.1,
                ax=_ax_pval,
                linewidths=0.5,
            )
            _ax_pval.set_title("Pairwise Wilcoxon p-values (per-basin NSE)\n"
                              "Green = not significant, Red = significant difference")
            plt.tight_layout()
            plt.show()

            print("\nInterpretation: p < 0.05 means the two models produce")
            print("statistically different per-basin NSE distributions.")
        else:
            print("Too few basins for Wilcoxon tests.")
    else:
        print("Need at least 2 models with per-basin metrics for significance testing.")
    return (ci_table,)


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

    A concise overview of every model evaluated in this tutorial.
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
        summary_final = summary_final.round(4)

        # Add ranking columns
        for col in _available_summary:
            if col in ("nse", "kge"):
                summary_final[f"{col}_rank"] = summary_final[col].rank(ascending=False).astype(int)
            elif col in ("rmse",):
                summary_final[f"{col}_rank"] = summary_final[col].rank(ascending=True).astype(int)
            elif col == "pbias":
                summary_final[f"{col}_rank"] = summary_final[col].abs().rank(ascending=True).astype(int)

        print("=" * 80)
        print("FINAL MODEL RANKINGS")
        print("=" * 80)
        print(summary_final.to_string())
        print()

        # Overall ranking (average of ranks)
        _rank_cols = [c for c in summary_final.columns if c.endswith("_rank")]
        if _rank_cols:
            summary_final["avg_rank"] = summary_final[_rank_cols].mean(axis=1)
            _best = summary_final["avg_rank"].idxmin()
            print(f"Best overall model (lowest average rank): {_best}")
            print(f"Average ranks:\n{summary_final['avg_rank'].sort_values().to_string()}")
    else:
        print("No metrics available for summary.")
    return (summary_final,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 10. Key Findings and Conclusions

    ### Performance Highlights

    1. **LSTM models** generally achieve the best NSE and KGE on test data when
       sufficient training data is available.

    2. **XGBoost** is a remarkably strong baseline that often comes close to DL
       models, especially on smaller datasets. Never skip the baseline!

    3. **Physics-informed models** may sacrifice a small amount of peak accuracy
       but gain significantly in:
       - Water balance consistency
       - Robustness under distribution shift
       - Interpretability of learned representations

    4. **Transformer-based models** (TFT) offer competitive performance with
       built-in interpretability via attention weights, but require more data and
       compute.

    ### What We Did Not Cover (Limitations)

    - **Multi-basin regional modelling**: Training one model on hundreds of basins
      (see NeuralHydrology library for production implementations)
    - **Uncertainty quantification**: Probabilistic predictions and prediction
      intervals
    - **Real-time operational deployment**: Continuous data feeds and model updating
    - **Very long sequences**: Full water-year memory vs sliding windows

    ### The Bottom Line

    > There is no single "best" model. The right choice depends on your data
    > availability, computational resources, interpretability requirements, and
    > how much you trust the stationarity of your system. **Always start with a
    > strong baseline (XGBoost) and justify the added complexity of DL.**

    ---

    ## References

    - Kratzert, F., et al. (2019). "Toward improved predictions in ungauged basins."
      *Water Resources Research*.
    - Nearing, G., et al. (2021). "What role does hydrological science play in the
      age of machine learning?" *Water Resources Research*.
    - Lim, B., et al. (2021). "Temporal Fusion Transformers for interpretable
      multi-horizon time series forecasting." *International Journal of Forecasting*.
    - Hoedt, P.-J., et al. (2021). "MC-LSTM: Mass-Conserving LSTM." *ICML 2021*.
    - Frame, J., et al. (2024). "Hybrid physics-ML approaches for hydrology."
    """)
    return


if __name__ == "__main__":
    app.run()
