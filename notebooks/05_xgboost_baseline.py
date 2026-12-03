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
    # Notebook 05: Machine Learning Baseline (XGBoost)

    In the previous notebook, we calibrated **HBV-Light** -- a process-based model
    encoding physical understanding of snow, soil moisture, and groundwater dynamics.
    Now let's try a radically different approach: **can pure pattern recognition compete
    with decades of hydrological knowledge?**

    ## Why an ML Baseline?

    XGBoost represents the best of **tabular machine learning**. Unlike HBV, it makes
    no assumptions about hydrological processes -- it just finds statistical patterns in
    the data. This gives us a second baseline perspective:

    | Comparison | Question |
    |-----------|---------|
    | DL vs. HBV (NB04) | Does DL outperform **hydrological knowledge**? |
    | DL vs. XGBoost (this notebook) | Does DL outperform **generic pattern recognition**? |
    | XGBoost vs. HBV | Does ML add anything beyond a well-calibrated conceptual model? |

    If XGBoost with hand-crafted features achieves an NSE of 0.85, and your LSTM only
    reaches 0.83, the LSTM is not adding value -- it is just adding complexity. On the
    other hand, if the LSTM reaches 0.92, you can confidently argue that the sequential
    architecture is capturing something that tabular features miss.

    ## What is XGBoost?

    **XGBoost** (eXtreme Gradient Boosting) is a tree-based ensemble method. Here is the
    core idea in terms a hydrologist can relate to:

    1. **Decision trees** split data based on thresholds (e.g., "if precipitation > 20 mm,
       predict high runoff"). Each tree is like a simple set of if-then rules.
    2. **Boosting** means we train trees *sequentially*: each new tree focuses on the
       *residual errors* (mistakes) of the previous trees.
    3. Think of it as **iteratively refining a forecast**: your first tree gives a rough
       estimate, the second tree corrects where the first was wrong, the third corrects
       the remaining errors, and so on.

    XGBoost is consistently one of the top-performing algorithms for tabular data. It has
    won countless Kaggle competitions and is widely used in operational settings. For
    hydrological time series converted to tabular features (lag variables, rolling
    statistics), it is a formidable baseline.

    ## Learning Objectives

    After completing this notebook, you will:

    1. **Understand feature engineering** for tabular hydrological models
    2. **Train XGBoost** on single-basin and multi-basin settings
    3. **Evaluate performance** with standard hydrological metrics
    4. **Interpret the model** using SHAP values
    5. **Have an ML baseline** to compare against deep learning models in later notebooks

    ## Prerequisites

    - Notebook 02 (concepts of regression and neural networks)
    - Notebook 03 (data preparation) -- but we provide a **synthetic data fallback**
      so you can run this notebook even without the CAMELS-CH data
    - Notebook 04 (conceptual model baseline) -- recommended but not required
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
    import xgboost as xgb

    # Add project root to Python path so we can import from src/
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))

    from src import data_loader, metrics

    # Set plotting defaults for consistency
    plt.rcParams["figure.figsize"] = (12, 5)
    plt.rcParams["figure.dpi"] = 100

    # Reproducibility
    RANDOM_SEED = 42
    np.random.seed(RANDOM_SEED)

    print("Imports successful.")
    print(f"Project root: {project_root}")
    print(f"XGBoost version: {xgb.__version__}")
    return (
        RANDOM_SEED,
        Path,
        data_loader,
        metrics,
        np,
        pd,
        plt,
        project_root,
        sys,
        xgb,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. Data Loading (with Synthetic Fallback)

    We try to load real CAMELS-CH data prepared in Notebook 03. If that data is not
    available yet (perhaps you skipped ahead, or the download has not finished), we
    generate **synthetic data** that mimics realistic hydrological time series.

    The synthetic data is designed to have the same statistical properties as real
    forcing-discharge data: seasonal cycles, autocorrelation, and realistic
    precipitation-runoff relationships.
    """)
    return


@app.cell
def _(RANDOM_SEED, Path, data_loader, np, pd, project_root):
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

        Args:
            basin_id: Identifier for the basin.
            n_years: Number of years of data to generate.
            seed: Random seed for reproducibility.

        Returns:
            DataFrame with datetime index and forcing/target columns.
        """
        rng = np.random.RandomState(seed)
        n_days = n_years * 365

        dates = pd.date_range("1990-01-01", periods=n_days, freq="D")
        doy = dates.dayofyear.values

        # --- Precipitation ---
        # Base occurrence probability varies seasonally (wetter in winter/spring)
        precip_prob = 0.35 + 0.15 * np.sin(2 * np.pi * (doy - 90) / 365.25)
        precip_occurs = rng.random(n_days) < precip_prob
        # Precipitation intensity (exponential distribution, mm/day)
        precip_intensity = rng.exponential(scale=8.0, size=n_days)
        precipitation = precip_occurs * precip_intensity

        # --- Temperature ---
        # Seasonal cycle with daily noise
        temp_mean = 10 + 12 * np.sin(2 * np.pi * (doy - 100) / 365.25)
        temp_mean += rng.normal(0, 2.5, n_days)  # daily variability
        temperature_min = temp_mean - rng.uniform(2, 6, n_days)
        temperature_max = temp_mean + rng.uniform(2, 6, n_days)

        # --- PET (potential evapotranspiration) ---
        # Hargreaves-like approximation: PET ~ f(temp, day length)
        pet = np.maximum(
            0, 0.15 * (temp_mean + 5) * np.sqrt(np.maximum(temperature_max - temperature_min, 0))
        )

        # --- Discharge (synthetic rainfall-runoff model) ---
        # Simple 2-bucket model: fast (surface) + slow (groundwater) response
        discharge = np.zeros(n_days)
        storage_fast = 5.0  # mm, initial fast storage
        storage_slow = 50.0  # mm, initial slow storage

        for i in range(n_days):
            # Partition precipitation
            if temp_mean[i] < 0:
                # Snow accumulation (simplified: no melt yet)
                infiltration = 0.0
                surface_runoff = 0.0
            else:
                # Rainfall partitioning depends on storage (saturation excess)
                saturation_frac = min(storage_fast / 30.0, 1.0)
                surface_runoff = precipitation[i] * saturation_frac * 0.3
                infiltration = precipitation[i] - surface_runoff

            # Fast storage (surface/shallow subsurface)
            storage_fast += infiltration - pet[i] * 0.6
            storage_fast = max(storage_fast, 0.0)
            fast_release = storage_fast * 0.15  # fast recession constant
            storage_fast -= fast_release

            # Slow storage (groundwater)
            storage_slow += infiltration * 0.3
            slow_release = storage_slow * 0.02  # slow recession constant
            storage_slow -= slow_release
            storage_slow = max(storage_slow, 0.0)

            # Total discharge (mm/day)
            discharge[i] = surface_runoff + fast_release + slow_release
            # Add small noise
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

    def generate_synthetic_attributes(basin_ids: list, seed: int = 42) -> pd.DataFrame:
        """
        Generate synthetic static catchment attributes for multiple basins.

        Args:
            basin_ids: List of basin identifiers.
            seed: Random seed.

        Returns:
            DataFrame indexed by basin_id with attribute columns.
        """
        rng = np.random.RandomState(seed)
        n = len(basin_ids)
        attrs = pd.DataFrame(
            {
                "area_km2": rng.uniform(10, 500, n),
                "elevation_mean": rng.uniform(400, 2500, n),
                "slope_mean": rng.uniform(5, 45, n),
                "forest_fraction": rng.uniform(0.1, 0.9, n),
                "clay_fraction": rng.uniform(0.05, 0.5, n),
                "precip_mean_annual": rng.uniform(800, 2500, n),
                "temp_mean_annual": rng.uniform(2, 12, n),
                "aridity_index": rng.uniform(0.5, 3.0, n),
            },
            index=basin_ids,
        )
        attrs.index.name = "basin_id"
        return attrs


    # =========================================================================
    # Try to load real data; fall back to synthetic if not available
    # =========================================================================
    USE_SYNTHETIC = False

    raw_data_dir = project_root / "data" / "raw" / "CAMELS_CH"
    processed_data_dir = project_root / "data" / "processed"

    # Basin IDs we will work with (a manageable subset)
    BASIN_IDS = ["2034", "2044", "2085", "2104", "2126"]

    basin_timeseries = {}

    try:
        # Attempt to load real CAMELS-CH data
        basin_timeseries = data_loader.load_camels_ch_timeseries(
            raw_data_dir, basin_ids=BASIN_IDS
        )
        if len(basin_timeseries) == 0:
            raise FileNotFoundError("No basins loaded")

        # Try to load attributes
        try:
            basin_attributes = data_loader.load_camels_ch_attributes(raw_data_dir)
        except Exception:
            basin_attributes = generate_synthetic_attributes(
                list(basin_timeseries.keys()), seed=RANDOM_SEED
            )
            print("Using synthetic attributes (real attributes not found).")

        print(f"Loaded real data for {len(basin_timeseries)} basins.")

    except Exception as e:
        print(f"Could not load real CAMELS-CH data: {e}")
        print("Generating synthetic data for demonstration...")
        USE_SYNTHETIC = True

        for _i, _bid in enumerate(BASIN_IDS):
            basin_timeseries[_bid] = generate_synthetic_basin(
                _bid, n_years=15, seed=RANDOM_SEED + _i
            )
        basin_attributes = generate_synthetic_attributes(
            BASIN_IDS, seed=RANDOM_SEED
        )
        print(f"Generated synthetic data for {len(basin_timeseries)} basins.")

    # Quick summary
    example_bid = list(basin_timeseries.keys())[0]
    example_df = basin_timeseries[example_bid]
    print(f"\nExample basin '{example_bid}': {len(example_df)} days, "
          f"columns: {list(example_df.columns)}")
    print(f"Date range: {example_df.index.min()} to {example_df.index.max()}")
    return (
        BASIN_IDS,
        USE_SYNTHETIC,
        basin_attributes,
        basin_timeseries,
        example_bid,
        example_df,
        generate_synthetic_attributes,
        generate_synthetic_basin,
    )


@app.cell(hide_code=True)
def _(mo, USE_SYNTHETIC):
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

    ## 2. Feature Engineering for Tabular Models

    This is where XGBoost and deep learning fundamentally differ in their approach to
    time series data:

    - **Deep learning (LSTM/Transformer)**: Learns temporal patterns *automatically*
      from raw sequential data. You feed in a window of daily values and the model
      figures out what matters.
    - **XGBoost (tabular)**: Requires us to *manually encode* temporal information as
      features. Each row must be a standalone snapshot with all relevant context.

    This means we need to create features that capture the hydrological "memory" that
    an LSTM would learn on its own. Let's see what features matter and *why*.

    ### Feature Categories

    | Feature Type | Example | Hydrological Rationale |
    |-------------|---------|----------------------|
    | **Lagged precipitation** | `precip_lag7` | Rainfall from 7 days ago may still be draining through the subsurface |
    | **Rolling means** | `precip_roll_mean_30d` | Captures antecedent wetness conditions over the past month |
    | **Rolling std** | `precip_roll_std_7d` | Captures variability -- steady rain vs. storms produce different runoff |
    | **Cyclical day-of-year** | `doy_sin`, `doy_cos` | Encodes seasonality (snow, vegetation, ET cycles) without discontinuities |
    | **Antecedent Precipitation Index** | `api_30d` | Exponentially weighted sum of past precip -- a classic hydrological indicator of soil moisture |

    The `src.data_loader.create_tabular_features()` function implements all of these.
    """)
    return


@app.cell
def _(basin_timeseries, data_loader, example_bid, pd):
    # =========================================================================
    # Create tabular features for the example basin
    # =========================================================================

    # Use the data_loader utility to create features with standard lag/rolling configs
    example_features = data_loader.create_tabular_features(
        basin_timeseries[example_bid],
        lags=[1, 2, 3, 5, 7, 14, 30],
        rolling_windows=[3, 7, 14, 30],
    )

    print(f"Feature matrix shape: {example_features.shape}")
    print(f"  Rows (days after dropping NaN from lag operations): {len(example_features)}")
    print(f"  Columns (features + target): {example_features.shape[1]}")
    print(f"\nFeature names ({example_features.shape[1]} total):")

    # Group features by type for clarity
    feature_names = example_features.columns.tolist()
    lag_feats = [f for f in feature_names if "lag" in f]
    roll_feats = [f for f in feature_names if "roll" in f]
    cal_feats = [f for f in feature_names if f in ["day_of_year", "month", "doy_sin", "doy_cos"]]
    api_feats = [f for f in feature_names if "api" in f]
    base_feats = [f for f in feature_names if f not in lag_feats + roll_feats + cal_feats + api_feats]

    print(f"  Base forcing variables: {base_feats}")
    print(f"  Lagged features ({len(lag_feats)}): {lag_feats[:5]} ...")
    print(f"  Rolling statistics ({len(roll_feats)}): {roll_feats[:5]} ...")
    print(f"  Calendar features ({len(cal_feats)}): {cal_feats}")
    print(f"  Antecedent precip index ({len(api_feats)}): {api_feats}")

    # Show a few rows
    print("\nFirst 3 rows (selected columns):")
    _display_cols = ["precipitation", "temperature_mean", "discharge_spec",
                     "precipitation_lag1", "precipitation_lag7",
                     "precipitation_roll_mean_7d", "doy_sin", "api_30d"]
    _display_cols = [c for c in _display_cols if c in example_features.columns]
    _sample = example_features[_display_cols].head(3).round(2)
    print(_sample.to_string())
    return (
        api_feats,
        base_feats,
        cal_feats,
        example_features,
        feature_names,
        lag_feats,
        roll_feats,
    )


@app.cell
def _(example_features, np, plt):
    # =========================================================================
    # Visualize feature correlations with discharge
    # =========================================================================

    _target = "discharge_spec"
    _feat_cols = [c for c in example_features.columns if c != _target]

    # Compute correlations with target
    _correlations = example_features[_feat_cols].corrwith(
        example_features[_target]
    ).sort_values(ascending=False)

    # Plot top 20 most correlated features
    _top_n = min(20, len(_correlations))
    _top_corr = _correlations.head(_top_n)

    _fig, _ax = plt.subplots(figsize=(10, 6))
    _colors = ["#2196F3" if v > 0 else "#F44336" for v in _top_corr.values]
    _ax.barh(range(len(_top_corr)), _top_corr.values, color=_colors, edgecolor="white")
    _ax.set_yticks(range(len(_top_corr)))
    _ax.set_yticklabels(_top_corr.index, fontsize=9)
    _ax.invert_yaxis()
    _ax.set_xlabel("Pearson Correlation with Discharge")
    _ax.set_title("Top Features Correlated with Runoff\n(This is what XGBoost will learn from)")
    _ax.axvline(x=0, color="black", linewidth=0.5)
    _ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("Interpretation:")
    print("  - Lagged precipitation and rolling means are strongly correlated with discharge")
    print("  - The API (antecedent precipitation index) captures cumulative wetness")
    print("  - These engineered features encode the 'memory' that an LSTM learns automatically")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. XGBoost Fundamentals

    Before training, let's understand how gradient boosting works. The algorithm builds
    an **ensemble of decision trees**, where each tree corrects the mistakes of the
    previous ones.

    ### The Boosting Process

    ```
    Iteration 1: Tree_1 predicts Q_hat_1
                  Residual_1 = Q_observed - Q_hat_1

    Iteration 2: Tree_2 is trained on Residual_1
                  Q_hat_2 = Q_hat_1 + lr * Tree_2(features)
                  Residual_2 = Q_observed - Q_hat_2

    Iteration 3: Tree_3 is trained on Residual_2
                  Q_hat_3 = Q_hat_2 + lr * Tree_3(features)
                  ...

    Final: Q_hat = Tree_1 + lr*Tree_2 + lr*Tree_3 + ... + lr*Tree_N
    ```

    Where `lr` is the **learning rate** -- how much each tree contributes. A smaller
    learning rate means slower but more stable learning (like a smaller step size in
    gradient descent).

    ### Key Hyperparameters

    | Parameter | What it controls | Typical range |
    |-----------|-----------------|---------------|
    | `max_depth` | Complexity of each tree (deeper = more complex splits) | 3-10 |
    | `learning_rate` (eta) | Contribution of each tree (lower = more conservative) | 0.01-0.3 |
    | `n_estimators` | Number of trees in the ensemble | 100-1000 |
    | `min_child_weight` | Minimum samples needed in a leaf (regularization) | 1-10 |
    | `subsample` | Fraction of data used per tree (adds randomness, reduces overfitting) | 0.5-1.0 |

    ### Hydrological Analogy

    Think of boosting as iteratively improving a hydrological forecast:
    - **Tree 1**: "Runoff is high when recent precipitation is high" (captures the obvious)
    - **Tree 2**: "But the first tree over-predicts in summer -- correct for ET effects"
    - **Tree 3**: "Still under-predicts during snowmelt -- adjust for spring timing"
    - Each tree adds nuance, focusing on where the current ensemble still fails.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. Single-Basin Training

    Let's start with the simplest case: training an XGBoost model on a single
    catchment. We will:

    1. Create the tabular feature matrix
    2. Split into train/validation/test using a **temporal split** (past for training,
       recent for testing -- the standard in hydrology)
    3. Train using the direct XGBoost API (not the sklearn wrapper) for educational
       purposes
    4. Evaluate with standard hydrological metrics
    """)
    return


@app.cell
def _(basin_timeseries, data_loader, example_bid, metrics, np, pd, plt, xgb):
    # =========================================================================
    # Single-basin XGBoost training
    # =========================================================================

    # Step 1: Create features for the training basin
    _bid = example_bid
    _df = basin_timeseries[_bid]
    _features = data_loader.create_tabular_features(_df)

    # Step 2: Temporal split
    # Standard in hydrology: train on past, test on future
    _splits = data_loader.temporal_split(_features)
    _train_df = _splits["train"]
    _val_df = _splits["val"]
    _test_df = _splits["test"]

    print(f"Basin: {_bid}")
    print(f"  Train: {_train_df.index.min()} to {_train_df.index.max()} ({len(_train_df)} days)")
    print(f"  Val:   {_val_df.index.min()} to {_val_df.index.max()} ({len(_val_df)} days)")
    print(f"  Test:  {_test_df.index.min()} to {_test_df.index.max()} ({len(_test_df)} days)")

    # Step 3: Separate features and target
    _target_col = "discharge_spec"
    _feature_cols = [c for c in _train_df.columns if c != _target_col]

    X_train_single = _train_df[_feature_cols].values
    y_train_single = _train_df[_target_col].values
    X_val_single = _val_df[_feature_cols].values
    y_val_single = _val_df[_target_col].values
    X_test_single = _test_df[_feature_cols].values
    y_test_single = _test_df[_target_col].values

    # Keep dates and feature names for later
    dates_train_single = _train_df.index
    dates_val_single = _val_df.index
    dates_test_single = _test_df.index
    feature_cols_single = _feature_cols

    print(f"\n  Feature matrix: {X_train_single.shape[1]} features")
    print(f"  Training samples: {X_train_single.shape[0]}")

    # Step 4: Create DMatrix objects (XGBoost's optimized data structure)
    # DMatrix is XGBoost's internal data format -- it is more memory-efficient
    # and faster than working with numpy arrays directly.
    dtrain = xgb.DMatrix(X_train_single, label=y_train_single, feature_names=_feature_cols)
    dval = xgb.DMatrix(X_val_single, label=y_val_single, feature_names=_feature_cols)
    dtest = xgb.DMatrix(X_test_single, label=y_test_single, feature_names=_feature_cols)

    # Step 5: Set hyperparameters
    # We start with reasonable defaults; we will tune them later
    params_single = {
        "objective": "reg:squarederror",  # MSE loss for regression
        "max_depth": 6,                   # Tree depth (controls complexity)
        "learning_rate": 0.1,             # Step size shrinkage
        "subsample": 0.8,                 # Row sampling per tree
        "colsample_bytree": 0.8,          # Column sampling per tree
        "min_child_weight": 5,            # Minimum sum of instance weight in a leaf
        "seed": 42,
        "verbosity": 0,                   # Suppress training output
    }

    # Keep the booster at the best validation round for prediction.
    # Store the full evaluation history for the learning curves.
    evals_result_single = {}
    model_single = xgb.train(
        params_single,
        dtrain,
        num_boost_round=500,              # Maximum number of trees
        evals=[(dtrain, "train"), (dval, "val")],
        evals_result=evals_result_single,
        callbacks=[xgb.callback.EarlyStopping(rounds=30, save_best=True)],
        verbose_eval=False,
    )

    print(f"\n  Training complete!")
    print(f"  Best iteration: {model_single.best_iteration}")
    print(f"  Best val RMSE: {evals_result_single['val']['rmse'][model_single.best_iteration]:.4f}")

    # Step 7: Generate predictions
    y_pred_train_single = model_single.predict(dtrain)
    y_pred_val_single = model_single.predict(dval)
    y_pred_test_single = model_single.predict(dtest)

    # Clip predictions to non-negative (discharge cannot be negative)
    y_pred_train_single = np.maximum(y_pred_train_single, 0)
    y_pred_val_single = np.maximum(y_pred_val_single, 0)
    y_pred_test_single = np.maximum(y_pred_test_single, 0)

    # Step 8: Compute metrics
    metrics_train_s = metrics.compute_all_metrics(y_train_single, y_pred_train_single)
    metrics_val_s = metrics.compute_all_metrics(y_val_single, y_pred_val_single)
    metrics_test_s = metrics.compute_all_metrics(y_test_single, y_pred_test_single)

    print(f"\n  Evaluation Metrics (Basin {_bid}):")
    print(f"  {'Metric':<20} {'Train':>10} {'Validation':>12} {'Test':>10}")
    print(f"  {'-'*54}")
    for _metric_name in ["nse", "kge", "rmse", "pbias"]:
        print(f"  {_metric_name:<20} {metrics_train_s[_metric_name]:>10.3f} "
              f"{metrics_val_s[_metric_name]:>12.3f} {metrics_test_s[_metric_name]:>10.3f}")
    return (
        X_test_single,
        X_train_single,
        X_val_single,
        dates_test_single,
        dates_train_single,
        dates_val_single,
        dtest,
        dtrain,
        dval,
        evals_result_single,
        feature_cols_single,
        metrics_test_s,
        metrics_train_s,
        metrics_val_s,
        model_single,
        params_single,
        y_pred_test_single,
        y_pred_train_single,
        y_pred_val_single,
        y_test_single,
        y_train_single,
        y_val_single,
    )


@app.cell
def _(evals_result_single, model_single, plt):
    # =========================================================================
    # Plot training curves (learning curves)
    # =========================================================================
    # These show how the model improves over training iterations.
    # The gap between train and val curves indicates overfitting.

    _fig, _axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Loss curves
    _train_rmse = evals_result_single["train"]["rmse"]
    _val_rmse = evals_result_single["val"]["rmse"]

    _axes[0].plot(_train_rmse, label="Train RMSE", alpha=0.8)
    _axes[0].plot(_val_rmse, label="Validation RMSE", alpha=0.8)
    _axes[0].axvline(
        x=model_single.best_iteration, color="red", linestyle="--",
        alpha=0.5, label=f"Best iteration ({model_single.best_iteration})"
    )
    _axes[0].set_xlabel("Boosting Round (number of trees)")
    _axes[0].set_ylabel("RMSE (mm/day)")
    _axes[0].set_title("Training Progress: XGBoost Learning Curve")
    _axes[0].legend()
    _axes[0].grid(True, alpha=0.3)

    # Right: XGBoost built-in feature importance (gain-based)
    _importance = model_single.get_score(importance_type="gain")
    _sorted_imp = sorted(_importance.items(), key=lambda x: x[1], reverse=True)[:15]
    _feat_names = [x[0] for x in _sorted_imp]
    _feat_vals = [x[1] for x in _sorted_imp]

    _axes[1].barh(range(len(_feat_names)), _feat_vals, color="#4CAF50", edgecolor="white")
    _axes[1].set_yticks(range(len(_feat_names)))
    _axes[1].set_yticklabels(_feat_names, fontsize=9)
    _axes[1].invert_yaxis()
    _axes[1].set_xlabel("Gain (average improvement in loss)")
    _axes[1].set_title("Top 15 Features by Importance (Gain)")
    _axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("Left: Early stopping prevented overfitting by halting when validation")
    print("      loss stopped improving.")
    print("Right: Feature importance shows which variables XGBoost relied on most.")
    print("      Gain measures the average improvement in the loss function when a")
    print("      feature is used in a tree split.")
    return


@app.cell
def _(
    dates_test_single,
    dates_val_single,
    example_bid,
    metrics_test_s,
    metrics_val_s,
    np,
    plt,
    y_pred_test_single,
    y_pred_val_single,
    y_test_single,
    y_val_single,
):
    # =========================================================================
    # Plot predictions vs observations (time series and scatter)
    # =========================================================================

    _fig, _axes = plt.subplots(2, 2, figsize=(16, 10))

    # --- Top-left: Validation period time series ---
    _axes[0, 0].plot(dates_val_single, y_val_single, "b-", alpha=0.7, linewidth=0.8, label="Observed")
    _axes[0, 0].plot(dates_val_single, y_pred_val_single, "r-", alpha=0.7, linewidth=0.8, label="Predicted")
    _axes[0, 0].set_xlabel("Date")
    _axes[0, 0].set_ylabel("Discharge (mm/day)")
    _axes[0, 0].set_title(f"Validation Period (NSE={metrics_val_s['nse']:.3f})")
    _axes[0, 0].legend()
    _axes[0, 0].grid(True, alpha=0.3)

    # --- Top-right: Test period time series ---
    _axes[0, 1].plot(dates_test_single, y_test_single, "b-", alpha=0.7, linewidth=0.8, label="Observed")
    _axes[0, 1].plot(dates_test_single, y_pred_test_single, "r-", alpha=0.7, linewidth=0.8, label="Predicted")
    _axes[0, 1].set_xlabel("Date")
    _axes[0, 1].set_ylabel("Discharge (mm/day)")
    _axes[0, 1].set_title(f"Test Period (NSE={metrics_test_s['nse']:.3f})")
    _axes[0, 1].legend()
    _axes[0, 1].grid(True, alpha=0.3)

    # --- Bottom-left: Scatter plot (validation) ---
    _max_val = max(np.max(y_val_single), np.max(y_pred_val_single)) * 1.1
    _axes[1, 0].scatter(y_val_single, y_pred_val_single, alpha=0.3, s=10, color="steelblue")
    _axes[1, 0].plot([0, _max_val], [0, _max_val], "k--", linewidth=1, label="1:1 line")
    _axes[1, 0].set_xlabel("Observed Discharge (mm/day)")
    _axes[1, 0].set_ylabel("Predicted Discharge (mm/day)")
    _axes[1, 0].set_title("Scatter: Validation")
    _axes[1, 0].set_xlim(0, _max_val)
    _axes[1, 0].set_ylim(0, _max_val)
    _axes[1, 0].set_aspect("equal")
    _axes[1, 0].legend()
    _axes[1, 0].grid(True, alpha=0.3)

    # --- Bottom-right: Scatter plot (test) ---
    _max_test = max(np.max(y_test_single), np.max(y_pred_test_single)) * 1.1
    _axes[1, 1].scatter(y_test_single, y_pred_test_single, alpha=0.3, s=10, color="steelblue")
    _axes[1, 1].plot([0, _max_test], [0, _max_test], "k--", linewidth=1, label="1:1 line")
    _axes[1, 1].set_xlabel("Observed Discharge (mm/day)")
    _axes[1, 1].set_ylabel("Predicted Discharge (mm/day)")
    _axes[1, 1].set_title("Scatter: Test")
    _axes[1, 1].set_xlim(0, _max_test)
    _axes[1, 1].set_ylim(0, _max_test)
    _axes[1, 1].set_aspect("equal")
    _axes[1, 1].legend()
    _axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle(f"XGBoost Single-Basin Results (Basin {example_bid})", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()

    print("The time series plots show how well XGBoost tracks the hydrograph dynamics.")
    print("The scatter plots reveal systematic biases: points above the 1:1 line indicate")
    print("over-prediction, points below indicate under-prediction.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 5. Multi-Basin (Regional) Training

    In hydrological practice, we often want a **regional model** that works across many
    catchments. This is where deep learning models often shine -- they can learn shared
    patterns across basins while adapting to individual differences via static attributes.

    For XGBoost, the approach is straightforward:
    1. Concatenate the tabular features from all basins
    2. Add **static catchment attributes** (area, mean elevation, slope, and glacier area) as
       additional columns -- these help the model distinguish between basins
    3. Train a single model on all data together

    This is analogous to multi-site calibration in conceptual modeling.
    """)
    return


@app.cell
def _(
    RANDOM_SEED,
    basin_attributes,
    basin_timeseries,
    data_loader,
    metrics,
    np,
    pd,
    xgb,
):
    # =========================================================================
    # Multi-basin (regional) XGBoost training
    # =========================================================================

    # Step 1: Create features for all basins and concatenate
    all_train_frames = []
    all_val_frames = []
    all_test_frames = []

    # Use descriptors known independently of discharge in the test period.
    _descriptors = basin_attributes.rename(
        columns={"area_km2": "area", "elevation_mean": "elev_mean"}
    ).reindex(columns=["area", "elev_mean", "slope_mean", "glac_area"])
    _descriptors.index = _descriptors.index.astype(str)

    for _bid, _ts_df in basin_timeseries.items():
        # Create tabular features
        _features_df = data_loader.create_tabular_features(_ts_df)

        # Add basin_id column
        _features_df["basin_id"] = _bid

        # Each date in a basin shares the same static descriptors.
        _features_df = _features_df.join(_descriptors, on="basin_id")

        # Temporal split
        _splits = data_loader.temporal_split(_features_df)
        all_train_frames.append(_splits["train"])
        all_val_frames.append(_splits["val"])
        all_test_frames.append(_splits["test"])

    # Concatenate all basins
    train_regional = pd.concat(all_train_frames, ignore_index=False)
    val_regional = pd.concat(all_val_frames, ignore_index=False)
    test_regional = pd.concat(all_test_frames, ignore_index=False)

    print(f"Regional dataset sizes:")
    print(f"  Train: {len(train_regional)} samples from {len(basin_timeseries)} basins")
    print(f"  Val:   {len(val_regional)} samples")
    print(f"  Test:  {len(test_regional)} samples")

    # Step 2: Prepare feature matrices
    _target_col = "discharge_spec"
    # Exclude non-feature columns
    _exclude_cols = [_target_col, "basin_id"]
    _regional_feature_cols = [c for c in train_regional.columns if c not in _exclude_cols]

    X_train_reg = train_regional[_regional_feature_cols].values
    y_train_reg = train_regional[_target_col].values
    X_val_reg = val_regional[_regional_feature_cols].values
    y_val_reg = val_regional[_target_col].values
    X_test_reg = test_regional[_regional_feature_cols].values
    y_test_reg = test_regional[_target_col].values

    # Store basin IDs for per-basin evaluation later
    basin_ids_train_reg = train_regional["basin_id"].values
    basin_ids_val_reg = val_regional["basin_id"].values
    basin_ids_test_reg = test_regional["basin_id"].values
    dates_test_reg = test_regional.index

    print(f"  Feature dimensions: {X_train_reg.shape[1]} features per sample")
    print(f"    (includes {len(_descriptors.columns)} static catchment attributes)")

    # Step 3: Create DMatrix and train
    dtrain_reg = xgb.DMatrix(
        X_train_reg, label=y_train_reg, feature_names=_regional_feature_cols
    )
    dval_reg = xgb.DMatrix(
        X_val_reg, label=y_val_reg, feature_names=_regional_feature_cols
    )
    dtest_reg = xgb.DMatrix(
        X_test_reg, label=y_test_reg, feature_names=_regional_feature_cols
    )

    params_regional = {
        "objective": "reg:squarederror",
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "seed": RANDOM_SEED,
        "verbosity": 0,
    }

    evals_result_reg = {}
    model_regional = xgb.train(
        params_regional,
        dtrain_reg,
        num_boost_round=500,
        evals=[(dtrain_reg, "train"), (dval_reg, "val")],
        evals_result=evals_result_reg,
        callbacks=[xgb.callback.EarlyStopping(rounds=30, save_best=True)],
        verbose_eval=False,
    )

    print(f"\n  Regional model training complete!")
    print(f"  Best iteration: {model_regional.best_iteration}")

    # Step 4: Predictions
    y_pred_test_reg = np.maximum(model_regional.predict(dtest_reg), 0)

    # Step 5: Overall metrics
    metrics_reg_overall = metrics.compute_all_metrics(y_test_reg, y_pred_test_reg)
    print(f"\n  Overall Test Metrics (all basins combined):")
    print(f"    NSE:   {metrics_reg_overall['nse']:.3f}")
    print(f"    KGE:   {metrics_reg_overall['kge']:.3f}")
    print(f"    RMSE:  {metrics_reg_overall['rmse']:.3f}")
    print(f"    PBIAS: {metrics_reg_overall['pbias']:.1f}%")
    return (
        X_test_reg,
        X_train_reg,
        X_val_reg,
        basin_ids_test_reg,
        basin_ids_train_reg,
        basin_ids_val_reg,
        dates_test_reg,
        dtest_reg,
        dtrain_reg,
        dval_reg,
        evals_result_reg,
        metrics_reg_overall,
        model_regional,
        params_regional,
        test_regional,
        train_regional,
        val_regional,
        y_pred_test_reg,
        y_test_reg,
        y_train_reg,
        y_val_reg,
    )


@app.cell
def _(basin_ids_test_reg, metrics, np, plt, y_pred_test_reg, y_test_reg):
    # =========================================================================
    # Per-basin performance comparison
    # =========================================================================
    # This is critical in hydrology: overall metrics can mask poor performance
    # in individual basins.

    _unique_basins = np.unique(basin_ids_test_reg)
    _basin_metrics = {}

    for _bid in _unique_basins:
        _mask = basin_ids_test_reg == _bid
        _obs = y_test_reg[_mask]
        _pred = y_pred_test_reg[_mask]
        _basin_metrics[_bid] = metrics.compute_all_metrics(_obs, _pred)

    # Create comparison DataFrame
    _metric_names = ["nse", "kge", "rmse", "pbias"]
    _comparison_data = {
        m: [_basin_metrics[b][m] for b in _unique_basins]
        for m in _metric_names
    }
    _comparison_data["basin_id"] = list(_unique_basins)

    # Display per-basin metrics
    print("Per-Basin Test Metrics (Regional Model):")
    print(f"  {'Basin':<10} {'NSE':>8} {'KGE':>8} {'RMSE':>8} {'PBIAS':>8}")
    print(f"  {'-'*44}")
    for _bid in _unique_basins:
        m = _basin_metrics[_bid]
        print(f"  {_bid:<10} {m['nse']:>8.3f} {m['kge']:>8.3f} "
              f"{m['rmse']:>8.3f} {m['pbias']:>8.1f}%")

    # Visualize per-basin performance
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: NSE per basin
    _nse_vals = [_basin_metrics[b]["nse"] for b in _unique_basins]
    _colors = ["#4CAF50" if v > 0.5 else "#FF9800" if v > 0 else "#F44336" for v in _nse_vals]
    _axes[0].bar(range(len(_unique_basins)), _nse_vals, color=_colors, edgecolor="white")
    _axes[0].set_xticks(range(len(_unique_basins)))
    _axes[0].set_xticklabels(_unique_basins, fontsize=9)
    _axes[0].set_ylabel("NSE")
    _axes[0].set_title("Nash-Sutcliffe Efficiency per Basin")
    _axes[0].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    _axes[0].axhline(y=0.5, color="green", linestyle=":", alpha=0.3, label="NSE=0.5 (acceptable)")
    _axes[0].set_xlabel("Basin ID")
    _axes[0].legend()
    _axes[0].grid(axis="y", alpha=0.3)

    # Right: KGE per basin
    _kge_vals = [_basin_metrics[b]["kge"] for b in _unique_basins]
    _colors_kge = ["#4CAF50" if v > 0.5 else "#FF9800" if v > 0 else "#F44336" for v in _kge_vals]
    _axes[1].bar(range(len(_unique_basins)), _kge_vals, color=_colors_kge, edgecolor="white")
    _axes[1].set_xticks(range(len(_unique_basins)))
    _axes[1].set_xticklabels(_unique_basins, fontsize=9)
    _axes[1].set_ylabel("KGE")
    _axes[1].set_title("Kling-Gupta Efficiency per Basin")
    _axes[1].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    _axes[1].axhline(y=0.5, color="green", linestyle=":", alpha=0.3, label="Illustrative KGE=0.5")
    _axes[1].set_xlabel("Basin ID")
    _axes[1].legend()
    _axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle("Regional XGBoost: Performance Varies Across Basins", fontsize=13)
    plt.tight_layout()
    plt.show()

    print("\nPerformance variation across basins is expected and important to report.")
    print("Green bars: good performance (NSE/KGE > 0.5)")
    print("Orange bars: moderate performance (0 < NSE/KGE < 0.5)")
    print("The colors illustrate score ranges. Choose a benchmark for each metric.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. Hyperparameter Tuning

    The default hyperparameters we chose above may not be optimal. Let's perform a
    simple **grid search** to find better settings.

    We search over a small grid of the most impactful hyperparameters:
    - `max_depth`: Controls tree complexity. Deeper trees can capture more complex
      interactions but risk overfitting.
    - `learning_rate`: Controls how much each tree contributes. Smaller values need
      more trees but often generalize better.
    - `n_estimators`: The number of boosting rounds. Early stopping effectively
      tunes this for us.

    We evaluate each combination on the **validation set** (never the test set!).
    """)
    return


@app.cell
def _(RANDOM_SEED, dtrain_reg, dval_reg, np, plt, xgb, y_val_reg):
    # =========================================================================
    # Hyperparameter grid search
    # =========================================================================

    # Define search grid (kept small for tutorial speed)
    _grid = {
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1, 0.2],
    }

    # Store results
    _tuning_results = []

    print("Hyperparameter Tuning (Grid Search on Validation Set)")
    print(f"{'max_depth':>10} {'lr':>8} {'best_iter':>10} {'val_rmse':>10}")
    print(f"{'-'*40}")

    for _depth in _grid["max_depth"]:
        for _lr in _grid["learning_rate"]:
            _params = {
                "objective": "reg:squarederror",
                "max_depth": _depth,
                "learning_rate": _lr,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 5,
                "seed": RANDOM_SEED,
                "verbosity": 0,
            }

            _evals = {}
            _model = xgb.train(
                _params,
                dtrain_reg,
                num_boost_round=500,
                evals=[(dval_reg, "val")],
                evals_result=_evals,
                callbacks=[xgb.callback.EarlyStopping(rounds=30, save_best=True)],
                verbose_eval=False,
            )

            _best_rmse = _evals["val"]["rmse"][_model.best_iteration]
            _tuning_results.append({
                "max_depth": _depth,
                "learning_rate": _lr,
                "best_iteration": _model.best_iteration,
                "val_rmse": _best_rmse,
            })

            print(f"{_depth:>10} {_lr:>8.2f} {_model.best_iteration:>10} {_best_rmse:>10.4f}")

    # Find best combination
    _best_idx = np.argmin([r["val_rmse"] for r in _tuning_results])
    best_params = _tuning_results[_best_idx]

    print(f"\nBest configuration:")
    print(f"  max_depth={best_params['max_depth']}, "
          f"learning_rate={best_params['learning_rate']}, "
          f"boosting rounds={best_params['best_iteration'] + 1}")
    print(f"  Validation RMSE: {best_params['val_rmse']:.4f}")

    # Visualize tuning results as heatmap
    _fig, _ax = plt.subplots(figsize=(8, 5))
    _depths = sorted(set(r["max_depth"] for r in _tuning_results))
    _lrs = sorted(set(r["learning_rate"] for r in _tuning_results))

    _heatmap = np.zeros((len(_depths), len(_lrs)))
    for r in _tuning_results:
        _i = _depths.index(r["max_depth"])
        _j = _lrs.index(r["learning_rate"])
        _heatmap[_i, _j] = r["val_rmse"]

    _im = _ax.imshow(_heatmap, cmap="RdYlGn_r", aspect="auto")
    _ax.set_xticks(range(len(_lrs)))
    _ax.set_xticklabels([f"{lr:.2f}" for lr in _lrs])
    _ax.set_yticks(range(len(_depths)))
    _ax.set_yticklabels(_depths)
    _ax.set_xlabel("Learning Rate")
    _ax.set_ylabel("Max Depth")
    _ax.set_title("Hyperparameter Tuning: Validation RMSE\n(lower/greener is better)")

    # Add text annotations
    for _i in range(len(_depths)):
        for _j in range(len(_lrs)):
            _ax.text(_j, _i, f"{_heatmap[_i, _j]:.3f}",
                     ha="center", va="center", fontsize=11, fontweight="bold")

    plt.colorbar(_im, ax=_ax, label="Validation RMSE")
    plt.tight_layout()
    plt.show()
    return (best_params,)


@app.cell
def _(
    RANDOM_SEED,
    best_params,
    dtest_reg,
    dtrain_reg,
    dval_reg,
    metrics,
    np,
    xgb,
    y_test_reg,
):
    # =========================================================================
    # Retrain with best hyperparameters
    # =========================================================================

    _best_xgb_params = {
        "objective": "reg:squarederror",
        "max_depth": best_params["max_depth"],
        "learning_rate": best_params["learning_rate"],
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "seed": RANDOM_SEED,
        "verbosity": 0,
    }

    _evals_best = {}
    model_best = xgb.train(
        _best_xgb_params,
        dtrain_reg,
        num_boost_round=500,
        evals=[(dtrain_reg, "train"), (dval_reg, "val")],
        evals_result=_evals_best,
        callbacks=[xgb.callback.EarlyStopping(rounds=30, save_best=True)],
        verbose_eval=False,
    )

    y_pred_test_best = np.maximum(model_best.predict(dtest_reg), 0)
    metrics_best = metrics.compute_all_metrics(y_test_reg, y_pred_test_best)

    print("Tuned Regional Model -- Test Metrics:")
    print(f"  NSE:   {metrics_best['nse']:.3f}")
    print(f"  KGE:   {metrics_best['kge']:.3f}")
    print(f"  RMSE:  {metrics_best['rmse']:.3f}")
    print(f"  PBIAS: {metrics_best['pbias']:.1f}%")
    return (metrics_best, model_best, y_pred_test_best)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. Feature Importance with SHAP

    One of XGBoost's great strengths is **interpretability**. While deep learning models
    are often criticized as "black boxes," XGBoost allows us to understand exactly which
    features drive predictions using **SHAP (SHapley Additive exPlanations)**.

    SHAP values are grounded in cooperative game theory. For each prediction, SHAP
    assigns each feature a value representing its contribution:
    - **Positive SHAP value**: This feature pushed the prediction higher
    - **Negative SHAP value**: This feature pushed the prediction lower
    - **Magnitude**: How much influence this feature had

    For hydrology, this lets us verify that the model is using sensible relationships:
    - We expect precipitation-related features to have high importance
    - Lagged features should matter (runoff has memory)
    - The API (antecedent precipitation index) should be important (soil wetness)
    """)
    return


@app.cell
def _(X_test_reg, model_best, np, plt):
    # =========================================================================
    # SHAP analysis for model interpretation
    # =========================================================================
    import shap

    # Create a SHAP TreeExplainer -- this is fast for tree-based models
    # because it uses an exact algorithm based on the tree structure.
    explainer = shap.TreeExplainer(model_best)

    # Compute SHAP values for test set
    # For speed, use a subset if the test set is very large
    _max_shap_samples = 2000
    if len(X_test_reg) > _max_shap_samples:
        _shap_indices = np.random.choice(len(X_test_reg), _max_shap_samples, replace=False)
        X_shap = X_test_reg[_shap_indices]
    else:
        X_shap = X_test_reg.copy()

    shap_values = explainer.shap_values(X_shap)
    print(f"SHAP values computed for {len(X_shap)} samples, {shap_values.shape[1]} features")

    # Get feature names from the model
    _shap_feature_names = model_best.feature_names
    if _shap_feature_names is None:
        _shap_feature_names = [f"f{i}" for i in range(shap_values.shape[1])]

    # --- SHAP Summary Plot (beeswarm) ---
    # This shows the distribution of SHAP values for each feature.
    # Each dot is one sample: position on x-axis = SHAP value, color = feature value.
    _fig, _ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_shap,
        feature_names=_shap_feature_names,
        max_display=20,
        show=False,
        plot_size=None,
    )
    plt.title("SHAP Summary: What Drives XGBoost's Runoff Predictions?", fontsize=12)
    plt.tight_layout()
    plt.show()

    print("\nHow to read this plot:")
    print("  - Each row is a feature, ordered by importance (top = most important)")
    print("  - Each dot is one prediction")
    print("  - X-axis: SHAP value (positive = increases predicted discharge)")
    print("  - Color: feature value (red = high, blue = low)")
    print("  - Example: If 'precipitation_lag1' dots are red on the right,")
    print("    high recent precipitation increases predicted discharge (makes sense!)")
    return (X_shap, explainer, shap, shap_values)


@app.cell
def _(X_shap, model_best, np, plt, shap, shap_values):
    # =========================================================================
    # SHAP bar plot: mean absolute SHAP values
    # =========================================================================

    _shap_feature_names_bar = model_best.feature_names
    if _shap_feature_names_bar is None:
        _shap_feature_names_bar = [f"f{i}" for i in range(shap_values.shape[1])]

    _fig, _axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Bar plot of mean |SHAP| values
    _mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    _sorted_idx = np.argsort(_mean_abs_shap)[::-1][:20]

    _axes[0].barh(
        range(len(_sorted_idx)),
        _mean_abs_shap[_sorted_idx],
        color="#FF7043",
        edgecolor="white",
    )
    _axes[0].set_yticks(range(len(_sorted_idx)))
    _axes[0].set_yticklabels(
        [_shap_feature_names_bar[i] for i in _sorted_idx], fontsize=9
    )
    _axes[0].invert_yaxis()
    _axes[0].set_xlabel("Mean |SHAP Value| (average impact on prediction)")
    _axes[0].set_title("Top 20 Features by SHAP Importance")
    _axes[0].grid(axis="x", alpha=0.3)

    # Right: Group SHAP importance by feature category
    _category_shap = {
        "Base forcing": 0.0,
        "Lagged features": 0.0,
        "Rolling stats": 0.0,
        "Calendar features": 0.0,
        "API": 0.0,
        "Static attributes": 0.0,
    }
    _static_attrs = [
        "area_km2", "elevation_mean", "slope_mean", "forest_fraction",
        "clay_fraction", "precip_mean_annual", "temp_mean_annual", "aridity_index",
    ]

    for _i, _fname in enumerate(_shap_feature_names_bar):
        _importance = _mean_abs_shap[_i]
        if "lag" in _fname:
            _category_shap["Lagged features"] += _importance
        elif "roll" in _fname:
            _category_shap["Rolling stats"] += _importance
        elif _fname in ["day_of_year", "month", "doy_sin", "doy_cos"]:
            _category_shap["Calendar features"] += _importance
        elif "api" in _fname:
            _category_shap["API"] += _importance
        elif _fname in _static_attrs:
            _category_shap["Static attributes"] += _importance
        else:
            _category_shap["Base forcing"] += _importance

    _cats = list(_category_shap.keys())
    _cat_vals = list(_category_shap.values())
    _cat_colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336", "#795548"]

    _axes[1].barh(range(len(_cats)), _cat_vals, color=_cat_colors, edgecolor="white")
    _axes[1].set_yticks(range(len(_cats)))
    _axes[1].set_yticklabels(_cats, fontsize=10)
    _axes[1].invert_yaxis()
    _axes[1].set_xlabel("Total |SHAP| Importance")
    _axes[1].set_title("Feature Category Importance\n(Why did we engineer those features?)")
    _axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("Key findings from SHAP analysis:")
    print("  - Lagged and rolling features capture the temporal 'memory' of the system")
    print("  - These engineered features are what an LSTM would learn automatically")
    print("  - The API (antecedent precipitation index) condenses soil moisture state")
    print("  - Static attributes help the regional model adapt to basin characteristics")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 8. Save Predictions

    We save predictions in a standardized format so we can compare XGBoost against the
    LSTM and Transformer models later (in the grand comparison notebook).

    The standard format is a Parquet file with columns:
    `basin_id`, `date`, `observed`, `predicted`, `split`
    """)
    return


@app.cell
def _(
    USE_SYNTHETIC,
    basin_ids_test_reg,
    data_loader,
    dates_test_reg,
    dates_test_single,
    example_bid,
    np,
    project_root,
    y_pred_test_best,
    y_pred_test_single,
    y_test_reg,
    y_test_single,
):
    # =========================================================================
    # Save predictions in standard format
    # =========================================================================

    _output_dir = project_root / "outputs" / "predictions"
    _dataset = "NB05 synthetic" if USE_SYNTHETIC else "CAMELS-CH v0.9"

    # --- Save single-basin predictions ---
    _n_single = len(y_test_single)
    _single_path = data_loader.save_predictions(
        basin_ids=np.array([example_bid] * _n_single),
        dates=dates_test_single.values,
        observed=y_test_single,
        predicted=y_pred_test_single,
        split=np.array(["test"] * _n_single),
        model_name="xgboost_single",
        output_dir=_output_dir,
        dataset=_dataset,
        lead_days=0,
    )

    # --- Save regional model predictions ---
    _n_reg = len(y_test_reg)
    _regional_path = data_loader.save_predictions(
        basin_ids=basin_ids_test_reg,
        dates=np.array(dates_test_reg),
        observed=y_test_reg,
        predicted=y_pred_test_best,
        split=np.array(["test"] * _n_reg),
        model_name="xgboost_regional",
        output_dir=_output_dir,
        dataset=_dataset,
        lead_days=0,
    )

    print(f"\nPredictions saved:")
    print(f"  Single-basin: {_single_path}")
    print(f"  Regional:     {_regional_path}")
    print(f"\nThese will be loaded in the comparison notebook (NB14) to evaluate")
    print("XGBoost against HBV-Light, LSTM, Transformer, and other models.")
    return


@app.cell(hide_code=True)
def _(metrics_best, metrics_test_s, mo):
    mo.md(rf"""
    ---

    ## 9. Summary and Key Findings

    ### XGBoost Performance Summary

    | Model | NSE | KGE | RMSE | PBIAS |
    |-------|-----|-----|------|-------|
    | **Single-basin** | {metrics_test_s['nse']:.3f} | {metrics_test_s['kge']:.3f} | {metrics_test_s['rmse']:.3f} | {metrics_test_s['pbias']:.1f}% |
    | **Regional (tuned)** | {metrics_best['nse']:.3f} | {metrics_best['kge']:.3f} | {metrics_best['rmse']:.3f} | {metrics_best['pbias']:.1f}% |

    ### What We Learned

    1. **Feature engineering is critical** for tabular models. We had to manually create
       lagged features, rolling statistics, and calendar encodings to give XGBoost the
       temporal context it needs. An LSTM learns this automatically from raw sequences.

    2. **XGBoost is a strong baseline.** It often performs surprisingly well on hydrological
       prediction tasks, especially when features are carefully engineered.

    3. **Per-basin performance varies.** A regional model does not work equally well for
       all basins. Some catchments are inherently harder to predict (e.g., snow-dominated,
       karst, or heavily regulated basins).

    4. **SHAP values provide interpretability.** We can verify that XGBoost is using
       hydrologically sensible features (precipitation lags, antecedent conditions, etc.).

    5. **Hyperparameter tuning matters** but does not change the fundamental capabilities
       of the model. The architecture (tabular vs. sequential) is often more important
       than fine-tuning.

    ### Limitations of XGBoost for Runoff Forecasting

    - **No inherent temporal structure**: Every time step is treated independently; temporal
      context must be manually encoded as features
    - **Feature engineering ceiling**: Performance is limited by the features we design. If
      we miss an important temporal pattern, XGBoost cannot discover it on its own
    - **Scalability of features**: Adding more lag days increases feature dimensionality
      quickly (5 variables x 7 lags = 35 features just from lags)
    - **No weight sharing across time**: Each lag is treated as an independent feature,
      unlike LSTMs where the same weights process each time step

    ### What's Next: Notebook 06 (LSTM)

    In the next notebook, we will train an **LSTM (Long Short-Term Memory)** network on
    the same data. The key differences will be:

    - The LSTM receives **raw sequential data** (a window of daily values) instead of
      engineered features
    - It learns **temporal patterns automatically** through its recurrent architecture
    - Its cell state provides a **continuous memory** of past conditions, similar to how
      soil moisture and groundwater integrate past precipitation

    The question we will answer: **Does the LSTM's ability to learn temporal patterns
    automatically outperform our hand-crafted features for XGBoost?**

    ---

    ## References

    - **XGBoost**: Chen, T. & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System."
      *KDD 2016*.
    - **SHAP**: Lundberg, S. M. & Lee, S.-I. (2017). "A Unified Approach to Interpreting Model
      Predictions." *NeurIPS 2017*.
    - **Related tree methods in hydrology**: Tyralis, H., Papacharalampous, G., & Langousis, A. (2019).
      "A Brief Review of Random Forests for Water Scientists and Practitioners and Their Recent
      History in Water Resources." *Water*.
    - **CAMELS-CH**: Hoege, M., et al. (2023). "CAMELS-CH: hydro-meteorological time series
      and landscape attributes for 331 catchments in hydrologic Switzerland."
    """)
    return


if __name__ == "__main__":
    app.run()
