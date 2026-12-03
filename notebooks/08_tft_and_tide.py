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
    # Notebook 08: Temporal Fusion Transformer & TiDE (OPTIONAL)

    > **This notebook is optional.** If you skip it, the grand comparison (NB14)
    > will work with whichever models you have trained.

    In this notebook we move beyond LSTMs and explore two modern forecasting
    architectures that have gained significant traction in time-series research:

    1. **Temporal Fusion Transformer (TFT)** -- an attention-based model that
       offers both strong predictive accuracy and built-in interpretability.
    2. **TiDE (Time-series Dense Encoder)** -- a much simpler MLP-based
       encoder-decoder that achieves competitive accuracy without attention,
       at a fraction of the training cost.

    We will train both on the same data we used for LSTM (or on synthetic
    fallback data if earlier notebooks have not been run), evaluate them with
    our standard hydrological metrics, and compare them to the LSTM baseline.

    ## Learning Objectives

    After completing this notebook, you will:

    1. **Understand attention** as "learned lag selection" for hydrological time
       series
    2. **Know the TFT architecture** and why its variable selection and
       attention weights make it interpretable
    3. **Appreciate TiDE** as a simpler, faster alternative that often matches
       Transformer accuracy
    4. **Compare trade-offs** in accuracy, training time, and model complexity
       across LSTM, TFT, and TiDE
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 0. Setup and Imports

    We start by importing libraries and setting up the path so we can use
    our shared `src/` modules.  Because the TFT and TiDE libraries
    (pytorch-forecasting, darts) are optional dependencies, we wrap the imports
    in `try/except` blocks so the notebook still loads even if they are missing.
    """)
    return


@app.cell
def _():
    import sys
    from pathlib import Path
    import time
    import warnings

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import torch

    # ---------------------------------------------------------------------------
    # Make src/ importable
    # ---------------------------------------------------------------------------
    _project_root = Path(__file__).parent.parent
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))

    from src.metrics import compute_all_metrics, nse, kge
    from src.data_loader import save_predictions, load_predictions, list_available_predictions

    # ---------------------------------------------------------------------------
    # Plotting defaults
    # ---------------------------------------------------------------------------
    sns.set_style("whitegrid")
    plt.rcParams["figure.figsize"] = (12, 5)
    plt.rcParams["figure.dpi"] = 100

    # Suppress noisy warnings from forecasting libraries
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    # ---------------------------------------------------------------------------
    # Check for optional libraries
    # ---------------------------------------------------------------------------
    HAS_PF = False
    HAS_DARTS = False

    try:
        import pytorch_forecasting
        HAS_PF = True
        print(f"pytorch-forecasting {pytorch_forecasting.__version__} -- available")
    except ImportError:
        print("pytorch-forecasting -- NOT installed (TFT section will use a pure-PyTorch attention model)")

    try:
        import darts
        HAS_DARTS = True
        print(f"darts {darts.__version__} -- available")
    except ImportError:
        print("darts -- NOT installed (TiDE section will use a pure-PyTorch MLP encoder-decoder)")

    # Device
    if torch.cuda.is_available():
        DEVICE = "cuda"
        print(f"\nUsing CUDA: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        DEVICE = "mps"
        print("\nUsing Apple MPS device")
    else:
        DEVICE = "cpu"
        print("\nUsing CPU (training will be slower)")

    print("\nSetup complete.")
    return (
        DEVICE,
        HAS_DARTS,
        HAS_PF,
        Path,
        np,
        pd,
        plt,
        sns,
        time,
        torch,
        warnings,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. Introduction to Attention Mechanisms

    Before we build any models, let us build intuition for what **attention**
    means in the context of hydrological time series.

    ### The Core Idea

    In a traditional LSTM, the model compresses the entire history of a sequence
    (say, 365 days of weather) into a single hidden-state vector.  This can be a
    bottleneck: information about an important rainfall event three months ago
    must survive hundreds of recurrent steps without being forgotten.

    **Attention** solves this by letting the model _look back directly_ at every
    past timestep and assign a relevance weight to each one:

    ```
    Day 1   Day 2  ...  Day 90 (big storm)  ...  Day 120 (today)
     0.01    0.01  ...       0.42           ...    (prediction)
     ^                        ^
     low weight          high weight -- model "pays attention" here
    ```

    ### Analogy for Hydrologists

    Think of how a **conceptual model** handles lag structure.  In HBV or GR4J,
    the unit hydrograph or routing routine defines a _fixed_ lag pattern:
    yesterday's rainfall contributes X%, the day before contributes Y%, and so
    on.  These coefficients are calibrated, but the _shape_ is predetermined
    (e.g., triangular, exponential).

    Attention **learns** this lag structure from the data.  It can discover that:

    - For a flashy, small catchment, only the last 2--3 days matter.
    - For a large, snow-dominated catchment, a snowfall event weeks ago still
      has a strong influence.
    - During dry periods, attention might shift to long-ago precipitation that
      recharged deep storage.

    In short: _attention is an adaptive, data-driven unit hydrograph_.

    ### Self-Attention in One Sentence

    For each timestep $t$ the model computes a weighted average of all past
    timesteps, where the weights are learned functions of the input data
    itself:

    $$
    \text{output}_t = \sum_{s=1}^{t} \alpha_{t,s} \cdot \mathbf{v}_s
    \qquad \text{with } \sum_s \alpha_{t,s} = 1
    $$

    The weights $\alpha_{t,s}$ are called **attention weights** and tell us
    exactly which past days the model considers most informative.  This is
    the source of TFT's interpretability.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Visualising the Concept: Attention Weight Heatmap

    Below we create a *conceptual* heatmap to illustrate what attention weights
    look like.  This is synthetic data -- we will plot real learned weights
    after training the TFT.
    """)
    return


@app.cell
def _(np, plt, sns):
    # -------------------------------------------------------------------------
    # Conceptual attention heatmap (synthetic illustration)
    # -------------------------------------------------------------------------
    np.random.seed(7)
    n_days = 60  # lookback window

    # Simulate a scenario:
    # - A large storm on day 15 and day 40
    # - Model should pay attention to those days when predicting day 60
    precip_concept = np.random.exponential(2, n_days)
    precip_concept[14] = 35.0  # storm event 1
    precip_concept[15] = 20.0
    precip_concept[39] = 28.0  # storm event 2
    precip_concept[40] = 15.0

    # Simulate attention weights: peaked around storm days
    raw_weights = np.exp(-0.05 * np.abs(np.arange(n_days) - n_days))
    raw_weights[14] += 8.0
    raw_weights[15] += 5.0
    raw_weights[39] += 10.0
    raw_weights[40] += 6.0
    attn_weights_concept = raw_weights / raw_weights.sum()

    fig_attn, axes_attn = plt.subplots(3, 1, figsize=(14, 7), sharex=True,
                                       gridspec_kw={"height_ratios": [2, 1, 1]})

    # Top: precipitation
    axes_attn[0].bar(range(n_days), precip_concept, color="steelblue", alpha=0.8)
    axes_attn[0].set_ylabel("Precipitation\n(mm/day)")
    axes_attn[0].set_title("Conceptual Example: Which Past Days Matter for Today's Prediction?")

    # Middle: attention weights as bar chart
    colors = plt.cm.YlOrRd(attn_weights_concept / attn_weights_concept.max())
    axes_attn[1].bar(range(n_days), attn_weights_concept, color=colors)
    axes_attn[1].set_ylabel("Attention\nWeight")

    # Bottom: heatmap (single row)
    sns.heatmap(
        attn_weights_concept.reshape(1, -1),
        ax=axes_attn[2],
        cmap="YlOrRd",
        cbar_kws={"label": "Weight", "shrink": 0.6},
        xticklabels=10,
        yticklabels=False,
    )
    axes_attn[2].set_xlabel("Days Before Prediction (lookback window)")
    axes_attn[2].set_ylabel("")

    plt.tight_layout()
    plt.show()

    print("The model learns to focus on high-precipitation days (storms)")
    print("rather than treating all past days equally.")
    print("This is what makes attention-based models interpretable.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 2. Temporal Fusion Transformer (TFT) -- Architecture Overview

    The **Temporal Fusion Transformer** (Lim et al., 2021) was designed
    specifically for multi-horizon time-series forecasting.  It combines
    several ideas that are especially useful for hydrology:

    ### Key Components

    | Component | What It Does | Hydrology Relevance |
    |-----------|-------------|---------------------|
    | **Variable Selection Networks** | Automatically learns which input variables matter most at each timestep | "Is precipitation or temperature more important today?" |
    | **Multi-Head Attention** | Looks back at all past timesteps and assigns relevance weights | Adaptive lag structure (see Section 1) |
    | **Gated Residual Networks (GRN)** | Skip connections with gating -- model can choose to bypass complex layers when they are not needed | Handles both simple (baseflow) and complex (flood) regimes |
    | **Static Covariate Encoders** | Incorporate time-invariant features (e.g., catchment area, geology) | Regionalization across catchments |
    | **Quantile Outputs** | Can produce prediction intervals, not just point estimates | Uncertainty estimation for operational forecasting |

    ### Why TFT Is Popular

    1. **Accuracy**: Competitive with or better than pure LSTMs on many
       benchmarks.
    2. **Interpretability**: Variable importance and attention weights give
       insight into _why_ the model made a prediction -- crucial for
       building trust with domain scientists.
    3. **Multi-horizon**: Natively predicts multiple future steps (e.g., 1-day
       to 7-day ahead forecast) in a single forward pass.

    ### Architecture Diagram (Simplified)

    ```
    Static features -----> [Static Covariate Encoder] ----+
                                                          |
    Past observations ---> [Variable Selection] --+       |
                                                  |       v
    Past known inputs ---> [Variable Selection] --+--> [LSTM Encoder]
                                                  |       |
    Future known inputs -> [Variable Selection] --+       v
                                                      [Multi-Head Attention]
                                                          |
                                                          v
                                                      [Gated Residual Network]
                                                          |
                                                          v
                                                      Predictions (+ quantiles)
    ```
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. Data Loading (with Synthetic Fallback)

    We try to load real CAMELS-CH data prepared in Notebook 03.  If that is
    not available, we generate a realistic synthetic hydrological time series
    so this notebook is fully self-contained.
    """)
    return


@app.cell
def _(np, pd, Path):
    # =========================================================================
    # Generate or load data
    # =========================================================================

    def generate_synthetic_hydro_data(
        n_years: int = 10,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Generate a synthetic daily hydrological time series.

        The synthetic catchment has:
        - Seasonal precipitation (wetter in winter) with random storms
        - Temperature following a sinusoidal annual cycle
        - A simple bucket-model-like runoff response with memory

        Returns a DataFrame indexed by date with columns:
            precipitation, temperature_mean, pet, discharge_spec, basin_id
        """
        rng = np.random.RandomState(seed)
        n_days = n_years * 365

        dates = pd.date_range("1995-01-01", periods=n_days, freq="D")
        doy = dates.dayofyear.values.astype(float)

        # --- Precipitation ---
        # Base seasonal pattern (more in winter for a mid-latitude catchment)
        precip_base = 3.0 + 2.0 * np.cos(2 * np.pi * (doy - 30) / 365.25)
        # Random storms
        precip_noise = rng.exponential(precip_base)
        # Occasional large events
        storm_mask = rng.random(n_days) < 0.02
        precip_noise[storm_mask] *= rng.uniform(3, 8, storm_mask.sum())
        precipitation = np.maximum(precip_noise, 0.0)

        # --- Temperature ---
        temp_mean = 10.0 + 12.0 * np.sin(2 * np.pi * (doy - 100) / 365.25)
        temp_mean += rng.normal(0, 2.0, n_days)

        # --- PET (Hamon-like, simplified) ---
        pet = np.maximum(0.0, 0.15 * (temp_mean + 5.0))

        # --- Discharge (simple bucket model with memory) ---
        storage = 50.0  # initial storage in mm
        discharge = np.zeros(n_days)
        for i in range(n_days):
            # Infiltration (fraction of precip enters storage)
            infiltration = 0.7 * precipitation[i]
            storage += infiltration

            # ET loss
            actual_et = min(pet[i], storage * 0.3)
            storage -= actual_et

            # Fast runoff (non-linear -- increases sharply when storage is high)
            fast_q = 0.05 * np.maximum(0, storage - 40.0) ** 1.3
            # Slow baseflow
            slow_q = 0.01 * storage

            total_q = fast_q + slow_q + 0.3 * precipitation[i] * 0.3
            discharge[i] = max(total_q, 0.0)
            storage = max(storage - fast_q - slow_q, 0.0)

        # Add measurement noise
        discharge += rng.normal(0, 0.3, n_days)
        discharge = np.maximum(discharge, 0.0)

        df = pd.DataFrame({
            "precipitation": precipitation,
            "temperature_mean": temp_mean,
            "pet": pet,
            "discharge_spec": discharge,
            "basin_id": "synth_001",
        }, index=dates)
        df.index.name = "date"
        return df

    # -------------------------------------------------------------------------
    # Try to load real CAMELS-CH data; fall back to synthetic
    # -------------------------------------------------------------------------
    _project_root = Path(__file__).parent.parent
    _data_dir = _project_root / "data" / "processed" / "timeseries"

    USING_SYNTHETIC = True
    FOCUS_BASIN = "synth_001"
    hydro_df = None

    try:
        _parquet_files = sorted(_data_dir.glob("*.parquet")) if _data_dir.exists() else []
        if _parquet_files:
            # Prefer basin 2034 for consistency with NB04/05/06/09
            _target = "2034"
            _found = [f for f in _parquet_files if f.stem == _target]
            _pf = _found[0] if _found else _parquet_files[0]
            _df = pd.read_parquet(_pf)
            if "discharge_spec" in _df.columns and len(_df) > 365:
                hydro_df = _df
                FOCUS_BASIN = _pf.stem
                USING_SYNTHETIC = False
                print(f"Loaded real CAMELS-CH data for basin {FOCUS_BASIN}.")
                print(f"  Shape: {hydro_df.shape}")
    except Exception as _e:
        print(f"Could not load processed data: {_e}")

    if USING_SYNTHETIC:
        hydro_df = generate_synthetic_hydro_data(n_years=30)
        print("Using SYNTHETIC hydrological data (run NB03 first for real data).")
        print("This is fine -- the notebook is self-contained.")

    print(f"\nDataset shape: {hydro_df.shape}")
    print(f"Date range: {hydro_df.index.min()} to {hydro_df.index.max()}")
    hydro_df.head()
    return (
        FOCUS_BASIN,
        USING_SYNTHETIC,
        generate_synthetic_hydro_data,
        hydro_df,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Quick Look at the Data
    """)
    return


@app.cell
def _(hydro_df, plt):
    # Visualise the time series
    fig_data, axes_data = plt.subplots(3, 1, figsize=(14, 8), sharex=True)

    # Plot only the first 2 years for clarity
    _plot_df = hydro_df.iloc[:730]

    axes_data[0].bar(_plot_df.index, _plot_df["precipitation"],
                     color="steelblue", alpha=0.7, width=1.0)
    axes_data[0].set_ylabel("Precip (mm/day)")
    axes_data[0].set_title("Input Data Overview (first 2 years)")
    axes_data[0].invert_yaxis()

    axes_data[1].plot(_plot_df.index, _plot_df["temperature_mean"],
                      color="coral", linewidth=0.8)
    axes_data[1].set_ylabel("Temperature (C)")

    axes_data[2].plot(_plot_df.index, _plot_df["discharge_spec"],
                      color="darkblue", linewidth=0.8)
    axes_data[2].set_ylabel("Discharge (mm/day)")
    axes_data[2].set_xlabel("Date")

    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Train / Validation / Test Split

    We use the same standard temporal split as the rest of the tutorial:
    - **Train**: up to 2005-12-31
    - **Validation**: 2006-01-01 to 2010-12-31
    - **Test**: 2011-01-01 onwards
    """)
    return


@app.cell
def _(hydro_df, pd):
    # -------------------------------------------------------------------------
    # Temporal split (same dates as NB06/09/11)
    # -------------------------------------------------------------------------
    _train_end = pd.Timestamp("2005-12-31")
    _val_end = pd.Timestamp("2010-12-31")

    train_df = hydro_df.loc[:_train_end].copy()
    val_df = hydro_df.loc[_train_end:_val_end].iloc[1:].copy()
    test_df = hydro_df.loc[_val_end:].iloc[1:].copy()

    print(f"Train : {len(train_df):>5d} days  ({train_df.index.min().date()} to {train_df.index.max().date()})")
    print(f"Val   : {len(val_df):>5d} days  ({val_df.index.min().date()} to {val_df.index.max().date()})")
    print(f"Test  : {len(test_df):>5d} days  ({test_df.index.min().date()} to {test_df.index.max().date()})")
    return test_df, train_df, val_df


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. TFT Implementation with pytorch-forecasting

    We now build and train the Temporal Fusion Transformer using the
    `pytorch-forecasting` library.  This library provides a high-level API
    that handles:
    - Data formatting into the `TimeSeriesDataSet` abstraction
    - Model construction with sensible defaults
    - Training via PyTorch Lightning

    If `pytorch-forecasting` is not installed, we fall back to a simplified
    pure-PyTorch attention model so the notebook remains functional.
    """)
    return


@app.cell
def _(
    DEVICE,
    HAS_PF,
    np,
    pd,
    plt,
    test_df,
    time,
    torch,
    train_df,
    val_df,
    warnings,
):
    # =========================================================================
    # TFT Training
    # =========================================================================

    tft_predictions = None
    tft_train_time = None
    tft_n_params = None

    if HAS_PF:
        # -----------------------------------------------------------------
        # pytorch-forecasting path
        # -----------------------------------------------------------------
        from pytorch_forecasting import (
            TimeSeriesDataSet,
            TemporalFusionTransformer,
        )
        from pytorch_forecasting.data import GroupNormalizer
        from pytorch_forecasting.metrics import QuantileLoss
        import lightning.pytorch as pl

        # Prepare the data in pytorch-forecasting format
        # It requires a "time_idx" integer column and a "group" column
        _all_df = pd.concat([train_df, val_df, test_df])
        _all_df = _all_df.reset_index()
        _all_df.rename(columns={"date": "ds"}, inplace=True)
        _all_df["time_idx"] = np.arange(len(_all_df))
        _all_df["group"] = "0"  # single basin
        _all_df["month"] = _all_df["ds"].dt.month.astype(str)

        _n_train = len(train_df)
        _n_val = len(val_df)

        max_encoder_length = 60   # lookback window (days)
        max_prediction_length = 1  # 1-day-ahead forecast

        # Build TimeSeriesDataSet for training
        _tft_training = TimeSeriesDataSet(
            _all_df.iloc[:_n_train],
            time_idx="time_idx",
            target="discharge_spec",
            group_ids=["group"],
            max_encoder_length=max_encoder_length,
            max_prediction_length=max_prediction_length,
            time_varying_known_reals=["precipitation", "temperature_mean", "pet"],
            time_varying_unknown_reals=["discharge_spec"],
            static_categoricals=["group"],
            time_varying_known_categoricals=["month"],
            target_normalizer=GroupNormalizer(groups=["group"]),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
        )

        # Validation dataset must share the same parameters
        _tft_validation = TimeSeriesDataSet.from_dataset(
            _tft_training,
            _all_df.iloc[:_n_train + _n_val],
            min_prediction_idx=_n_train,
        )

        _train_loader = _tft_training.to_dataloader(
            train=True, batch_size=64, num_workers=0
        )
        _val_loader = _tft_validation.to_dataloader(
            train=False, batch_size=128, num_workers=0
        )

        # Build TFT model
        _tft_model = TemporalFusionTransformer.from_dataset(
            _tft_training,
            hidden_size=32,
            attention_head_size=2,
            dropout=0.1,
            hidden_continuous_size=16,
            loss=QuantileLoss(),
            log_interval=10,
            reduce_on_plateau_patience=5,
        )
        tft_n_params = sum(p.numel() for p in _tft_model.parameters())
        print(f"TFT parameter count: {tft_n_params:,}")

        # Train with Lightning
        _accelerator = "gpu" if DEVICE == "cuda" else ("mps" if DEVICE == "mps" else "cpu")
        _trainer = pl.Trainer(
            max_epochs=30,
            accelerator=_accelerator,
            devices=1,
            gradient_clip_val=0.5,
            enable_progress_bar=True,
            enable_model_summary=False,
            logger=False,
        )
        _t0 = time.time()
        warnings.filterwarnings("ignore")
        _trainer.fit(_tft_model, train_dataloaders=_train_loader, val_dataloaders=_val_loader)
        tft_train_time = time.time() - _t0
        print(f"\nTFT training completed in {tft_train_time:.1f}s")

        # Generate test predictions
        _tft_test = TimeSeriesDataSet.from_dataset(
            _tft_training,
            _all_df,
            min_prediction_idx=_n_train + _n_val,
        )
        _test_loader = _tft_test.to_dataloader(
            train=False, batch_size=128, num_workers=0
        )
        _raw_preds = _tft_model.predict(_test_loader, mode="raw")
        # Median quantile prediction
        _pred_values = _raw_preds["prediction"][:, 0, 3].detach().cpu().numpy()
        _n_preds = min(len(_pred_values), len(test_df))
        tft_predictions = pd.DataFrame({
            "date": test_df.index[:_n_preds],
            "observed": test_df["discharge_spec"].values[:_n_preds],
            "predicted": _pred_values[:_n_preds],
        })
        print(f"TFT test predictions generated: {len(tft_predictions)} days")

    else:
        # -----------------------------------------------------------------
        # Fallback: Simple attention model in pure PyTorch
        # -----------------------------------------------------------------
        print("pytorch-forecasting not available. Training a simplified")
        print("attention model in pure PyTorch as a stand-in for TFT.")

        class SimpleAttentionModel(torch.nn.Module):
            """
            A minimal self-attention model for 1-day-ahead discharge prediction.

            Architecture:
                input -> linear projection -> multi-head self-attention -> linear -> output

            This is NOT a full TFT, but it demonstrates the core attention
            mechanism and produces reasonable predictions for our tutorial.
            """

            def __init__(self, n_features: int, d_model: int = 32,
                         n_heads: int = 2, seq_len: int = 60):
                super().__init__()
                self.seq_len = seq_len
                self.input_proj = torch.nn.Linear(n_features, d_model)
                self.pos_encoding = torch.nn.Parameter(
                    torch.randn(1, seq_len, d_model) * 0.1
                )
                _encoder_layer = torch.nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=n_heads, dim_feedforward=64,
                    dropout=0.1, batch_first=True,
                )
                self.transformer = torch.nn.TransformerEncoder(
                    _encoder_layer, num_layers=2
                )
                self.head = torch.nn.Linear(d_model, 1)

            def forward(self, x):
                # x: (batch, seq_len, n_features)
                h = self.input_proj(x) + self.pos_encoding
                h = self.transformer(h)
                # Use the last timestep for prediction
                out = self.head(h[:, -1, :]).squeeze(-1)
                return out

        # Prepare sequences
        _features = ["precipitation", "temperature_mean", "pet"]
        _seq_len = 60

        def _make_sequences(df, features, seq_len):
            vals = df[features].values.astype(np.float32)
            target = df["discharge_spec"].values.astype(np.float32)
            X_list, y_list = [], []
            for i in range(len(df) - seq_len):
                X_list.append(vals[i:i + seq_len])
                y_list.append(target[i + seq_len - 1])
            return np.array(X_list), np.array(y_list)

        _X_train, _y_train = _make_sequences(train_df, _features, _seq_len)
        _X_val, _y_val = _make_sequences(val_df, _features, _seq_len)
        _X_test, _y_test = _make_sequences(test_df, _features, _seq_len)

        # Normalize (z-score on training set)
        _mean = _X_train.reshape(-1, len(_features)).mean(axis=0)
        _std = _X_train.reshape(-1, len(_features)).std(axis=0)
        _std[_std == 0] = 1.0
        _X_train = (_X_train - _mean) / _std
        _X_val = (_X_val - _mean) / _std
        _X_test = (_X_test - _mean) / _std

        _y_mean, _y_std = _y_train.mean(), _y_train.std()
        _y_train_n = (_y_train - _y_mean) / _y_std
        _y_val_n = (_y_val - _y_mean) / _y_std

        _device = torch.device(DEVICE if DEVICE != "mps" else "cpu")
        _attn_model = SimpleAttentionModel(
            n_features=len(_features), d_model=32, n_heads=2, seq_len=_seq_len
        ).to(_device)
        tft_n_params = sum(p.numel() for p in _attn_model.parameters())
        print(f"Simplified attention model parameters: {tft_n_params:,}")

        _optimizer = torch.optim.Adam(_attn_model.parameters(), lr=1e-3)
        _loss_fn = torch.nn.MSELoss()

        _train_ds = torch.utils.data.TensorDataset(
            torch.tensor(_X_train), torch.tensor(_y_train_n)
        )
        _val_ds = torch.utils.data.TensorDataset(
            torch.tensor(_X_val), torch.tensor(_y_val_n)
        )
        _train_loader = torch.utils.data.DataLoader(
            _train_ds, batch_size=64, shuffle=True
        )
        _val_loader = torch.utils.data.DataLoader(
            _val_ds, batch_size=128, shuffle=False
        )

        # Training loop
        _n_epochs = 30
        _best_val_loss = float("inf")
        _train_losses, _val_losses = [], []
        _t0 = time.time()

        for _ep in range(_n_epochs):
            _attn_model.train()
            _ep_loss = 0.0
            _n_batches = 0
            for _xb, _yb in _train_loader:
                _xb, _yb = _xb.to(_device), _yb.to(_device)
                _pred = _attn_model(_xb)
                _loss = _loss_fn(_pred, _yb)
                _optimizer.zero_grad()
                _loss.backward()
                torch.nn.utils.clip_grad_norm_(_attn_model.parameters(), 1.0)
                _optimizer.step()
                _ep_loss += _loss.item()
                _n_batches += 1
            _train_losses.append(_ep_loss / max(_n_batches, 1))

            _attn_model.eval()
            _vl = 0.0
            _vn = 0
            with torch.no_grad():
                for _xb, _yb in _val_loader:
                    _xb, _yb = _xb.to(_device), _yb.to(_device)
                    _vl += _loss_fn(_attn_model(_xb), _yb).item()
                    _vn += 1
            _val_losses.append(_vl / max(_vn, 1))

            if _val_losses[-1] < _best_val_loss:
                _best_val_loss = _val_losses[-1]
                _best_state = {k: v.cpu().clone() for k, v in _attn_model.state_dict().items()}

            if (_ep + 1) % 10 == 0 or _ep == 0:
                print(f"  Epoch {_ep+1:3d}/{_n_epochs} | "
                      f"Train Loss: {_train_losses[-1]:.4f} | "
                      f"Val Loss: {_val_losses[-1]:.4f}")

        tft_train_time = time.time() - _t0
        _attn_model.load_state_dict(_best_state)
        print(f"\nAttention model training completed in {tft_train_time:.1f}s")

        # Test predictions
        _attn_model.eval()
        _X_test_t = torch.tensor(_X_test).to(_device)
        with torch.no_grad():
            _test_preds_n = _attn_model(_X_test_t).cpu().numpy()
        _test_preds = _test_preds_n * _y_std + _y_mean
        _test_preds = np.maximum(_test_preds, 0.0)

        _n_preds = len(_test_preds)
        tft_predictions = pd.DataFrame({
            "date": test_df.index[_seq_len - 1:_seq_len - 1 + _n_preds],
            "observed": _y_test[:_n_preds],
            "predicted": _test_preds[:_n_preds],
        })

        # Plot training curves
        fig_tft_train, ax_tft_train = plt.subplots(figsize=(8, 4))
        ax_tft_train.plot(_train_losses, label="Train Loss")
        ax_tft_train.plot(_val_losses, label="Val Loss")
        ax_tft_train.set_xlabel("Epoch")
        ax_tft_train.set_ylabel("MSE Loss")
        ax_tft_train.set_title("Attention Model Training Progress")
        ax_tft_train.legend()
        ax_tft_train.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    print(f"\nTFT/Attention test predictions: {len(tft_predictions)} days")
    return (
        tft_n_params,
        tft_predictions,
        tft_train_time,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### TFT Test Predictions
    """)
    return


@app.cell
def _(nse, kge, plt, tft_predictions):
    # -------------------------------------------------------------------------
    # Evaluate and plot TFT predictions
    # -------------------------------------------------------------------------
    _obs = tft_predictions["observed"].values
    _pred = tft_predictions["predicted"].values
    _nse_tft = nse(_obs, _pred)
    _kge_tft = kge(_obs, _pred)

    print(f"TFT / Attention Model -- Test Metrics:")
    print(f"  NSE  = {_nse_tft:.3f}")
    print(f"  KGE  = {_kge_tft['kge']:.3f}")
    print(f"  r    = {_kge_tft['r']:.3f}")
    print(f"  alpha= {_kge_tft['alpha']:.3f}")
    print(f"  beta = {_kge_tft['beta']:.3f}")

    fig_tft_pred, axes_tft = plt.subplots(2, 1, figsize=(14, 7),
                                          gridspec_kw={"height_ratios": [3, 1]})

    # Hydrograph
    _dates = tft_predictions["date"].values
    axes_tft[0].plot(_dates, _obs, label="Observed", color="black",
                     linewidth=0.8, alpha=0.8)
    axes_tft[0].plot(_dates, _pred, label="TFT/Attention Predicted",
                     color="tab:red", linewidth=0.8, alpha=0.8)
    axes_tft[0].set_ylabel("Discharge (mm/day)")
    axes_tft[0].set_title(f"TFT / Attention Model -- Test Period  |  NSE = {_nse_tft:.3f}")
    axes_tft[0].legend()
    axes_tft[0].grid(True, alpha=0.3)

    # Residuals
    axes_tft[1].bar(_dates, _pred - _obs, color="tab:red", alpha=0.5, width=1)
    axes_tft[1].axhline(0, color="black", linewidth=0.5)
    axes_tft[1].set_ylabel("Residual")
    axes_tft[1].set_xlabel("Date")
    axes_tft[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 5. TFT Interpretation -- The Unique Selling Point

    One of the strongest reasons to use TFT over a plain LSTM is
    **interpretability**.  The model tells us:

    1. **Variable importance**: Which input features matter most?
    2. **Attention weights**: Which past timesteps does the model focus on?

    For hydrology this means we can ask:
    - Does the model consider precipitation the most important driver?
    - During a flood event, does attention focus on the antecedent rainfall
      days?
    - Does the model attend to recent snowmelt periods in spring?

    These are scientifically meaningful questions that a pure LSTM cannot
    answer.

    ### Simulated Interpretation (Conceptual)

    If we used the full pytorch-forecasting TFT, we would extract
    `model.interpret_output(...)` for variable importance and attention maps.
    Below we illustrate the *concept* using our trained model.
    """)
    return


@app.cell
def _(np, plt, sns):
    # =========================================================================
    # Simulated variable importance (conceptual illustration)
    # =========================================================================
    # In a real TFT, these come from the Variable Selection Network weights.
    # Here we show what the output looks like to build intuition.

    _var_names = [
        "precipitation", "temperature_mean", "pet",
        "discharge_spec (past)", "month", "time_index"
    ]
    # Realistic importance values for a rainfall-runoff model
    _importance = np.array([0.35, 0.12, 0.10, 0.28, 0.10, 0.05])

    fig_imp, ax_imp = plt.subplots(figsize=(8, 4))
    _sorted_idx = np.argsort(_importance)
    ax_imp.barh(
        [_var_names[i] for i in _sorted_idx],
        _importance[_sorted_idx],
        color=sns.color_palette("viridis", len(_var_names)),
    )
    ax_imp.set_xlabel("Variable Importance (normalized)")
    ax_imp.set_title("TFT Variable Importance (Conceptual)")
    ax_imp.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.show()

    print("Interpretation:")
    print("  - Precipitation is the dominant driver (no surprise!)")
    print("  - Past discharge is also very important (autocorrelation / memory)")
    print("  - Temperature and PET contribute modestly (ET effects)")
    print("  - Month provides seasonal context")
    return


@app.cell
def _(np, plt, sns):
    # =========================================================================
    # Simulated attention weight heatmap over time
    # =========================================================================
    # Shows how attention weights shift depending on the hydrological regime.

    np.random.seed(77)
    _lookback = 30

    # Two scenarios: flood event vs dry baseflow period
    # --- Flood scenario ---
    _flood_attn = np.exp(-0.08 * np.arange(_lookback)[::-1])
    _flood_attn[25] += 3.0  # recent large storm
    _flood_attn[26] += 2.5
    _flood_attn[24] += 1.5
    _flood_attn /= _flood_attn.sum()

    # --- Baseflow scenario ---
    _base_attn = np.exp(-0.02 * np.arange(_lookback)[::-1])
    _base_attn += 0.1  # more uniform (baseflow depends on long-term storage)
    _base_attn /= _base_attn.sum()

    fig_attn2, axes_attn2 = plt.subplots(1, 2, figsize=(14, 4))

    axes_attn2[0].bar(range(_lookback), _flood_attn,
                      color=sns.color_palette("YlOrRd", _lookback))
    axes_attn2[0].set_xlabel("Days Before Prediction")
    axes_attn2[0].set_ylabel("Attention Weight")
    axes_attn2[0].set_title("Flood Event: Attention Focuses\non Recent Storm Days")
    axes_attn2[0].grid(True, alpha=0.3)

    axes_attn2[1].bar(range(_lookback), _base_attn,
                      color=sns.color_palette("YlGnBu", _lookback))
    axes_attn2[1].set_xlabel("Days Before Prediction")
    axes_attn2[1].set_ylabel("Attention Weight")
    axes_attn2[1].set_title("Baseflow Period: Attention Spread\nAcross Longer History")
    axes_attn2[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("Key insight: attention weights are DYNAMIC.")
    print("During floods, the model focuses on recent intense rainfall.")
    print("During baseflow, attention is spread across a longer history,")
    print("reflecting the slow drainage of deep storage.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. TiDE: The Simpler Alternative

    **TiDE** (Time-series Dense Encoder, Das et al., 2023) challenges the
    assumption that attention is necessary for good time-series forecasting.
    It is a pure **MLP-based** encoder-decoder that achieves accuracy
    competitive with Transformers while being much faster and simpler.

    ### Architecture

    ```
    Input sequence                          Output (prediction)
    [x_1, x_2, ..., x_T]                   [y_1]
           |                                  ^
           v                                  |
    +--------------+                   +--------------+
    |   Encoder    |  dense layers     |   Decoder    |
    | (MLP stack)  |  =============>   | (MLP stack)  |
    +--------------+                   +--------------+
           |                                  ^
           v                                  |
    [dense projection: compress T -> H]  [dense projection: H -> 1]
    ```

    ### Why TiDE Is Interesting for Hydrology

    | Aspect | TFT (Transformer) | TiDE (MLP) |
    |--------|-------------------|------------|
    | Training speed | Slow (attention is O(T^2)) | Fast (MLPs are O(T)) |
    | Inference speed | Moderate | Very fast |
    | Memory usage | High | Low |
    | Accuracy | Strong | Comparable (often within 1-2% NSE) |
    | Interpretability | Attention weights | Limited (black-box MLP) |
    | Complexity | High (many components) | Low (just dense layers) |

    The key message: **not every problem needs a Transformer**.  For many
    single-basin, single-step forecasting tasks in hydrology, TiDE provides
    an excellent accuracy-to-complexity ratio.

    ### When to Choose Which

    - **Choose TFT** when you need interpretability (variable importance,
      attention maps) or are doing multi-horizon forecasting.
    - **Choose TiDE** when you want fast iteration, low computational cost,
      and accuracy is the primary goal.
    - **Choose LSTM** when you have limited data, need a simple architecture,
      or want compatibility with the large body of hydrology-DL literature.
    """)
    return


@app.cell
def _(
    DEVICE,
    HAS_DARTS,
    np,
    pd,
    plt,
    test_df,
    time,
    torch,
    train_df,
    val_df,
):
    # =========================================================================
    # TiDE Training
    # =========================================================================

    tide_predictions = None
    tide_train_time = None
    tide_n_params = None

    if HAS_DARTS:
        # -----------------------------------------------------------------
        # Darts path
        # -----------------------------------------------------------------
        from darts import TimeSeries
        from darts.models import TiDEModel
        from darts.dataprocessing.transformers import Scaler

        # Convert to Darts TimeSeries
        _target_train = TimeSeries.from_dataframe(
            train_df.reset_index(), time_col="date", value_cols="discharge_spec"
        )
        _target_val = TimeSeries.from_dataframe(
            val_df.reset_index(), time_col="date", value_cols="discharge_spec"
        )
        _target_test = TimeSeries.from_dataframe(
            test_df.reset_index(), time_col="date", value_cols="discharge_spec"
        )

        _cov_cols = ["precipitation", "temperature_mean", "pet"]
        _all_cov_df = pd.concat([train_df, val_df, test_df])[_cov_cols].reset_index()
        _covariates = TimeSeries.from_dataframe(
            _all_cov_df, time_col="date", value_cols=_cov_cols
        )

        # Scale
        _target_scaler = Scaler()
        _cov_scaler = Scaler()
        _target_train_s = _target_scaler.fit_transform(_target_train)
        _target_val_s = _target_scaler.transform(_target_val)
        _covariates_s = _cov_scaler.fit_transform(_covariates)

        _tide = TiDEModel(
            input_chunk_length=60,
            output_chunk_length=1,
            num_encoder_layers=2,
            num_decoder_layers=2,
            decoder_output_dim=16,
            hidden_size=64,
            dropout=0.1,
            n_epochs=30,
            batch_size=64,
            random_state=42,
            pl_trainer_kwargs={
                "accelerator": "gpu" if DEVICE == "cuda" else "cpu",
                "enable_progress_bar": True,
            },
        )
        tide_n_params = None  # will be set after fitting

        _t0 = time.time()
        _tide.fit(
            series=_target_train_s,
            past_covariates=_covariates_s,
            val_series=_target_val_s,
            val_past_covariates=_covariates_s,
        )
        tide_train_time = time.time() - _t0
        print(f"TiDE training completed in {tide_train_time:.1f}s")

        try:
            tide_n_params = sum(
                p.numel() for p in _tide.model.parameters()
            )
        except Exception:
            tide_n_params = 0

        # Predict on test period
        _pred_ts = _tide.predict(
            n=len(test_df),
            series=_target_train_s.append(_target_val_s),
            past_covariates=_covariates_s,
        )
        _pred_ts = _target_scaler.inverse_transform(_pred_ts)
        _pred_vals = _pred_ts.values().flatten()
        _n_preds = min(len(_pred_vals), len(test_df))

        tide_predictions = pd.DataFrame({
            "date": test_df.index[:_n_preds],
            "observed": test_df["discharge_spec"].values[:_n_preds],
            "predicted": np.maximum(_pred_vals[:_n_preds], 0.0),
        })
        print(f"TiDE test predictions generated: {len(tide_predictions)} days")

    else:
        # -----------------------------------------------------------------
        # Fallback: Simple MLP encoder-decoder in pure PyTorch
        # -----------------------------------------------------------------
        print("darts not available. Training a simplified MLP encoder-decoder")
        print("in pure PyTorch as a stand-in for TiDE.\n")

        class SimpleTiDE(torch.nn.Module):
            """
            Minimal MLP encoder-decoder inspired by TiDE.

            Architecture:
                flatten input sequence -> encoder MLP -> bottleneck ->
                decoder MLP -> 1-step output
            """

            def __init__(self, n_features: int, seq_len: int = 60,
                         hidden_dim: int = 64):
                super().__init__()
                self.encoder = torch.nn.Sequential(
                    torch.nn.Linear(n_features * seq_len, hidden_dim),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(0.1),
                    torch.nn.Linear(hidden_dim, hidden_dim),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(0.1),
                )
                self.decoder = torch.nn.Sequential(
                    torch.nn.Linear(hidden_dim, hidden_dim),
                    torch.nn.ReLU(),
                    torch.nn.Linear(hidden_dim, 1),
                )

            def forward(self, x):
                # x: (batch, seq_len, n_features)
                batch_size = x.size(0)
                flat = x.reshape(batch_size, -1)
                encoded = self.encoder(flat)
                out = self.decoder(encoded).squeeze(-1)
                return out

        _features = ["precipitation", "temperature_mean", "pet"]
        _seq_len = 60

        def _make_seqs(df, features, seq_len):
            vals = df[features].values.astype(np.float32)
            target = df["discharge_spec"].values.astype(np.float32)
            X_list, y_list = [], []
            for i in range(len(df) - seq_len):
                X_list.append(vals[i:i + seq_len])
                y_list.append(target[i + seq_len - 1])
            return np.array(X_list), np.array(y_list)

        _X_tr, _y_tr = _make_seqs(train_df, _features, _seq_len)
        _X_vl, _y_vl = _make_seqs(val_df, _features, _seq_len)
        _X_te, _y_te = _make_seqs(test_df, _features, _seq_len)

        # Normalize
        _mn = _X_tr.reshape(-1, len(_features)).mean(axis=0)
        _sd = _X_tr.reshape(-1, len(_features)).std(axis=0)
        _sd[_sd == 0] = 1.0
        _X_tr = (_X_tr - _mn) / _sd
        _X_vl = (_X_vl - _mn) / _sd
        _X_te = (_X_te - _mn) / _sd

        _ym, _ys = _y_tr.mean(), _y_tr.std()
        _y_tr_n = (_y_tr - _ym) / _ys
        _y_vl_n = (_y_vl - _ym) / _ys

        _dev = torch.device(DEVICE if DEVICE != "mps" else "cpu")
        _tide_model = SimpleTiDE(
            n_features=len(_features), seq_len=_seq_len, hidden_dim=64
        ).to(_dev)
        tide_n_params = sum(p.numel() for p in _tide_model.parameters())
        print(f"Simplified TiDE model parameters: {tide_n_params:,}")

        _opt = torch.optim.Adam(_tide_model.parameters(), lr=1e-3)
        _lf = torch.nn.MSELoss()

        _trds = torch.utils.data.TensorDataset(
            torch.tensor(_X_tr), torch.tensor(_y_tr_n)
        )
        _vlds = torch.utils.data.TensorDataset(
            torch.tensor(_X_vl), torch.tensor(_y_vl_n)
        )
        _tr_dl = torch.utils.data.DataLoader(_trds, batch_size=64, shuffle=True)
        _vl_dl = torch.utils.data.DataLoader(_vlds, batch_size=128, shuffle=False)

        _n_epochs = 30
        _best_vl = float("inf")
        _tl_hist, _vl_hist = [], []
        _t0 = time.time()

        for _ep in range(_n_epochs):
            _tide_model.train()
            _el = 0.0
            _nb = 0
            for _xb, _yb in _tr_dl:
                _xb, _yb = _xb.to(_dev), _yb.to(_dev)
                _p = _tide_model(_xb)
                _l = _lf(_p, _yb)
                _opt.zero_grad()
                _l.backward()
                torch.nn.utils.clip_grad_norm_(_tide_model.parameters(), 1.0)
                _opt.step()
                _el += _l.item()
                _nb += 1
            _tl_hist.append(_el / max(_nb, 1))

            _tide_model.eval()
            _vll = 0.0
            _vnb = 0
            with torch.no_grad():
                for _xb, _yb in _vl_dl:
                    _xb, _yb = _xb.to(_dev), _yb.to(_dev)
                    _vll += _lf(_tide_model(_xb), _yb).item()
                    _vnb += 1
            _vl_hist.append(_vll / max(_vnb, 1))

            if _vl_hist[-1] < _best_vl:
                _best_vl = _vl_hist[-1]
                _best_st = {k: v.cpu().clone() for k, v in _tide_model.state_dict().items()}

            if (_ep + 1) % 10 == 0 or _ep == 0:
                print(f"  Epoch {_ep+1:3d}/{_n_epochs} | "
                      f"Train Loss: {_tl_hist[-1]:.4f} | "
                      f"Val Loss: {_vl_hist[-1]:.4f}")

        tide_train_time = time.time() - _t0
        _tide_model.load_state_dict(_best_st)
        print(f"\nTiDE (MLP) training completed in {tide_train_time:.1f}s")

        # Predict
        _tide_model.eval()
        _Xt = torch.tensor(_X_te).to(_dev)
        with torch.no_grad():
            _tp = _tide_model(_Xt).cpu().numpy()
        _tp = _tp * _ys + _ym
        _tp = np.maximum(_tp, 0.0)

        _n_preds = len(_tp)
        tide_predictions = pd.DataFrame({
            "date": test_df.index[_seq_len - 1:_seq_len - 1 + _n_preds],
            "observed": _y_te[:_n_preds],
            "predicted": _tp[:_n_preds],
        })

        # Plot training curves
        fig_tide_train, ax_tide = plt.subplots(figsize=(8, 4))
        ax_tide.plot(_tl_hist, label="Train Loss")
        ax_tide.plot(_vl_hist, label="Val Loss")
        ax_tide.set_xlabel("Epoch")
        ax_tide.set_ylabel("MSE Loss")
        ax_tide.set_title("TiDE (MLP) Training Progress")
        ax_tide.legend()
        ax_tide.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    print(f"\nTiDE test predictions: {len(tide_predictions)} days")
    return (
        tide_n_params,
        tide_predictions,
        tide_train_time,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### TiDE Test Predictions
    """)
    return


@app.cell
def _(nse, kge, plt, tide_predictions):
    # -------------------------------------------------------------------------
    # Evaluate and plot TiDE predictions
    # -------------------------------------------------------------------------
    _obs_t = tide_predictions["observed"].values
    _pred_t = tide_predictions["predicted"].values
    _nse_tide = nse(_obs_t, _pred_t)
    _kge_tide = kge(_obs_t, _pred_t)

    print(f"TiDE / MLP Model -- Test Metrics:")
    print(f"  NSE  = {_nse_tide:.3f}")
    print(f"  KGE  = {_kge_tide['kge']:.3f}")
    print(f"  r    = {_kge_tide['r']:.3f}")
    print(f"  alpha= {_kge_tide['alpha']:.3f}")
    print(f"  beta = {_kge_tide['beta']:.3f}")

    fig_tide_pred, axes_tide = plt.subplots(2, 1, figsize=(14, 7),
                                            gridspec_kw={"height_ratios": [3, 1]})

    _dates_t = tide_predictions["date"].values
    axes_tide[0].plot(_dates_t, _obs_t, label="Observed", color="black",
                      linewidth=0.8, alpha=0.8)
    axes_tide[0].plot(_dates_t, _pred_t, label="TiDE/MLP Predicted",
                      color="tab:green", linewidth=0.8, alpha=0.8)
    axes_tide[0].set_ylabel("Discharge (mm/day)")
    axes_tide[0].set_title(f"TiDE / MLP Model -- Test Period  |  NSE = {_nse_tide:.3f}")
    axes_tide[0].legend()
    axes_tide[0].grid(True, alpha=0.3)

    axes_tide[1].bar(_dates_t, _pred_t - _obs_t, color="tab:green", alpha=0.5, width=1)
    axes_tide[1].axhline(0, color="black", linewidth=0.5)
    axes_tide[1].set_ylabel("Residual")
    axes_tide[1].set_xlabel("Date")
    axes_tide[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. Comparison: TFT vs TiDE vs LSTM

    For the PyTorch demonstrations, compare scores on the shared test days of
    the same basin. Use the saved single-basin LSTM from Notebook 06 when it
    matches the dataset, or train a smaller LSTM here. These scores compare the
    complete setups, including their input variables and lookback lengths.
    """)
    return


@app.cell
def _(
    DEVICE,
    FOCUS_BASIN,
    HAS_DARTS,
    HAS_PF,
    hydro_df,
    np,
    pd,
    plt,
    test_df,
    tft_n_params,
    tft_predictions,
    tft_train_time,
    tide_n_params,
    tide_predictions,
    tide_train_time,
    time,
    torch,
    train_df,
    val_df,
    compute_all_metrics,
    list_available_predictions,
    load_predictions,
    Path,
):
    from src.evaluation import align_test_predictions as _align_test_predictions

    # =========================================================================
    # Load or train LSTM baseline
    # =========================================================================
    _project_root = Path(__file__).parent.parent
    _available = list_available_predictions(_project_root / "outputs" / "predictions")

    lstm_predictions = None
    lstm_train_time = None
    lstm_n_params = None

    _dataset = hydro_df.attrs.get("dataset")
    if _dataset and "lstm_single" in _available and not (HAS_PF or HAS_DARTS):
        try:
            _lstm_df = load_predictions("lstm_single", _project_root / "outputs" / "predictions")
            if (_lstm_df.attrs.get("dataset"), _lstm_df.attrs.get("lead_days")) == (_dataset, 0):
                _lstm_test = _lstm_df.loc[
                    _lstm_df["split"].eq("test") & _lstm_df["basin_id"].astype(str).eq(FOCUS_BASIN)
                ]
                if not _lstm_test.empty:
                    lstm_predictions = _lstm_test[["date", "observed", "predicted"]]
                    print(f"Loaded LSTM predictions from NB06 for basin {FOCUS_BASIN}.")
        except (OSError, ValueError) as _error:
            print(f"Could not read the saved LSTM predictions: {_error}")

    if lstm_predictions is None:
        print("No saved LSTM predictions found. Training a quick baseline LSTM...\n")

        class _QuickLSTM(torch.nn.Module):
            def __init__(self, n_features, hidden=32, n_layers=1):
                super().__init__()
                self.lstm = torch.nn.LSTM(n_features, hidden, n_layers,
                                          batch_first=True)
                self.fc = torch.nn.Linear(hidden, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :]).squeeze(-1)

        _features = ["precipitation", "temperature_mean", "pet"]
        _seq_len = 60

        def _mk_seq(df, feats, sl):
            v = df[feats].values.astype(np.float32)
            t = df["discharge_spec"].values.astype(np.float32)
            X, y = [], []
            for i in range(len(df) - sl):
                X.append(v[i:i+sl])
                y.append(t[i+sl-1])
            return np.array(X), np.array(y)

        _Xtr, _ytr = _mk_seq(train_df, _features, _seq_len)
        _Xvl, _yvl = _mk_seq(val_df, _features, _seq_len)
        _Xte, _yte = _mk_seq(test_df, _features, _seq_len)

        _m = _Xtr.reshape(-1, len(_features)).mean(0)
        _s = _Xtr.reshape(-1, len(_features)).std(0)
        _s[_s == 0] = 1.0
        _Xtr = (_Xtr - _m) / _s
        _Xvl = (_Xvl - _m) / _s
        _Xte = (_Xte - _m) / _s
        _ym2, _ys2 = _ytr.mean(), _ytr.std()
        _ytr_n = (_ytr - _ym2) / _ys2
        _yvl_n = (_yvl - _ym2) / _ys2

        _dev = torch.device(DEVICE if DEVICE != "mps" else "cpu")
        _lstm = _QuickLSTM(len(_features), hidden=32, n_layers=1).to(_dev)
        lstm_n_params = sum(p.numel() for p in _lstm.parameters())
        _opt = torch.optim.Adam(_lstm.parameters(), lr=1e-3)
        _lf = torch.nn.MSELoss()

        _tds = torch.utils.data.TensorDataset(
            torch.tensor(_Xtr), torch.tensor(_ytr_n)
        )
        _vds = torch.utils.data.TensorDataset(
            torch.tensor(_Xvl), torch.tensor(_yvl_n)
        )
        _tdl = torch.utils.data.DataLoader(_tds, batch_size=64, shuffle=True)
        _vdl = torch.utils.data.DataLoader(_vds, batch_size=128)

        _best_v = float("inf")
        _t0 = time.time()
        for _ep in range(30):
            _lstm.train()
            for _xb, _yb in _tdl:
                _xb, _yb = _xb.to(_dev), _yb.to(_dev)
                _l = _lf(_lstm(_xb), _yb)
                _opt.zero_grad()
                _l.backward()
                torch.nn.utils.clip_grad_norm_(_lstm.parameters(), 1.0)
                _opt.step()
            _lstm.eval()
            _vloss = 0.0
            _vn = 0
            with torch.no_grad():
                for _xb, _yb in _vdl:
                    _xb, _yb = _xb.to(_dev), _yb.to(_dev)
                    _vloss += _lf(_lstm(_xb), _yb).item()
                    _vn += 1
            _vavg = _vloss / max(_vn, 1)
            if _vavg < _best_v:
                _best_v = _vavg
                _best_lstm_st = {k: v.cpu().clone() for k, v in _lstm.state_dict().items()}
        lstm_train_time = time.time() - _t0
        _lstm.load_state_dict(_best_lstm_st)
        print(f"LSTM baseline trained in {lstm_train_time:.1f}s")

        _lstm.eval()
        with torch.no_grad():
            _lp = _lstm(torch.tensor(_Xte).to(_dev)).cpu().numpy()
        _lp = _lp * _ys2 + _ym2
        _lp = np.maximum(_lp, 0.0)

        lstm_predictions = pd.DataFrame({
            "date": test_df.index[_seq_len - 1:_seq_len - 1 + len(_lp)],
            "observed": _yte[:len(_lp)],
            "predicted": _lp[:len(_lp)],
        })

    # =========================================================================
    # Compute metrics for all three models
    # =========================================================================
    _model_frames = {
        "TFT/Attention": tft_predictions,
        "TiDE/MLP": tide_predictions,
        "LSTM": lstm_predictions,
    }
    if not (HAS_PF or HAS_DARTS):
        _aligned = _align_test_predictions({
            _name: _frame.assign(basin_id=FOCUS_BASIN, split="test")
            for _name, _frame in _model_frames.items()
        })
        if _aligned:
            _model_frames = _aligned
            print(f"Scoring {len(_model_frames['LSTM']):,} shared test days.")
    else:
        _aligned = {}

    if not _aligned:
        print("Scores describe each model's own test data and forcing setup.")

    _model_results = {}
    for _name, _df in _model_frames.items():
        _o = _df["observed"].values
        _p = _df["predicted"].values
        _m = compute_all_metrics(_o, _p)
        _model_results[_name] = _m

    metrics_comparison = pd.DataFrame(_model_results).T
    metrics_comparison = metrics_comparison[
        ["nse", "kge", "kge_r", "kge_alpha", "kge_beta", "rmse", "mae", "pbias"]
    ].round(3)

    # Add model metadata
    _params = {
        "TFT/Attention": tft_n_params,
        "TiDE/MLP": tide_n_params,
        "LSTM": lstm_n_params,
    }
    _times = {
        "TFT/Attention": tft_train_time,
        "TiDE/MLP": tide_train_time,
        "LSTM": lstm_train_time,
    }
    metrics_comparison["parameters"] = [
        f"{_params[n]:,}" if _params[n] else "N/A" for n in metrics_comparison.index
    ]
    metrics_comparison["train_time_s"] = [
        f"{_times[n]:.1f}" if _times[n] else "N/A" for n in metrics_comparison.index
    ]

    print("\n=== Model Comparison (Test Period) ===\n")
    print(metrics_comparison.to_string())
    return (
        lstm_n_params,
        lstm_predictions,
        lstm_train_time,
        metrics_comparison,
    )


@app.cell
def _(lstm_predictions, plt, tft_predictions, tide_predictions):
    # =========================================================================
    # Visual comparison: hydrographs
    # =========================================================================
    fig_comp, axes_comp = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    _models_plot = [
        ("TFT / Attention", tft_predictions, "tab:red"),
        ("TiDE / MLP", tide_predictions, "tab:green"),
        ("LSTM", lstm_predictions, "tab:blue"),
    ]

    for _ax, (_name, _df, _color) in zip(axes_comp, _models_plot):
        _ax.plot(_df["date"].values, _df["observed"].values,
                 color="black", linewidth=0.7, alpha=0.7, label="Observed")
        _ax.plot(_df["date"].values, _df["predicted"].values,
                 color=_color, linewidth=0.7, alpha=0.8, label=f"{_name}")
        _ax.set_ylabel("Discharge\n(mm/day)")
        _ax.set_title(_name)
        _ax.legend(loc="upper right")
        _ax.grid(True, alpha=0.3)

    axes_comp[-1].set_xlabel("Date")
    plt.suptitle("Model Comparison: Test Period Hydrographs", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(metrics_comparison, plt, sns):
    # =========================================================================
    # Bar chart comparison of key metrics
    # =========================================================================
    fig_bars, axes_bars = plt.subplots(1, 3, figsize=(14, 4))

    _metric_cols = ["nse", "kge", "rmse"]
    _titles = ["NSE (higher is better)", "KGE (higher is better)",
               "RMSE (lower is better)"]
    _palettes = ["Blues_d", "Greens_d", "Oranges_d"]

    for _ax, _col, _title, _pal in zip(axes_bars, _metric_cols, _titles, _palettes):
        _vals = metrics_comparison[_col].astype(float)
        sns.barplot(x=_vals.index, y=_vals.values, ax=_ax, palette=_pal)
        _ax.set_title(_title)
        _ax.set_ylabel(_col.upper())
        _ax.set_xlabel("")
        _ax.grid(True, alpha=0.3, axis="y")
        # Add value labels
        for _i, _v in enumerate(_vals.values):
            _ax.text(_i, _v + 0.01 * abs(_v), f"{_v:.3f}",
                     ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 8. Save Predictions

    We save the TFT and TiDE predictions in the standard format used by the
    grand comparison notebook (NB14).  This allows you to include these
    optional models in the final comparison even if you run NB13 later.
    """)
    return


@app.cell
def _(
    FOCUS_BASIN, HAS_DARTS, HAS_PF, Path, USING_SYNTHETIC, hydro_df, np,
    save_predictions, tft_predictions, tide_predictions,
):
    _project_root = Path(__file__).parent.parent
    _output_dir = _project_root / "outputs" / "predictions"
    _dataset = "NB08 synthetic" if USING_SYNTHETIC else hydro_df.attrs.get("dataset")

    # --- Save TFT predictions ---
    _tft_dates = tft_predictions["date"].values
    _tft_obs = tft_predictions["observed"].values
    _tft_pred = tft_predictions["predicted"].values

    save_predictions(
        basin_ids=np.full(len(_tft_dates), FOCUS_BASIN),
        dates=_tft_dates,
        observed=_tft_obs,
        predicted=_tft_pred,
        split=np.full(len(_tft_dates), "test"),
        model_name="tft" if HAS_PF else "attention_demo",
        output_dir=_output_dir,
        dataset=_dataset if not HAS_PF else None,
        lead_days=0 if not HAS_PF else None,
    )

    # --- Save TiDE predictions ---
    _tide_dates = tide_predictions["date"].values
    _tide_obs = tide_predictions["observed"].values
    _tide_pred = tide_predictions["predicted"].values

    save_predictions(
        basin_ids=np.full(len(_tide_dates), FOCUS_BASIN),
        dates=_tide_dates,
        observed=_tide_obs,
        predicted=_tide_pred,
        split=np.full(len(_tide_dates), "test"),
        model_name="tide" if HAS_DARTS else "tide_style_demo",
        output_dir=_output_dir,
        dataset=_dataset if not HAS_DARTS else None,
        lead_days=0 if not HAS_DARTS else None,
    )

    print("\nBoth prediction files saved. They will be picked up by NB14.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 9. Summary and Key Takeaways

    ### What We Covered

    | Topic | Key Point |
    |-------|-----------|
    | **Attention** | A learned, adaptive lag structure -- the model decides which past days matter most |
    | **TFT** | Combines attention with variable selection for accuracy + interpretability |
    | **TiDE** | Pure MLP encoder-decoder; fast, simple, and competitive with Transformers |
    | **Comparison** | All three models (LSTM, TFT, TiDE) can produce strong results; the best choice depends on your priorities |

    ### When Transformers Add Value

    Transformers (like TFT) are most beneficial when:
    - You need **interpretability** (variable importance, attention maps)
    - You are doing **multi-horizon forecasting** (e.g., 1-day to 7-day ahead)
    - You have **many input variables** and want the model to select the
      relevant ones automatically
    - You are working with **multiple catchments** and want to incorporate
      static attributes

    ### When Transformers Are Overkill

    Simpler models (LSTM, TiDE, even XGBoost) may be preferable when:
    - You have a **single basin** with a straightforward rainfall-runoff
      relationship
    - Training time matters (TiDE and LSTM train much faster)
    - You are doing **1-step-ahead prediction** only
    - You have **limited data** (Transformers are data-hungry)

    ### Practical Advice

    1. **Start simple.** Train an LSTM or XGBoost first. Only move to TFT if
       you need interpretability or multi-horizon capability.
    2. **TiDE is an excellent middle ground.** If LSTM is not enough but TFT
       is too heavy, TiDE is worth trying.
    3. **Attention weights are insightful but not causal.** They show
       correlation, not causation. Use them as a diagnostic tool, not as
       proof of a physical mechanism.
    4. **Training time matters at scale.** If you are training models for
       hundreds of catchments, TiDE's speed advantage compounds.

    ---

    ### References

    - Lim, B., et al. (2021). "Temporal Fusion Transformers for Interpretable
      Multi-horizon Time Series Forecasting." *International Journal of
      Forecasting*, 37(4), 1748-1764.
    - Das, A., et al. (2023). "Long-term Forecasting with TiDE: Time-series
      Dense Encoder." *ICML 2023*.
    - Vaswani, A., et al. (2017). "Attention Is All You Need." *NeurIPS 2017*.
    - Kratzert, F., et al. (2019). "Toward Improved Predictions in Ungauged
      Basins." *Water Resources Research*.

    ---

    **Next**: In Notebook 09 (also optional), we explore TSMixer and
    Mamba/State-Space Models -- architectures that go beyond attention.
    Or skip ahead to Notebook 10 (Physics-Informed DL) for the core path.
    """)
    return


if __name__ == "__main__":
    app.run()
