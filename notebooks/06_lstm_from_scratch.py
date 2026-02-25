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
    # Notebook 06: Your First LSTM -- From Scratch in PyTorch

    In this notebook we leave the world of hand-crafted features and gradient-boosted
    trees and step into deep learning proper.  We will:

    1. Learn the **PyTorch fundamentals** you need (tensors, autograd, modules, dataloaders)
    2. Prepare **sliding-window sequences** for an LSTM
    3. Build an LSTM model **from scratch** and inspect every tensor shape
    4. Write a **training loop by hand** so you understand every step
    5. Train on a **single basin** and compare with the XGBoost baseline from NB05
    6. Scale up to **regional multi-basin training** (the Kratzert approach)
    7. Save predictions in the standard format for the grand comparison (NB14)

    ## Prerequisites

    | Notebook | What you need from it |
    |----------|----------------------|
    | **NB02** | Intuition for layers, activations, and training = calibration |
    | **NB03** | Understanding of CAMELS-CH data, train/val/test splits |
    | **NB05** | XGBoost baseline results to compare against |

    > If you have not run NB03/NB05, don't worry -- this notebook includes a
    > **synthetic data fallback** so you can learn the PyTorch concepts
    > regardless of whether the real data is on disk.
    """)
    return


@app.cell
def _():
    # ── Core imports ──────────────────────────────────────────────────────
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # PyTorch
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    # Make sure we can import from src/
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from src.data_loader import (
        DEFAULT_FORCING_VARS,
        DEFAULT_SEQ_LENGTH,
        DEFAULT_TARGET,
        DEFAULT_TRAIN_END,
        DEFAULT_VAL_END,
        Normalizer,
        RunoffSequenceDataset,
        create_sequences,
        save_predictions,
    )
    from src.metrics import compute_all_metrics
    from src.models import LSTMRunoffModel
    from src.training import get_device, train_epoch, evaluate, train_model

    # Plotting defaults
    plt.rcParams["figure.figsize"] = (10, 5)
    plt.rcParams["figure.dpi"] = 100

    # Reproducibility
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("All imports successful.")
    return (
        DataLoader,
        DEFAULT_FORCING_VARS,
        DEFAULT_SEQ_LENGTH,
        DEFAULT_TARGET,
        DEFAULT_TRAIN_END,
        DEFAULT_VAL_END,
        LSTMRunoffModel,
        Normalizer,
        Path,
        RunoffSequenceDataset,
        SEED,
        TensorDataset,
        compute_all_metrics,
        create_sequences,
        evaluate,
        get_device,
        nn,
        np,
        pd,
        plt,
        save_predictions,
        sys,
        torch,
        train_epoch,
        train_model,
    )


# ======================================================================
# PART 1 -- PyTorch Fundamentals
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. PyTorch Fundamentals for Hydrologists

    Before we build an LSTM, let's cover the four PyTorch building blocks you
    will use in every deep-learning project.

    | Concept | One-liner | Hydrology analogy |
    |---------|-----------|-------------------|
    | **Tensor** | Multi-dimensional array with GPU support | Like a NumPy array that can run on a GPU |
    | **Autograd** | Automatic differentiation engine | Computes parameter sensitivities for free |
    | **nn.Module** | Base class for all models | Like a model class with `.run()` and `.calibrate()` |
    | **DataLoader** | Batching & shuffling utility | Feeds data to the model in manageable chunks |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.1 Tensors -- the foundation

    A tensor is just a multi-dimensional array.  If you know NumPy, you already
    know 90 % of the tensor API.  The two extras that matter for deep learning:

    * **Device awareness** -- tensors can live on the CPU or a GPU, and PyTorch
      moves data transparently.
    * **Gradient tracking** -- setting `requires_grad=True` tells PyTorch to
      record every operation so it can later compute derivatives automatically.
    """)
    return


@app.cell
def _(np, torch):
    # --- Tensors 101 ---

    # From a Python list
    t1 = torch.tensor([1.0, 2.0, 3.0])
    print(f"From list:       {t1}   shape={t1.shape}  dtype={t1.dtype}")

    # From a NumPy array (zero-copy when possible)
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    t2 = torch.from_numpy(arr)
    print(f"From numpy:      {t2.shape}  dtype={t2.dtype}")

    # Random tensor (like np.random.randn)
    t3 = torch.randn(3, 4)
    print(f"Random 3x4:      {t3.shape}")

    # Arithmetic works element-wise, exactly like NumPy
    print(f"t1 * 2 + 1:      {t1 * 2 + 1}")

    # Key difference from NumPy: gradient tracking
    x = torch.tensor([2.0], requires_grad=True)
    y = x ** 2 + 3 * x  # y = x^2 + 3x
    y.backward()         # compute dy/dx
    print(f"\nx = {x.item():.1f},  y = x^2 + 3x = {y.item():.1f}")
    print(f"dy/dx = 2x + 3 = {x.grad.item():.1f}   (PyTorch computed this automatically!)")
    return arr, t1, t2, t3, x, y


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.2 Autograd -- automatic differentiation

    In traditional hydrology, calibration algorithms like SCE-UA use
    *finite-difference* approximations of the gradient (perturb a parameter,
    re-run the model, measure change in the objective).  This is expensive:
    for $N$ parameters you need $N$ extra model runs per iteration.

    PyTorch's **autograd** records every arithmetic operation on tensors that
    have `requires_grad=True` and builds a computation graph.  Calling
    `.backward()` walks this graph in reverse (backpropagation) to compute
    *exact* gradients in a single pass -- regardless of how many parameters
    your model has.

    | Method | Cost per gradient step | Exact? |
    |--------|----------------------|--------|
    | Finite differences | O(N) model evaluations | Approximate |
    | Autograd (backprop) | O(1) backward pass | Exact |

    This is why deep learning can efficiently optimise models with millions of
    parameters.
    """)
    return


@app.cell
def _(torch):
    # --- Autograd in action: a mini "training step" ---

    # Imagine a trivial model: y_pred = w * x + b
    # We want to find w and b that minimise MSE against y_true.

    w = torch.tensor([0.0], requires_grad=True)
    b = torch.tensor([0.0], requires_grad=True)

    x_demo = torch.tensor([1.0, 2.0, 3.0, 4.0])
    y_true = torch.tensor([3.0, 5.0, 7.0, 9.0])  # true relationship: y = 2x + 1

    # Forward pass
    y_pred = w * x_demo + b
    _loss = ((y_pred - y_true) ** 2).mean()  # MSE

    # Backward pass -- computes dL/dw and dL/db in one shot
    _loss.backward()

    print(f"Initial w={w.item():.2f}, b={b.item():.2f}")
    print(f"Loss = {_loss.item():.4f}")
    print(f"dL/dw = {w.grad.item():.4f}   (tells us: increase w to reduce loss)")
    print(f"dL/db = {b.grad.item():.4f}   (tells us: increase b to reduce loss)")
    print(
        "\nWith these gradients a single optimizer step would move w toward 2.0 "
        "and b toward 1.0."
    )
    return b, w, x_demo, y_pred, y_true


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.3 nn.Module -- building models

    Every PyTorch model inherits from `nn.Module`.  You define:

    * `__init__` -- create the layers (like declaring storage compartments)
    * `forward`  -- describe the data flow through the layers (like the model equations)

    PyTorch handles parameter management, GPU transfer, and gradient computation
    for you.
    """)
    return


@app.cell
def _(nn, torch):
    # --- A minimal nn.Module example ---

    class TinyModel(nn.Module):
        """A one-layer network: input -> linear -> ReLU -> output."""

        def __init__(self, n_in: int, n_hidden: int, n_out: int):
            super().__init__()
            self.layer1 = nn.Linear(n_in, n_hidden)
            self.relu = nn.ReLU()
            self.layer2 = nn.Linear(n_hidden, n_out)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.layer1(x)   # shape: (batch, n_hidden)
            x = self.relu(x)     # element-wise non-linearity
            x = self.layer2(x)   # shape: (batch, n_out)
            return x

    demo_model = TinyModel(n_in=5, n_hidden=16, n_out=1)

    # PyTorch tracks every parameter automatically
    total_params = sum(p.numel() for p in demo_model.parameters())
    print(f"TinyModel  layers: {list(demo_model.named_children())}")
    print(f"Total parameters:  {total_params}")
    print(f"\nForward pass with random input:")

    demo_input = torch.randn(4, 5)  # batch_size=4, n_features=5
    demo_output = demo_model(demo_input)
    print(f"  Input shape:  {demo_input.shape}   (batch_size, n_features)")
    print(f"  Output shape: {demo_output.shape}  (batch_size, n_out)")
    return TinyModel, demo_input, demo_model, demo_output, total_params


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.4 DataLoader -- efficient batching

    Real datasets are too large to feed to the model in one go.  A `DataLoader`
    wraps a dataset and yields **mini-batches** -- small random subsets that
    the model processes one at a time.  This:

    * Keeps memory usage constant regardless of dataset size
    * Introduces stochasticity that helps optimisation escape local minima
    * Makes training faster by parallelising data loading
    """)
    return


@app.cell
def _(DataLoader, TensorDataset, torch):
    # --- DataLoader demo ---

    # Create a small toy dataset: 20 samples, 3 features, 1 target
    X_toy = torch.randn(20, 3)
    y_toy = torch.randn(20, 1)
    dataset_toy = TensorDataset(X_toy, y_toy)

    loader_toy = DataLoader(dataset_toy, batch_size=8, shuffle=True)

    print(f"Dataset size: {len(dataset_toy)} samples")
    print(f"Batch size:   8")
    print(f"Batches per epoch: {len(loader_toy)}")
    print()
    for _i, (_X_batch, _y_batch) in enumerate(loader_toy):
        print(f"  Batch {_i}: X shape={_X_batch.shape}, y shape={_y_batch.shape}")
    return X_toy, dataset_toy, loader_toy, y_toy


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > **Recap** -- With tensors, autograd, `nn.Module`, and `DataLoader` you
    > have everything needed to build, train, and evaluate any deep-learning
    > model.  The rest is architecture design and domain knowledge -- which is
    > where hydrology comes in.

    ---

    ## 2. Preparing Sequence Data for the LSTM

    ### Why LSTMs need sequences

    Recall from NB02 that an LSTM has a **cell state** -- a learned memory that
    evolves over time.  To leverage that memory, we feed the model a **window of
    consecutive days**, not a single day.

    In hydrology terms: today's runoff depends on the rainfall, temperature, and
    soil moisture conditions of the past days, weeks, or even months.  By
    providing a 365-day input window we let the LSTM "see" an entire
    hydrological year of antecedent conditions.

    ### Sliding window

    ```
    Day:  1  2  3  4  5  6  7  8  9  ...
          |---------- seq_len ---------|
          [  X_0 (input features)  ]  -> y_0 (target at last day)
             [  X_1                ]  -> y_1
                [  X_2             ]  -> y_2
    ```

    Each sample is a `(seq_len, n_features)` tensor paired with the runoff
    value at the final time step.
    """)
    return


@app.cell
def _(
    DEFAULT_FORCING_VARS,
    DEFAULT_SEQ_LENGTH,
    DEFAULT_TARGET,
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    Normalizer,
    Path,
    create_sequences,
    np,
    pd,
    plt,
):
    # ── Load real data OR fall back to synthetic ──────────────────────────
    #
    # We try to load the processed CAMELS-CH data produced in NB03.
    # If it is not available we generate a realistic synthetic dataset so
    # you can still follow along and learn the PyTorch / LSTM concepts.
    # ------------------------------------------------------------------

    _project_root = Path(__file__).parent.parent
    _data_dir = _project_root / "data" / "processed" / "timeseries"

    USE_SYNTHETIC = True  # Will be set to False if real data loads
    basin_data_all = {}   # basin_id -> DataFrame

    # --- Attempt to load real data -------------------------------------------
    try:
        _parquet_files = sorted(_data_dir.glob("*.parquet"))
        if _parquet_files:
            for f in _parquet_files[:10]:  # load up to 10 basins
                _df = pd.read_parquet(f)
                if DEFAULT_TARGET in _df.columns:
                    _bid = f.stem
                    basin_data_all[_bid] = _df
            if basin_data_all:
                USE_SYNTHETIC = False
                print(f"Loaded real CAMELS-CH data for {len(basin_data_all)} basins.")
    except Exception as _e:
        print(f"Could not load processed data: {_e}")

    # --- Synthetic fallback --------------------------------------------------
    if USE_SYNTHETIC:
        print("No processed data found -- generating synthetic hydrology dataset.")
        print("(This is perfectly fine for learning PyTorch and LSTM concepts.)\n")

        _rng = np.random.RandomState(42)
        _n_days = 10_000  # ~27 years: covers train (..2005), val (2006-2010), test (2011+)
        _dates = pd.date_range("1990-01-01", periods=_n_days, freq="D")

        def _make_synthetic_basin(basin_id: str, rng: np.random.RandomState) -> pd.DataFrame:
            """Generate a single synthetic basin with realistic seasonality."""
            doy = np.arange(_n_days) % 365
            # Seasonal temperature (degC)
            temp_mean = 10 + 12 * np.sin(2 * np.pi * (doy - 100) / 365) + rng.normal(0, 2, _n_days)
            temp_min = temp_mean - 3 - rng.exponential(1, _n_days)
            temp_max = temp_mean + 3 + rng.exponential(1, _n_days)
            # Precipitation (mm/d) -- exponential with seasonal modulation
            precip_scale = 4 + 2 * np.sin(2 * np.pi * (doy - 200) / 365)
            precipitation = rng.exponential(precip_scale, _n_days)
            precipitation[rng.random(_n_days) < 0.5] = 0  # ~50% dry days
            # PET (mm/d)
            pet = np.maximum(0, 2 + 3 * np.sin(2 * np.pi * (doy - 80) / 365) + rng.normal(0, 0.3, _n_days))
            # Simple non-linear rainfall-runoff (bucket-like)
            soil = np.zeros(_n_days)
            discharge = np.zeros(_n_days)
            _s = 50.0
            for t in range(1, _n_days):
                _s += precipitation[t] - pet[t] * min(_s / 200, 1.0)
                _s = max(_s, 0)
                # Baseflow + quickflow
                _bf = 0.01 * _s
                _qf = max(0, (_s - 150)) * 0.1 if _s > 150 else 0.0
                discharge[t] = _bf + _qf + rng.normal(0, 0.05)
                _s -= (_bf + _qf)
                _s = max(_s, 0)
                soil[t] = _s
            discharge = np.maximum(discharge, 0)

            return pd.DataFrame(
                {
                    "precipitation": precipitation,
                    "temperature_mean": temp_mean,
                    "temperature_min": temp_min,
                    "temperature_max": temp_max,
                    "pet": pet,
                    DEFAULT_TARGET: discharge,
                },
                index=_dates,
            )

        # Generate 5 synthetic basins with slightly different characteristics
        for _i in range(5):
            _bid = f"synth_{_i:03d}"
            basin_data_all[_bid] = _make_synthetic_basin(_bid, _rng)

        print(f"Generated {len(basin_data_all)} synthetic basins, each with {_n_days} days.")

    # ── Pick a single "focus" basin for the first exercises ───────────────
    # Prefer basin "2034" for consistency with NB04 (HBV) and NB05 (XGBoost)
    FOCUS_BASIN = "2034" if "2034" in basin_data_all else list(basin_data_all.keys())[0]
    df_focus = basin_data_all[FOCUS_BASIN].copy()
    print(f"\nFocus basin: {FOCUS_BASIN}")
    print(f"Date range:  {df_focus.index.min().date()} to {df_focus.index.max().date()}")
    print(f"Columns:     {list(df_focus.columns)}")
    print(df_focus.head(3))
    return FOCUS_BASIN, USE_SYNTHETIC, basin_data_all, df_focus


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.1 Train / Validation / Test Split

    As in NB03/NB05, we split by **time** -- never randomly -- to mimic a
    realistic forecasting scenario: the model only sees past data during
    training.
    """)
    return


@app.cell
def _(
    DEFAULT_FORCING_VARS,
    DEFAULT_SEQ_LENGTH,
    DEFAULT_TARGET,
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    Normalizer,
    create_sequences,
    df_focus,
    np,
    plt,
):
    # ── Temporal split ────────────────────────────────────────────────────
    df_train_raw = df_focus.loc[:DEFAULT_TRAIN_END].copy()
    df_val_raw = df_focus.loc[DEFAULT_TRAIN_END:DEFAULT_VAL_END].iloc[1:].copy()
    df_test_raw = df_focus.loc[DEFAULT_VAL_END:].iloc[1:].copy()

    print(f"Train: {len(df_train_raw):,} days  ({df_train_raw.index.min().date()} to {df_train_raw.index.max().date()})")
    print(f"Val:   {len(df_val_raw):,} days  ({df_val_raw.index.min().date()} to {df_val_raw.index.max().date()})")
    print(f"Test:  {len(df_test_raw):,} days  ({df_test_raw.index.min().date()} to {df_test_raw.index.max().date()})")

    # ── Normalisation ─────────────────────────────────────────────────────
    # We fit the normaliser on training data ONLY to prevent data leakage.
    forcing_cols = [c for c in DEFAULT_FORCING_VARS if c in df_focus.columns]

    feat_normalizer = Normalizer(method="zscore")
    feat_normalizer.fit(df_train_raw[forcing_cols].values)

    target_normalizer = Normalizer(method="log_zscore")  # discharge is right-skewed
    target_normalizer.fit(df_train_raw[[DEFAULT_TARGET]].values)

    # Apply normalisation
    for _df in [df_train_raw, df_val_raw, df_test_raw]:
        _df[forcing_cols] = feat_normalizer.transform(_df[forcing_cols].values)
        _df[DEFAULT_TARGET] = target_normalizer.transform(
            _df[[DEFAULT_TARGET]].values
        ).ravel()

    # Handle any NaN rows from the transform
    df_train_raw = df_train_raw.dropna()
    df_val_raw = df_val_raw.dropna()
    df_test_raw = df_test_raw.dropna()

    # ── Create sliding-window sequences ───────────────────────────────────
    SEQ_LEN = min(DEFAULT_SEQ_LENGTH, 180)  # 180 days keeps CPU training feasible

    X_train, y_train, dates_train = create_sequences(
        df_train_raw, forcing_vars=forcing_cols, target_var=DEFAULT_TARGET,
        seq_length=SEQ_LEN, stride=1,
    )
    X_val, y_val, dates_val = create_sequences(
        df_val_raw, forcing_vars=forcing_cols, target_var=DEFAULT_TARGET,
        seq_length=SEQ_LEN, stride=1,
    )
    X_test, y_test, dates_test = create_sequences(
        df_test_raw, forcing_vars=forcing_cols, target_var=DEFAULT_TARGET,
        seq_length=SEQ_LEN, stride=1,
    )

    print(f"\nSequence shapes (samples, seq_len, features):")
    print(f"  Train: {X_train.shape}")
    print(f"  Val:   {X_val.shape}")
    print(f"  Test:  {X_test.shape}")
    print(f"Target shapes:")
    print(f"  Train: {y_train.shape}")
    print(f"  Val:   {y_val.shape}")
    print(f"  Test:  {y_test.shape}")

    # ── Visualise a single sequence ───────────────────────────────────────
    _fig, _axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    _sample_idx = 0
    _seq = X_train[_sample_idx]  # shape (seq_len, n_features)
    _target_val = y_train[_sample_idx]

    for _j, _name in enumerate(forcing_cols):
        _axes[0].plot(_seq[:, _j], label=_name, alpha=0.8)
    _axes[0].set_ylabel("Normalised value")
    _axes[0].set_title(f"Single input sequence (sample {_sample_idx}, {SEQ_LEN} days)")
    _axes[0].legend(fontsize=8, ncol=3)
    _axes[0].grid(True, alpha=0.3)

    _axes[1].axhline(_target_val, color="red", linewidth=2, label=f"Target = {_target_val:.3f}")
    _axes[1].set_xlabel("Day within sequence")
    _axes[1].set_ylabel("Normalised discharge")
    _axes[1].set_title("Target: discharge on the last day of the window")
    _axes[1].legend()
    _axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    return (
        SEQ_LEN,
        X_test,
        X_train,
        X_val,
        dates_test,
        dates_train,
        dates_val,
        df_test_raw,
        df_train_raw,
        df_val_raw,
        feat_normalizer,
        forcing_cols,
        target_normalizer,
        y_test,
        y_train,
        y_val,
    )


# ======================================================================
# PART 3 -- Build the LSTM Model
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. Building the LSTM Model -- Step by Step

    ### 3.1 Recap: the LSTM cell

    Each time step the LSTM processes one day of input and updates two internal
    vectors:

    * **Hidden state** $h_t$ -- a compressed summary of everything seen so far.
      Think of it as the "output" of the cell at each time step.
    * **Cell state** $c_t$ -- a longer-term memory that information can flow
      through largely unchanged.  In hydrology terms, think of it as soil
      moisture storage.

    Three **gates** control the information flow:

    | Gate | What it does | Hydrology analogy |
    |------|-------------|-------------------|
    | **Forget** $f_t$ | Decides what to discard from $c_{t-1}$ | Drainage / ET |
    | **Input** $i_t$ | Decides what new information to store in $c_t$ | Infiltration |
    | **Output** $o_t$ | Decides what part of $c_t$ to expose as $h_t$ | Runoff generation |

    ### 3.2 The basic LSTM model

    Our `LSTMRunoffModel` (defined in `src/models.py`) is a clean, minimal
    architecture:

    ```
    Input                   LSTM                  Fully-connected
    (batch, seq, feats) --> (batch, seq, hidden) --> (batch, 1)
                                                      |
                                   take last time step, project to scalar output
    ```

    Let's instantiate it and trace the tensor shapes through the forward pass.
    """)
    return


@app.cell
def _(LSTMRunoffModel, SEQ_LEN, X_train, torch):
    # ── Model configuration ───────────────────────────────────────────────
    N_FEATURES = X_train.shape[2]  # number of input forcing variables
    HIDDEN_SIZE = 64               # number of LSTM hidden units
    NUM_LAYERS = 1                 # single LSTM layer for now
    OUTPUT_SIZE = 1                # predict one value (next-day discharge)

    # Instantiate the model (same class as in src/models.py)
    lstm_model = LSTMRunoffModel(
        input_size=N_FEATURES,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=OUTPUT_SIZE,
    )

    # ── Trace shapes through the forward pass ─────────────────────────────
    _dummy = torch.randn(4, SEQ_LEN, N_FEATURES)  # batch=4 for illustration
    print("=== Shape trace through the LSTM ===\n")
    print(f"Input tensor:    {_dummy.shape}     (batch_size, seq_len, n_features)")

    # Internal LSTM shapes
    _h0 = torch.zeros(NUM_LAYERS, 4, HIDDEN_SIZE)
    _c0 = torch.zeros(NUM_LAYERS, 4, HIDDEN_SIZE)
    print(f"Initial h0:      {_h0.shape}        (num_layers, batch_size, hidden_size)")
    print(f"Initial c0:      {_c0.shape}        (num_layers, batch_size, hidden_size)")

    _lstm_out, (_hn, _cn) = lstm_model.lstm(_dummy, (_h0, _c0))
    print(f"LSTM output:     {_lstm_out.shape}  (batch_size, seq_len, hidden_size)")
    print(f"  -> last step:  {_lstm_out[:, -1, :].shape}      (batch_size, hidden_size)")

    _final = lstm_model.fc(_lstm_out[:, -1, :])
    print(f"FC output:       {_final.shape}         (batch_size, output_size)")

    print(f"\n=== Model summary ===")
    _total = sum(p.numel() for p in lstm_model.parameters())
    _trainable = sum(p.numel() for p in lstm_model.parameters() if p.requires_grad)
    print(f"Total parameters:     {_total:,}")
    print(f"Trainable parameters: {_trainable:,}")

    # Show parameter breakdown
    print(f"\nParameter breakdown:")
    for name, param in lstm_model.named_parameters():
        print(f"  {name:30s}  shape={str(list(param.shape)):20s}  count={param.numel():,}")
    return HIDDEN_SIZE, N_FEATURES, NUM_LAYERS, OUTPUT_SIZE, lstm_model


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.3 Extended model: LSTM with static catchment attributes

    In the landmark Kratzert et al. (2019) paper, **static catchment attributes**
    (area, mean elevation, soil type, etc.) are concatenated to the LSTM output
    before the final linear layer.  This lets a single model learn how different
    catchments behave.

    We define `LSTMWithStatic` here for use in the regional training section later.
    """)
    return


@app.cell
def _(nn, torch):
    class LSTMWithStatic(nn.Module):
        """
        LSTM that also ingests static catchment attributes.

        Architecture:
            dynamic input -> LSTM -> concat(last hidden, static) -> FC -> output

        This mirrors the approach from Kratzert et al. (2019):
        static features tell the model *which* catchment it is modelling,
        while the LSTM processes the dynamic forcing sequence.
        """

        def __init__(
            self,
            input_size: int,
            hidden_size: int,
            num_layers: int,
            static_size: int,
            output_size: int = 1,
            dropout: float = 0.0,
        ):
            super().__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers

            self.lstm = nn.LSTM(
                input_size, hidden_size, num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
            )
            # After LSTM we concatenate the last hidden state with static features
            self.fc = nn.Sequential(
                nn.Linear(hidden_size + static_size, 32),
                nn.ReLU(),
                nn.Linear(32, output_size),
            )

        def forward(
            self,
            x: torch.Tensor,
            static: torch.Tensor,
        ) -> torch.Tensor:
            """
            Args:
                x:      (batch, seq_len, input_size) -- dynamic forcing data
                static: (batch, static_size) -- catchment attributes

            Returns:
                (batch, output_size) -- predicted discharge
            """
            # Initialise hidden states to zero
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
            c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)

            lstm_out, _ = self.lstm(x, (h0, c0))
            last_hidden = lstm_out[:, -1, :]  # (batch, hidden_size)

            # Concatenate temporal summary with static attributes
            combined = torch.cat([last_hidden, static], dim=1)  # (batch, hidden+static)
            out = self.fc(combined)
            return out

    # Quick shape check
    _demo_static_model = LSTMWithStatic(
        input_size=5, hidden_size=64, num_layers=1, static_size=3, output_size=1,
    )
    _x = torch.randn(4, 180, 5)
    _s = torch.randn(4, 3)
    _out = _demo_static_model(_x, _s)
    print(f"LSTMWithStatic  input: dynamic {_x.shape}, static {_s.shape}")
    print(f"                output: {_out.shape}")
    _p = sum(p.numel() for p in _demo_static_model.parameters())
    print(f"                params: {_p:,}")
    return (LSTMWithStatic,)


# ======================================================================
# PART 4 -- Training Loop From Scratch
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. The Training Loop -- From Scratch

    Before using the convenience function from `src.training.train_model`, it
    is crucial that you understand **every single step** that happens during
    training.  This section builds the loop manually so there is no magic.

    Each training epoch repeats four steps:

    ```
    for each mini-batch:
        1. FORWARD PASS    -- feed inputs through the model, get predictions
        2. COMPUTE LOSS    -- measure prediction error (MSE)
        3. BACKPROPAGATION -- compute gradients of loss w.r.t. all parameters
        4. OPTIMIZER STEP  -- update parameters in the direction that reduces loss
    ```

    Sounds familiar?  It is exactly the calibration loop you know from HBV or
    GR4J, except that the gradient is computed *exactly* by autograd instead of
    approximated by finite differences.
    """)
    return


@app.cell
def _(
    DataLoader,
    HIDDEN_SIZE,
    LSTMRunoffModel,
    NUM_LAYERS,
    N_FEATURES,
    OUTPUT_SIZE,
    RunoffSequenceDataset,
    X_train,
    X_val,
    get_device,
    nn,
    np,
    plt,
    torch,
    y_train,
    y_val,
):
    # ── Setup ─────────────────────────────────────────────────────────────
    device = get_device()

    # Create fresh model for this manual loop (so results are independent)
    model_manual = LSTMRunoffModel(
        input_size=N_FEATURES,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=OUTPUT_SIZE,
    ).to(device)

    # MSE loss -- the most common starting point
    loss_fn = nn.MSELoss()

    # Adam optimiser -- adaptive learning rate per parameter
    # lr=0.001 is a good default for most DL tasks
    optimizer = torch.optim.Adam(model_manual.parameters(), lr=1e-3)

    # DataLoaders
    train_dataset = RunoffSequenceDataset(X_train, y_train)
    val_dataset = RunoffSequenceDataset(X_val, y_val)

    BATCH_SIZE = 64
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Training samples:   {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")
    print(f"Batch size:         {BATCH_SIZE}")
    print(f"Batches/epoch:      {len(train_loader)}")
    print(f"Device:             {device}")

    # ── Manual training loop ──────────────────────────────────────────────
    N_EPOCHS_MANUAL = 15  # keep it short for demonstration
    train_losses_manual = []
    val_losses_manual = []

    print(f"\n{'Epoch':>6}  {'Train Loss':>12}  {'Val Loss':>12}")
    print("-" * 34)

    for epoch in range(N_EPOCHS_MANUAL):
        # --- TRAINING PHASE ---
        model_manual.train()  # enable training mode (activates dropout etc.)
        epoch_train_loss = 0.0
        n_batches = 0

        for _X_batch, _y_batch in train_loader:
            # Move data to device (CPU or GPU)
            _X_batch = _X_batch.to(device)
            _y_batch = _y_batch.to(device)

            # STEP 1: Forward pass
            predictions = model_manual(_X_batch)          # shape: (batch, 1)
            predictions = predictions.squeeze(-1)        # shape: (batch,)

            # STEP 2: Compute loss
            _loss = loss_fn(predictions, _y_batch)

            # STEP 3: Backpropagation -- compute gradients
            optimizer.zero_grad()   # clear old gradients
            _loss.backward()         # compute new gradients

            # (Optional but important) Gradient clipping to prevent
            # exploding gradients -- a common issue with LSTMs
            torch.nn.utils.clip_grad_norm_(model_manual.parameters(), max_norm=1.0)

            # STEP 4: Update parameters
            optimizer.step()

            epoch_train_loss += _loss.item()
            n_batches += 1

        avg_train = epoch_train_loss / n_batches

        # --- VALIDATION PHASE (no gradient computation) ---
        model_manual.eval()
        epoch_val_loss = 0.0
        n_val = 0

        with torch.no_grad():  # disable gradient tracking for speed
            for _X_batch, _y_batch in val_loader:
                _X_batch = _X_batch.to(device)
                _y_batch = _y_batch.to(device)
                preds = model_manual(_X_batch).squeeze(-1)
                epoch_val_loss += loss_fn(preds, _y_batch).item()
                n_val += 1

        avg_val = epoch_val_loss / max(n_val, 1)

        train_losses_manual.append(avg_train)
        val_losses_manual.append(avg_val)

        print(f"{epoch + 1:6d}  {avg_train:12.6f}  {avg_val:12.6f}")

    # ── Plot training curves ──────────────────────────────────────────────
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _ax.plot(range(1, N_EPOCHS_MANUAL + 1), train_losses_manual, "o-", label="Train loss")
    _ax.plot(range(1, N_EPOCHS_MANUAL + 1), val_losses_manual, "s-", label="Val loss")
    _ax.set_xlabel("Epoch")
    _ax.set_ylabel("MSE Loss")
    _ax.set_title("Manual Training Loop -- Loss Curves")
    _ax.legend()
    _ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    print(
        f"\nAfter {N_EPOCHS_MANUAL} epochs: train_loss={train_losses_manual[-1]:.6f}, "
        f"val_loss={val_losses_manual[-1]:.6f}"
    )
    return (
        BATCH_SIZE,
        N_EPOCHS_MANUAL,
        device,
        loss_fn,
        model_manual,
        optimizer,
        train_dataset,
        train_loader,
        train_losses_manual,
        val_dataset,
        val_loader,
        val_losses_manual,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > **What just happened?**
    >
    > In 15 epochs (a few seconds on CPU) the loss already started decreasing.
    > That is autograd + Adam doing their job: at every step the optimiser
    > receives an exact gradient and adjusts thousands of parameters
    > simultaneously.
    >
    > Compare this to SCE-UA which might need hundreds of model evaluations
    > to calibrate 10-20 parameters!  The efficiency of gradient-based
    > optimisation is **the** reason deep learning scales to large models.

    ---

    ## 5. Single-Basin Training (Full Run)

    Now let's do a proper training run with:

    * More epochs
    * **Learning rate scheduling** (ReduceLROnPlateau -- halve LR when validation
      loss stops improving)
    * **Early stopping** (stop if no improvement for `patience` epochs)

    We use the `train_model` function from `src.training`, which wraps
    everything we coded manually above.
    """)
    return


@app.cell
def _(
    BATCH_SIZE,
    DataLoader,
    HIDDEN_SIZE,
    LSTMRunoffModel,
    NUM_LAYERS,
    N_FEATURES,
    OUTPUT_SIZE,
    Path,
    RunoffSequenceDataset,
    X_train,
    X_val,
    device,
    nn,
    plt,
    torch,
    train_model,
    y_train,
    y_val,
):
    # ── Fresh model & optimiser ───────────────────────────────────────────
    torch.manual_seed(42)
    single_model = LSTMRunoffModel(
        input_size=N_FEATURES,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=OUTPUT_SIZE,
    )

    single_optimizer = torch.optim.Adam(single_model.parameters(), lr=1e-3)
    single_loss_fn = nn.MSELoss()

    # DataLoaders (re-create so the cell is self-contained)
    _train_ds = RunoffSequenceDataset(X_train, y_train)
    _val_ds = RunoffSequenceDataset(X_val, y_val)
    _train_loader = DataLoader(_train_ds, batch_size=BATCH_SIZE, shuffle=True)
    _val_loader = DataLoader(_val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # ── Train with early stopping ─────────────────────────────────────────
    _ckpt_dir = Path(__file__).parent.parent / "models" / "saved" / "lstm_single"

    history_single = train_model(
        model=single_model,
        train_loader=_train_loader,
        val_loader=_val_loader,
        optimizer=single_optimizer,
        loss_fn=single_loss_fn,
        n_epochs=50,
        device=device,
        patience=10,
        checkpoint_dir=_ckpt_dir,
        print_every=5,
    )

    # ── Plot loss curves ──────────────────────────────────────────────────
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(12, 4))

    _epochs = range(1, len(history_single["train_loss"]) + 1)
    _ax1.plot(_epochs, history_single["train_loss"], label="Train")
    _ax1.plot(_epochs, history_single["val_loss"], label="Validation")
    _ax1.axvline(history_single["best_epoch"] + 1, color="red", linestyle="--", alpha=0.5,
                 label=f"Best epoch ({history_single['best_epoch'] + 1})")
    _ax1.set_xlabel("Epoch")
    _ax1.set_ylabel("MSE Loss")
    _ax1.set_title("Single-Basin LSTM Training")
    _ax1.legend()
    _ax1.grid(True, alpha=0.3)

    _ax2.plot(_epochs, history_single["lr_history"], "g-")
    _ax2.set_xlabel("Epoch")
    _ax2.set_ylabel("Learning Rate")
    _ax2.set_title("Learning Rate Schedule")
    _ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    return history_single, single_loss_fn, single_model, single_optimizer


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.1 Predictions and Hydrograph

    Let's generate predictions on the **test set** and plot a hydrograph.
    Remember: the test period was *never* seen during training.
    """)
    return


@app.cell
def _(
    BATCH_SIZE,
    DataLoader,
    RunoffSequenceDataset,
    X_test,
    X_train,
    X_val,
    compute_all_metrics,
    dates_test,
    dates_train,
    dates_val,
    device,
    np,
    pd,
    plt,
    single_model,
    target_normalizer,
    torch,
    y_test,
    y_train,
    y_val,
):
    def predict(model, X, batch_size=256, _device=device):
        """Generate predictions from a trained model."""
        model.eval()
        ds = RunoffSequenceDataset(X, np.zeros(len(X)))  # dummy targets
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        preds = []
        with torch.no_grad():
            for batch in loader:
                X_b = batch[0].to(_device)
                out = model(X_b).squeeze(-1).cpu().numpy()
                preds.append(out)
        return np.concatenate(preds)

    # Predict on all splits
    pred_train_norm = predict(single_model, X_train)
    pred_val_norm = predict(single_model, X_val)
    pred_test_norm = predict(single_model, X_test)

    # Inverse-transform back to original discharge units
    pred_train_orig = np.maximum(target_normalizer.inverse_transform(pred_train_norm), 0.0)
    pred_val_orig = np.maximum(target_normalizer.inverse_transform(pred_val_norm), 0.0)
    pred_test_orig = np.maximum(target_normalizer.inverse_transform(pred_test_norm), 0.0)
    obs_train_orig = target_normalizer.inverse_transform(y_train)
    obs_val_orig = target_normalizer.inverse_transform(y_val)
    obs_test_orig = target_normalizer.inverse_transform(y_test)

    # ── Compute metrics ───────────────────────────────────────────────────
    metrics_train = compute_all_metrics(obs_train_orig, pred_train_orig)
    metrics_val = compute_all_metrics(obs_val_orig, pred_val_orig)
    metrics_test = compute_all_metrics(obs_test_orig, pred_test_orig)

    print("=== Single-Basin LSTM -- Test Metrics ===\n")
    _metrics_df = pd.DataFrame(
        {"Train": metrics_train, "Validation": metrics_val, "Test": metrics_test}
    ).round(4)
    print(_metrics_df.to_string())

    # ── Hydrograph ────────────────────────────────────────────────────────
    _fig, _axes = plt.subplots(3, 1, figsize=(14, 10), sharex=False)

    for _ax, _dates, _obs, _pred, _title in [
        (_axes[0], dates_train, obs_train_orig, pred_train_orig, "Train"),
        (_axes[1], dates_val, obs_val_orig, pred_val_orig, "Validation"),
        (_axes[2], dates_test, obs_test_orig, pred_test_orig, "Test"),
    ]:
        _ax.plot(_dates, _obs, "b-", alpha=0.7, linewidth=0.8, label="Observed")
        _ax.plot(_dates, _pred, "r-", alpha=0.7, linewidth=0.8, label="LSTM Predicted")
        _nse = compute_all_metrics(_obs, _pred)["nse"]
        _ax.set_title(f"{_title} Period  (NSE = {_nse:.3f})")
        _ax.set_ylabel("Discharge")
        _ax.legend(loc="upper right")
        _ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    return (
        metrics_test,
        metrics_train,
        metrics_val,
        obs_test_orig,
        obs_train_orig,
        obs_val_orig,
        pred_test_norm,
        pred_test_orig,
        pred_train_norm,
        pred_train_orig,
        pred_val_norm,
        pred_val_orig,
        predict,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.2 Comparison with XGBoost (NB05)

    If you have run NB05 and saved XGBoost predictions, we can load them for a
    side-by-side comparison.  If not, we will note the expected differences
    qualitatively.
    """)
    return


@app.cell
def _(
    Path,
    compute_all_metrics,
    dates_test,
    np,
    obs_test_orig,
    pd,
    plt,
    pred_test_orig,
):
    # Try loading XGBoost predictions from NB05
    _project_root = Path(__file__).parent.parent
    _xgb_path = _project_root / "outputs" / "predictions" / "xgboost_single.parquet"

    xgb_test_pred = None
    xgb_test_obs = None
    _xgb_dates = None

    if _xgb_path.exists():
        _xgb_df = pd.read_parquet(_xgb_path)
        # Filter to same basin as LSTM focus basin
        if "basin_id" in _xgb_df.columns:
            _xgb_df = _xgb_df[_xgb_df["basin_id"] == FOCUS_BASIN]
        _xgb_test = _xgb_df[_xgb_df["split"] == "test"].copy()
        if len(_xgb_test) > 0:
            _xgb_test = _xgb_test.set_index("date").sort_index()
            xgb_test_pred = _xgb_test["predicted"].values
            xgb_test_obs = _xgb_test["observed"].values
            _xgb_dates = _xgb_test.index
            print(f"Loaded XGBoost predictions from NB05 (basin {FOCUS_BASIN}).")
        else:
            print(f"XGBoost predictions found but no data for basin {FOCUS_BASIN}.")
    else:
        print(f"XGBoost predictions not found at {_xgb_path}.")
        print("Run NB05 first for a direct comparison, or review the qualitative notes below.")

    # ── Side-by-side table ────────────────────────────────────────────────
    _comparison = {"LSTM (single basin)": compute_all_metrics(obs_test_orig, pred_test_orig)}
    if xgb_test_pred is not None and xgb_test_obs is not None:
        _comparison["XGBoost (single basin)"] = compute_all_metrics(xgb_test_obs, xgb_test_pred)

    comparison_df = pd.DataFrame(_comparison).round(4)
    print("\n=== Test-Period Comparison ===\n")
    print(comparison_df.to_string())

    # ── Hydrograph comparison ─────────────────────────────────────────────
    if xgb_test_pred is not None and _xgb_dates is not None:
        # Align by date: find the overlapping period
        _lstm_series = pd.Series(pred_test_orig, index=pd.DatetimeIndex(dates_test), name="lstm")
        _obs_series = pd.Series(obs_test_orig, index=pd.DatetimeIndex(dates_test), name="obs")
        _xgb_series = pd.Series(xgb_test_pred, index=pd.DatetimeIndex(_xgb_dates), name="xgb")

        _aligned = pd.concat([_obs_series, _lstm_series, _xgb_series], axis=1).dropna()
        print(f"\nOverlapping test period: {_aligned.index.min().date()} to {_aligned.index.max().date()} ({len(_aligned)} days)")

        _fig, _ax = plt.subplots(figsize=(14, 5))
        _ax.plot(_aligned.index, _aligned["obs"], "b-", alpha=0.7, linewidth=0.8, label="Observed")
        _ax.plot(_aligned.index, _aligned["lstm"], "r-", alpha=0.7, linewidth=0.8, label="LSTM")
        _ax.plot(_aligned.index, _aligned["xgb"], "g--", alpha=0.7, linewidth=0.8, label="XGBoost")
        _ax.set_xlabel("Date")
        _ax.set_ylabel("Discharge (mm/day)")
        _ax.set_title(f"Test Period: LSTM vs XGBoost (Basin {FOCUS_BASIN})")
        _ax.legend()
        _ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    else:
        print("\nExpected differences (from the literature):")
        print("  - LSTM generally captures recession limbs and baseflow dynamics better")
        print("  - XGBoost may match or exceed LSTM for peak flows (if lag features are well-chosen)")
        print("  - LSTM's advantage grows as the time horizon and data volume increase")
    return comparison_df, xgb_test_obs, xgb_test_pred


# ======================================================================
# PART 6 -- Regional Multi-Basin Training
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. Regional Multi-Basin Training -- The Kratzert Approach

    ### Why train one model on many basins?

    Kratzert et al. (2019) showed that a *single* LSTM trained on ~500 basins
    simultaneously outperformed models calibrated *individually* for each basin.
    The intuition:

    * The model sees a much larger and more diverse training set.
    * Patterns learned from one basin (e.g., snowmelt dynamics) transfer to
      others.
    * Static catchment attributes tell the model *which* basin it is dealing
      with, allowing it to adapt its behaviour.

    This is conceptually similar to **regionalisation** in traditional hydrology
    (estimating parameters for ungauged basins), but the LSTM learns the
    mapping from attributes to behaviour automatically.

    ### Implementation plan

    1. Pool sequences from all basins into one big training set
    2. Generate simple synthetic "static attributes" (if using synthetic data)
    3. Use the `LSTMWithStatic` model defined above
    4. Train and evaluate per-basin performance
    """)
    return


@app.cell
def _(
    BATCH_SIZE,
    DEFAULT_FORCING_VARS,
    DEFAULT_TARGET,
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    DataLoader,
    LSTMWithStatic,
    Normalizer,
    RunoffSequenceDataset,
    SEQ_LEN,
    basin_data_all,
    create_sequences,
    device,
    nn,
    np,
    plt,
    torch,
    train_model,
    Path,
):
    # ── Prepare multi-basin data ──────────────────────────────────────────
    basin_ids_all = sorted(basin_data_all.keys())
    n_basins = len(basin_ids_all)
    print(f"Number of basins for regional training: {n_basins}")

    # Forcing columns available in our data
    _forcing_cols = [c for c in DEFAULT_FORCING_VARS if c in basin_data_all[basin_ids_all[0]].columns]

    # ── Create synthetic static attributes if needed ──────────────────────
    # In the real CAMELS-CH workflow, these come from the attribute tables.
    # Here we generate simple numeric descriptors per basin.
    N_STATIC = 4
    _rng = np.random.RandomState(42)
    static_attrs = {}
    for _i, _bid in enumerate(basin_ids_all):
        static_attrs[_bid] = _rng.randn(N_STATIC).astype(np.float32)

    # ── Per-basin: normalise, create sequences, split ─────────────────────
    X_reg_train_list, y_reg_train_list, s_reg_train_list = [], [], []
    X_reg_val_list, y_reg_val_list, s_reg_val_list = [], [], []
    X_reg_test_list, y_reg_test_list, s_reg_test_list = [], [], []
    dates_reg_test_dict = {}  # for per-basin evaluation later
    basin_ids_test_list = []
    target_normalizers = {}  # store per-basin target normalizers for inverse transform

    for _bid in basin_ids_all:
        _df = basin_data_all[_bid].copy()

        # Temporal split
        _df_tr = _df.loc[:DEFAULT_TRAIN_END].copy()
        _df_va = _df.loc[DEFAULT_TRAIN_END:DEFAULT_VAL_END].iloc[1:].copy()
        _df_te = _df.loc[DEFAULT_VAL_END:].iloc[1:].copy()

        if len(_df_tr) < SEQ_LEN + 10 or len(_df_va) < SEQ_LEN + 1:
            continue  # skip basins with insufficient data

        # Normalise (fit on train only)
        _fnorm = Normalizer("zscore").fit(_df_tr[_forcing_cols].values)
        _tnorm = Normalizer("log_zscore").fit(_df_tr[[DEFAULT_TARGET]].values)
        target_normalizers[_bid] = _tnorm

        for _part in [_df_tr, _df_va, _df_te]:
            _part[_forcing_cols] = _fnorm.transform(_part[_forcing_cols].values)
            _part[DEFAULT_TARGET] = _tnorm.transform(_part[[DEFAULT_TARGET]].values).ravel()

        _df_tr = _df_tr.dropna()
        _df_va = _df_va.dropna()
        _df_te = _df_te.dropna()

        # Create sequences
        for _part, _xl, _yl, _sl in [
            (_df_tr, X_reg_train_list, y_reg_train_list, s_reg_train_list),
            (_df_va, X_reg_val_list, y_reg_val_list, s_reg_val_list),
            (_df_te, X_reg_test_list, y_reg_test_list, s_reg_test_list),
        ]:
            if len(_part) < SEQ_LEN + 1:
                continue
            _X, _y, _d = create_sequences(
                _part, forcing_vars=_forcing_cols, target_var=DEFAULT_TARGET,
                seq_length=SEQ_LEN, stride=1,
            )
            _xl.append(_X)
            _yl.append(_y)
            # Broadcast static attributes to match number of sequences
            _sl.append(np.tile(static_attrs[_bid], (len(_X), 1)))

            if _part is _df_te:
                # Store test dates per basin for evaluation
                dates_reg_test_dict[_bid] = _d
                basin_ids_test_list.extend([_bid] * len(_X))

    # Concatenate
    X_reg_train = np.concatenate(X_reg_train_list)
    y_reg_train = np.concatenate(y_reg_train_list)
    s_reg_train = np.concatenate(s_reg_train_list)

    X_reg_val = np.concatenate(X_reg_val_list)
    y_reg_val = np.concatenate(y_reg_val_list)
    s_reg_val = np.concatenate(s_reg_val_list)

    X_reg_test = np.concatenate(X_reg_test_list)
    y_reg_test = np.concatenate(y_reg_test_list)
    s_reg_test = np.concatenate(s_reg_test_list)

    print(f"\nRegional dataset sizes:")
    print(f"  Train: {X_reg_train.shape[0]:,} sequences from {n_basins} basins")
    print(f"  Val:   {X_reg_val.shape[0]:,}")
    print(f"  Test:  {X_reg_test.shape[0]:,}")
    print(f"  Static attributes per basin: {N_STATIC}")

    # ── DataLoaders ───────────────────────────────────────────────────────
    reg_train_ds = RunoffSequenceDataset(X_reg_train, y_reg_train, s_reg_train)
    reg_val_ds = RunoffSequenceDataset(X_reg_val, y_reg_val, s_reg_val)

    reg_train_loader = DataLoader(reg_train_ds, batch_size=BATCH_SIZE, shuffle=True)
    reg_val_loader = DataLoader(reg_val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # ── Regional LSTM with static features ────────────────────────────────
    torch.manual_seed(42)
    regional_model = LSTMWithStatic(
        input_size=X_reg_train.shape[2],
        hidden_size=64,
        num_layers=1,
        static_size=N_STATIC,
        output_size=1,
        dropout=0.0,
    )
    reg_optimizer = torch.optim.Adam(regional_model.parameters(), lr=1e-3)
    reg_loss_fn = nn.MSELoss()

    _ckpt_dir_reg = Path(__file__).parent.parent / "models" / "saved" / "lstm_regional"

    history_regional = train_model(
        model=regional_model,
        train_loader=reg_train_loader,
        val_loader=reg_val_loader,
        optimizer=reg_optimizer,
        loss_fn=reg_loss_fn,
        n_epochs=50,
        device=device,
        patience=10,
        checkpoint_dir=_ckpt_dir_reg,
        print_every=5,
    )

    # ── Plot ──────────────────────────────────────────────────────────────
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _ep = range(1, len(history_regional["train_loss"]) + 1)
    _ax.plot(_ep, history_regional["train_loss"], label="Train")
    _ax.plot(_ep, history_regional["val_loss"], label="Validation")
    _ax.axvline(history_regional["best_epoch"] + 1, color="red", linestyle="--", alpha=0.5,
                label=f"Best epoch ({history_regional['best_epoch'] + 1})")
    _ax.set_xlabel("Epoch")
    _ax.set_ylabel("MSE Loss")
    _ax.set_title("Regional Multi-Basin LSTM Training")
    _ax.legend()
    _ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    return (
        N_STATIC,
        X_reg_test,
        X_reg_train,
        X_reg_val,
        basin_ids_all,
        basin_ids_test_list,
        dates_reg_test_dict,
        history_regional,
        n_basins,
        reg_loss_fn,
        reg_optimizer,
        reg_train_ds,
        reg_train_loader,
        reg_val_ds,
        reg_val_loader,
        regional_model,
        s_reg_test,
        s_reg_train,
        s_reg_val,
        static_attrs,
        target_normalizers,
        y_reg_test,
        y_reg_train,
        y_reg_val,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.1 Per-Basin Performance

    A key evaluation of regional models: how does the *single* regional model
    perform on each individual basin?  We expect it to generalise well because
    the static features tell the model which basin it is modelling.
    """)
    return


@app.cell
def _(
    BATCH_SIZE,
    DataLoader,
    RunoffSequenceDataset,
    X_reg_test,
    basin_ids_all,
    basin_ids_test_list,
    compute_all_metrics,
    device,
    np,
    pd,
    plt,
    regional_model,
    s_reg_test,
    target_normalizers,
    torch,
    y_reg_test,
):
    # ── Generate regional predictions on test set ─────────────────────────
    regional_model.eval()
    _test_ds = RunoffSequenceDataset(X_reg_test, y_reg_test, s_reg_test)
    _test_loader = DataLoader(_test_ds, batch_size=BATCH_SIZE, shuffle=False)

    _reg_preds_norm = []
    with torch.no_grad():
        for batch in _test_loader:
            _X, _s, _y = batch
            _X = _X.to(device)
            _s = _s.to(device)
            _out = regional_model(_X, _s).squeeze(-1).cpu().numpy()
            _reg_preds_norm.append(_out)

    _reg_preds_norm = np.concatenate(_reg_preds_norm)

    # ── Inverse-transform predictions & observations per basin ────────────
    # The model predicts in normalised (log-zscore) space.  We must convert
    # back to original discharge units before evaluation and saving.
    _basin_arr = np.array(basin_ids_test_list)
    reg_preds_all = np.empty_like(_reg_preds_norm)
    reg_obs_all = np.empty_like(y_reg_test)

    for _bid in basin_ids_all:
        _mask = _basin_arr == _bid
        if _mask.sum() == 0:
            continue
        _tnorm = target_normalizers[_bid]
        reg_preds_all[_mask] = _tnorm.inverse_transform(_reg_preds_norm[_mask])
        reg_obs_all[_mask] = _tnorm.inverse_transform(y_reg_test[_mask])

    # Clip predictions: discharge cannot be negative
    reg_preds_all = np.maximum(reg_preds_all, 0.0)

    # ── Per-basin metrics ─────────────────────────────────────────────────
    per_basin_metrics = {}

    for _bid in basin_ids_all:
        _mask = _basin_arr == _bid
        if _mask.sum() < 10:
            continue
        _obs = reg_obs_all[_mask]
        _pred = reg_preds_all[_mask]
        _m = compute_all_metrics(_obs, _pred)
        per_basin_metrics[_bid] = _m

    per_basin_df = pd.DataFrame(per_basin_metrics).T
    print("=== Per-Basin Regional LSTM Metrics (Test Set) ===\n")
    print(per_basin_df[["nse", "kge", "rmse", "pbias"]].round(4).to_string())

    # ── Bar chart of per-basin NSE ────────────────────────────────────────
    _fig, _ax = plt.subplots(figsize=(max(6, n_basins * 1.5), 4))
    _nse_vals = per_basin_df["nse"].values
    _colors = ["#2ca02c" if v > 0.5 else "#ff7f0e" if v > 0 else "#d62728" for v in _nse_vals]
    _ax.bar(range(len(per_basin_df)), _nse_vals, color=_colors, edgecolor="black", linewidth=0.5)
    _ax.set_xticks(range(len(per_basin_df)))
    _ax.set_xticklabels(per_basin_df.index, rotation=45, ha="right")
    _ax.set_ylabel("NSE")
    _ax.set_title("Regional LSTM -- Per-Basin NSE (Test Period)")
    _ax.axhline(0, color="black", linewidth=0.5)
    _ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="NSE = 0.5")
    _ax.legend()
    _ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.show()

    print(f"\nMedian NSE across basins: {per_basin_df['nse'].median():.4f}")
    return per_basin_df, per_basin_metrics, reg_obs_all, reg_preds_all


# ======================================================================
# PART 7 -- Direct Comparison
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. Direct Comparison: LSTM vs XGBoost

    How do the LSTM models stack up against gradient boosting?

    ### Where LSTMs tend to win

    * **Recession limbs** -- the LSTM's memory lets it model the slow decay
      of discharge after a storm without explicit lag features.
    * **Snowmelt dynamics** -- accumulated memory over weeks/months captures
      temperature-driven melt processes.
    * **Multi-basin generalisation** -- a single regional LSTM often outperforms
      basin-specific XGBoost models.

    ### Where XGBoost may win

    * **Peak flows** -- XGBoost with well-engineered lag features can be very
      competitive for short-term peaks.
    * **Small datasets** -- XGBoost needs less data and is less prone to
      overfitting with limited samples.
    * **Training speed** -- XGBoost trains in seconds; LSTMs need minutes to
      hours.
    * **Interpretability** -- SHAP values give clear feature attributions.

    ### Regularisation tips for LSTMs

    Unlike XGBoost (which has built-in regularisation via tree constraints), LSTMs
    need explicit strategies to prevent overfitting:

    - **Dropout** -- Apply dropout between LSTM layers and before the fully-connected
      head. Typical values: 0.1-0.3. Our `LSTMRunoffModel` in `src/models.py`
      supports a `dropout` parameter for this.
    - **Early stopping** -- Monitor validation loss and stop training when it
      plateaus. The training loop in this notebook already does this.
    - **Weight decay (L2)** -- Add `weight_decay=1e-5` to the Adam optimiser to
      penalise large weights.
    - **Data augmentation** -- Unlike images, augmenting hydrological time series
      is not straightforward. However, some options exist:
      - *Gaussian noise injection*: add small noise to forcings during training
        (simulates measurement uncertainty).
      - *Temporal jittering*: randomly shift sequences by +/- 1-2 days.
      - *Multi-basin training*: the most effective "augmentation" is simply
        training on more basins (Kratzert et al., 2019).
    """)
    return


@app.cell
def _(
    Path,
    comparison_df,
    compute_all_metrics,
    metrics_test,
    np,
    pd,
    per_basin_df,
):
    # ── Build summary comparison table ────────────────────────────────────
    _project_root = Path(__file__).parent.parent

    # Gather all available results
    _results = {
        "LSTM (single)": {
            "NSE": metrics_test.get("nse", np.nan),
            "KGE": metrics_test.get("kge", np.nan),
            "RMSE": metrics_test.get("rmse", np.nan),
            "PBIAS": metrics_test.get("pbias", np.nan),
        },
    }

    if per_basin_df is not None and len(per_basin_df) > 0:
        _results["LSTM (regional, median)"] = {
            "NSE": per_basin_df["nse"].median(),
            "KGE": per_basin_df["kge"].median(),
            "RMSE": per_basin_df["rmse"].median(),
            "PBIAS": per_basin_df["pbias"].median(),
        }

    # Try to load XGBoost results
    for _name, _file in [
        ("XGBoost (single)", "xgboost_single.parquet"),
        ("XGBoost (regional)", "xgboost_regional.parquet"),
    ]:
        _path = _project_root / "outputs" / "predictions" / _file
        if _path.exists():
            _df = pd.read_parquet(_path)
            _test = _df[_df["split"] == "test"]
            if len(_test) > 0:
                _m = compute_all_metrics(_test["observed"].values, _test["predicted"].values)
                _results[_name] = {
                    "NSE": _m["nse"],
                    "KGE": _m["kge"],
                    "RMSE": _m["rmse"],
                    "PBIAS": _m["pbias"],
                }

    summary_table = pd.DataFrame(_results).T.round(4)
    print("=== Model Comparison (Test Period) ===\n")
    print(summary_table.to_string())
    print("\nNote: If XGBoost results are missing, run NB05 first.")
    return (summary_table,)


# ======================================================================
# PART 8 -- Save Predictions
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 8. Save Predictions

    We save predictions in the standard format used across all notebooks.
    This makes it easy to load them for the grand comparison in NB14.
    """)
    return


@app.cell
def _(
    FOCUS_BASIN,
    Path,
    basin_ids_test_list,
    dates_reg_test_dict,
    dates_test,
    np,
    obs_test_orig,
    pd,
    pred_test_orig,
    reg_obs_all,
    reg_preds_all,
    save_predictions,
):
    _project_root = Path(__file__).parent.parent
    _out_dir = _project_root / "outputs" / "predictions"

    # ── Single-basin predictions ──────────────────────────────────────────
    save_predictions(
        basin_ids=np.array([FOCUS_BASIN] * len(dates_test)),
        dates=np.array(dates_test),
        observed=obs_test_orig,
        predicted=pred_test_orig,
        split=np.array(["test"] * len(dates_test)),
        model_name="lstm_single",
        output_dir=_out_dir,
    )

    # ── Regional predictions ──────────────────────────────────────────────
    # Flatten all test dates across basins
    _all_dates = []
    for _bid in sorted(dates_reg_test_dict.keys()):
        _all_dates.extend(dates_reg_test_dict[_bid])

    # Save predictions (already inverse-transformed and clipped to >= 0)
    if len(_all_dates) == len(reg_preds_all):
        save_predictions(
            basin_ids=np.array(basin_ids_test_list),
            dates=np.array(_all_dates),
            observed=reg_obs_all,
            predicted=reg_preds_all,
            split=np.array(["test"] * len(reg_preds_all)),
            model_name="lstm_regional",
            output_dir=_out_dir,
        )
    else:
        # Fallback: save with index-based "dates"
        save_predictions(
            basin_ids=np.array(basin_ids_test_list),
            dates=pd.date_range("2011-01-01", periods=len(reg_preds_all), freq="D"),
            observed=reg_obs_all,
            predicted=reg_preds_all,
            split=np.array(["test"] * len(reg_preds_all)),
            model_name="lstm_regional",
            output_dir=_out_dir,
        )

    print("\nPredictions saved.  These will be used in NB07 and NB14.")
    return


# ======================================================================
# PART 9 -- Summary & Next Steps
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 9. Summary and Key Takeaways

    ### What we built in this notebook

    | Step | What we did |
    |------|------------|
    | PyTorch fundamentals | Tensors, autograd, nn.Module, DataLoader |
    | Sequence preparation | Sliding-window approach for time-series LSTM input |
    | LSTM architecture | Traced tensor shapes through every layer |
    | Manual training loop | Forward pass, loss, backprop, optimizer -- no magic |
    | Single-basin LSTM | Trained, evaluated, plotted hydrographs |
    | Regional LSTM | One model for many basins with static attributes |
    | Comparison | LSTM vs XGBoost on the same test data |

    ### Key insights for hydrologists

    1. **Autograd is the game-changer.**  Exact gradients in one backward pass,
       regardless of model size.  This is why deep learning can optimise
       millions of parameters where SCE-UA struggles with 20.

    2. **The LSTM's memory is its superpower.**  Unlike XGBoost, the LSTM does
       not need hand-crafted lag features -- it learns temporal dependencies
       directly from the sequence.

    3. **Regional training works.**  A single model trained on multiple basins
       (with static attributes) can outperform individually calibrated models.
       This is the Kratzert et al. (2019) insight that changed the field.

    4. **But LSTMs are not magic.**  They need more data, more compute, and
       careful training (learning rate scheduling, early stopping, gradient
       clipping).  For small datasets or when interpretability matters, XGBoost
       is still an excellent choice.

    ### What's next

    In **Notebook 07: Evaluation Deep Dive**, we will:

    * Apply the full battery of hydrological metrics (NSE, KGE, flow duration
      curves, peak flow analysis)
    * Decompose model performance by flow regime (low, medium, high flows)
    * Perform event-based analysis
    * Build a rigorous statistical comparison between LSTM and XGBoost

    ---

    ## References

    * Kratzert, F., et al. (2018). "Rainfall-runoff modelling using Long
      Short-Term Memory (LSTM) networks." *HESS*, 22(11), 6005--6022.
    * Kratzert, F., et al. (2019). "Toward improved predictions in ungauged
      basins: Exploiting the power of machine learning." *WRR*, 55(12),
      11344--11354.
    * Nearing, G. S., et al. (2021). "What role does hydrological science play
      in the age of machine learning?" *WRR*, 57(1), e2020WR028091.
    * Hochreiter, S. & Schmidhuber, J. (1997). "Long Short-Term Memory."
      *Neural Computation*, 9(8), 1735--1780.
    * PyTorch documentation: https://pytorch.org/docs/stable/
    * NeuralHydrology library: https://github.com/neuralhydrology/neuralhydrology
    """)
    return


if __name__ == "__main__":
    app.run()
