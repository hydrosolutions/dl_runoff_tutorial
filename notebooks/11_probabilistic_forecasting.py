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
    # Notebook 11: Probabilistic Forecasting

    **A single number is never the full answer.**

    Every hydrological forecast carries uncertainty -- from measurement errors in
    forcing data, simplifications in model structure, and the inherently chaotic
    nature of weather.  A point prediction of "5.3 m³/s tomorrow" is far less
    useful than "between 3.1 and 8.7 m³/s with 80% confidence."

    In this notebook we move beyond deterministic predictions and teach the LSTM
    to output **prediction intervals** that honestly communicate how much it
    knows (and doesn't know).  We will:

    1. Understand **why point predictions fail** for operational decisions
    2. Learn **quantile regression** -- a simple, elegant way to get calibrated
       prediction intervals from any neural network
    3. Train an LSTM with the **multi-objective NSE + log-NSE loss** to improve
       low-flow performance
    4. Train a **quantile LSTM** that outputs the 10th, 50th, and 90th percentiles
    5. Evaluate probabilistic forecasts with **CRPS**, **reliability diagrams**,
       and **sharpness**
    6. Compare how prediction intervals behave during **floods vs baseflow**

    ## Prerequisites

    | Notebook | What you need from it |
    |----------|----------------------|
    | **NB06** | LSTM architecture, training loops, sequence preparation |
    | **NB07** | Evaluation metrics (NSE, KGE, etc.) |
    | **NB10** | Physics-informed losses (motivation for custom loss functions) |

    > This notebook includes a **synthetic data fallback** so you can follow
    > along even if you haven't run the earlier notebooks.
    """)
    return


# ======================================================================
# PART 1 -- Setup & Data
# ======================================================================


@app.cell
def _():
    # ── Core imports ──────────────────────────────────────────────────────
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    # PyTorch
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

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
        load_predictions,
        list_available_predictions,
        save_predictions,
    )
    from src.metrics import compute_all_metrics
    from src.training import (
        get_device,
        train_model,
        NSELoss,
        QuantileLoss,
    )

    # Plotting defaults
    plt.rcParams["figure.figsize"] = (12, 5)
    plt.rcParams["figure.dpi"] = 110

    # Reproducibility
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = get_device()
    print("All imports successful.")
    return (
        DataLoader,
        DEFAULT_FORCING_VARS,
        DEFAULT_SEQ_LENGTH,
        DEFAULT_TARGET,
        DEFAULT_TRAIN_END,
        DEFAULT_VAL_END,
        NSELoss,
        Normalizer,
        Path,
        QuantileLoss,
        RunoffSequenceDataset,
        SEED,
        create_sequences,
        device,
        list_available_predictions,
        load_predictions,
        mdates,
        nn,
        np,
        pd,
        plt,
        save_predictions,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. Why Point Predictions Are Not Enough

    Consider two scenarios where you need a streamflow forecast:

    | Scenario | What you actually need |
    |----------|----------------------|
    | **Flood warning** | "Is there a >10% chance of exceeding 50 m³/s?" → You need the **upper tail** |
    | **Minimum environmental flow** | "Will we stay above 0.5 m³/s with 90% confidence?" → You need the **lower tail** |

    A point prediction (the mean or median) cannot answer either question.
    You need the **conditional distribution** of discharge given the inputs.

    ### The quantile regression idea

    Instead of training the model to predict:
    $$\hat{Q} = f(X; \theta) \quad \text{(a single value)}$$

    We train it to predict multiple **quantiles** of the conditional distribution:
    $$\hat{Q}_{\tau} = f_\tau(X; \theta) \quad \text{for } \tau \in \{0.1, 0.5, 0.9\}$$

    - $\hat{Q}_{0.1}$ = "90% of the time, flow will be **above** this"
    - $\hat{Q}_{0.5}$ = the **median** prediction (our best single guess)
    - $\hat{Q}_{0.9}$ = "90% of the time, flow will be **below** this"

    The interval $[\hat{Q}_{0.1}, \hat{Q}_{0.9}]$ is an **80% prediction interval**.
    """)
    return


# ======================================================================
# PART 2 -- Data Loading
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 2. Data Preparation

    We reuse the same CAMELS-CH data and preprocessing from NB06.
    If the processed data isn't available, we fall back to synthetic data.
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
):
    # ── Configuration ─────────────────────────────────────────────────────
    _project_root = Path(__file__).parent.parent
    _data_dir = _project_root / "data" / "processed" / "timeseries"

    SEQ_LEN = DEFAULT_SEQ_LENGTH
    _forcing_cols = DEFAULT_FORCING_VARS

    # ── Try to load real CAMELS-CH data ───────────────────────────────────
    USE_SYNTHETIC = False
    basin_data = {}  # {basin_id: DataFrame}
    target_normalizers_prob = {}  # per-basin target normalizers

    _parquets = sorted(_data_dir.glob("*.parquet")) if _data_dir.exists() else []
    if len(_parquets) > 0:
        for _fp in _parquets[:10]:  # use up to 10 basins
            _bid = _fp.stem
            _df = pd.read_parquet(_fp)
            _df.index = pd.to_datetime(_df.index)
            _df = _df.sort_index()
            if DEFAULT_TARGET in _df.columns and len(_df) > SEQ_LEN * 3:
                basin_data[_bid] = _df

    if len(basin_data) < 2:
        USE_SYNTHETIC = True

    if USE_SYNTHETIC:
        print("No processed CAMELS-CH data found. Generating synthetic data.\n")
        _rng = np.random.RandomState(42)
        _forcing_cols = ["precip", "temp", "pet"]

        for _i in range(6):
            _bid = f"CH_{_i + 1:04d}"
            _n = 365 * 8  # 8 years
            _t = np.arange(_n, dtype=float)

            # Synthetic forcing
            _precip = np.maximum(_rng.gamma(2, 3, _n), 0)
            _temp = 10 + 8 * np.sin(2 * np.pi * (_t - 80) / 365.25) + _rng.normal(0, 2, _n)
            _pet = np.maximum(2.5 + 2.0 * np.sin(2 * np.pi * (_t - 100) / 365.25) + _rng.normal(0, 0.5, _n), 0)

            # Synthetic discharge (loosely correlated with precip, with memory)
            _q = np.zeros(_n)
            _storage = 5.0
            _scale = _rng.uniform(0.5, 3.0)
            for _j in range(1, _n):
                _storage += _precip[_j] * 0.5 - _pet[_j] * 0.3
                _storage = max(_storage, 0.1)
                _q[_j] = _storage * 0.15 * _scale + _rng.normal(0, 0.1)
                _storage *= 0.92
            _q = np.maximum(_q, 0.01)

            _dates = pd.date_range("2008-01-01", periods=_n, freq="D")
            _df = pd.DataFrame(
                {"precip": _precip, "temp": _temp, "pet": _pet, DEFAULT_TARGET: _q},
                index=_dates,
            )
            basin_data[_bid] = _df

    basin_ids = sorted(basin_data.keys())
    print(f"Basins loaded: {len(basin_ids)}")

    # ── Per-basin: normalise, create sequences, split ─────────────────────
    X_train_list, y_train_list = [], []
    X_val_list, y_val_list = [], []
    X_test_list, y_test_list = [], []
    dates_test_list = []
    basin_ids_test = []

    for _bid in basin_ids:
        _df = basin_data[_bid].copy()
        _avail_cols = [c for c in _forcing_cols if c in _df.columns]
        if len(_avail_cols) == 0:
            continue

        # Temporal split
        _df_tr = _df.loc[:DEFAULT_TRAIN_END].copy()
        _df_va = _df.loc[DEFAULT_TRAIN_END:DEFAULT_VAL_END].iloc[1:].copy()
        _df_te = _df.loc[DEFAULT_VAL_END:].iloc[1:].copy()

        if len(_df_tr) < SEQ_LEN + 10 or len(_df_va) < SEQ_LEN + 1:
            continue

        # Normalise (fit on train only)
        _fnorm = Normalizer("zscore").fit(_df_tr[_avail_cols].values)
        _tnorm = Normalizer("log_zscore").fit(_df_tr[[DEFAULT_TARGET]].values)
        target_normalizers_prob[_bid] = _tnorm

        for _part in [_df_tr, _df_va, _df_te]:
            _part[_avail_cols] = _fnorm.transform(_part[_avail_cols].values)
            _part[DEFAULT_TARGET] = _tnorm.transform(_part[[DEFAULT_TARGET]].values).ravel()

        _df_tr = _df_tr.dropna()
        _df_va = _df_va.dropna()
        _df_te = _df_te.dropna()

        for _part, _xl, _yl in [
            (_df_tr, X_train_list, y_train_list),
            (_df_va, X_val_list, y_val_list),
        ]:
            if len(_part) < SEQ_LEN + 1:
                continue
            _X, _y, _ = create_sequences(
                _part, forcing_vars=_avail_cols, target_var=DEFAULT_TARGET,
                seq_length=SEQ_LEN, stride=1,
            )
            _xl.append(_X)
            _yl.append(_y)

        # Test set: keep basin labels and dates for evaluation
        if len(_df_te) >= SEQ_LEN + 1:
            _X, _y, _d = create_sequences(
                _df_te, forcing_vars=_avail_cols, target_var=DEFAULT_TARGET,
                seq_length=SEQ_LEN, stride=1,
            )
            X_test_list.append(_X)
            y_test_list.append(_y)
            dates_test_list.extend(_d)
            basin_ids_test.extend([_bid] * len(_X))

    # Concatenate
    X_train = np.concatenate(X_train_list)
    y_train = np.concatenate(y_train_list)
    X_val = np.concatenate(X_val_list)
    y_val = np.concatenate(y_val_list)
    X_test = np.concatenate(X_test_list)
    y_test = np.concatenate(y_test_list)

    INPUT_SIZE = X_train.shape[2]

    print(f"Train: {X_train.shape[0]:,} sequences  |  Val: {X_val.shape[0]:,}  |  Test: {X_test.shape[0]:,}")
    print(f"Input features: {INPUT_SIZE}  |  Sequence length: {SEQ_LEN}")
    return (
        INPUT_SIZE,
        SEQ_LEN,
        USE_SYNTHETIC,
        X_test,
        X_train,
        X_val,
        basin_data,
        basin_ids,
        basin_ids_test,
        dates_test_list,
        target_normalizers_prob,
        y_test,
        y_train,
        y_val,
    )


# ======================================================================
# PART 3 -- Baseline: Standard LSTM with MSE Loss
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. Baseline: Standard LSTM (MSE Loss)

    Before we improve anything, let's establish a baseline using the same
    LSTM architecture and MSE loss from NB06.  This gives us a point of
    comparison for both the NSE+log-NSE loss and the quantile model.
    """)
    return


@app.cell
def _(
    DataLoader,
    INPUT_SIZE,
    RunoffSequenceDataset,
    X_train,
    X_val,
    device,
    nn,
    np,
    torch,
    train_model,
    y_train,
    y_val,
    Path,
):
    HIDDEN_SIZE = 64
    NUM_LAYERS = 1
    BATCH_SIZE = 256

    # ── Model definition (same architecture as NB06 single-basin) ─────────
    class _BaselineLSTM(nn.Module):
        def __init__(self, input_size, hidden_size, num_layers, output_size=1):
            super().__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 32),
                nn.ReLU(),
                nn.Linear(32, output_size),
            )

        def forward(self, x):
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
            c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
            out, _ = self.lstm(x, (h0, c0))
            return self.fc(out[:, -1, :])

    # ── Dataloaders ───────────────────────────────────────────────────────
    # Use dummy static features (zeros) to keep RunoffSequenceDataset happy
    _s_train = np.zeros((len(y_train), 1), dtype=np.float32)
    _s_val = np.zeros((len(y_val), 1), dtype=np.float32)

    _train_ds = RunoffSequenceDataset(X_train, y_train, _s_train)
    _val_ds = RunoffSequenceDataset(X_val, y_val, _s_val)
    train_loader = DataLoader(_train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(_val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # ── Train baseline ────────────────────────────────────────────────────
    torch.manual_seed(42)
    baseline_model = _BaselineLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, output_size=1)

    _optimizer = torch.optim.Adam(baseline_model.parameters(), lr=1e-3)
    _loss_fn = nn.MSELoss()

    _ckpt = Path(__file__).parent.parent / "models" / "saved" / "prob_baseline"
    history_baseline = train_model(
        model=baseline_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=_optimizer,
        loss_fn=_loss_fn,
        n_epochs=50,
        device=device,
        patience=10,
        checkpoint_dir=_ckpt,
        print_every=10,
    )

    print(f"\nBaseline (MSE) -- Best val loss: {history_baseline['best_val_loss']:.6f}")
    return (
        BATCH_SIZE,
        HIDDEN_SIZE,
        NUM_LAYERS,
        _BaselineLSTM,
        baseline_model,
        history_baseline,
        train_loader,
        val_loader,
    )


# ======================================================================
# PART 4 -- NSE + log-NSE Loss (Low-Flow Improvement)
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. Multi-Objective Loss: NSE + log-NSE

    Standard MSE is dominated by high-flow errors because errors are squared.
    A 10 m³/s error on a 100 m³/s flood contributes 100× more to the loss
    than a 1 m³/s error on a 0.5 m³/s baseflow -- even though the relative
    error on the baseflow prediction is far worse.

    The **NSE + log-NSE loss** addresses this:

    $$L = \alpha \cdot (1 - \text{NSE}) + (1 - \alpha) \cdot (1 - \text{log-NSE})$$

    | Component | What it emphasises |
    |-----------|-------------------|
    | **NSE** | Overall variance explained (dominated by high flows) |
    | **log-NSE** | Performance in log-space (gives equal weight to low & high flows) |
    | **alpha** | Controls the trade-off (0.5 = equal weight) |

    This is the approach recommended by Kratzert et al. and implemented in
    the NeuralHydrology framework.

    > **Important:** This loss operates on **original (un-normalised) discharge
    > units**.  Since our model predicts in normalised space, we use it here on
    > the normalised values where it still provides a meaningful relative weighting
    > between the NSE and log-NSE objectives.  For a production setup, you would
    > inverse-transform before computing the loss, or normalise with log-transform
    > only (as we already do with `log_zscore`).
    """)
    return


@app.cell
def _(
    _BaselineLSTM,
    INPUT_SIZE,
    HIDDEN_SIZE,
    NUM_LAYERS,
    NSELoss,
    Path,
    device,
    torch,
    train_loader,
    train_model,
    val_loader,
):
    # ── Train with NSE + log-NSE loss ─────────────────────────────────────
    torch.manual_seed(42)
    nse_model = _BaselineLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, output_size=1)

    _optimizer_nse = torch.optim.Adam(nse_model.parameters(), lr=1e-3)
    nse_loss_fn = NSELoss(alpha=0.5)

    _ckpt_nse = Path(__file__).parent.parent / "models" / "saved" / "prob_nse_lognse"
    history_nse = train_model(
        model=nse_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=_optimizer_nse,
        loss_fn=nse_loss_fn,
        n_epochs=50,
        device=device,
        patience=10,
        checkpoint_dir=_ckpt_nse,
        print_every=10,
    )

    print(f"\nNSE+log-NSE -- Best val loss: {history_nse['best_val_loss']:.6f}")
    return history_nse, nse_loss_fn, nse_model


@app.cell
def _(history_baseline, history_nse, plt):
    # ── Compare training curves ───────────────────────────────────────────
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4))

    for _ax, _hist, _title in [
        (_axes[0], history_baseline, "Baseline (MSE)"),
        (_axes[1], history_nse, "NSE + log-NSE"),
    ]:
        _ep = range(1, len(_hist["train_loss"]) + 1)
        _ax.plot(_ep, _hist["train_loss"], label="Train", alpha=0.8)
        _ax.plot(_ep, _hist["val_loss"], label="Validation", alpha=0.8)
        _ax.axvline(_hist["best_epoch"] + 1, color="red", linestyle="--", alpha=0.5,
                     label=f"Best epoch ({_hist['best_epoch'] + 1})")
        _ax.set_xlabel("Epoch")
        _ax.set_ylabel("Loss")
        _ax.set_title(_title)
        _ax.legend(fontsize=9)
        _ax.grid(True, alpha=0.3)

    _fig.suptitle("Training Curves: MSE vs NSE+log-NSE Loss",
                   fontsize=13, fontweight="bold", y=1.02)
    _fig.tight_layout()
    plt.show()
    return


# ======================================================================
# PART 5 -- Quantile LSTM
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 5. Quantile LSTM: Predicting Uncertainty

    Now we get to the main event.  Instead of predicting a single discharge
    value, our model will output **three values** simultaneously:

    | Output | Quantile | Meaning |
    |--------|----------|---------|
    | $\hat{Q}_{0.1}$ | 10th percentile | Lower bound of 80% PI |
    | $\hat{Q}_{0.5}$ | 50th percentile | Median (best single guess) |
    | $\hat{Q}_{0.9}$ | 90th percentile | Upper bound of 80% PI |

    The architecture is identical to the baseline LSTM -- the only changes are:

    1. **Output layer**: `output_size=3` instead of 1
    2. **Loss function**: `QuantileLoss` instead of `MSELoss`

    That's it.  No new theory, no special layers -- just a different loss
    function that teaches the network to output different parts of the
    conditional distribution.

    ### The pinball (quantile) loss

    For quantile $\tau$, the loss on a single sample is:

    $$L_\tau(\hat{Q}_\tau, Q_{obs}) = \begin{cases}
    \tau \cdot (Q_{obs} - \hat{Q}_\tau) & \text{if } Q_{obs} \geq \hat{Q}_\tau \\
    (1 - \tau) \cdot (\hat{Q}_\tau - Q_{obs}) & \text{if } Q_{obs} < \hat{Q}_\tau
    \end{cases}$$

    This is **asymmetric**: for $\tau = 0.1$, under-predictions are penalised
    $9\times$ more than over-predictions, pushing $\hat{Q}_{0.1}$ to a value
    that only 10% of observations fall below.
    """)
    return


@app.cell
def _(
    _BaselineLSTM,
    INPUT_SIZE,
    HIDDEN_SIZE,
    NUM_LAYERS,
    Path,
    QuantileLoss,
    device,
    torch,
    train_loader,
    train_model,
    val_loader,
):
    # ── Define quantiles ──────────────────────────────────────────────────
    QUANTILES = [0.1, 0.5, 0.9]
    N_QUANTILES = len(QUANTILES)

    # ── Build quantile model (same LSTM, wider output) ────────────────────
    torch.manual_seed(42)
    quantile_model = _BaselineLSTM(
        INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS,
        output_size=N_QUANTILES,  # <-- the only architectural change
    )

    _optimizer_q = torch.optim.Adam(quantile_model.parameters(), lr=1e-3)
    quantile_loss_fn = QuantileLoss(quantiles=QUANTILES)

    _ckpt_q = Path(__file__).parent.parent / "models" / "saved" / "prob_quantile"
    history_quantile = train_model(
        model=quantile_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=_optimizer_q,
        loss_fn=quantile_loss_fn,
        n_epochs=50,
        device=device,
        patience=10,
        checkpoint_dir=_ckpt_q,
        print_every=10,
    )

    print(f"\nQuantile LSTM -- Best val loss: {history_quantile['best_val_loss']:.6f}")
    return (
        N_QUANTILES,
        QUANTILES,
        history_quantile,
        quantile_loss_fn,
        quantile_model,
    )


# ======================================================================
# PART 6 -- Generate Predictions
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. Generating Predictions

    Now we run all three models on the test set and inverse-transform the
    predictions back to original discharge units.
    """)
    return


@app.cell
def _(
    BATCH_SIZE,
    N_QUANTILES,
    X_test,
    baseline_model,
    basin_ids,
    basin_ids_test,
    device,
    np,
    nse_model,
    quantile_model,
    target_normalizers_prob,
    torch,
    y_test,
):
    def _predict(model, X, batch_size=256):
        """Run model inference in batches."""
        model.eval()
        _preds = []
        with torch.no_grad():
            for _i in range(0, len(X), batch_size):
                _batch = torch.tensor(X[_i:_i + batch_size], dtype=torch.float32).to(device)
                # Models expect (X, static) -- pass dummy static
                _s = torch.zeros(_batch.size(0), 1, device=device)
                _out = model(_batch, _s).cpu().numpy()
                _preds.append(_out)
        return np.concatenate(_preds)

    # ── Run inference ─────────────────────────────────────────────────────
    pred_baseline_norm = _predict(baseline_model, X_test, BATCH_SIZE).squeeze(-1)
    pred_nse_norm = _predict(nse_model, X_test, BATCH_SIZE).squeeze(-1)
    pred_quantile_norm = _predict(quantile_model, X_test, BATCH_SIZE)  # (N, 3)

    # ── Inverse-transform per basin ───────────────────────────────────────
    _basin_arr = np.array(basin_ids_test)

    pred_baseline = np.empty_like(pred_baseline_norm)
    pred_nse_orig = np.empty_like(pred_nse_norm)
    pred_q_orig = np.empty_like(pred_quantile_norm)  # (N, 3)
    obs_orig = np.empty_like(y_test)

    for _bid in basin_ids:
        _mask = _basin_arr == _bid
        if _mask.sum() == 0:
            continue
        _tnorm = target_normalizers_prob[_bid]

        obs_orig[_mask] = _tnorm.inverse_transform(y_test[_mask])
        pred_baseline[_mask] = _tnorm.inverse_transform(pred_baseline_norm[_mask])
        pred_nse_orig[_mask] = _tnorm.inverse_transform(pred_nse_norm[_mask])

        for _q_idx in range(N_QUANTILES):
            pred_q_orig[_mask, _q_idx] = _tnorm.inverse_transform(
                pred_quantile_norm[_mask, _q_idx]
            )

    # Clip to non-negative (defensive -- log_zscore already mostly ensures this)
    obs_orig = np.maximum(obs_orig, 0.0)
    pred_baseline = np.maximum(pred_baseline, 0.0)
    pred_nse_orig = np.maximum(pred_nse_orig, 0.0)
    pred_q_orig = np.maximum(pred_q_orig, 0.0)

    # Enforce quantile ordering: q10 <= q50 <= q90
    # (The model usually learns this, but we enforce it for safety)
    pred_q_orig = np.sort(pred_q_orig, axis=1)

    print(f"Predictions generated for {len(obs_orig):,} test samples")
    print(f"  Observed range:   [{obs_orig.min():.2f}, {obs_orig.max():.2f}] m³/s")
    print(f"  Baseline range:   [{pred_baseline.min():.2f}, {pred_baseline.max():.2f}]")
    print(f"  NSE+logNSE range: [{pred_nse_orig.min():.2f}, {pred_nse_orig.max():.2f}]")
    print(f"  Quantile q50:     [{pred_q_orig[:, 1].min():.2f}, {pred_q_orig[:, 1].max():.2f}]")
    return (
        obs_orig,
        pred_baseline,
        pred_nse_orig,
        pred_q_orig,
    )


# ======================================================================
# PART 7 -- Point Prediction Comparison (Baseline vs NSE+log-NSE)
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. Point Prediction Comparison

    Before we look at prediction intervals, let's compare the two
    deterministic models: **MSE baseline** vs **NSE+log-NSE**.

    We expect the blended loss to show improved performance at **low flows**
    (recession, baseflow) with comparable or slightly reduced performance at
    high flows.
    """)
    return


@app.cell
def _(
    basin_ids,
    basin_ids_test,
    compute_all_metrics,
    np,
    obs_orig,
    pd,
    pred_baseline,
    pred_nse_orig,
    pred_q_orig,
):
    # ── Overall metrics ───────────────────────────────────────────────────
    _models = {
        "MSE Baseline": pred_baseline,
        "NSE+logNSE": pred_nse_orig,
        "Quantile (median)": pred_q_orig[:, 1],
    }

    overall_metrics = {}
    for _name, _pred in _models.items():
        overall_metrics[_name] = compute_all_metrics(obs_orig, _pred)

    metrics_df = pd.DataFrame(overall_metrics).T
    print("=== Overall Test Metrics ===\n")
    print(metrics_df[["nse", "kge", "rmse", "pbias", "nse_log"]].round(4).to_string())

    # ── Low-flow vs high-flow comparison ──────────────────────────────────
    _p10 = np.percentile(obs_orig, 10)
    _p90 = np.percentile(obs_orig, 90)

    _low_mask = obs_orig < _p10
    _high_mask = obs_orig > _p90

    print(f"\n=== Low-Flow Metrics (Q < P10 = {_p10:.2f} m³/s) ===\n")
    _low_metrics = {}
    for _name, _pred in _models.items():
        if _low_mask.sum() > 10:
            _low_metrics[_name] = compute_all_metrics(obs_orig[_low_mask], _pred[_low_mask])
    if _low_metrics:
        print(pd.DataFrame(_low_metrics).T[["nse", "rmse", "pbias"]].round(4).to_string())

    print(f"\n=== High-Flow Metrics (Q > P90 = {_p90:.2f} m³/s) ===\n")
    _high_metrics = {}
    for _name, _pred in _models.items():
        if _high_mask.sum() > 10:
            _high_metrics[_name] = compute_all_metrics(obs_orig[_high_mask], _pred[_high_mask])
    if _high_metrics:
        print(pd.DataFrame(_high_metrics).T[["nse", "rmse", "pbias"]].round(4).to_string())
    return (metrics_df,)


@app.cell
def _(
    basin_ids,
    basin_ids_test,
    dates_test_list,
    mdates,
    np,
    obs_orig,
    pd,
    plt,
    pred_baseline,
    pred_nse_orig,
):
    # ── Hydrograph comparison for one basin ───────────────────────────────
    _basin_arr = np.array(basin_ids_test)
    _plot_bid = basin_ids[0]  # first basin
    _mask = _basin_arr == _plot_bid

    _dates = pd.to_datetime(np.array(dates_test_list)[_mask])
    _obs = obs_orig[_mask]
    _pred_mse = pred_baseline[_mask]
    _pred_nse = pred_nse_orig[_mask]

    _fig, _axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Full test period
    for _ax, _pred, _label, _color in [
        (_axes[0], _pred_mse, "MSE Baseline", "#d62728"),
        (_axes[1], _pred_nse, "NSE+logNSE", "#2ca02c"),
    ]:
        _ax.plot(_dates, _obs, "b-", alpha=0.6, linewidth=0.8, label="Observed")
        _ax.plot(_dates, _pred, color=_color, alpha=0.7, linewidth=0.8, label=_label)
        _ax.set_ylabel("Discharge (m³/s)")
        _ax.legend(loc="upper right", fontsize=9)
        _ax.grid(True, alpha=0.3)
        _ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    _axes[0].set_title(f"Basin {_plot_bid} -- MSE Baseline", fontweight="bold")
    _axes[1].set_title(f"Basin {_plot_bid} -- NSE + log-NSE Loss", fontweight="bold")

    _fig.suptitle("Effect of Loss Function on Hydrograph",
                   fontsize=13, fontweight="bold", y=1.01)
    _fig.tight_layout()
    plt.show()
    return


# ======================================================================
# PART 8 -- Visualising Prediction Intervals
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 8. Visualising Prediction Intervals

    This is where probabilistic forecasting shines.  Instead of a single line,
    we show the **median** (solid line) with a **shaded 80% prediction interval**
    (the region between the 10th and 90th percentiles).

    Key things to look for:
    - **Wider intervals during flood peaks** → the model "knows" it is uncertain
    - **Narrow intervals during baseflow** → confident predictions
    - **Observations inside the band ~80% of the time** → well-calibrated
    """)
    return


@app.cell
def _(
    basin_ids,
    basin_ids_test,
    dates_test_list,
    mdates,
    np,
    obs_orig,
    pd,
    plt,
    pred_q_orig,
):
    # ── Prediction interval hydrograph ────────────────────────────────────
    _basin_arr = np.array(basin_ids_test)
    _plot_bid = basin_ids[0]
    _mask = _basin_arr == _plot_bid

    _dates = pd.to_datetime(np.array(dates_test_list)[_mask])
    _obs = obs_orig[_mask]
    _q10 = pred_q_orig[_mask, 0]
    _q50 = pred_q_orig[_mask, 1]
    _q90 = pred_q_orig[_mask, 2]

    _fig, _axes = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [3, 1]})

    # Top: hydrograph with prediction interval
    _ax = _axes[0]
    _ax.fill_between(_dates, _q10, _q90, alpha=0.3, color="#1f77b4", label="80% PI (Q10-Q90)")
    _ax.plot(_dates, _q50, color="#1f77b4", linewidth=1.0, alpha=0.8, label="Median (Q50)")
    _ax.plot(_dates, _obs, "k-", linewidth=0.7, alpha=0.7, label="Observed")
    _ax.set_ylabel("Discharge (m³/s)")
    _ax.set_title(f"Basin {_plot_bid} -- Quantile LSTM Prediction Intervals",
                   fontsize=12, fontweight="bold")
    _ax.legend(loc="upper right", fontsize=9)
    _ax.grid(True, alpha=0.3)
    _ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # Bottom: interval width (a measure of predictive uncertainty)
    _ax2 = _axes[1]
    _width = _q90 - _q10
    _ax2.fill_between(_dates, 0, _width, alpha=0.5, color="#ff7f0e")
    _ax2.set_ylabel("Interval Width\n(m³/s)")
    _ax2.set_xlabel("Date")
    _ax2.grid(True, alpha=0.3)
    _ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    _fig.tight_layout()
    plt.show()
    return


@app.cell
def _(
    basin_ids,
    basin_ids_test,
    dates_test_list,
    mdates,
    np,
    obs_orig,
    pd,
    plt,
    pred_q_orig,
):
    # ── Zoom into a high-flow event and a low-flow period ─────────────────
    _basin_arr = np.array(basin_ids_test)
    _plot_bid = basin_ids[0]
    _mask = _basin_arr == _plot_bid

    _dates_full = pd.to_datetime(np.array(dates_test_list)[_mask])
    _obs_full = obs_orig[_mask]
    _q10_full = pred_q_orig[_mask, 0]
    _q50_full = pred_q_orig[_mask, 1]
    _q90_full = pred_q_orig[_mask, 2]

    # Find a high-flow window (around the peak)
    _peak_idx = np.argmax(_obs_full)
    _start = max(0, _peak_idx - 30)
    _end = min(len(_obs_full), _peak_idx + 30)

    # Find a low-flow window (around the minimum)
    _low_idx = np.argmin(_obs_full)
    _low_start = max(0, _low_idx - 30)
    _low_end = min(len(_obs_full), _low_idx + 30)

    _fig, _axes = plt.subplots(1, 2, figsize=(14, 5))

    for _ax, _s, _e, _title in [
        (_axes[0], _start, _end, "High-Flow Event (Flood)"),
        (_axes[1], _low_start, _low_end, "Low-Flow Period (Baseflow)"),
    ]:
        _d = _dates_full[_s:_e]
        _ax.fill_between(_d, _q10_full[_s:_e], _q90_full[_s:_e],
                          alpha=0.3, color="#1f77b4", label="80% PI")
        _ax.plot(_d, _q50_full[_s:_e], color="#1f77b4", linewidth=1.2, label="Median")
        _ax.plot(_d, _obs_full[_s:_e], "k-", linewidth=1.2, label="Observed")
        _ax.set_title(_title, fontweight="bold")
        _ax.set_ylabel("Discharge (m³/s)")
        _ax.legend(fontsize=8)
        _ax.grid(True, alpha=0.3)
        _ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    _fig.suptitle("Prediction Intervals: Floods vs Baseflow",
                   fontsize=13, fontweight="bold", y=1.02)
    _fig.tight_layout()
    plt.show()
    return


# ======================================================================
# PART 9 -- Evaluating Probabilistic Forecasts
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 9. Evaluating Probabilistic Forecasts

    Point predictions are evaluated with NSE and KGE.  Probabilistic forecasts
    need their own metrics:

    | Metric | What it measures | Ideal value |
    |--------|-----------------|-------------|
    | **Reliability** | Does the 80% PI actually contain 80% of observations? | Coverage ≈ nominal level |
    | **Sharpness** | How narrow are the intervals? (narrower = more informative) | As small as possible |
    | **CRPS** | Overall skill (combines reliability + sharpness) | 0 (perfect) |

    ### CRPS: The Gold Standard

    The **Continuous Ranked Probability Score** generalises MAE to probabilistic
    forecasts.  For a set of quantiles, it can be approximated as:

    $$\text{CRPS} \approx \frac{1}{K} \sum_{k=1}^{K} 2 \cdot L_{\tau_k}(\hat{Q}_{\tau_k}, Q_{obs})$$

    where $L_{\tau}$ is the pinball loss at quantile $\tau$.  Lower is better.
    """)
    return


@app.cell
def _(QUANTILES, np, obs_orig, pd, plt, pred_q_orig):
    # ── Reliability: coverage of the 80% prediction interval ──────────────
    _q10 = pred_q_orig[:, 0]
    _q90 = pred_q_orig[:, 2]

    _inside = (obs_orig >= _q10) & (obs_orig <= _q90)
    coverage_80 = _inside.mean() * 100

    print(f"=== Reliability ===")
    print(f"80% PI coverage: {coverage_80:.1f}%  (target: 80.0%)")
    if coverage_80 > 85:
        print("  → Over-dispersed: intervals are too wide (conservative)")
    elif coverage_80 < 75:
        print("  → Under-dispersed: intervals are too narrow (overconfident)")
    else:
        print("  → Well calibrated!")

    # ── Sharpness: average interval width ─────────────────────────────────
    _widths = _q90 - _q10
    sharpness = _widths.mean()
    print(f"\n=== Sharpness ===")
    print(f"Mean interval width: {sharpness:.3f} m³/s")
    print(f"Median interval width: {np.median(_widths):.3f} m³/s")

    # ── CRPS approximation from quantiles ─────────────────────────────────
    _quantile_arr = np.array(QUANTILES)
    _crps_samples = np.zeros(len(obs_orig))
    for _k, _tau in enumerate(_quantile_arr):
        _error = obs_orig - pred_q_orig[:, _k]
        _pinball = np.where(_error >= 0, _tau * _error, (_tau - 1) * _error)
        _crps_samples += 2 * _pinball
    _crps_samples /= len(QUANTILES)
    crps_mean = _crps_samples.mean()

    print(f"\n=== CRPS (approximation from {len(QUANTILES)} quantiles) ===")
    print(f"Mean CRPS: {crps_mean:.4f} m³/s")
    print("(Lower is better. For comparison, MAE of the median is "
          f"{np.mean(np.abs(obs_orig - pred_q_orig[:, 1])):.4f})")

    # ── Reliability diagram ───────────────────────────────────────────────
    # Check coverage at multiple nominal levels
    _check_quantiles = np.arange(0.05, 1.0, 0.05)
    # For a proper reliability diagram we'd need more quantiles;
    # approximate by interpolating between our 3 quantiles
    _nominal_levels = [0.1, 0.5, 0.9]
    _observed_freqs = []
    for _tau in _nominal_levels:
        _idx = QUANTILES.index(_tau) if _tau in QUANTILES else None
        if _idx is not None:
            _freq = (obs_orig <= pred_q_orig[:, _idx]).mean()
            _observed_freqs.append((_tau, _freq))

    print("\n=== Reliability (per quantile) ===")
    print(f"{'Nominal':>10s}  {'Observed':>10s}  {'Status':>12s}")
    for _nom, _obs_freq in _observed_freqs:
        _status = "OK" if abs(_obs_freq - _nom) < 0.05 else "Miscalibrated"
        print(f"{_nom:10.2f}  {_obs_freq:10.3f}  {_status:>12s}")

    return coverage_80, crps_mean, sharpness


@app.cell
def _(
    basin_ids,
    basin_ids_test,
    compute_all_metrics,
    np,
    obs_orig,
    pd,
    plt,
    pred_q_orig,
):
    # ── Per-basin probabilistic metrics ───────────────────────────────────
    _basin_arr = np.array(basin_ids_test)
    _QUANTILES = [0.1, 0.5, 0.9]

    _basin_prob_metrics = []
    for _bid in basin_ids:
        _mask = _basin_arr == _bid
        if _mask.sum() < 10:
            continue

        _obs = obs_orig[_mask]
        _q10 = pred_q_orig[_mask, 0]
        _q50 = pred_q_orig[_mask, 1]
        _q90 = pred_q_orig[_mask, 2]

        # Point metrics on median
        _m = compute_all_metrics(_obs, _q50)

        # Coverage
        _inside = (_obs >= _q10) & (_obs <= _q90)
        _m["coverage_80"] = _inside.mean() * 100

        # Sharpness
        _m["sharpness"] = (_q90 - _q10).mean()

        # CRPS
        _crps = np.zeros(_mask.sum())
        for _k, _tau in enumerate(_QUANTILES):
            _error = _obs - pred_q_orig[_mask, _k]
            _pinball = np.where(_error >= 0, _tau * _error, (_tau - 1) * _error)
            _crps += 2 * _pinball
        _crps /= len(_QUANTILES)
        _m["crps"] = _crps.mean()

        _m["basin_id"] = _bid
        _basin_prob_metrics.append(_m)

    basin_prob_df = pd.DataFrame(_basin_prob_metrics).set_index("basin_id")
    print("=== Per-Basin Probabilistic Metrics ===\n")
    print(basin_prob_df[["nse", "kge", "coverage_80", "sharpness", "crps"]].round(3).to_string())

    # ── Visualise ─────────────────────────────────────────────────────────
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4))

    _x = range(len(basin_prob_df))
    _labels = basin_prob_df.index

    # NSE of median
    _axes[0].bar(_x, basin_prob_df["nse"], color="#1f77b4", edgecolor="black", linewidth=0.3)
    _axes[0].set_ylabel("NSE")
    _axes[0].set_title("NSE (Median Prediction)")
    _axes[0].axhline(0, color="gray", linewidth=0.5)

    # Coverage
    _axes[1].bar(_x, basin_prob_df["coverage_80"], color="#2ca02c", edgecolor="black", linewidth=0.3)
    _axes[1].axhline(80, color="red", linestyle="--", linewidth=1, label="Target (80%)")
    _axes[1].set_ylabel("Coverage (%)")
    _axes[1].set_title("80% PI Coverage")
    _axes[1].legend(fontsize=8)

    # CRPS
    _axes[2].bar(_x, basin_prob_df["crps"], color="#ff7f0e", edgecolor="black", linewidth=0.3)
    _axes[2].set_ylabel("CRPS (m³/s)")
    _axes[2].set_title("CRPS (lower = better)")

    for _ax in _axes:
        _ax.set_xticks(list(_x))
        _ax.set_xticklabels(_labels, rotation=45, ha="right", fontsize=8)
        _ax.grid(True, alpha=0.3, axis="y")

    _fig.suptitle("Per-Basin Probabilistic Forecast Quality",
                   fontsize=13, fontweight="bold", y=1.02)
    _fig.tight_layout()
    plt.show()
    return (basin_prob_df,)


# ======================================================================
# PART 10 -- Flow-Regime Uncertainty Analysis
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 10. How Does Uncertainty Change with Flow Regime?

    A well-behaved probabilistic model should produce:
    - **Wider intervals during floods** (more uncertainty)
    - **Narrower intervals during baseflow** (more confidence)
    - **Consistent coverage** across all flow levels (~80% everywhere)

    This is called **conditional calibration** -- the prediction intervals are
    reliable not just on average, but within each flow regime.
    """)
    return


@app.cell
def _(np, obs_orig, plt, pred_q_orig):
    # ── Interval width vs observed flow ───────────────────────────────────
    _widths = pred_q_orig[:, 2] - pred_q_orig[:, 0]
    _relative_widths = _widths / (obs_orig + 0.01)  # normalise by observed flow

    # Bin by flow percentile
    _percentiles = np.percentile(obs_orig, np.arange(0, 101, 10))
    _bin_labels = []
    _bin_widths = []
    _bin_rel_widths = []
    _bin_coverage = []

    for _i in range(len(_percentiles) - 1):
        _mask = (obs_orig >= _percentiles[_i]) & (obs_orig < _percentiles[_i + 1])
        if _mask.sum() < 5:
            continue
        _label = f"P{_i * 10}-P{(_i + 1) * 10}"
        _bin_labels.append(_label)
        _bin_widths.append(_widths[_mask].mean())
        _bin_rel_widths.append(_relative_widths[_mask].mean())

        _inside = (obs_orig[_mask] >= pred_q_orig[_mask, 0]) & \
                  (obs_orig[_mask] <= pred_q_orig[_mask, 2])
        _bin_coverage.append(_inside.mean() * 100)

    _fig, _axes = plt.subplots(1, 3, figsize=(15, 5))

    # Absolute width
    _axes[0].bar(range(len(_bin_labels)), _bin_widths, color="#1f77b4",
                  edgecolor="black", linewidth=0.3)
    _axes[0].set_xticks(range(len(_bin_labels)))
    _axes[0].set_xticklabels(_bin_labels, rotation=45, fontsize=8)
    _axes[0].set_ylabel("Mean Interval Width (m³/s)")
    _axes[0].set_title("Absolute Uncertainty vs Flow Level")
    _axes[0].grid(True, alpha=0.3, axis="y")

    # Relative width
    _axes[1].bar(range(len(_bin_labels)), _bin_rel_widths, color="#ff7f0e",
                  edgecolor="black", linewidth=0.3)
    _axes[1].set_xticks(range(len(_bin_labels)))
    _axes[1].set_xticklabels(_bin_labels, rotation=45, fontsize=8)
    _axes[1].set_ylabel("Relative Width (width / Q_obs)")
    _axes[1].set_title("Relative Uncertainty vs Flow Level")
    _axes[1].grid(True, alpha=0.3, axis="y")

    # Coverage per bin
    _axes[2].bar(range(len(_bin_labels)), _bin_coverage, color="#2ca02c",
                  edgecolor="black", linewidth=0.3)
    _axes[2].axhline(80, color="red", linestyle="--", linewidth=1, label="Target (80%)")
    _axes[2].set_xticks(range(len(_bin_labels)))
    _axes[2].set_xticklabels(_bin_labels, rotation=45, fontsize=8)
    _axes[2].set_ylabel("Coverage (%)")
    _axes[2].set_title("Conditional Calibration")
    _axes[2].legend(fontsize=8)
    _axes[2].grid(True, alpha=0.3, axis="y")
    _axes[2].set_ylim(0, 100)

    _fig.suptitle("Prediction Interval Behaviour Across Flow Regimes",
                   fontsize=13, fontweight="bold", y=1.02)
    _fig.tight_layout()
    plt.show()
    return


# ======================================================================
# PART 11 -- PIT Histogram (Probability Integral Transform)
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 11. PIT Histogram

    The **Probability Integral Transform (PIT)** is a powerful diagnostic for
    probabilistic forecasts.  If the predicted distribution is perfectly
    calibrated, the PIT values should follow a **uniform distribution** --
    the histogram should be flat.

    - **Hump in the middle** → over-dispersed (intervals too wide)
    - **U-shape** → under-dispersed (intervals too narrow)
    - **Skewed** → systematic bias in the predicted distribution

    We approximate the PIT using our three quantiles by checking where the
    observation falls relative to the predicted quantiles.
    """)
    return


@app.cell
def _(QUANTILES, np, obs_orig, plt, pred_q_orig):
    # ── Approximate PIT from quantiles ────────────────────────────────────
    # For each observation, determine which "bin" it falls into
    # relative to the predicted quantiles.
    _n = len(obs_orig)
    _pit = np.zeros(_n)

    _q_levels = np.array([0.0] + QUANTILES + [1.0])  # [0.0, 0.1, 0.5, 0.9, 1.0]

    for _i in range(_n):
        _obs_i = obs_orig[_i]
        _q_vals = pred_q_orig[_i]  # [q10, q50, q90]

        if _obs_i <= _q_vals[0]:
            # Below q10 → PIT in [0, 0.1]
            _pit[_i] = 0.05  # midpoint
        elif _obs_i <= _q_vals[1]:
            # Between q10 and q50 → PIT in [0.1, 0.5]
            _frac = (_obs_i - _q_vals[0]) / max(_q_vals[1] - _q_vals[0], 1e-6)
            _pit[_i] = 0.1 + _frac * 0.4
        elif _obs_i <= _q_vals[2]:
            # Between q50 and q90 → PIT in [0.5, 0.9]
            _frac = (_obs_i - _q_vals[1]) / max(_q_vals[2] - _q_vals[1], 1e-6)
            _pit[_i] = 0.5 + _frac * 0.4
        else:
            # Above q90 → PIT in [0.9, 1.0]
            _pit[_i] = 0.95  # midpoint

    _fig, _ax = plt.subplots(figsize=(8, 4))
    _ax.hist(_pit, bins=20, density=True, color="#1f77b4", edgecolor="black",
              linewidth=0.5, alpha=0.8)
    _ax.axhline(1.0, color="red", linestyle="--", linewidth=1.5, label="Ideal (uniform)")
    _ax.set_xlabel("PIT Value")
    _ax.set_ylabel("Density")
    _ax.set_title("PIT Histogram -- Quantile LSTM", fontsize=12, fontweight="bold")
    _ax.legend()
    _ax.grid(True, alpha=0.3)
    _ax.set_xlim(0, 1)

    _fig.tight_layout()
    plt.show()

    # Interpret
    _pit_std = np.std(_pit)
    _expected_std = np.sqrt(1 / 12)  # std of uniform(0,1)
    print(f"PIT std: {_pit_std:.3f}  (uniform std = {_expected_std:.3f})")
    if _pit_std < _expected_std * 0.85:
        print("→ Intervals appear over-dispersed (too wide)")
    elif _pit_std > _expected_std * 1.15:
        print("→ Intervals appear under-dispersed (too narrow)")
    else:
        print("→ Reasonably well calibrated")
    return


# ======================================================================
# PART 12 -- Save Predictions
# ======================================================================


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 12. Save Predictions

    We save the quantile predictions and the NSE+log-NSE point predictions in
    the standard format for the grand comparison in NB14.

    For the quantile model, we save the **median** (Q50) as the point prediction,
    plus the Q10 and Q90 as additional columns.
    """)
    return


@app.cell
def _(
    Path,
    basin_ids_test,
    dates_test_list,
    np,
    obs_orig,
    pd,
    pred_nse_orig,
    pred_q_orig,
    save_predictions,
):
    _project_root = Path(__file__).parent.parent
    _out_dir = _project_root / "outputs" / "predictions"
    _out_dir.mkdir(parents=True, exist_ok=True)

    # ── Save NSE+logNSE model predictions ─────────────────────────────────
    save_predictions(
        basin_ids=np.array(basin_ids_test),
        dates=np.array(dates_test_list),
        observed=obs_orig,
        predicted=pred_nse_orig,
        split=np.array(["test"] * len(obs_orig)),
        model_name="lstm_nse_lognse",
        output_dir=_out_dir,
    )
    print("Saved: lstm_nse_lognse.parquet")

    # ── Save quantile model predictions (median as point + intervals) ─────
    save_predictions(
        basin_ids=np.array(basin_ids_test),
        dates=np.array(dates_test_list),
        observed=obs_orig,
        predicted=pred_q_orig[:, 1],  # median as point prediction
        split=np.array(["test"] * len(obs_orig)),
        model_name="lstm_quantile",
        output_dir=_out_dir,
    )

    # Save quantile-specific predictions as a separate parquet
    _q_df = pd.DataFrame({
        "basin_id": basin_ids_test,
        "date": dates_test_list,
        "observed": obs_orig,
        "q10": pred_q_orig[:, 0],
        "q50": pred_q_orig[:, 1],
        "q90": pred_q_orig[:, 2],
        "split": "test",
    })
    _q_df.to_parquet(_out_dir / "lstm_quantile_intervals.parquet", index=False)

    print("Saved: lstm_quantile.parquet (point predictions)")
    print("Saved: lstm_quantile_intervals.parquet (with Q10/Q50/Q90)")
    print(f"\nThese will be picked up by NB14 (Grand Comparison).")
    return


# ======================================================================
# PART 13 -- Summary
# ======================================================================


@app.cell(hide_code=True)
def _(mo, coverage_80, crps_mean, sharpness, metrics_df):
    mo.md(rf"""
    ---

    ## 13. Summary and Key Takeaways

    ### What we learned

    | Concept | Key insight |
    |---------|------------|
    | **MSE loss** | Dominated by high flows; poor at baseflow and recession |
    | **NSE + log-NSE loss** | Balances high and low flow performance via alpha parameter |
    | **Quantile regression** | Same LSTM, different loss → full prediction intervals |
    | **80% coverage** | Our model achieved {coverage_80:.1f}% (target: 80%) |
    | **CRPS** | {crps_mean:.4f} m³/s -- combines reliability and sharpness |
    | **Sharpness** | Mean interval width: {sharpness:.3f} m³/s |

    ### The three loss functions compared

    | Loss | Architecture change | What you get |
    |------|-------------------|-------------|
    | `nn.MSELoss()` | None | Point prediction (mean) |
    | `NSELoss(alpha=0.5)` | None | Better point prediction (balanced high/low flow) |
    | `QuantileLoss([0.1, 0.5, 0.9])` | `output_size=3` | Prediction intervals + median |

    ### Practical guidance

    - **Always report uncertainty** in operational forecasts.  A point prediction
      without confidence bounds is incomplete.
    - **Start with 3 quantiles** (10, 50, 90).  Add more (e.g., 5, 25, 75, 95)
      for a richer representation of the predictive distribution.
    - **Check conditional calibration** -- reliability should hold across flow
      regimes, not just on average.
    - **Use CRPS** as your primary probabilistic metric -- it rewards both
      reliability (correct coverage) and sharpness (narrow intervals).

    ### What's next

    | Notebook | Topic |
    |----------|-------|
    | **NB12** | Differentiable conceptual models (HBV in PyTorch) |
    | **NB13** | Non-stationarity and climate change robustness |
    | **NB14** | Grand comparison of all models |
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
