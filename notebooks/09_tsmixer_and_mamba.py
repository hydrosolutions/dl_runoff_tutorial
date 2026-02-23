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
    # Notebook 09: TSMixer & Mamba -- Beyond Attention (OPTIONAL)

    > **This notebook is optional.** If you skip it, the grand comparison (NB13)
    > will work with whichever models you have trained.

    In the previous notebook we explored attention-based architectures (TFT, TiDE).
    Here we ask a provocative question: **do we actually need attention at all?**

    Recent work shows that simpler MLP-based mixers and state space models can
    match or beat Transformers on many time series benchmarks -- often at a
    fraction of the computational cost.  Even more exciting for hydrologists,
    state space models turn out to be **the exact same mathematical framework**
    as the conceptual ODE models you already know.

    ## Learning Objectives

    After completing this notebook you will:

    1. Understand why the community is looking beyond Transformers for time series
    2. Build and train a **TSMixer** (MLP-Mixer for time series) from scratch
    3. See the deep connection between **State Space Models** and hydrology ODEs
    4. Implement a **minimal SSM** in pure PyTorch (no CUDA required)
    5. Understand what **Mamba** adds (selective state transitions)
    6. Compare all architectures trained so far

    ## Prerequisites

    - Notebooks 01-02 (neural network fundamentals)
    - Notebook 06 (LSTM, PyTorch training loop) is helpful but not required
    - No GPU required -- everything runs on CPU
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 0. Setup and Imports
    """)
    return


@app.cell
def _():
    import sys
    from pathlib import Path

    # Allow importing from the project src/ directory
    sys.path.insert(0, str(Path(__file__).parent.parent))

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import torch
    import torch.nn as nn

    # Project utilities
    from src.training import get_device
    from src.metrics import nse, rmse, compute_all_metrics

    # Plotting defaults
    plt.rcParams["figure.figsize"] = (10, 5)
    plt.rcParams["figure.dpi"] = 100

    # Reproducibility
    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = get_device()
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {device}")
    return (
        SEED,
        Path,
        device,
        nn,
        np,
        pd,
        plt,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. The Case Against Transformers

    Transformers have dominated NLP and are making inroads into time series.
    But there are good reasons to look beyond attention:

    ### Quadratic cost

    Self-attention computes a score between **every pair** of time steps,
    giving $O(n^2)$ complexity in sequence length $n$.  For daily hydrology
    with 365-day look-back windows, that is 133,225 pairwise comparisons
    *per attention head, per layer*.  For hourly data it quickly becomes
    prohibitive.

    ### Positional encoding is a workaround

    Transformers treat the input as an unordered *set* -- they have no built-in
    notion of sequence order.  Positional encodings (sinusoidal, learned, etc.)
    are bolted on to inject ordering information.  Compare this with an LSTM or
    an ODE solver that processes time step by step -- order is structural, not
    learned.

    ### The "Are Transformers Effective for Time Series?" debate

    Zeng et al. (2023) showed that a **single linear layer** (DLinear)
    outperformed many Transformer architectures on standard forecasting
    benchmarks.  Their conclusion: the attention mechanism may not be the
    right inductive bias for time series, where temporal locality and
    channel mixing matter more than long-range token-to-token dependencies.

    | Architecture | Complexity | Order handling | Inductive bias |
    |-------------|-----------|----------------|----------------|
    | Transformer | $O(n^2)$ | Positional encoding (learned) | Global pairwise attention |
    | LSTM        | $O(n)$   | Structural (recurrent) | Sequential state update |
    | MLP-Mixer   | $O(n)$   | Structural (fixed-length) | Local time + feature mixing |
    | SSM / Mamba | $O(n)$   | Structural (state equation) | Continuous dynamics |

    > The question is not "which is best?" but **"which inductive bias best
    > matches the physics of the problem?"**  For hydrology, where the system
    > is governed by differential equations and state variables, SSMs have an
    > unfair advantage -- they *are* the governing equations.

    ### References

    - Zeng, A. et al. (2023). "Are Transformers Effective for Time Series
      Forecasting?" *AAAI 2023*.
    - Chen, S. et al. (2023). "TSMixer: An All-MLP Architecture for Time
      Series Forecasting." *arXiv:2303.06053*.
    - Gu, A. & Dao, T. (2023). "Mamba: Linear-Time Sequence Modeling with
      Selective State Spaces." *arXiv:2312.00752*.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 2. TSMixer: MLP-Mixer for Time Series

    ### The Core Idea

    TSMixer adapts the **MLP-Mixer** vision architecture (Tolstikhin et al.,
    2021) to time series.  Instead of attention, it uses two types of shared
    MLPs applied alternately:

    1. **Time-mixing**: A shared MLP applied independently to each feature
       across the time axis.  This captures temporal patterns (trends,
       seasonality, lag effects).
    2. **Feature-mixing**: A shared MLP applied independently at each time
       step across the feature axis.  This captures interactions between
       variables (e.g., precip-temperature coupling).

    ```
    Input (batch, T, F)
          |
          v
    +-----------------+
    | Time-Mixing MLP |   <-- shared across features
    |   (operates on  |       learns temporal patterns
    |    T dimension)  |
    +-----------------+
          |  + residual
          v
    +--------------------+
    | Feature-Mixing MLP |  <-- shared across time steps
    |   (operates on     |      learns variable interactions
    |    F dimension)    |
    +--------------------+
          |  + residual
          v
       Repeat N times
          |
          v
       Output head
    ```

    ### Why it works

    - **No attention**: $O(n)$ in sequence length -- just matrix multiplies
    - **Temporal locality**: The time-mixing MLP sees all time steps for a
      given feature, naturally capturing multi-scale patterns
    - **Feature interactions**: The feature-mixing MLP sees all variables
      at a given time step, learning cross-variable relationships
    - **Simplicity**: Just MLPs, layer norms, and residual connections
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Building TSMixer from Scratch

    We have implemented TSMixer in `src/models.py`.  Let us import it and
    inspect the architecture before training.
    """)
    return


@app.cell
def _(np, torch):
    from src.models import TSMixerModel

    # -----------------------------------------------------------------------
    # Generate synthetic rainfall-runoff data for training
    # -----------------------------------------------------------------------
    # We create a dataset where runoff depends on:
    #   - Recent precipitation (sum over last few days)
    #   - Temperature (affects ET and snowmelt)
    #   - A non-linear saturation effect
    #
    # This is our SYNTHETIC DATA FALLBACK: if real CAMELS-CH data is not
    # available, we can still demonstrate every architecture.
    # -----------------------------------------------------------------------

    def generate_synthetic_hydro_data(
        n_days: int = 3000,
        seq_length: int = 30,
        seed: int = 42,
    ) -> tuple:
        """
        Generate synthetic forcing (precip, temp) and runoff sequences.

        Returns:
            X_train, y_train, X_val, y_val, X_test, y_test
            Each X has shape (n_samples, seq_length, 2) -- 2 features.
            Each y has shape (n_samples,).
        """
        rng = np.random.RandomState(seed)

        # Daily precipitation (mm) -- gamma-distributed with many dry days
        precip = rng.gamma(shape=0.5, scale=5.0, size=n_days)
        precip[precip < 0.5] = 0.0  # threshold small values to zero

        # Daily temperature (C) -- seasonal cycle + noise
        day_of_year = np.arange(n_days) % 365
        temp = 10 + 12 * np.sin(2 * np.pi * (day_of_year - 90) / 365) + rng.normal(0, 2, n_days)

        # Simple conceptual runoff model:
        #   Storage S updated daily: S += precip - ET - Q
        #   ET = max(0, 0.5 * temp / 20)
        #   Q = k * S^alpha  (non-linear release)
        S = 50.0  # initial storage (mm)
        runoff = np.zeros(n_days)
        for t in range(n_days):
            et = max(0.0, 0.5 * temp[t] / 20.0)
            S = max(0.0, S + precip[t] - et)
            Q = 0.05 * S ** 1.5 / (S + 50)  # non-linear release
            Q = min(Q, S)  # cannot exceed storage
            S -= Q
            runoff[t] = Q + 0.01 * precip[t]  # quick runoff component

        # Normalize for neural network training
        precip_norm = (precip - precip.mean()) / (precip.std() + 1e-8)
        temp_norm = (temp - temp.mean()) / (temp.std() + 1e-8)
        runoff_mean, runoff_std = runoff.mean(), runoff.std() + 1e-8
        runoff_norm = (runoff - runoff_mean) / runoff_std

        # Create sliding-window sequences
        features = np.stack([precip_norm, temp_norm], axis=-1)  # (n_days, 2)
        X_list, y_list = [], []
        for i in range(len(features) - seq_length):
            X_list.append(features[i : i + seq_length])
            y_list.append(runoff_norm[i + seq_length - 1])

        X_all = np.array(X_list, dtype=np.float32)
        y_all = np.array(y_list, dtype=np.float32)

        # Split: 60% train, 20% val, 20% test (temporal)
        n = len(X_all)
        n_train = int(0.6 * n)
        n_val = int(0.2 * n)

        X_train = torch.tensor(X_all[:n_train])
        y_train = torch.tensor(y_all[:n_train])
        X_val = torch.tensor(X_all[n_train : n_train + n_val])
        y_val = torch.tensor(y_all[n_train : n_train + n_val])
        X_test = torch.tensor(X_all[n_train + n_val :])
        y_test = torch.tensor(y_all[n_train + n_val :])

        stats = {"runoff_mean": runoff_mean, "runoff_std": runoff_std}

        return X_train, y_train, X_val, y_val, X_test, y_test, stats

    SEQ_LENGTH = 30
    N_FEATURES = 2  # precip, temp

    X_train, y_train, X_val, y_val, X_test, y_test, norm_stats = (
        generate_synthetic_hydro_data(n_days=3000, seq_length=SEQ_LENGTH, seed=42)
    )

    print(f"Training samples:   {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples:       {len(X_test)}")
    print(f"Sequence shape:     {X_train.shape}  (samples, time steps, features)")
    return (
        N_FEATURES,
        SEQ_LENGTH,
        TSMixerModel,
        X_test,
        X_train,
        X_val,
        generate_synthetic_hydro_data,
        norm_stats,
        y_test,
        y_train,
        y_val,
    )


@app.cell
def _(
    N_FEATURES,
    SEQ_LENGTH,
    TSMixerModel,
    X_test,
    X_train,
    X_val,
    device,
    nn,
    np,
    plt,
    torch,
    y_test,
    y_train,
    y_val,
):
    # -----------------------------------------------------------------------
    # Instantiate and train TSMixer
    # -----------------------------------------------------------------------

    tsmixer = TSMixerModel(
        seq_length=SEQ_LENGTH,
        n_features=N_FEATURES,
        n_blocks=2,
        hidden_dim=32,
        dropout=0.1,
        output_size=1,
    ).to(device)

    # Count parameters
    tsmixer_n_params = sum(p.numel() for p in tsmixer.parameters())
    print(f"TSMixer parameters: {tsmixer_n_params:,}")
    print(tsmixer)

    # Training setup
    _optimizer = torch.optim.Adam(tsmixer.parameters(), lr=1e-3)
    _loss_fn = nn.MSELoss()
    _batch_size = 64
    _n_epochs = 40

    # Simple training loop (no DataLoader for clarity)
    _train_losses = []
    _val_losses = []

    for _epoch in range(_n_epochs):
        tsmixer.train()
        _epoch_loss = 0.0
        _n_batches = 0
        for _i in range(0, len(X_train), _batch_size):
            _xb = X_train[_i : _i + _batch_size].to(device)
            _yb = y_train[_i : _i + _batch_size].to(device)
            _pred = tsmixer(_xb).squeeze(-1)
            _loss = _loss_fn(_pred, _yb)
            _optimizer.zero_grad()
            _loss.backward()
            torch.nn.utils.clip_grad_norm_(tsmixer.parameters(), 1.0)
            _optimizer.step()
            _epoch_loss += _loss.item()
            _n_batches += 1
        _train_losses.append(_epoch_loss / _n_batches)

        # Validation
        tsmixer.eval()
        with torch.no_grad():
            _vp = tsmixer(X_val.to(device)).squeeze(-1)
            _vl = _loss_fn(_vp, y_val.to(device)).item()
        _val_losses.append(_vl)

        if (_epoch + 1) % 10 == 0 or _epoch == 0:
            print(f"  Epoch {_epoch + 1:3d}/{_n_epochs}  train={_train_losses[-1]:.4f}  val={_vl:.4f}")

    # Evaluate on test set
    tsmixer.eval()
    with torch.no_grad():
        tsmixer_pred = tsmixer(X_test.to(device)).squeeze(-1).cpu().numpy()
    tsmixer_true = y_test.numpy()

    from src.metrics import nse as _nse_fn, rmse as _rmse_fn

    tsmixer_nse = _nse_fn(tsmixer_true, tsmixer_pred)
    tsmixer_rmse = _rmse_fn(tsmixer_true, tsmixer_pred)

    # Plot
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 4))

    _axes[0].plot(_train_losses, label="Train")
    _axes[0].plot(_val_losses, label="Validation")
    _axes[0].set_xlabel("Epoch")
    _axes[0].set_ylabel("MSE Loss")
    _axes[0].set_title("TSMixer Training")
    _axes[0].legend()
    _axes[0].grid(True, alpha=0.3)

    _t = np.arange(200)
    _axes[1].plot(_t, tsmixer_true[:200], label="Observed", alpha=0.8)
    _axes[1].plot(_t, tsmixer_pred[:200], label="TSMixer", alpha=0.8)
    _axes[1].set_xlabel("Time step")
    _axes[1].set_ylabel("Normalised runoff")
    _axes[1].set_title(f"TSMixer Test Predictions  (NSE={tsmixer_nse:.3f}, RMSE={tsmixer_rmse:.4f})")
    _axes[1].legend()
    _axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print(f"\nTSMixer test results:  NSE = {tsmixer_nse:.3f}  |  RMSE = {tsmixer_rmse:.4f}")
    return (
        tsmixer,
        tsmixer_n_params,
        tsmixer_nse,
        tsmixer_pred,
        tsmixer_rmse,
        tsmixer_true,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. State Space Models: The Bridge to Hydrology

    This is the **key insight of this notebook**.

    ### SSMs are differential equations

    A continuous-time State Space Model is defined by:

    $$\frac{dx}{dt} = Ax + Bu, \qquad y = Cx + Du$$

    Where:
    - $x$ is the **state vector** (hidden state)
    - $u$ is the **input** (forcing)
    - $y$ is the **output** (observation)
    - $A, B, C, D$ are **system matrices** (learned from data)

    ### Conceptual hydrology models ARE differential equations

    Consider the simplest bucket model for a catchment:

    $$\frac{dS}{dt} = P - ET - Q$$

    Where:
    - $S$ is storage (state)
    - $P$ is precipitation (input)
    - $ET$ is evapotranspiration (depends on state and forcing)
    - $Q$ is discharge (output, depends on state)

    ### The parallel is exact

    | SSM Component | Hydrology Equivalent | Role |
    |---------------|---------------------|------|
    | State $x$ | Storage $S$ (soil moisture, groundwater, snowpack) | Memory of the system |
    | Input $u$ | Forcing (P, T, radiation) | External drivers |
    | Output $y$ | Discharge $Q$ | Observable response |
    | Matrix $A$ | Storage dynamics (drainage, ET coefficients) | How state evolves |
    | Matrix $B$ | Input partitioning (infiltration, interception) | How forcing enters state |
    | Matrix $C$ | Output function (baseflow, quickflow coefficients) | How state produces output |

    ### The big difference

    In a **conceptual model** (HBV, GR4J, SAC-SMA):
    - The structure of $A, B, C$ is **prescribed by the hydrologist**
      (e.g., linear reservoir: $Q = k \cdot S$)
    - A few parameters ($k$, thresholds, capacities) are **calibrated**
    - Physical interpretability is maintained

    In a **learned SSM** (S4, Mamba):
    - The matrices $A, B, C$ are **learned from data**
    - The state dimension can be much larger (16, 32, 64 compartments)
    - The model discovers its own "conceptual structure"

    > **SSMs are literally what hydrologists have been doing for decades,
    > but with the system matrices learned from data instead of prescribed
    > by physics.**

    ### Side-by-side: HBV vs SSM

    ```
    HBV Model:                          State Space Model:
    ┌─────────────────┐                 ┌─────────────────┐
    │  Snow storage    │                 │  State x_1      │
    │  dSs/dt = ...    │                 │  dx_1/dt = ...   │
    ├─────────────────┤                 ├─────────────────┤
    │  Soil moisture   │       <==>     │  State x_2      │
    │  dSm/dt = ...    │                 │  dx_2/dt = ...   │
    ├─────────────────┤                 ├─────────────────┤
    │  Groundwater     │                 │  State x_3 ...  │
    │  dSg/dt = ...    │                 │  dx_N/dt = ...   │
    └──────┬──────────┘                 └──────┬──────────┘
           │                                    │
           v                                    v
      Q = f(Ss, Sm, Sg)                   y = C * x
      (prescribed function)              (learned projection)
    ```

    The HBV model has 3 named storages with physically-motivated equations.
    The SSM has N learned "storages" with data-driven dynamics.  Both are
    systems of ODEs, discretised and stepped forward in time.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. Building a Minimal SSM From Scratch

    Let us implement the discretised SSM equations in pure PyTorch.
    No external libraries, no CUDA -- just matrix multiplications.

    The discrete-time update (using zero-order hold discretisation) is:

    $$x_{k+1} = \bar{A} \cdot x_k + \bar{B} \cdot u_k$$
    $$y_k = C \cdot x_k + D \cdot u_k$$

    Where $\bar{A}$ and $\bar{B}$ are the discretised versions of the
    continuous matrices.  For our educational implementation we learn
    $\bar{A}$ directly (stabilised with tanh to keep eigenvalues in
    $(-1, 1)$ so the system does not diverge).

    We have implemented this as `SimpleSSM` in `src/models.py`.
    Let us import it and see it learn.
    """)
    return


@app.cell
def _(device, nn, np, plt, torch):
    from src.models import SimpleSSM

    # -----------------------------------------------------------------------
    # Demonstration: SSM learning a simple sequence-to-sequence task
    # -----------------------------------------------------------------------
    # Task: Given a noisy sine wave as input, predict a phase-shifted
    # version as output. This tests whether the SSM can learn temporal
    # dynamics (phase shift = state-dependent delay).
    # -----------------------------------------------------------------------

    torch.manual_seed(42)

    _n_steps = 500
    _t = torch.linspace(0, 10 * np.pi, _n_steps)
    _input_signal = torch.sin(_t) + 0.1 * torch.randn(_n_steps)
    _target_signal = torch.sin(_t + np.pi / 4)  # phase-shifted by pi/4

    # Shape: (1, seq_len, 1) -- single batch, single feature
    _u = _input_signal.unsqueeze(0).unsqueeze(-1).to(device)
    _y_target = _target_signal.unsqueeze(0).unsqueeze(-1).to(device)

    # Create a small SSM
    demo_ssm = SimpleSSM(input_size=1, state_size=8, output_size=1).to(device)

    _opt = torch.optim.Adam(demo_ssm.parameters(), lr=1e-2)
    _criterion = nn.MSELoss()

    _losses = []
    for _step in range(300):
        _y_pred = demo_ssm(_u)
        _loss = _criterion(_y_pred, _y_target)
        _opt.zero_grad()
        _loss.backward()
        _opt.step()
        _losses.append(_loss.item())

    # Final prediction
    demo_ssm.eval()
    with torch.no_grad():
        _y_final = demo_ssm(_u).squeeze().cpu().numpy()

    # Plot
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 4))

    _axes[0].plot(_losses)
    _axes[0].set_xlabel("Training step")
    _axes[0].set_ylabel("MSE Loss")
    _axes[0].set_title("SSM Learning Curve")
    _axes[0].set_yscale("log")
    _axes[0].grid(True, alpha=0.3)

    _tt = np.arange(200)
    _axes[1].plot(_tt, _input_signal.numpy()[:200], label="Input (noisy sine)", alpha=0.5)
    _axes[1].plot(_tt, _target_signal.numpy()[:200], label="Target (phase-shifted)", linewidth=2)
    _axes[1].plot(_tt, _y_final[:200], "--", label="SSM prediction", linewidth=2)
    _axes[1].set_xlabel("Time step")
    _axes[1].set_ylabel("Signal")
    _axes[1].set_title("SSM Learns Phase-Shift Dynamics")
    _axes[1].legend()
    _axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("The SSM learned to shift the input sine wave by pi/4 radians.")
    print("It did this by learning state dynamics (the A matrix) that introduce delay.")
    print(f"Final loss: {_losses[-1]:.6f}")

    # Show the learned A matrix (stabilised)
    _A_learned = demo_ssm.A_bar.detach().cpu().numpy()
    print(f"\nLearned A_bar matrix (eigenvalues bounded by tanh):")
    print(f"  Shape: {_A_learned.shape}")
    print(f"  Eigenvalue magnitudes: {np.abs(np.linalg.eigvals(_A_learned)).round(3)}")
    return (SimpleSSM, demo_ssm)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What just happened?

    The SSM learned to:

    1. **Store information** in its 8-dimensional state vector $x_k$
       (like 8 invisible storage compartments)
    2. **Evolve the state** via the $\bar{A}$ matrix (like drainage between
       compartments)
    3. **Project the state** to an output via $C$ (like generating discharge
       from storage)

    The eigenvalues of $\bar{A}$ tell us how the "memory" decays.
    Values close to 1 mean long memory; values near 0 mean fast decay.
    This is directly analogous to the **recession constant** in a
    linear reservoir model!

    | SSM eigenvalue | Hydrological analogy |
    |---------------|---------------------|
    | Close to 1.0 | Slow drainage (deep groundwater) |
    | Close to 0.0 | Fast drainage (surface runoff) |
    | Negative | Oscillatory dynamics |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4b. Training the SSM on Runoff Prediction

    Now let us train our SimpleSSM on the same synthetic rainfall-runoff
    data we used for TSMixer, so we can compare them fairly.
    """)
    return


@app.cell
def _(
    N_FEATURES,
    X_test,
    X_train,
    X_val,
    device,
    nn,
    np,
    plt,
    torch,
    y_test,
    y_train,
    y_val,
):
    from src.models import SimpleSSMForecaster

    # -----------------------------------------------------------------------
    # Train SSM on the synthetic runoff data
    # -----------------------------------------------------------------------

    ssm_model = SimpleSSMForecaster(
        input_size=N_FEATURES,
        state_size=32,
        output_size=1,
    ).to(device)

    ssm_n_params = sum(p.numel() for p in ssm_model.parameters())
    print(f"SSM parameters: {ssm_n_params:,}")
    print(ssm_model)

    _optimizer = torch.optim.Adam(ssm_model.parameters(), lr=1e-3)
    _loss_fn = nn.MSELoss()
    _batch_size = 64
    _n_epochs = 40

    _train_losses = []
    _val_losses = []

    for _epoch in range(_n_epochs):
        ssm_model.train()
        _epoch_loss = 0.0
        _n_batches = 0
        for _i in range(0, len(X_train), _batch_size):
            _xb = X_train[_i : _i + _batch_size].to(device)
            _yb = y_train[_i : _i + _batch_size].to(device)
            _pred = ssm_model(_xb).squeeze(-1)
            _loss = _loss_fn(_pred, _yb)
            _optimizer.zero_grad()
            _loss.backward()
            torch.nn.utils.clip_grad_norm_(ssm_model.parameters(), 1.0)
            _optimizer.step()
            _epoch_loss += _loss.item()
            _n_batches += 1
        _train_losses.append(_epoch_loss / _n_batches)

        ssm_model.eval()
        with torch.no_grad():
            _vp = ssm_model(X_val.to(device)).squeeze(-1)
            _vl = _loss_fn(_vp, y_val.to(device)).item()
        _val_losses.append(_vl)

        if (_epoch + 1) % 10 == 0 or _epoch == 0:
            print(f"  Epoch {_epoch + 1:3d}/{_n_epochs}  train={_train_losses[-1]:.4f}  val={_vl:.4f}")

    # Evaluate
    ssm_model.eval()
    with torch.no_grad():
        ssm_pred = ssm_model(X_test.to(device)).squeeze(-1).cpu().numpy()
    ssm_true = y_test.numpy()

    from src.metrics import nse as _nse, rmse as _rmse

    ssm_nse = _nse(ssm_true, ssm_pred)
    ssm_rmse = _rmse(ssm_true, ssm_pred)

    # Plot
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 4))

    _axes[0].plot(_train_losses, label="Train")
    _axes[0].plot(_val_losses, label="Validation")
    _axes[0].set_xlabel("Epoch")
    _axes[0].set_ylabel("MSE Loss")
    _axes[0].set_title("SimpleSSM Training")
    _axes[0].legend()
    _axes[0].grid(True, alpha=0.3)

    _t = np.arange(200)
    _axes[1].plot(_t, ssm_true[:200], label="Observed", alpha=0.8)
    _axes[1].plot(_t, ssm_pred[:200], label="SSM", alpha=0.8)
    _axes[1].set_xlabel("Time step")
    _axes[1].set_ylabel("Normalised runoff")
    _axes[1].set_title(f"SSM Test Predictions  (NSE={ssm_nse:.3f}, RMSE={ssm_rmse:.4f})")
    _axes[1].legend()
    _axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print(f"\nSSM test results:  NSE = {ssm_nse:.3f}  |  RMSE = {ssm_rmse:.4f}")
    return (
        SimpleSSMForecaster,
        ssm_model,
        ssm_n_params,
        ssm_nse,
        ssm_pred,
        ssm_rmse,
        ssm_true,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 5. Mamba: Selective State Spaces

    ### What makes Mamba special?

    The standard SSM (S4 and our SimpleSSM) uses **fixed** $A$, $B$, $C$
    matrices -- the same transition applies at every time step regardless
    of the input.  This is like having a linear reservoir with a constant
    recession coefficient.

    **Mamba** (Gu & Dao, 2023) introduces **input-dependent** (selective)
    state transitions:

    $$A_k = f_A(u_k), \quad B_k = f_B(u_k), \quad C_k = f_C(u_k)$$

    The matrices change at every time step based on the current input.
    This means:

    - During a **storm event** (high precip), the system can "open the
      gates" (larger $B$) to absorb more input into state
    - During **dry periods**, the system can "slow down" (larger eigenvalues
      in $A$) for slower drainage
    - The **selection mechanism** lets the model decide which inputs are
      important and which to ignore

    ### Hydrological intuition

    Think of a catchment where:
    - The infiltration rate depends on antecedent soil moisture (wetter soil
      = more surface runoff, less infiltration)
    - The recession rate depends on the current storage level (non-linear
      reservoir)
    - ET depends on temperature and available soil water

    These are all **state-dependent dynamics** -- exactly what Mamba models.

    ### Hardware requirements

    The full Mamba implementation (`mamba-ssm` package) requires **CUDA**
    for its custom selective scan kernel.  Let us try to import it, and
    fall back to our SimpleSSM if unavailable.
    """)
    return


@app.cell
def _():
    # -----------------------------------------------------------------------
    # Try to import the full Mamba implementation (CUDA required)
    # -----------------------------------------------------------------------
    MAMBA_AVAILABLE = False
    try:
        from mamba_ssm import Mamba
        MAMBA_AVAILABLE = True
        print("mamba-ssm is available. Full Mamba model will be used.")
    except ImportError:
        print("mamba-ssm is NOT available (requires CUDA).")
        print("This is expected on CPU-only machines and macOS.")
        print()
        print("Our SimpleSSM captures the core SSM idea -- the main difference")
        print("is that Mamba adds input-dependent (selective) state transitions.")
        print("For understanding the concept, SimpleSSM is sufficient.")
    except Exception as _e:
        print(f"Error importing mamba-ssm: {_e}")
        print("Falling back to SimpleSSM.")
    return (MAMBA_AVAILABLE,)


@app.cell(hide_code=True)
def _(MAMBA_AVAILABLE, mo):
    if MAMBA_AVAILABLE:
        mo.md(r"""
        ### Mamba is available -- training full model

        Since you have CUDA and `mamba-ssm` installed, we can train the full
        Mamba architecture with selective state transitions.
        """)
    else:
        mo.md(r"""
        ### Mamba not available -- using SimpleSSM as stand-in

        Since `mamba-ssm` requires CUDA, we use our `SimpleSSM` from
        `src/models.py` as the SSM representative.  The core concepts are
        identical:

        | Aspect | SimpleSSM (ours) | Mamba (full) |
        |--------|-----------------|--------------|
        | State equation | $x_{k+1} = \bar{A} x_k + \bar{B} u_k$ | Same, but $A_k, B_k$ depend on $u_k$ |
        | Complexity | $O(n \cdot d^2)$ | $O(n \cdot d)$ via selective scan |
        | Hardware | CPU or GPU | CUDA only |
        | Selectivity | Fixed dynamics | Input-dependent dynamics |
        | Key insight | SSM = discretised ODE | SSM = discretised ODE with gating |

        The pedagogical takeaway is the same: **SSMs are differential
        equations learned from data, and that is exactly what hydrology
        has been doing with conceptual models for decades.**
        """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. Comparison: All Models So Far

    Let us compare every model we have trained in this notebook on the
    synthetic test set.  If predictions from earlier notebooks are
    available (in `outputs/predictions/`), we include those too.
    """)
    return


@app.cell
def _(
    Path,
    np,
    pd,
    plt,
    ssm_n_params,
    ssm_nse,
    ssm_pred,
    ssm_rmse,
    ssm_true,
    tsmixer_n_params,
    tsmixer_nse,
    tsmixer_pred,
    tsmixer_rmse,
    tsmixer_true,
):
    # -----------------------------------------------------------------------
    # Build comparison table
    # -----------------------------------------------------------------------

    _results = {
        "TSMixer": {
            "NSE": tsmixer_nse,
            "RMSE": tsmixer_rmse,
            "Parameters": tsmixer_n_params,
        },
        "SimpleSSM": {
            "NSE": ssm_nse,
            "RMSE": ssm_rmse,
            "Parameters": ssm_n_params,
        },
    }

    # Check for predictions from earlier notebooks
    _pred_dir = Path(__file__).parent.parent / "outputs" / "predictions"
    _earlier_models = {}
    if _pred_dir.exists():
        for _pf in sorted(_pred_dir.glob("*.parquet")):
            _name = _pf.stem
            try:
                _df = pd.read_parquet(_pf)
                _test_df = _df[_df["split"] == "test"]
                if len(_test_df) > 0:
                    from src.metrics import nse as _nse_fn2, rmse as _rmse_fn2

                    _earlier_models[_name] = {
                        "NSE": _nse_fn2(
                            _test_df["observed"].values,
                            _test_df["predicted"].values,
                        ),
                        "RMSE": _rmse_fn2(
                            _test_df["observed"].values,
                            _test_df["predicted"].values,
                        ),
                        "Parameters": "N/A (earlier NB)",
                    }
            except Exception:
                pass

    _all_results = {**_earlier_models, **_results}

    comparison_df = pd.DataFrame(_all_results).T
    comparison_df.index.name = "Model"

    print("=" * 65)
    print("   MODEL COMPARISON (test set)")
    print("=" * 65)
    print(comparison_df.to_string())
    print()

    if len(_earlier_models) > 0:
        print(f"Found {len(_earlier_models)} model(s) from earlier notebooks: "
              f"{list(_earlier_models.keys())}")
    else:
        print("No predictions from earlier notebooks found in outputs/predictions/.")
        print("That is fine -- train those notebooks to see them appear here.")

    # Visualisation: overlay predictions on test set
    _fig, _axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    _t = np.arange(min(300, len(tsmixer_true)))

    _axes[0].plot(_t, tsmixer_true[:len(_t)], "k-", label="Observed", alpha=0.6)
    _axes[0].plot(_t, tsmixer_pred[:len(_t)], label=f"TSMixer (NSE={tsmixer_nse:.3f})", alpha=0.8)
    _axes[0].set_ylabel("Normalised runoff")
    _axes[0].set_title("TSMixer vs Observed")
    _axes[0].legend()
    _axes[0].grid(True, alpha=0.3)

    _axes[1].plot(_t, ssm_true[:len(_t)], "k-", label="Observed", alpha=0.6)
    _axes[1].plot(_t, ssm_pred[:len(_t)], label=f"SimpleSSM (NSE={ssm_nse:.3f})", alpha=0.8)
    _axes[1].set_xlabel("Time step")
    _axes[1].set_ylabel("Normalised runoff")
    _axes[1].set_title("SimpleSSM vs Observed")
    _axes[1].legend()
    _axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Bar chart comparison
    _model_names = list(_all_results.keys())
    _nse_vals = [_all_results[m]["NSE"] for m in _model_names]

    _fig2, _ax2 = plt.subplots(figsize=(8, 5))
    _colors = ["#2196F3" if m in _earlier_models else "#FF9800" for m in _model_names]
    _bars = _ax2.bar(_model_names, _nse_vals, color=_colors, edgecolor="black", alpha=0.85)
    _ax2.set_ylabel("NSE")
    _ax2.set_title("Model Comparison: Nash-Sutcliffe Efficiency (higher is better)")
    _ax2.axhline(y=0, color="gray", linestyle="--", alpha=0.5, label="NSE = 0 (mean benchmark)")
    _ax2.legend()
    _ax2.grid(True, alpha=0.3, axis="y")

    # Annotate bars
    for _bar, _val in zip(_bars, _nse_vals):
        if not np.isnan(_val):
            _ax2.text(
                _bar.get_x() + _bar.get_width() / 2,
                _bar.get_height() + 0.01,
                f"{_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    plt.show()
    return (comparison_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Accuracy vs Complexity Trade-off

    The table above shows a pattern common across the time series
    forecasting literature:

    - **Simpler models can be surprisingly competitive.**  TSMixer with
      its pure-MLP architecture often matches more complex attention-based
      models.
    - **SSMs have a natural advantage** for dynamical systems (like
      hydrology) because they embody the right mathematical structure.
    - **Parameter count is not destiny.**  More parameters do not always
      mean better performance, especially on limited data.

    For operational hydrology the practical considerations matter just as
    much as accuracy:

    | Consideration | TSMixer | SSM | LSTM | Transformer |
    |--------------|---------|-----|------|-------------|
    | Training speed | Fast | Fast | Moderate | Slow |
    | Memory footprint | Low | Low | Moderate | High |
    | CPU-only support | Yes | Yes | Yes | Yes (but slow) |
    | Interpretability | Low | Medium (states = storage) | Medium (cell state) | Low |
    | Inductive bias for ODEs | None | Strong | Weak | None |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. Save Predictions

    We save predictions in the standard parquet format so NB13 (Grand
    Comparison) can pick them up.
    """)
    return


@app.cell
def _(
    Path,
    np,
    pd,
    ssm_pred,
    ssm_true,
    tsmixer_pred,
    tsmixer_true,
):
    # -----------------------------------------------------------------------
    # Save TSMixer and SSM predictions
    # -----------------------------------------------------------------------

    _output_dir = Path(__file__).parent.parent / "outputs" / "predictions"
    _output_dir.mkdir(parents=True, exist_ok=True)

    _n_test = len(tsmixer_true)

    # TSMixer predictions
    _tsmixer_df = pd.DataFrame({
        "basin_id": ["synthetic"] * _n_test,
        "date": pd.date_range("2020-01-01", periods=_n_test, freq="D"),
        "observed": tsmixer_true,
        "predicted": tsmixer_pred,
        "split": ["test"] * _n_test,
    })
    _tsmixer_path = _output_dir / "tsmixer.parquet"
    _tsmixer_df.to_parquet(_tsmixer_path, index=False)
    print(f"TSMixer predictions saved to {_tsmixer_path}")

    # SSM predictions
    _ssm_df = pd.DataFrame({
        "basin_id": ["synthetic"] * _n_test,
        "date": pd.date_range("2020-01-01", periods=_n_test, freq="D"),
        "observed": ssm_true,
        "predicted": ssm_pred,
        "split": ["test"] * _n_test,
    })
    _ssm_path = _output_dir / "ssm.parquet"
    _ssm_df.to_parquet(_ssm_path, index=False)
    print(f"SSM predictions saved to {_ssm_path}")

    # List all available predictions
    _available = sorted(f.stem for f in _output_dir.glob("*.parquet"))
    print(f"\nAll available predictions: {_available}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 8. Summary: The Evolving Landscape of Sequence Models

    ### What we learned

    1. **Transformers are powerful but not always necessary.**  Their $O(n^2)$
       cost and lack of built-in temporal structure make them suboptimal for
       many time series tasks.

    2. **TSMixer shows that simple MLPs with the right mixing structure
       can be highly effective.**  Time-mixing captures temporal patterns;
       feature-mixing captures variable interactions.  No attention needed.

    3. **State Space Models are the natural framework for hydrology.**
       The SSM equations $dx/dt = Ax + Bu$, $y = Cx$ are mathematically
       identical to conceptual models like HBV ($dS/dt = P - ET - Q$).
       The difference is whether the system matrices are prescribed (physics)
       or learned (data).

    4. **Mamba adds selectivity** -- input-dependent transitions that let
       the model adapt its dynamics to current conditions.  Think of a
       catchment whose recession rate changes with saturation level.

    5. **When simpler is better**: For many practical hydrological forecasting
       tasks, an LSTM or even XGBoost baseline may perform just as well as
       these more exotic architectures, especially with limited data.

    ### The big picture

    ```
    Linear Regression     Simple, interpretable, limited
         |
         v
    Neural Networks       Non-linear, flexible
         |
         v
    LSTMs                 + Memory (sequential state)
         |
         ├──> Transformers    + Attention (global context) -- O(n^2)
         |
         ├──> TSMixer         + Mixing MLPs (local patterns) -- O(n)
         |
         └──> SSMs / Mamba    + State equations (continuous dynamics) -- O(n)
                              ^^^^^^^^^^^^^^^^^
                              This is what hydrology has been doing all along!
    ```

    ### When to use what

    | Situation | Recommendation |
    |-----------|---------------|
    | Limited data (< 5 years) | XGBoost or simple LSTM |
    | Standard forecasting task | LSTM (proven, well-understood) |
    | Many input variables | TSMixer (good at feature mixing) |
    | Physical interpretability needed | SSM (states = storage) |
    | State-of-the-art accuracy + CUDA | Mamba |
    | Need to explain to stakeholders | Conceptual model + ML hybrid |

    ### References

    - Chen, S. et al. (2023). "TSMixer: An All-MLP Architecture for Time
      Series Forecasting." *arXiv:2303.06053*.
    - Gu, A. et al. (2022). "Efficiently Modeling Long Sequences with
      Structured State Spaces (S4)." *ICLR 2022*.
    - Gu, A. & Dao, T. (2023). "Mamba: Linear-Time Sequence Modeling with
      Selective State Spaces." *arXiv:2312.00752*.
    - Zeng, A. et al. (2023). "Are Transformers Effective for Time Series
      Forecasting?" *AAAI 2023*.
    - Tolstikhin, I. et al. (2021). "MLP-Mixer: An All-MLP Architecture
      for Vision." *NeurIPS 2021*.
    - Kratzert, F. et al. (2019). "Towards Learning Universal, Regional,
      and Local Hydrological Behaviors via Machine Learning Applied to
      Large-Sample Datasets." *HESS*.
    """)
    return


if __name__ == "__main__":
    app.run()
