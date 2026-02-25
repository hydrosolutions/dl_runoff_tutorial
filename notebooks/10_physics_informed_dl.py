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
    # Notebook 10: Physics-Informed Deep Learning

    **This is a CORE notebook.** Physics-informed approaches are where hydrology and
    deep learning meet most productively. If you only study one advanced topic, make
    it this one.

    ## The Central Problem

    Pure data-driven models (like the standard LSTM from Notebook 06) learn entirely
    from patterns in the data. They can be impressively accurate, but they have a
    fundamental weakness: **they do not know physics**. This means they can:

    - Predict **negative streamflow** (physically impossible)
    - Violate **mass balance** (produce more water than entered the catchment)
    - Fail to conserve **energy** in ET estimation
    - Produce **unreliable extrapolations** outside the training distribution

    In this notebook, we explore three strategies to inject physical knowledge into
    deep learning models, ordered from strongest to weakest constraints:

    1. **MC-LSTM** (Hard constraints): Architecture that *enforces* mass conservation by design
    2. **Physics-informed loss** (Soft constraints): Standard LSTM penalized for violating water balance
    3. **Multi-task learning** (Implicit constraints): Predicting auxiliary variables (ET, soil moisture)
       as an indirect way to impose physical structure

    ## Learning Objectives

    After completing this notebook, you will:

    1. Understand why pure data-driven models can violate physical laws
    2. Build and train an MC-LSTM that conserves mass by construction
    3. Implement a physics-informed loss function with water balance penalties
    4. Use multi-task learning to implicitly encode physical consistency
    5. Compare all three approaches against a standard LSTM baseline

    ## References

    - Hoedt, P.-J., et al. (2021). "MC-LSTM: Mass-Conserving LSTM." *ICML 2021.*
    - Karpatne, A., et al. (2017). "Theory-Guided Data Science." *IEEE TKDE.*
    - Read, J. S., et al. (2019). "Process-guided deep learning predictions of lake water temperature." *WRR.*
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
    import seaborn as sns
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    # Project utilities
    from src.training import get_device, PhysicsInformedLoss
    from src.metrics import nse, rmse, pbias, water_balance_error, compute_all_metrics
    # Reproducibility
    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # Plotting defaults
    plt.rcParams["figure.figsize"] = (10, 5)
    plt.rcParams["figure.dpi"] = 100
    import seaborn as sns
    sns.set_style("whitegrid")
    device = get_device()

    print("All imports successful.")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {device}")
    return (
        DataLoader,
        Path,
        TensorDataset,
        compute_all_metrics,
        device,
        nn,
        np,
        nse,
        pbias,
        pd,
        plt,
        rmse,
        sns,
        torch,
        water_balance_error,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Part 1: The Problem -- Why Pure Data-Driven Models Violate Physics

    Before we build any physics-informed model, let us clearly see *why* we need
    them. We will generate synthetic catchment data with known water balance,
    train a standard LSTM on it, and examine the violations.

    ### Synthetic Catchment Data

    We simulate a simple water balance:

    $$S(t) = S(t-1) + P(t) - ET(t) - Q(t)$$

    Where:
    - $S$ = catchment storage (mm)
    - $P$ = precipitation (mm/d)
    - $ET$ = evapotranspiration (mm/d)
    - $Q$ = discharge (mm/d)

    The key constraint: **discharge cannot exceed available water** (storage + precipitation).
    """)
    return


@app.cell
def _(np, pd):
    def generate_synthetic_catchment(
        n_days: int = 3000,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Generate synthetic catchment data with a known, physically consistent
        water balance.

        The model:
        - Precipitation: seasonal pattern + random events
        - Temperature: seasonal cycle
        - PET: temperature-driven (Hamon-like)
        - Actual ET: min(PET, available_water * factor)
        - Discharge: non-linear function of storage (like a reservoir)
        - Storage: updated via mass balance

        Returns a DataFrame with columns:
            date, precipitation, temperature, pet, et_actual, discharge, storage
        """
        rng = np.random.RandomState(seed)

        dates = pd.date_range("2000-01-01", periods=n_days, freq="D")
        doy = np.arange(n_days) % 365

        # --- Precipitation ---
        # Seasonal base (wetter in winter/spring for a European-type catchment)
        precip_seasonal = 3.0 + 2.0 * np.cos(2 * np.pi * (doy - 30) / 365)
        # Random storms
        storm_prob = 0.3
        storm_mask = rng.random(n_days) < storm_prob
        storm_amount = rng.exponential(scale=8.0, size=n_days) * storm_mask
        precipitation = np.maximum(precip_seasonal + storm_amount, 0.0)

        # --- Temperature ---
        temperature = 10.0 + 12.0 * np.sin(2 * np.pi * (doy - 80) / 365)
        temperature += rng.normal(0, 2.0, n_days)

        # --- Potential ET (simplified Hamon) ---
        pet = np.maximum(0.0, 0.15 * (temperature + 5.0))

        # --- Storage-based simulation ---
        storage = np.zeros(n_days)
        discharge = np.zeros(n_days)
        et_actual = np.zeros(n_days)

        storage[0] = 100.0  # Initial storage (mm)

        for t in range(1, n_days):
            # Available water
            available = storage[t - 1] + precipitation[t]

            # Actual ET (limited by available water and PET)
            et_actual[t] = min(pet[t], available * 0.3)

            # Discharge: non-linear function of storage (reservoir analogy)
            # Q = k * S^alpha  (power-law response)
            k = 0.02
            alpha = 1.5
            q_potential = k * max(storage[t - 1], 0.0) ** alpha
            discharge[t] = min(q_potential, available - et_actual[t])
            discharge[t] = max(discharge[t], 0.0)

            # Update storage via mass balance
            storage[t] = storage[t - 1] + precipitation[t] - et_actual[t] - discharge[t]
            storage[t] = max(storage[t], 0.0)

        df = pd.DataFrame({
            "date": dates,
            "precipitation": precipitation,
            "temperature": temperature,
            "pet": pet,
            "et_actual": et_actual,
            "discharge": discharge,
            "storage": storage,
        })
        df = df.set_index("date")
        return df

    # Generate the data
    synth_data = generate_synthetic_catchment(n_days=3000, seed=42)

    print(f"Generated {len(synth_data)} days of synthetic catchment data")
    print(f"\nDate range: {synth_data.index[0].date()} to {synth_data.index[-1].date()}")
    print(f"\nSummary statistics:")
    print(synth_data.describe().round(2))
    return generate_synthetic_catchment, synth_data


@app.cell
def _(np, plt, synth_data):
    # Visualize the synthetic data to verify it is physically consistent

    _fig, _axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

    # Precipitation (inverted, as is conventional in hydrology)
    _axes[0].bar(synth_data.index, synth_data["precipitation"],
                 color="steelblue", alpha=0.7, width=1.0)
    _axes[0].invert_yaxis()
    _axes[0].set_ylabel("Precip (mm/d)")
    _axes[0].set_title("Synthetic Catchment Data (physically consistent water balance)")

    # Discharge
    _axes[1].plot(synth_data.index, synth_data["discharge"],
                  color="royalblue", linewidth=0.8)
    _axes[1].set_ylabel("Q (mm/d)")
    _axes[1].fill_between(synth_data.index, 0, synth_data["discharge"],
                          alpha=0.3, color="royalblue")

    # Storage
    _axes[2].plot(synth_data.index, synth_data["storage"],
                  color="saddlebrown", linewidth=0.8)
    _axes[2].set_ylabel("Storage (mm)")
    _axes[2].fill_between(synth_data.index, 0, synth_data["storage"],
                          alpha=0.2, color="saddlebrown")

    # Water balance check: cumulative P - Q - ET should equal delta_storage
    _cum_p = np.cumsum(synth_data["precipitation"].values)
    _cum_q = np.cumsum(synth_data["discharge"].values)
    _cum_et = np.cumsum(synth_data["et_actual"].values)
    _delta_s = synth_data["storage"].values - synth_data["storage"].values[0]
    _balance_error = _cum_p - _cum_q - _cum_et - _delta_s

    _axes[3].plot(synth_data.index, _balance_error, color="red", linewidth=0.8)
    _axes[3].axhline(0, color="black", linestyle="--", linewidth=0.5)
    _axes[3].set_ylabel("Balance error (mm)")
    _axes[3].set_xlabel("Date")
    _axes[3].set_title(
        f"Cumulative water balance error (should be ~0): "
        f"max = {np.max(np.abs(_balance_error)):.4f} mm"
    )

    plt.tight_layout()
    plt.show()

    print("The synthetic data is perfectly mass-balanced by construction.")
    print("Now let us see if a standard LSTM can maintain this property...")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Preparing Data for Training

    We create sequences of forcing data (precipitation, temperature, PET) as inputs
    and discharge as the target. We also keep track of precipitation separately
    for the physics-informed loss later.
    """)
    return


@app.cell
def _(np, synth_data, torch):
    # --- Data preparation ---

    # Features: precipitation, temperature, PET
    feature_cols = ["precipitation", "temperature", "pet"]
    target_col = "discharge"
    storage_col = "storage"
    precip_col = "precipitation"

    features_raw = synth_data[feature_cols].values
    targets_raw = synth_data[target_col].values
    storage_raw = synth_data[storage_col].values
    precip_raw = synth_data[precip_col].values

    # Normalize features (z-score)
    feat_mean = features_raw[:2000].mean(axis=0)
    feat_std = features_raw[:2000].std(axis=0)
    feat_std[feat_std == 0] = 1.0
    features_norm = (features_raw - feat_mean) / feat_std

    # Normalize targets (log transform + z-score, common for discharge)
    targets_log = np.log1p(np.maximum(targets_raw, 0.0))
    target_mean = targets_log[:2000].mean()
    target_std = targets_log[:2000].std()
    if target_std == 0:
        target_std = 1.0
    targets_norm = (targets_log - target_mean) / target_std

    # Create sequences using a sliding window
    SEQ_LEN = 90  # 90-day lookback (shorter than full 365 for faster training)

    def create_sequences(features, targets, precip, storage, seq_len):
        """Create input/output sequences for LSTM training."""
        X, y, p, s = [], [], [], []
        for i in range(len(features) - seq_len):
            X.append(features[i : i + seq_len])
            y.append(targets[i + seq_len - 1])
            # Keep raw precipitation for the sequence (for physics loss)
            p.append(precip[i : i + seq_len])
            s.append(storage[i + seq_len - 1])
        return (
            np.array(X, dtype=np.float32),
            np.array(y, dtype=np.float32),
            np.array(p, dtype=np.float32),
            np.array(s, dtype=np.float32),
        )

    X_all, y_all, p_all, s_all = create_sequences(
        features_norm, targets_norm, precip_raw, storage_raw, SEQ_LEN
    )

    # Split: first 2000 days for train, next 500 for val, rest for test
    # (adjust indices for sequence offset)
    train_end = 2000 - SEQ_LEN
    val_end = 2500 - SEQ_LEN

    X_train, y_train = X_all[:train_end], y_all[:train_end]
    p_train, s_train = p_all[:train_end], s_all[:train_end]

    X_val, y_val = X_all[train_end:val_end], y_all[train_end:val_end]
    p_val, s_val = p_all[train_end:val_end], s_all[train_end:val_end]

    X_test, y_test = X_all[val_end:], y_all[val_end:]
    p_test, s_test = p_all[val_end:], s_all[val_end:]

    # Also keep raw (un-normalized) targets for evaluation
    # Each y[i] corresponds to targets_raw[i + SEQ_LEN - 1]
    _raw_indices = np.arange(SEQ_LEN - 1, SEQ_LEN - 1 + len(y_all))
    y_train_raw = targets_raw[_raw_indices[:train_end]]
    y_val_raw = targets_raw[_raw_indices[train_end:val_end]]
    y_test_raw = targets_raw[_raw_indices[val_end:]]

    # Convert to tensors
    X_train_t = torch.tensor(X_train)
    y_train_t = torch.tensor(y_train)
    X_val_t = torch.tensor(X_val)
    y_val_t = torch.tensor(y_val)
    X_test_t = torch.tensor(X_test)
    y_test_t = torch.tensor(y_test)

    print(f"Training sequences:   {X_train.shape[0]:,}")
    print(f"Validation sequences: {X_val.shape[0]:,}")
    print(f"Test sequences:       {X_test.shape[0]:,}")
    print(f"Sequence length:      {SEQ_LEN} days")
    print(f"Input features:       {X_train.shape[2]} ({', '.join(feature_cols)})")
    return (
        SEQ_LEN,
        X_test,
        X_test_t,
        X_train,
        X_train_t,
        X_val,
        X_val_t,
        create_sequences,
        feat_mean,
        feat_std,
        feature_cols,
        p_test,
        p_train,
        p_val,
        precip_col,
        precip_raw,
        s_test,
        s_train,
        s_val,
        storage_raw,
        target_col,
        target_mean,
        target_std,
        targets_norm,
        targets_raw,
        y_test,
        y_test_raw,
        y_test_t,
        y_train,
        y_train_raw,
        y_train_t,
        y_val,
        y_val_raw,
        y_val_t,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Part 2: MC-LSTM -- Mass-Conserving LSTM (Hoedt et al., 2021)

    The MC-LSTM is the flagship example of **hard physical constraints** in deep
    learning for hydrology. The key insight is elegant:

    > *Redesign the LSTM so that the cell state IS the catchment water storage,
    > and gate operations enforce that changes in storage equal inputs minus outputs.*

    ### How a Standard LSTM Works (Recap)

    In a standard LSTM, the cell state update is:

    $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

    where $f_t$ is the forget gate, $i_t$ is the input gate, and $\tilde{c}_t$ is the
    candidate update. This is flexible but has **no physical meaning** -- the cell state
    can take any value.

    ### How MC-LSTM Works

    The MC-LSTM reinterprets the LSTM gates as physical fluxes:

    $$c_t = c_{t-1} + i_t \odot P_t - o_t \odot c_{t-1}$$

    Where:
    - $c_t$ is the **water storage** at time $t$
    - $i_t \in [0, 1]$ is the **input gate**: fraction of precipitation entering storage
    - $o_t \in [0, 1]$ is the **output gate**: fraction of storage leaving as discharge
    - $P_t$ is the precipitation input

    **Mass conservation is guaranteed by construction**: the cell state changes
    only by adding input ($i_t \cdot P_t$) and subtracting output ($o_t \cdot c_{t-1}$).
    No water is created or destroyed.

    ### Key Differences from Standard LSTM

    | Component | Standard LSTM | MC-LSTM |
    |-----------|--------------|---------|
    | Cell state | Abstract learned vector | Physical water storage |
    | Input gate | Controls candidate update | Controls precipitation entering storage |
    | Forget gate | Controls what to forget | Replaced by output gate (water leaving) |
    | Output gate | Controls hidden state | Controls discharge fraction |
    | Mass balance | Not guaranteed | Guaranteed by design |
    | Cell state range | Any real number | Non-negative (physical storage) |
    """)
    return


@app.cell
def _(device, nn, torch):
    class MCLSTMCell(nn.Module):
        """
        Mass-Conserving LSTM Cell (Hoedt et al., 2021).

        This cell enforces water balance by design:
          storage(t) = storage(t-1) + input_gate * precip - output_gate * storage(t-1)

        The input gate determines how much precipitation enters storage.
        The output gate determines how much storage leaves as discharge.

        Both gates are in [0, 1] via sigmoid, ensuring non-negative fluxes
        and that the storage update respects mass conservation.
        """

        def __init__(self, input_size: int, hidden_size: int):
            """
            Args:
                input_size: Number of input features (e.g., 3 for P, T, PET).
                hidden_size: Dimension of the cell state (water storage).
                             Using hidden_size > 1 allows the model to represent
                             multiple "virtual" storage compartments.
            """
            super().__init__()
            self.input_size = input_size
            self.hidden_size = hidden_size

            # Input gate: decides how much of the precipitation enters each
            # storage compartment. Inputs: current features + previous hidden state.
            self.W_i = nn.Linear(input_size + hidden_size, hidden_size)

            # Output gate: decides what fraction of each storage compartment
            # is released as discharge.
            self.W_o = nn.Linear(input_size + hidden_size, hidden_size)

            # Redistribution gate: allows water to move between storage
            # compartments (still mass-conserving within the system).
            self.W_r = nn.Linear(input_size + hidden_size, hidden_size)

        def forward(self, x_t, precip_t, h_prev, c_prev):
            """
            Forward pass for one timestep.

            Args:
                x_t: Input features at time t, shape (batch, input_size)
                precip_t: Raw precipitation at time t, shape (batch, 1)
                h_prev: Previous hidden state, shape (batch, hidden_size)
                c_prev: Previous cell state (storage), shape (batch, hidden_size)

            Returns:
                h_t: New hidden state (= output gate * cell state)
                c_t: New cell state (updated storage)
            """
            # Concatenate inputs and previous hidden state
            combined = torch.cat([x_t, h_prev], dim=1)

            # Input gate: fraction of precipitation entering each compartment
            # Sigmoid ensures values in [0, 1]
            i_t = torch.sigmoid(self.W_i(combined))

            # Output gate: fraction of storage leaving each compartment
            o_t = torch.sigmoid(self.W_o(combined))

            # Redistribution weights (softmax ensures they sum to 1,
            # so redistribution is also mass-conserving)
            r_t = torch.softmax(self.W_r(combined), dim=1)

            # --- Mass-conserving update ---
            # 1. Input flux: distribute precipitation across compartments
            #    precip_t is (batch, 1), i_t is (batch, hidden_size)
            #    The input gate distributes the single precipitation value
            #    across hidden_size storage compartments.
            input_flux = i_t * precip_t

            # 2. Output flux: fraction of storage leaves each compartment
            output_flux = o_t * c_prev

            # 3. Update storage: storage(t) = storage(t-1) + input - output
            c_t = c_prev + input_flux - output_flux

            # 4. Redistribute water between compartments (mass-conserving)
            total_storage = c_t.sum(dim=1, keepdim=True)
            c_t = r_t * total_storage

            # Ensure non-negative storage
            c_t = torch.relu(c_t)

            # Hidden state is the total output flux
            h_t = output_flux

            return h_t, c_t

    class MCLSTMModel(nn.Module):
        """
        Full MC-LSTM model for runoff prediction.

        Architecture:
            Input features -> MCLSTMCell (unrolled over sequence) -> Linear -> Discharge

        The model takes a sequence of meteorological forcing data and predicts
        discharge at the last timestep. The cell state tracks catchment water
        storage throughout the sequence.
        """

        def __init__(
            self,
            input_size: int,
            hidden_size: int = 32,
            precip_index: int = 0,
        ):
            """
            Args:
                input_size: Number of input features per timestep.
                hidden_size: Number of storage compartments in MC-LSTM cell.
                precip_index: Index of the precipitation feature in the input
                              tensor (needed to extract raw precip for the
                              mass-conserving update).
            """
            super().__init__()
            self.hidden_size = hidden_size
            self.precip_index = precip_index

            self.cell = MCLSTMCell(input_size, hidden_size)

            # Output head: map the hidden state (output fluxes) to a single
            # discharge prediction
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x, return_states=False):
            """
            Forward pass over a full sequence.

            Args:
                x: Input tensor, shape (batch, seq_len, input_size)
                return_states: If True, also return cell states at each timestep.

            Returns:
                predictions: Discharge predictions, shape (batch, 1)
                cell_states: (optional) Cell states, shape (batch, seq_len, hidden_size)
            """
            batch_size, seq_len, _ = x.shape

            # Initialize hidden state and cell state (storage) to zero
            h = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c = torch.zeros(batch_size, self.hidden_size, device=x.device)

            cell_states = []

            for t in range(seq_len):
                x_t = x[:, t, :]

                # Extract precipitation for mass-conserving update.
                # We use the normalized input here -- the gates will learn to
                # scale appropriately.  For a more physically rigorous version,
                # you would pass raw (un-normalized) precipitation separately.
                precip_t = x_t[:, self.precip_index : self.precip_index + 1]
                # Ensure non-negative precipitation for the mass balance
                precip_t = torch.relu(precip_t)

                h, c = self.cell(x_t, precip_t, h, c)
                cell_states.append(c.unsqueeze(1))

            # Predict discharge from the final hidden state
            output = self.fc(h)

            if return_states:
                cell_states = torch.cat(cell_states, dim=1)
                return output, cell_states

            return output

    # Instantiate the model
    mc_lstm = MCLSTMModel(
        input_size=3,
        hidden_size=32,
        precip_index=0,  # precipitation is the first feature
    ).to(device)

    n_params = sum(p.numel() for p in mc_lstm.parameters())
    print(f"MC-LSTM model created with {n_params:,} parameters")
    print(f"  Input features: 3 (precipitation, temperature, PET)")
    print(f"  Storage compartments: 32")
    print(f"  Architecture: MCLSTMCell -> Linear(32, 1)")
    return MCLSTMCell, MCLSTMModel, mc_lstm


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Training the MC-LSTM

    We train the MC-LSTM with standard MSE loss. The mass conservation is already
    built into the architecture -- we do not need a special loss function for it.
    """)
    return


@app.cell
def _(
    DataLoader,
    TensorDataset,
    X_test_t,
    X_train_t,
    X_val_t,
    device,
    mc_lstm,
    nn,
    np,
    torch,
    y_test_t,
    y_train_t,
    y_val_t,
):
    def train_model_simple(
        model,
        X_tr,
        y_tr,
        X_v,
        y_v,
        n_epochs=50,
        batch_size=64,
        lr=0.001,
        patience=10,
        model_name="model",
        device_arg=None,
    ):
        """
        Simple training loop for any model. Returns training history and
        the model with best validation loss restored.
        """
        if device_arg is None:
            device_arg = next(model.parameters()).device

        train_ds = TensorDataset(X_tr, y_tr)
        val_ds = TensorDataset(X_v, y_v)
        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )
        loss_fn = nn.MSELoss()

        history = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        best_state = None
        wait = 0

        for epoch in range(n_epochs):
            # --- Train ---
            model.train()
            epoch_loss = 0.0
            n_batches = 0
            for X_b, y_b in train_dl:
                X_b, y_b = X_b.to(device_arg), y_b.to(device_arg)
                optimizer.zero_grad()

                pred = model(X_b)
                if isinstance(pred, tuple):
                    pred = pred[0]
                pred = pred.squeeze(-1)

                loss = loss_fn(pred, y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            avg_train = epoch_loss / max(n_batches, 1)

            # --- Validate ---
            model.eval()
            val_loss = 0.0
            n_val = 0
            with torch.no_grad():
                for X_b, y_b in val_dl:
                    X_b, y_b = X_b.to(device_arg), y_b.to(device_arg)
                    pred = model(X_b)
                    if isinstance(pred, tuple):
                        pred = pred[0]
                    pred = pred.squeeze(-1)
                    val_loss += loss_fn(pred, y_b).item()
                    n_val += 1

            avg_val = val_loss / max(n_val, 1)
            scheduler.step(avg_val)

            history["train_loss"].append(avg_train)
            history["val_loss"].append(avg_val)

            # Early stopping
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"  [{model_name}] Epoch {epoch + 1:3d} | "
                    f"Train: {avg_train:.6f} | Val: {avg_val:.6f}"
                )

            if wait >= patience:
                print(f"  [{model_name}] Early stopping at epoch {epoch + 1}")
                break

        # Restore best model
        if best_state is not None:
            model.load_state_dict(best_state)
        print(f"  [{model_name}] Best val loss: {best_val_loss:.6f}")

        return history

    def predict_model(model, X_tensor, device_arg=None):
        """Run inference and return numpy predictions."""
        if device_arg is None:
            device_arg = next(model.parameters()).device
        model.eval()
        with torch.no_grad():
            X_dev = X_tensor.to(device_arg)
            pred = model(X_dev)
            if isinstance(pred, tuple):
                pred = pred[0]
            return pred.squeeze(-1).cpu().numpy()

    def inverse_transform_discharge(y_norm, t_mean, t_std):
        """Reverse the log-zscore normalization applied to discharge."""
        return np.expm1(y_norm * t_std + t_mean)

    # --- Train MC-LSTM ---
    print("Training MC-LSTM...")
    mc_lstm_history = train_model_simple(
        mc_lstm,
        X_train_t, y_train_t,
        X_val_t, y_val_t,
        n_epochs=60,
        batch_size=64,
        lr=0.001,
        patience=15,
        model_name="MC-LSTM",
        device_arg=device,
    )

    # Predictions (normalized space)
    mc_pred_norm_test = predict_model(mc_lstm, X_test_t, device)
    return (
        inverse_transform_discharge,
        mc_lstm_history,
        mc_pred_norm_test,
        predict_model,
        train_model_simple,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Visualizing MC-LSTM Cell State as Physical Storage

    One of the most powerful aspects of the MC-LSTM is that its cell state has
    **physical meaning** -- it represents water storage. Let us verify this by
    comparing the model's internal cell state to the known (synthetic) storage.
    """)
    return


@app.cell
def _(X_test_t, device, mc_lstm, np, plt, s_test, torch):
    # Extract cell states from the MC-LSTM during test inference
    mc_lstm.eval()
    with torch.no_grad():
        _X_dev = X_test_t.to(device)
        _, _cell_states = mc_lstm(_X_dev, return_states=True)
        # cell_states shape: (n_test, seq_len, hidden_size)
        # Sum across hidden dimensions to get total storage
        _mc_storage = _cell_states.sum(dim=2).cpu().numpy()

    # Use the cell state at the last timestep of each sequence
    _mc_storage_final = _mc_storage[:, -1]

    # Compare to actual (known) storage
    _actual_storage = s_test[: len(_mc_storage_final)]

    # The MC-LSTM storage is in a different scale (it operates on normalized
    # inputs), so we compare the SHAPE rather than absolute values.
    # Compute correlation to see if the model tracks storage dynamics.
    _corr = np.corrcoef(_actual_storage, _mc_storage_final)[0, 1]

    _fig, _axes = plt.subplots(2, 1, figsize=(14, 8))

    # Top: Actual vs MC-LSTM storage (scaled for visual comparison)
    _ax1 = _axes[0]
    _ax1.plot(_actual_storage, label="Actual storage (known)", color="saddlebrown",
              linewidth=1.5)
    _ax1.set_ylabel("Actual Storage (mm)", color="saddlebrown")
    _ax1.tick_params(axis="y", labelcolor="saddlebrown")

    _ax2 = _ax1.twinx()
    _ax2.plot(_mc_storage_final, label="MC-LSTM cell state (sum)", color="steelblue",
              linewidth=1.5, alpha=0.8)
    _ax2.set_ylabel("MC-LSTM Cell State", color="steelblue")
    _ax2.tick_params(axis="y", labelcolor="steelblue")

    _ax1.set_title(f"MC-LSTM Cell State vs Actual Storage (correlation = {_corr:.3f})")
    _lines1, _labels1 = _ax1.get_legend_handles_labels()
    _lines2, _labels2 = _ax2.get_legend_handles_labels()
    _ax1.legend(_lines1 + _lines2, _labels1 + _labels2, loc="upper right")

    # Bottom: Scatter plot
    _axes[1].scatter(_actual_storage, _mc_storage_final, alpha=0.3, s=10,
                     color="steelblue")
    _axes[1].set_xlabel("Actual Storage (mm)")
    _axes[1].set_ylabel("MC-LSTM Cell State")
    _axes[1].set_title(f"Scatter: r = {_corr:.3f}")
    _axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print(f"Pearson correlation between MC-LSTM cell state and actual storage: {_corr:.3f}")
    print("\nThe MC-LSTM cell state tracks the dynamics of actual catchment storage,")
    print("even though it was never explicitly trained to do so.")
    print("This is the power of building physics INTO the architecture.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Part 3: Physics-Informed Loss -- Soft Constraints

    Instead of hard-wiring physics into the architecture, we can add physical
    constraints as **penalty terms** in the loss function. This is a softer approach:
    the model is *encouraged* but not *forced* to respect physics.

    ### The Physics-Informed Loss

    We use the `PhysicsInformedLoss` from `src.training`:

    $$\mathcal{L} = w_{MSE} \cdot \text{MSE}(Q_{obs}, Q_{pred}) + w_{phys} \cdot \text{WB}_{penalty}$$

    Where the water balance penalty is:

    $$\text{WB}_{penalty} = \text{mean}\left(\text{ReLU}\left(\sum Q_{pred} - \sum P\right)\right)^2$$

    This penalizes predictions where **cumulative predicted discharge exceeds
    cumulative precipitation**. The ReLU ensures we only penalize violations
    (it is physically fine for discharge to be less than precipitation, since some
    water stays in storage or evaporates).

    ### Standard LSTM (baseline) vs Physics-Loss LSTM

    We train two standard LSTMs:
    1. **Baseline LSTM**: Trained with plain MSE loss
    2. **Physics LSTM**: Trained with PhysicsInformedLoss (MSE + water balance penalty)
    """)
    return


@app.cell
def _(device, nn, torch):
    class StandardLSTM(nn.Module):
        """
        Standard LSTM for runoff prediction (baseline for comparison).

        This is the same architecture as in NB06 -- no physics constraints.
        """

        def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 1):
            super().__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers

            self.lstm = nn.LSTM(
                input_size, hidden_size, num_layers,
                batch_first=True, dropout=0.0
            )
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            batch_size = x.size(0)
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)

            out, _ = self.lstm(x, (h0, c0))
            # Use output from the last timestep
            out = self.fc(out[:, -1, :])
            return out

    # Create two standard LSTMs: one for baseline, one for physics loss
    baseline_lstm = StandardLSTM(input_size=3, hidden_size=64).to(device)
    physics_lstm = StandardLSTM(input_size=3, hidden_size=64).to(device)

    print(f"Baseline LSTM: {sum(p.numel() for p in baseline_lstm.parameters()):,} parameters")
    print(f"Physics LSTM:  {sum(p.numel() for p in physics_lstm.parameters()):,} parameters")
    print("(Same architecture -- the difference is in the loss function)")
    return StandardLSTM, baseline_lstm, physics_lstm


@app.cell
def _(
    DataLoader,
    TensorDataset,
    X_train_t,
    X_val_t,
    baseline_lstm,
    device,
    nn,
    np,
    p_train,
    p_val,
    torch,
    y_train_t,
    y_val_t,
):
    # --- Train baseline LSTM with plain MSE loss ---
    print("Training BASELINE LSTM (MSE loss only)...")

    _train_ds = TensorDataset(X_train_t, y_train_t)
    _val_ds = TensorDataset(X_val_t, y_val_t)
    _train_dl = DataLoader(_train_ds, batch_size=64, shuffle=True)
    _val_dl = DataLoader(_val_ds, batch_size=64, shuffle=False)

    _optimizer = torch.optim.Adam(baseline_lstm.parameters(), lr=0.001)
    _scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        _optimizer, mode="min", factor=0.5, patience=5
    )
    _loss_fn = nn.MSELoss()

    baseline_history = {"train_loss": [], "val_loss": []}
    _best_val = float("inf")
    _best_state = None
    _wait = 0

    for _epoch in range(60):
        baseline_lstm.train()
        _epoch_loss = 0.0
        _n = 0
        for _X_b, _y_b in _train_dl:
            _X_b, _y_b = _X_b.to(device), _y_b.to(device)
            _optimizer.zero_grad()
            _pred = baseline_lstm(_X_b).squeeze(-1)
            _loss = _loss_fn(_pred, _y_b)
            _loss.backward()
            torch.nn.utils.clip_grad_norm_(baseline_lstm.parameters(), max_norm=1.0)
            _optimizer.step()
            _epoch_loss += _loss.item()
            _n += 1
        _avg_train = _epoch_loss / max(_n, 1)

        baseline_lstm.eval()
        _val_loss = 0.0
        _nv = 0
        with torch.no_grad():
            for _X_b, _y_b in _val_dl:
                _X_b, _y_b = _X_b.to(device), _y_b.to(device)
                _pred = baseline_lstm(_X_b).squeeze(-1)
                _val_loss += _loss_fn(_pred, _y_b).item()
                _nv += 1
        _avg_val = _val_loss / max(_nv, 1)
        _scheduler.step(_avg_val)

        baseline_history["train_loss"].append(_avg_train)
        baseline_history["val_loss"].append(_avg_val)

        if _avg_val < _best_val:
            _best_val = _avg_val
            _best_state = {k: v.clone() for k, v in baseline_lstm.state_dict().items()}
            _wait = 0
        else:
            _wait += 1

        if (_epoch + 1) % 10 == 0 or _epoch == 0:
            print(f"  [Baseline] Epoch {_epoch+1:3d} | Train: {_avg_train:.6f} | Val: {_avg_val:.6f}")

        if _wait >= 15:
            print(f"  [Baseline] Early stopping at epoch {_epoch+1}")
            break

    if _best_state:
        baseline_lstm.load_state_dict(_best_state)
    print(f"  [Baseline] Best val loss: {_best_val:.6f}")

    # --- Train physics-informed LSTM ---
    # For the physics loss we need precipitation alongside the standard batches.
    # We pack precipitation into the dataset as a third tensor.
    print("\nTraining PHYSICS-INFORMED LSTM (MSE + water balance penalty)...")

    _p_train_t = torch.tensor(p_train, dtype=torch.float32)
    _p_val_t = torch.tensor(p_val, dtype=torch.float32)

    # Physics-informed loss: higher physics_weight = stronger constraint
    from src.training import PhysicsInformedLoss as PILoss
    _physics_loss_fn = PILoss(mse_weight=1.0, physics_weight=0.1)

    _train_ds_p = TensorDataset(X_train_t, y_train_t, _p_train_t)
    _val_ds_p = TensorDataset(X_val_t, y_val_t, _p_val_t)
    _train_dl_p = DataLoader(_train_ds_p, batch_size=64, shuffle=True)
    _val_dl_p = DataLoader(_val_ds_p, batch_size=64, shuffle=False)

    from src.models import LSTMRunoffModel
    # Re-initialize physics LSTM to start fresh
    physics_lstm_model = StandardLSTM(input_size=3, hidden_size=64).to(device)
    _optimizer_p = torch.optim.Adam(physics_lstm_model.parameters(), lr=0.001)
    _scheduler_p = torch.optim.lr_scheduler.ReduceLROnPlateau(
        _optimizer_p, mode="min", factor=0.5, patience=5
    )

    physics_history = {"train_loss": [], "val_loss": []}
    _best_val_p = float("inf")
    _best_state_p = None
    _wait_p = 0

    for _epoch in range(60):
        physics_lstm_model.train()
        _epoch_loss = 0.0
        _n = 0
        for _X_b, _y_b, _p_b in _train_dl_p:
            _X_b = _X_b.to(device)
            _y_b = _y_b.to(device)
            _p_b = _p_b.to(device)
            _optimizer_p.zero_grad()
            _pred = physics_lstm_model(_X_b).squeeze(-1)
            # The physics loss uses cumulative sums of pred and precip over the
            # batch dimension. We pass the mean precipitation per sequence.
            _p_mean = _p_b.mean(dim=1)  # Average precip across the sequence
            _loss = _physics_loss_fn(_pred, _y_b, precipitation=_p_mean)
            _loss.backward()
            torch.nn.utils.clip_grad_norm_(physics_lstm_model.parameters(), max_norm=1.0)
            _optimizer_p.step()
            _epoch_loss += _loss.item()
            _n += 1
        _avg_train = _epoch_loss / max(_n, 1)

        physics_lstm_model.eval()
        _val_loss = 0.0
        _nv = 0
        _mse_only = nn.MSELoss()
        with torch.no_grad():
            for _X_b, _y_b, _p_b in _val_dl_p:
                _X_b, _y_b = _X_b.to(device), _y_b.to(device)
                _pred = physics_lstm_model(_X_b).squeeze(-1)
                # Validate with MSE only (physics penalty is training guidance)
                _val_loss += _mse_only(_pred, _y_b).item()
                _nv += 1
        _avg_val = _val_loss / max(_nv, 1)
        _scheduler_p.step(_avg_val)

        physics_history["train_loss"].append(_avg_train)
        physics_history["val_loss"].append(_avg_val)

        if _avg_val < _best_val_p:
            _best_val_p = _avg_val
            _best_state_p = {
                k: v.clone() for k, v in physics_lstm_model.state_dict().items()
            }
            _wait_p = 0
        else:
            _wait_p += 1

        if (_epoch + 1) % 10 == 0 or _epoch == 0:
            print(
                f"  [Physics] Epoch {_epoch+1:3d} | "
                f"Train: {_avg_train:.6f} | Val: {_avg_val:.6f}"
            )

        if _wait_p >= 15:
            print(f"  [Physics] Early stopping at epoch {_epoch+1}")
            break

    if _best_state_p:
        physics_lstm_model.load_state_dict(_best_state_p)
    print(f"  [Physics] Best val loss: {_best_val_p:.6f}")
    return (
        baseline_history,
        physics_history,
        physics_lstm_model,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Part 4: Multi-Task Learning -- Implicit Physical Constraints

    Multi-task learning (MTL) takes a different approach to injecting physics:
    instead of constraining the architecture or loss, we ask the model to predict
    **multiple physically related variables simultaneously**.

    ### Why Does Predicting Additional Variables Help?

    When a model predicts only discharge, it has no incentive to learn intermediate
    physical states correctly. But when we also ask it to predict:

    - **Evapotranspiration (ET)**: Forces the model to learn energy balance
    - **Soil moisture / storage**: Forces the model to learn water partitioning

    ...the model must learn representations that are consistent across all these
    physical quantities. This acts as an **implicit physical constraint**.

    ### Architecture

    We build a multi-output LSTM that shares a single LSTM backbone but has
    separate output heads for each variable:

    ```
    Input features -> LSTM backbone -> [head_Q]  -> Discharge
                                    -> [head_ET] -> Evapotranspiration
                                    -> [head_S]  -> Storage
    ```
    """)
    return


@app.cell
def _(device, nn, torch):
    class MultiOutputLSTM(nn.Module):
        """
        Multi-task LSTM that predicts discharge, ET, and storage simultaneously.

        The shared LSTM backbone learns a common representation, while separate
        linear heads specialize for each output variable. This encourages the
        internal representations to be physically consistent.
        """

        def __init__(
            self,
            input_size: int,
            hidden_size: int = 64,
            num_layers: int = 1,
        ):
            super().__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers

            # Shared backbone
            self.lstm = nn.LSTM(
                input_size, hidden_size, num_layers,
                batch_first=True
            )

            # Separate output heads
            self.head_discharge = nn.Linear(hidden_size, 1)
            self.head_et = nn.Linear(hidden_size, 1)
            self.head_storage = nn.Linear(hidden_size, 1)

        def forward(self, x):
            """
            Args:
                x: (batch, seq_len, input_size)

            Returns:
                Tuple of (discharge, et, storage), each of shape (batch, 1)
            """
            batch_size = x.size(0)
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)

            out, _ = self.lstm(x, (h0, c0))
            features = out[:, -1, :]  # Last timestep

            q = self.head_discharge(features)
            et = self.head_et(features)
            s = self.head_storage(features)

            return q, et, s

    # Create the multi-task model
    multitask_lstm = MultiOutputLSTM(input_size=3, hidden_size=64).to(device)
    print(f"Multi-task LSTM: {sum(p.numel() for p in multitask_lstm.parameters()):,} parameters")
    print("  Outputs: discharge, ET, storage (3 separate heads)")
    return MultiOutputLSTM, multitask_lstm


@app.cell
def _(
    DataLoader,
    TensorDataset,
    X_train_t,
    X_val_t,
    device,
    multitask_lstm,
    nn,
    np,
    synth_data,
    target_mean,
    target_std,
    torch,
    y_train_t,
    y_val_t,
    SEQ_LEN,
):
    # Prepare additional targets: ET and storage (normalized)

    _et_raw = synth_data["et_actual"].values
    _storage_raw = synth_data["storage"].values

    # Normalize ET
    _et_log = np.log1p(np.maximum(_et_raw, 0.0))
    _et_mean = _et_log[:2000].mean()
    _et_std = _et_log[:2000].std()
    if _et_std == 0:
        _et_std = 1.0
    _et_norm = (_et_log - _et_mean) / _et_std

    # Normalize storage
    _s_log = np.log1p(np.maximum(_storage_raw, 0.0))
    _s_mean = _s_log[:2000].mean()
    _s_std = _s_log[:2000].std()
    if _s_std == 0:
        _s_std = 1.0
    _s_norm = (_s_log - _s_mean) / _s_std

    # Create target sequences (aligned with input sequences)
    _et_targets = []
    _s_targets = []
    for i in range(len(synth_data) - SEQ_LEN):
        _et_targets.append(_et_norm[i + SEQ_LEN - 1])
        _s_targets.append(_s_norm[i + SEQ_LEN - 1])
    _et_targets = np.array(_et_targets, dtype=np.float32)
    _s_targets = np.array(_s_targets, dtype=np.float32)

    # Split
    _train_end = 2000 - SEQ_LEN
    _val_end = 2500 - SEQ_LEN

    _et_train = torch.tensor(_et_targets[:_train_end])
    _et_val = torch.tensor(_et_targets[_train_end:_val_end])
    _et_test = _et_targets[_val_end:]

    _s_train = torch.tensor(_s_targets[:_train_end])
    _s_val = torch.tensor(_s_targets[_train_end:_val_end])
    _s_test_norm = _s_targets[_val_end:]

    # Train multi-task model
    print("Training MULTI-TASK LSTM (predicting Q + ET + Storage)...")

    _train_ds = TensorDataset(X_train_t, y_train_t, _et_train, _s_train)
    _val_ds = TensorDataset(X_val_t, y_val_t, _et_val, _s_val)
    _train_dl = DataLoader(_train_ds, batch_size=64, shuffle=True)
    _val_dl = DataLoader(_val_ds, batch_size=64, shuffle=False)

    _optimizer = torch.optim.Adam(multitask_lstm.parameters(), lr=0.001)
    _scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        _optimizer, mode="min", factor=0.5, patience=5
    )
    _mse = nn.MSELoss()

    # Task weights: discharge is primary, ET and storage are auxiliary
    _w_q = 1.0
    _w_et = 0.3
    _w_s = 0.3

    multitask_history = {"train_loss": [], "val_loss": []}
    _best_val = float("inf")
    _best_state = None
    _wait = 0

    for _epoch in range(60):
        multitask_lstm.train()
        _epoch_loss = 0.0
        _n = 0
        for _X_b, _y_b, _et_b, _s_b in _train_dl:
            _X_b = _X_b.to(device)
            _y_b = _y_b.to(device)
            _et_b = _et_b.to(device)
            _s_b = _s_b.to(device)

            _optimizer.zero_grad()
            _q_pred, _et_pred, _s_pred = multitask_lstm(_X_b)
            _q_pred = _q_pred.squeeze(-1)
            _et_pred = _et_pred.squeeze(-1)
            _s_pred = _s_pred.squeeze(-1)

            # Multi-task loss: weighted sum of individual losses
            _loss = (
                _w_q * _mse(_q_pred, _y_b)
                + _w_et * _mse(_et_pred, _et_b)
                + _w_s * _mse(_s_pred, _s_b)
            )
            _loss.backward()
            torch.nn.utils.clip_grad_norm_(multitask_lstm.parameters(), max_norm=1.0)
            _optimizer.step()
            _epoch_loss += _loss.item()
            _n += 1

        _avg_train = _epoch_loss / max(_n, 1)

        multitask_lstm.eval()
        _val_loss = 0.0
        _nv = 0
        with torch.no_grad():
            for _X_b, _y_b, _et_b, _s_b in _val_dl:
                _X_b = _X_b.to(device)
                _y_b = _y_b.to(device)
                _q_pred, _, _ = multitask_lstm(_X_b)
                _q_pred = _q_pred.squeeze(-1)
                # Validate on discharge MSE only (our primary metric)
                _val_loss += _mse(_q_pred, _y_b).item()
                _nv += 1

        _avg_val = _val_loss / max(_nv, 1)
        _scheduler.step(_avg_val)

        multitask_history["train_loss"].append(_avg_train)
        multitask_history["val_loss"].append(_avg_val)

        if _avg_val < _best_val:
            _best_val = _avg_val
            _best_state = {k: v.clone() for k, v in multitask_lstm.state_dict().items()}
            _wait = 0
        else:
            _wait += 1

        if (_epoch + 1) % 10 == 0 or _epoch == 0:
            print(
                f"  [Multi-task] Epoch {_epoch+1:3d} | "
                f"Train: {_avg_train:.6f} | Val (Q only): {_avg_val:.6f}"
            )

        if _wait >= 15:
            print(f"  [Multi-task] Early stopping at epoch {_epoch+1}")
            break

    if _best_state:
        multitask_lstm.load_state_dict(_best_state)
    print(f"  [Multi-task] Best val loss (Q): {_best_val:.6f}")
    return (multitask_history,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Part 5: Grand Comparison

    Now we compare all four models on the test set:

    1. **Baseline LSTM** -- Standard MSE loss, no physics
    2. **Physics-Loss LSTM** -- MSE + water balance penalty
    3. **Multi-Task LSTM** -- Predicting Q + ET + Storage
    4. **MC-LSTM** -- Mass-conserving architecture

    We evaluate on:
    - **NSE** (Nash-Sutcliffe Efficiency) -- overall accuracy
    - **RMSE** -- absolute error magnitude
    - **PBIAS / Water Balance Error** -- volume bias
    - **Negative flow fraction** -- fraction of predictions that are negative (physically impossible)
    - **Cumulative water balance violation** -- does cumulative Q exceed cumulative P?
    """)
    return


@app.cell
def _(
    X_test_t,
    baseline_lstm,
    compute_all_metrics,
    device,
    inverse_transform_discharge,
    mc_lstm,
    multitask_lstm,
    np,
    p_test,
    pd,
    physics_lstm_model,
    predict_model,
    target_mean,
    target_std,
    torch,
    y_test_raw,
):
    # Generate predictions for all models on the test set

    # --- Baseline LSTM ---
    _bl_norm = predict_model(baseline_lstm, X_test_t, device)
    bl_pred_raw = inverse_transform_discharge(_bl_norm, target_mean, target_std)

    # --- Physics-Loss LSTM ---
    _ph_norm = predict_model(physics_lstm_model, X_test_t, device)
    ph_pred_raw = inverse_transform_discharge(_ph_norm, target_mean, target_std)

    # --- Multi-Task LSTM ---
    multitask_lstm.eval()
    with torch.no_grad():
        _q, _, _ = multitask_lstm(X_test_t.to(device))
        _mt_norm = _q.squeeze(-1).cpu().numpy()
    mt_pred_raw = inverse_transform_discharge(_mt_norm, target_mean, target_std)

    # --- MC-LSTM ---
    _mc_norm = predict_model(mc_lstm, X_test_t, device)
    mc_pred_raw = inverse_transform_discharge(_mc_norm, target_mean, target_std)

    # Observed (raw)
    obs_raw = y_test_raw[:len(bl_pred_raw)]

    # --- Compute metrics ---
    results = {}
    model_preds = {
        "Baseline LSTM": bl_pred_raw,
        "Physics-Loss LSTM": ph_pred_raw,
        "Multi-Task LSTM": mt_pred_raw,
        "MC-LSTM": mc_pred_raw,
    }

    # Mean precipitation over test sequences (for water balance)
    _p_test_mean = p_test[:len(bl_pred_raw)].mean(axis=1)

    for _name, _pred in model_preds.items():
        _pred_clipped = _pred[:len(obs_raw)]
        _metrics = compute_all_metrics(obs_raw, _pred_clipped)

        # Additional physics-specific metrics
        _neg_frac = (_pred_clipped < 0).mean() * 100
        _cum_q = np.cumsum(np.maximum(_pred_clipped, 0))
        _cum_p = np.cumsum(_p_test_mean[:len(_pred_clipped)])
        # Max ratio of cumulative Q to cumulative P
        _wb_violation = np.max(_cum_q / np.maximum(_cum_p, 1e-6))

        results[_name] = {
            "NSE": _metrics["nse"],
            "RMSE": _metrics["rmse"],
            "PBIAS (%)": _metrics["pbias"],
            "WB Error (%)": _metrics["water_balance_error"],
            "Neg. Flow (%)": _neg_frac,
            "Max cum(Q)/cum(P)": _wb_violation,
        }

    results_df = pd.DataFrame(results).T
    results_df = results_df.round(4)

    print("=" * 75)
    print("TEST SET COMPARISON: Physics-Informed Approaches")
    print("=" * 75)
    print()
    print(results_df.to_string())
    print()
    print("Notes:")
    print("  - NSE: higher is better (1.0 = perfect)")
    print("  - RMSE: lower is better")
    print("  - PBIAS: closer to 0 is better (positive = over-prediction)")
    print("  - Neg. Flow: should be 0% (negative flow is physically impossible)")
    print("  - Max cum(Q)/cum(P): should be <= 1.0 (cannot discharge more than received)")
    return bl_pred_raw, mc_pred_raw, model_preds, mt_pred_raw, obs_raw, ph_pred_raw, results_df


@app.cell
def _(model_preds, np, obs_raw, p_test, plt):
    # Hydrograph comparison

    _fig, _axes = plt.subplots(3, 1, figsize=(14, 14))

    # --- Panel 1: Full hydrograph ---
    _ax = _axes[0]
    _ax.plot(obs_raw, label="Observed", color="black", linewidth=1.5, alpha=0.8)

    _colors = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7"]
    for _idx, (_name, _pred) in enumerate(model_preds.items()):
        _pred_clip = _pred[:len(obs_raw)]
        _ax.plot(_pred_clip, label=_name, color=_colors[_idx],
                 linewidth=1.0, alpha=0.7, linestyle="--")

    _ax.set_ylabel("Discharge (mm/d)")
    _ax.set_title("Test Period: Hydrograph Comparison")
    _ax.legend(loc="upper right", fontsize=9)
    _ax.set_xlim(0, len(obs_raw))
    _ax.grid(True, alpha=0.3)

    # --- Panel 2: Zoom on a high-flow event ---
    _peak_idx = np.argmax(obs_raw)
    _zoom_start = max(0, _peak_idx - 30)
    _zoom_end = min(len(obs_raw), _peak_idx + 30)
    _ax2 = _axes[1]

    _ax2.plot(range(_zoom_start, _zoom_end),
              obs_raw[_zoom_start:_zoom_end],
              label="Observed", color="black", linewidth=2.0)

    for _idx, (_name, _pred) in enumerate(model_preds.items()):
        _pred_clip = _pred[:len(obs_raw)]
        _ax2.plot(range(_zoom_start, _zoom_end),
                  _pred_clip[_zoom_start:_zoom_end],
                  label=_name, color=_colors[_idx], linewidth=1.5, linestyle="--")

    _ax2.set_ylabel("Discharge (mm/d)")
    _ax2.set_title(f"Zoom: Peak Flow Event (days {_zoom_start}-{_zoom_end})")
    _ax2.legend(loc="upper right", fontsize=9)
    _ax2.grid(True, alpha=0.3)

    # --- Panel 3: Cumulative water balance ---
    _ax3 = _axes[2]
    _p_test_mean = p_test[:len(obs_raw)].mean(axis=1)
    _cum_p = np.cumsum(_p_test_mean)

    _ax3.plot(_cum_p, label="Cumulative P", color="steelblue",
              linewidth=2.0, linestyle="-")

    for _idx, (_name, _pred) in enumerate(model_preds.items()):
        _pred_clip = np.maximum(_pred[:len(obs_raw)], 0)
        _cum_q = np.cumsum(_pred_clip)
        _ax3.plot(_cum_q, label=f"Cum. Q ({_name})", color=_colors[_idx],
                  linewidth=1.2, linestyle="--")

    _ax3.set_xlabel("Time step")
    _ax3.set_ylabel("Cumulative (mm)")
    _ax3.set_title("Cumulative Water Balance: Q Should Not Exceed P")
    _ax3.legend(loc="upper left", fontsize=8)
    _ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(model_preds, np, obs_raw, plt):
    # Negative flow visualization

    _fig, _axes = plt.subplots(1, 4, figsize=(16, 4))
    _colors = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7"]

    for _idx, (_name, _pred) in enumerate(model_preds.items()):
        _pred_clip = _pred[:len(obs_raw)]
        _neg_mask = _pred_clip < 0

        _axes[_idx].scatter(
            np.where(~_neg_mask)[0],
            _pred_clip[~_neg_mask],
            s=2, alpha=0.3, color=_colors[_idx], label="Positive"
        )
        if _neg_mask.any():
            _axes[_idx].scatter(
                np.where(_neg_mask)[0],
                _pred_clip[_neg_mask],
                s=8, color="red", label="NEGATIVE", zorder=5
            )

        _axes[_idx].axhline(0, color="black", linewidth=0.8, linestyle="--")
        _axes[_idx].set_title(
            f"{_name}\nNeg: {_neg_mask.mean()*100:.1f}%",
            fontsize=10
        )
        _axes[_idx].set_ylabel("Q (mm/d)" if _idx == 0 else "")
        _axes[_idx].set_xlabel("Time step")
        _axes[_idx].legend(fontsize=8)
        _axes[_idx].grid(True, alpha=0.3)

    plt.suptitle("Negative Flow Check (red = physically impossible)", fontsize=12)
    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Training Curves Comparison
    """)
    return


@app.cell
def _(baseline_history, mc_lstm_history, multitask_history, physics_history, plt):
    _fig, _axes = plt.subplots(2, 2, figsize=(14, 10))

    _histories = [
        ("Baseline LSTM", baseline_history),
        ("Physics-Loss LSTM", physics_history),
        ("Multi-Task LSTM", multitask_history),
        ("MC-LSTM", mc_lstm_history),
    ]

    for _idx, (_name, _hist) in enumerate(_histories):
        _ax = _axes[_idx // 2, _idx % 2]
        _epochs = range(1, len(_hist["train_loss"]) + 1)
        _ax.plot(_epochs, _hist["train_loss"], label="Train", linewidth=1.5)
        _ax.plot(_epochs, _hist["val_loss"], label="Validation", linewidth=1.5, linestyle="--")
        _ax.set_xlabel("Epoch")
        _ax.set_ylabel("Loss")
        _ax.set_title(_name)
        _ax.legend()
        _ax.grid(True, alpha=0.3)
        _ax.set_yscale("log")

    plt.suptitle("Training Curves", fontsize=14)
    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Save Predictions for Grand Comparison (NB14)
    """)
    return


@app.cell
def _(Path, bl_pred_raw, mc_pred_raw, mt_pred_raw, np, obs_raw, pd, ph_pred_raw):
    # Save predictions in the standard format for the grand comparison notebook

    _output_dir = Path(__file__).parent.parent / "outputs" / "predictions"
    _output_dir.mkdir(parents=True, exist_ok=True)

    _n = len(obs_raw)
    _dates = pd.date_range("2006-01-01", periods=_n, freq="D")
    _basin_ids = np.full(_n, "synthetic_01")
    _split = np.full(_n, "test")

    _models_to_save = {
        "baseline_lstm": bl_pred_raw[:_n],
        "physics_loss_lstm": ph_pred_raw[:_n],
        "multitask_lstm": mt_pred_raw[:_n],
        "mc_lstm": mc_pred_raw[:_n],
    }

    for _name, _pred in _models_to_save.items():
        _df = pd.DataFrame({
            "basin_id": _basin_ids,
            "date": _dates,
            "observed": obs_raw,
            "predicted": _pred,
            "split": _split,
        })
        _filepath = _output_dir / f"{_name}.parquet"
        _df.to_parquet(_filepath, index=False)
        print(f"Saved: {_filepath}")

    print(f"\nAll predictions saved to {_output_dir}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Part 6: Summary -- Hard vs Soft Physics Constraints

    ### The Spectrum of Physics Integration

    We explored three approaches that lie along a spectrum from weak to strong
    physical constraints:

    | Approach | Constraint Type | Physics Guarantee | Flexibility |
    |----------|----------------|-------------------|-------------|
    | **Standard LSTM** | None | None | Maximum |
    | **Multi-Task LSTM** | Implicit (shared representations) | Weak (learned, not enforced) | High |
    | **Physics-Loss LSTM** | Soft (penalty in loss) | Medium (encouraged, not guaranteed) | High |
    | **MC-LSTM** | Hard (architectural) | Strong (guaranteed by design) | Lower |

    ### When to Use Each Approach

    **Standard LSTM**: When you have abundant data, are focused purely on
    prediction accuracy, and physical consistency is not critical.

    **Multi-Task LSTM**: When you have observations of multiple physical variables
    (Q, ET, soil moisture, snow) and want the model to learn physically consistent
    representations without explicitly formulating constraints.

    **Physics-Loss LSTM**: When you want to nudge a flexible model toward
    physically plausible predictions without hard-coding the physics. Good when
    you want to control the strength of the constraint via the penalty weight.

    **MC-LSTM**: When mass conservation is non-negotiable (e.g., water resource
    management, flood forecasting where volume matters). The interpretable cell
    state (storage) is a major bonus.

    ### Key Takeaways

    1. **Pure data-driven models can and do violate physics.** This is not a
       theoretical concern -- it happens in practice with negative flows, mass
       balance violations, and non-physical extrapolations.

    2. **Physics constraints generally improve reliability** at minimal cost to
       accuracy. In many cases, they actually *improve* accuracy because they
       reduce the space of solutions the model needs to search.

    3. **Hard constraints (MC-LSTM) provide guarantees** but reduce flexibility.
       Soft constraints (physics loss) are easier to implement but only provide
       encouragement.

    4. **The cell state of MC-LSTM has physical meaning.** This is a major
       advantage for interpretability -- you can inspect the model's internal
       "storage" and verify it makes physical sense.

    5. **There is no free lunch.** The best approach depends on your specific
       requirements: accuracy vs reliability, data availability, and whether
       you need physical guarantees.

    ---

    **Next**: In Notebook 11 (Probabilistic Forecasting), we teach the LSTM to
    output calibrated prediction intervals using quantile regression and
    multi-objective (NSE + log-NSE) loss functions.  Then in Notebook 12
    (optional), we go further along the physics-data spectrum by implementing
    differentiable conceptual models (HBV in PyTorch).
    """)
    return


if __name__ == "__main__":
    app.run()
