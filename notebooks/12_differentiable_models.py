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
    # Notebook 12: Differentiable Conceptual Models (Optional)

    > **This notebook is optional.** If you skip it, the grand comparison (NB14) will
    > work with whichever models you have trained. This notebook is for readers who
    > want to explore the frontier of hybrid modeling, where physics-based structure
    > meets data-driven optimization.

    ## The Big Idea

    You already know how to calibrate HBV: define the model equations, choose an
    objective function (NSE, KGE), and run an optimization algorithm like SCE-UA
    or DREAM to find the best parameter values.

    But what if we implemented HBV's equations in **PyTorch** instead of plain
    NumPy? Then we could:

    1. **Use gradient descent** (backpropagation) instead of SCE-UA for calibration
    2. **Replace specific components** (like the ET equation) with neural networks
    3. **Train everything end-to-end** -- physics structure + learned components

    This is the idea behind **differentiable modeling**: take the physics you trust,
    implement it in an automatic differentiation framework, and let gradients do
    the rest.

    ## Learning Objectives

    After completing this notebook, you will:

    1. Understand how to implement a conceptual model (HBV) as differentiable PyTorch code
    2. See how gradient-based calibration compares to traditional methods (SCE-UA)
    3. Build a hybrid model where a neural network replaces one HBV component
    4. Appreciate the physics-data spectrum and when each approach is appropriate

    ## References

    - Feng, D., et al. (2022). "Differentiable, learnable, regionalized process-based
      models with multiscale parameterization and Physics-Informed machine learning." *WRR.*
    - Tsai, W.-P., et al. (2021). "From calibration to parameter learning: Harnessing
      the scaling effects of big data in geoscientific modeling." *Nature Communications.*
    - Hochreiter, S. & Schmidhuber, J. (1997). "Long Short-Term Memory." *Neural Computation.*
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
    import matplotlib.patches as mpatches
    import seaborn as sns
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    # Project utilities
    from src.training import get_device
    from src.metrics import nse, rmse, pbias, compute_all_metrics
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
        mpatches,
        nn,
        np,
        nse,
        pbias,
        pd,
        plt,
        rmse,
        sns,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Synthetic Catchment Data

    We generate a synthetic catchment following a simplified HBV-like structure.
    This gives us **known ground-truth parameters** so we can verify that our
    differentiable model recovers them.

    The simulation includes:
    - **Snow routine**: Accumulation when T < T_threshold, melt when T > T_threshold
    - **Soil moisture routine**: Recharge depends on soil moisture state
    - **Response routine**: Two reservoirs (upper = fast, lower = slow)
    """)
    return


@app.cell
def _(np, pd):
    def generate_hbv_synthetic(
        n_days: int = 3000,
        seed: int = 42,
    ) -> tuple:
        """
        Generate synthetic catchment data using simplified HBV equations.

        Returns:
            - DataFrame with forcing data and true fluxes/states
            - Dictionary of true parameter values

        The HBV parameters:
            TT: Temperature threshold for snow/rain partitioning (deg C)
            CFMAX: Degree-day melt factor (mm/deg C/day)
            FC: Maximum soil moisture storage (mm)
            BETA: Shape coefficient for recharge
            LP: Limit for potential ET (fraction of FC)
            K0: Recession coefficient for upper reservoir (1/day)
            K1: Recession coefficient for lower reservoir (1/day)
            PERC: Percolation from upper to lower reservoir (mm/day)
        """
        rng = np.random.RandomState(seed)

        # True HBV parameters (what we want to recover)
        true_params = {
            "TT": 0.0,       # Snow/rain threshold (deg C)
            "CFMAX": 3.5,    # Degree-day melt factor (mm/deg C/day)
            "FC": 250.0,     # Max soil moisture (mm)
            "BETA": 2.5,     # Recharge shape coefficient
            "LP": 0.7,       # Limit for potential ET (fraction of FC)
            "K0": 0.15,      # Upper reservoir recession (1/day)
            "K1": 0.01,      # Lower reservoir recession (1/day)
            "PERC": 1.5,     # Percolation rate (mm/day)
        }

        dates = pd.date_range("2000-01-01", periods=n_days, freq="D")
        doy = np.arange(n_days) % 365

        # --- Forcing data ---
        # Temperature: seasonal cycle centered around 8 deg C
        temperature = 8.0 + 14.0 * np.sin(2 * np.pi * (doy - 80) / 365)
        temperature += rng.normal(0, 3.0, n_days)

        # Precipitation: seasonal with random storms
        precip_base = 3.0 + 1.5 * np.cos(2 * np.pi * (doy - 30) / 365)
        storm_mask = rng.random(n_days) < 0.3
        storm_amount = rng.exponential(scale=7.0, size=n_days) * storm_mask
        precipitation = np.maximum(precip_base + storm_amount, 0.0)

        # Potential ET: temperature-driven
        pet = np.maximum(0.0, 0.15 * (temperature + 5.0))

        # --- Run HBV simulation ---
        TT = true_params["TT"]
        CFMAX = true_params["CFMAX"]
        FC = true_params["FC"]
        BETA = true_params["BETA"]
        LP = true_params["LP"]
        K0 = true_params["K0"]
        K1 = true_params["K1"]
        PERC = true_params["PERC"]

        # State variables
        snow = np.zeros(n_days)
        soil_moisture = np.zeros(n_days)
        upper_reservoir = np.zeros(n_days)
        lower_reservoir = np.zeros(n_days)
        discharge = np.zeros(n_days)
        et_actual = np.zeros(n_days)
        snowmelt = np.zeros(n_days)
        recharge = np.zeros(n_days)

        # Initial conditions
        soil_moisture[0] = FC * 0.5
        upper_reservoir[0] = 10.0
        lower_reservoir[0] = 30.0

        for t in range(1, n_days):
            # --- Snow routine ---
            if temperature[t] < TT:
                # Snowfall: all precipitation becomes snow
                snow[t] = snow[t - 1] + precipitation[t]
                rain = 0.0
            else:
                # Rainfall + potential snowmelt
                rain = precipitation[t]
                melt = min(CFMAX * (temperature[t] - TT), snow[t - 1])
                snow[t] = snow[t - 1] - melt
                snowmelt[t] = melt
                rain += melt

            # --- Soil moisture routine ---
            # Recharge fraction depends on soil moisture state (power law)
            sm_frac = soil_moisture[t - 1] / FC
            sm_frac = min(max(sm_frac, 0.0), 1.0)
            recharge_frac = sm_frac ** BETA
            recharge[t] = rain * recharge_frac

            # Actual ET (limited by available soil moisture and LP threshold)
            if soil_moisture[t - 1] < LP * FC:
                et_frac = soil_moisture[t - 1] / (LP * FC) if LP * FC > 0 else 0.0
            else:
                et_frac = 1.0
            et_actual[t] = pet[t] * min(et_frac, 1.0)
            et_actual[t] = min(et_actual[t], soil_moisture[t - 1] + rain - recharge[t])
            et_actual[t] = max(et_actual[t], 0.0)

            # Update soil moisture
            soil_moisture[t] = soil_moisture[t - 1] + rain - recharge[t] - et_actual[t]
            soil_moisture[t] = max(min(soil_moisture[t], FC), 0.0)

            # --- Response routine (two parallel reservoirs) ---
            # Percolation from upper to lower
            perc_actual = min(PERC, upper_reservoir[t - 1])

            # Upper reservoir: quick response
            upper_reservoir[t] = upper_reservoir[t - 1] + recharge[t] - perc_actual
            q_upper = K0 * upper_reservoir[t]
            upper_reservoir[t] -= q_upper
            upper_reservoir[t] = max(upper_reservoir[t], 0.0)

            # Lower reservoir: slow response (baseflow)
            lower_reservoir[t] = lower_reservoir[t - 1] + perc_actual
            q_lower = K1 * lower_reservoir[t]
            lower_reservoir[t] -= q_lower
            lower_reservoir[t] = max(lower_reservoir[t], 0.0)

            # Total discharge
            discharge[t] = q_upper + q_lower
            discharge[t] = max(discharge[t], 0.0)

        df = pd.DataFrame({
            "date": dates,
            "precipitation": precipitation,
            "temperature": temperature,
            "pet": pet,
            "discharge": discharge,
            "et_actual": et_actual,
            "snow": snow,
            "snowmelt": snowmelt,
            "soil_moisture": soil_moisture,
            "recharge": recharge,
            "upper_reservoir": upper_reservoir,
            "lower_reservoir": lower_reservoir,
        })
        df = df.set_index("date")
        return df, true_params

    # Generate data
    hbv_data, true_params = generate_hbv_synthetic(n_days=3000, seed=42)

    print("Synthetic HBV catchment generated with KNOWN parameters:")
    print()
    for _k, _v in true_params.items():
        print(f"  {_k:>6s} = {_v:.2f}")
    print(f"\nData shape: {hbv_data.shape}")
    print(f"Date range: {hbv_data.index[0].date()} to {hbv_data.index[-1].date()}")
    return generate_hbv_synthetic, hbv_data, true_params


@app.cell
def _(hbv_data, plt):
    # Visualize the synthetic HBV data

    _fig, _axes = plt.subplots(5, 1, figsize=(14, 16), sharex=True)

    # Precipitation + Temperature
    _ax1 = _axes[0]
    _ax1.bar(hbv_data.index, hbv_data["precipitation"], color="steelblue",
             alpha=0.7, width=1.0, label="Precipitation")
    _ax1.invert_yaxis()
    _ax1.set_ylabel("Precip (mm/d)")
    _ax_t = _ax1.twinx()
    _ax_t.plot(hbv_data.index, hbv_data["temperature"], color="red",
               linewidth=0.5, alpha=0.6, label="Temperature")
    _ax_t.axhline(0, color="red", linestyle=":", alpha=0.3)
    _ax_t.set_ylabel("Temp (C)", color="red")
    _ax1.set_title("Synthetic HBV Catchment: Forcing Data & Model States")

    # Snow
    _axes[1].fill_between(hbv_data.index, 0, hbv_data["snow"],
                          color="lightblue", alpha=0.7)
    _axes[1].set_ylabel("Snow (mm)")

    # Soil moisture
    _axes[2].fill_between(hbv_data.index, 0, hbv_data["soil_moisture"],
                          color="saddlebrown", alpha=0.5)
    _axes[2].set_ylabel("Soil Moisture (mm)")

    # Reservoirs
    _axes[3].fill_between(hbv_data.index, 0, hbv_data["upper_reservoir"],
                          color="royalblue", alpha=0.5, label="Upper")
    _axes[3].fill_between(hbv_data.index, 0, hbv_data["lower_reservoir"],
                          color="navy", alpha=0.3, label="Lower")
    _axes[3].set_ylabel("Reservoirs (mm)")
    _axes[3].legend()

    # Discharge
    _axes[4].plot(hbv_data.index, hbv_data["discharge"], color="royalblue",
                  linewidth=0.8)
    _axes[4].fill_between(hbv_data.index, 0, hbv_data["discharge"],
                          alpha=0.3, color="royalblue")
    _axes[4].set_ylabel("Q (mm/d)")
    _axes[4].set_xlabel("Date")

    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Part 1: Differentiable HBV in PyTorch

    Now we implement the same HBV equations -- but in PyTorch. This has two
    critical advantages over a NumPy implementation:

    1. **Automatic differentiation**: PyTorch tracks gradients through every
       operation. We can compute $\partial \text{Loss} / \partial \theta$ for all
       parameters $\theta$ without writing derivative code by hand.

    2. **GPU acceleration**: The forward pass runs on GPU if available (though for
       a single catchment this matters less than for regional models).

    ### Parameter Constraints

    HBV parameters have physical bounds (e.g., FC > 0, 0 < K0 < 1). We enforce
    these using **sigmoid transformations**:

    $$\theta = \theta_{min} + (\theta_{max} - \theta_{min}) \cdot \sigma(z)$$

    where $z$ is the unconstrained parameter that the optimizer actually updates,
    and $\sigma$ is the sigmoid function. This maps any real-valued $z$ to the
    valid range $[\theta_{min}, \theta_{max}]$.
    """)
    return


@app.cell
def _(nn, torch):
    class DifferentiableHBV(nn.Module):
        """
        Differentiable implementation of the HBV conceptual model in PyTorch.

        All operations use PyTorch tensors so that gradients flow through
        the entire simulation. Parameters are stored as unconstrained
        values and mapped to their physical ranges via sigmoid.

        This allows us to calibrate HBV using gradient descent (backpropagation)
        instead of traditional methods like SCE-UA.
        """

        # Physical bounds for each parameter
        PARAM_BOUNDS = {
            "TT":    (-3.0,  3.0),    # Snow threshold (deg C)
            "CFMAX": (0.5,   8.0),    # Melt factor (mm/degC/day)
            "FC":    (50.0,  500.0),   # Max soil moisture (mm)
            "BETA":  (1.0,   5.0),    # Recharge shape
            "LP":    (0.3,   1.0),    # PET limit fraction
            "K0":    (0.01,  0.5),    # Upper recession (1/day)
            "K1":    (0.001, 0.1),    # Lower recession (1/day)
            "PERC":  (0.0,   5.0),    # Percolation (mm/day)
        }

        def __init__(self):
            super().__init__()
            # Initialize unconstrained parameters (z-values)
            # Starting near zero puts parameters near the middle of their range
            self.z_TT = nn.Parameter(torch.tensor(0.0))
            self.z_CFMAX = nn.Parameter(torch.tensor(0.0))
            self.z_FC = nn.Parameter(torch.tensor(0.0))
            self.z_BETA = nn.Parameter(torch.tensor(0.0))
            self.z_LP = nn.Parameter(torch.tensor(0.0))
            self.z_K0 = nn.Parameter(torch.tensor(0.0))
            self.z_K1 = nn.Parameter(torch.tensor(0.0))
            self.z_PERC = nn.Parameter(torch.tensor(0.0))

        def _constrain(self, z: torch.Tensor, low: float, high: float) -> torch.Tensor:
            """Map unconstrained z to [low, high] via sigmoid."""
            return low + (high - low) * torch.sigmoid(z)

        def get_params(self) -> dict:
            """Return current parameter values in physical (constrained) space."""
            return {
                "TT": self._constrain(self.z_TT, *self.PARAM_BOUNDS["TT"]).item(),
                "CFMAX": self._constrain(self.z_CFMAX, *self.PARAM_BOUNDS["CFMAX"]).item(),
                "FC": self._constrain(self.z_FC, *self.PARAM_BOUNDS["FC"]).item(),
                "BETA": self._constrain(self.z_BETA, *self.PARAM_BOUNDS["BETA"]).item(),
                "LP": self._constrain(self.z_LP, *self.PARAM_BOUNDS["LP"]).item(),
                "K0": self._constrain(self.z_K0, *self.PARAM_BOUNDS["K0"]).item(),
                "K1": self._constrain(self.z_K1, *self.PARAM_BOUNDS["K1"]).item(),
                "PERC": self._constrain(self.z_PERC, *self.PARAM_BOUNDS["PERC"]).item(),
            }

        def forward(
            self,
            precipitation: torch.Tensor,
            temperature: torch.Tensor,
            pet: torch.Tensor,
        ) -> tuple:
            """
            Run the full HBV simulation.

            Args:
                precipitation: (n_days,) tensor
                temperature: (n_days,) tensor
                pet: (n_days,) tensor

            Returns:
                discharge: (n_days,) tensor of predicted discharge
                states: dict of internal state time series
            """
            n_days = precipitation.shape[0]

            # Get constrained parameters
            TT = self._constrain(self.z_TT, *self.PARAM_BOUNDS["TT"])
            CFMAX = self._constrain(self.z_CFMAX, *self.PARAM_BOUNDS["CFMAX"])
            FC = self._constrain(self.z_FC, *self.PARAM_BOUNDS["FC"])
            BETA = self._constrain(self.z_BETA, *self.PARAM_BOUNDS["BETA"])
            LP = self._constrain(self.z_LP, *self.PARAM_BOUNDS["LP"])
            K0 = self._constrain(self.z_K0, *self.PARAM_BOUNDS["K0"])
            K1 = self._constrain(self.z_K1, *self.PARAM_BOUNDS["K1"])
            PERC = self._constrain(self.z_PERC, *self.PARAM_BOUNDS["PERC"])

            # Initialize states
            snow = torch.zeros(n_days, device=precipitation.device)
            soil_moisture = torch.zeros(n_days, device=precipitation.device)
            upper_res = torch.zeros(n_days, device=precipitation.device)
            lower_res = torch.zeros(n_days, device=precipitation.device)
            discharge = torch.zeros(n_days, device=precipitation.device)
            et_actual = torch.zeros(n_days, device=precipitation.device)

            # Initial conditions
            soil_moisture[0] = FC * 0.5
            upper_res[0] = torch.tensor(10.0, device=precipitation.device)
            lower_res[0] = torch.tensor(30.0, device=precipitation.device)

            for t in range(1, n_days):
                # --- Snow routine ---
                # Use smooth approximation of threshold instead of hard if/else.
                # A hard conditional (if T < TT) breaks gradient flow.
                # We use a sigmoid to smoothly transition between snow and rain.
                # steepness controls how sharp the transition is.
                steepness = 5.0
                snow_frac = torch.sigmoid(-steepness * (temperature[t] - TT))
                rain_frac = 1.0 - snow_frac

                # Snowfall
                snowfall = snow_frac * precipitation[t]
                rain = rain_frac * precipitation[t]

                # Snowmelt (only when T > TT, smooth approximation)
                melt_potential = CFMAX * torch.relu(temperature[t] - TT)
                melt = torch.min(melt_potential, snow[t - 1] + snowfall)

                snow_t = snow[t - 1] + snowfall - melt
                rain_plus_melt = rain + melt

                # --- Soil moisture routine ---
                sm_frac = torch.clamp(soil_moisture[t - 1] / FC, 0.0, 1.0)
                recharge_frac = sm_frac ** BETA
                recharge = rain_plus_melt * recharge_frac

                # Actual ET
                lp_threshold = LP * FC
                et_frac = torch.where(
                    soil_moisture[t - 1] < lp_threshold,
                    soil_moisture[t - 1] / torch.clamp(lp_threshold, min=1e-6),
                    torch.ones_like(soil_moisture[t - 1]),
                )
                et_frac = torch.clamp(et_frac, 0.0, 1.0)
                et_t = pet[t] * et_frac
                # Cannot evaporate more than available
                available = soil_moisture[t - 1] + rain_plus_melt - recharge
                et_t = torch.min(et_t, torch.relu(available))

                sm_t = soil_moisture[t - 1] + rain_plus_melt - recharge - et_t
                sm_t = torch.min(torch.relu(sm_t), FC)

                # --- Response routine ---
                perc_actual = torch.min(PERC, upper_res[t - 1])

                # Upper reservoir (fast response)
                upper_t = upper_res[t - 1] + recharge - perc_actual
                q_upper = K0 * torch.relu(upper_t)
                upper_t = torch.relu(upper_t - q_upper)

                # Lower reservoir (slow response / baseflow)
                lower_t = lower_res[t - 1] + perc_actual
                q_lower = K1 * torch.relu(lower_t)
                lower_t = torch.relu(lower_t - q_lower)

                # Total discharge
                q_t = q_upper + q_lower

                # Store states (using in-place operations carefully)
                snow = snow.clone()
                snow[t] = snow_t
                soil_moisture = soil_moisture.clone()
                soil_moisture[t] = sm_t
                upper_res = upper_res.clone()
                upper_res[t] = upper_t
                lower_res = lower_res.clone()
                lower_res[t] = lower_t
                discharge = discharge.clone()
                discharge[t] = q_t
                et_actual = et_actual.clone()
                et_actual[t] = et_t

            states = {
                "snow": snow,
                "soil_moisture": soil_moisture,
                "upper_reservoir": upper_res,
                "lower_reservoir": lower_res,
                "et_actual": et_actual,
            }
            return discharge, states

    # Instantiate the model
    diff_hbv = DifferentiableHBV()
    n_params = sum(p.numel() for p in diff_hbv.parameters())

    print(f"Differentiable HBV model: {n_params} learnable parameters")
    print(f"\nInitial parameter values (before calibration):")
    for _k, _v in diff_hbv.get_params().items():
        print(f"  {_k:>6s} = {_v:.3f}")
    return DifferentiableHBV, diff_hbv


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Calibrating Differentiable HBV with Gradient Descent

    Traditional HBV calibration uses derivative-free methods like SCE-UA that
    evaluate the model many times with different parameter combinations. Gradient
    descent is fundamentally different: it computes the gradient of the loss with
    respect to every parameter in a single backward pass, then takes a step in
    the steepest descent direction.

    For 8 parameters this matters less, but for regional models with thousands of
    catchment-specific parameters, gradient-based calibration is vastly more efficient.

    We use **NSE-based loss**: $\mathcal{L} = 1 - \text{NSE}$ (since NSE is
    differentiable and we want to maximize it, which is equivalent to minimizing
    $1 - \text{NSE}$).
    """)
    return


@app.cell
def _(device, diff_hbv, hbv_data, np, plt, torch, true_params):
    # Prepare forcing data as tensors
    _precip = torch.tensor(hbv_data["precipitation"].values, dtype=torch.float32, device=device)
    _temp = torch.tensor(hbv_data["temperature"].values, dtype=torch.float32, device=device)
    _pet = torch.tensor(hbv_data["pet"].values, dtype=torch.float32, device=device)
    _q_obs = torch.tensor(hbv_data["discharge"].values, dtype=torch.float32, device=device)

    # Training on first 2000 days, validate on the rest
    _train_n = 2000
    # Skip the first 365 days for warm-up
    _warmup = 365

    def nse_loss(pred, obs, warmup=365):
        """Differentiable NSE loss (1 - NSE)."""
        p = pred[warmup:]
        o = obs[warmup:]
        ss_res = torch.sum((o - p) ** 2)
        ss_tot = torch.sum((o - o.mean()) ** 2)
        return ss_res / torch.clamp(ss_tot, min=1e-6)

    # Move model to device
    diff_hbv.to(device)

    # Optimizer -- Adam works well for differentiable models
    _optimizer = torch.optim.Adam(diff_hbv.parameters(), lr=0.05)
    _scheduler = torch.optim.lr_scheduler.StepLR(_optimizer, step_size=100, gamma=0.5)

    # Training loop
    _n_epochs = 300
    _loss_history = []
    _param_history = {_k: [] for _k in true_params.keys()}

    print("Calibrating Differentiable HBV via gradient descent...")
    print(f"  Training on days {_warmup} to {_train_n}")
    print(f"  Epochs: {_n_epochs}")
    print()

    for _epoch in range(_n_epochs):
        diff_hbv.train()
        _optimizer.zero_grad()

        # Forward pass: run the full HBV simulation
        _q_pred, _states = diff_hbv(
            _precip[:_train_n],
            _temp[:_train_n],
            _pet[:_train_n],
        )

        # Compute loss (1 - NSE on the training period, after warm-up)
        _loss = nse_loss(_q_pred, _q_obs[:_train_n], warmup=_warmup)

        # Backward pass: compute gradients of loss w.r.t. all parameters
        _loss.backward()

        # Clip gradients for stability
        torch.nn.utils.clip_grad_norm_(diff_hbv.parameters(), max_norm=1.0)

        # Update parameters
        _optimizer.step()
        _scheduler.step()

        _loss_history.append(_loss.item())

        # Track parameter evolution
        _current_params = diff_hbv.get_params()
        for _k in true_params.keys():
            _param_history[_k].append(_current_params[_k])

        if (_epoch + 1) % 50 == 0 or _epoch == 0:
            _nse_val = 1.0 - _loss.item()
            print(
                f"  Epoch {_epoch + 1:3d}/{_n_epochs} | "
                f"Loss: {_loss.item():.6f} | NSE: {_nse_val:.4f}"
            )

    print(f"\nCalibration complete.")
    print(f"Final NSE (training): {1.0 - _loss_history[-1]:.4f}")

    # --- Visualize parameter convergence ---
    _fig, _axes = plt.subplots(2, 4, figsize=(16, 8))
    _axes = _axes.ravel()

    for idx, (name, history) in enumerate(_param_history.items()):
        _ax = _axes[idx]
        _ax.plot(history, linewidth=1.5, color="steelblue")
        _ax.axhline(true_params[name], color="red", linestyle="--",
                     linewidth=1.5, label=f"True: {true_params[name]:.2f}")
        _ax.set_title(name, fontsize=11)
        _ax.set_xlabel("Epoch")
        _ax.legend(fontsize=8)
        _ax.grid(True, alpha=0.3)

    plt.suptitle("Parameter Convergence: Gradient Descent vs True Values", fontsize=14)
    plt.tight_layout()
    plt.show()

    # Print parameter comparison
    print("\nParameter comparison (True vs Calibrated):")
    print(f"  {'Param':>6s} | {'True':>8s} | {'Calibrated':>10s} | {'Error':>8s}")
    print(f"  {'-' * 42}")
    _final_params = diff_hbv.get_params()
    for _k in true_params.keys():
        _err = abs(_final_params[_k] - true_params[_k])
        print(f"  {_k:>6s} | {true_params[_k]:8.3f} | {_final_params[_k]:10.3f} | {_err:8.3f}")
    return nse_loss,


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Evaluating the Differentiable HBV on the Test Period
    """)
    return


@app.cell
def _(compute_all_metrics, device, diff_hbv, hbv_data, np, plt, torch):
    # Run the calibrated model on the FULL time series
    diff_hbv.eval()
    with torch.no_grad():
        _q_pred_full, _states_full = diff_hbv(
            torch.tensor(hbv_data["precipitation"].values, dtype=torch.float32, device=device),
            torch.tensor(hbv_data["temperature"].values, dtype=torch.float32, device=device),
            torch.tensor(hbv_data["pet"].values, dtype=torch.float32, device=device),
        )
        _q_pred_np = _q_pred_full.cpu().numpy()

    _q_obs_np = hbv_data["discharge"].values
    _train_n = 2000

    # Compute metrics on test period
    _test_obs = _q_obs_np[_train_n:]
    _test_pred = _q_pred_np[_train_n:]
    _test_metrics = compute_all_metrics(_test_obs, _test_pred)

    print("Differentiable HBV -- Test Period Metrics:")
    print(f"  NSE:   {_test_metrics['nse']:.4f}")
    print(f"  RMSE:  {_test_metrics['rmse']:.4f}")
    print(f"  PBIAS: {_test_metrics['pbias']:.2f}%")
    print(f"  KGE:   {_test_metrics['kge']:.4f}")

    # Hydrograph comparison
    _fig, _axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    _dates = hbv_data.index

    # Training period
    _axes[0].plot(_dates[:_train_n], _q_obs_np[:_train_n],
                  label="Observed", color="black", linewidth=1.0)
    _axes[0].plot(_dates[:_train_n], _q_pred_np[:_train_n],
                  label="Diff. HBV", color="steelblue", linewidth=0.8,
                  linestyle="--", alpha=0.8)
    _axes[0].set_ylabel("Q (mm/d)")
    _axes[0].set_title("Training Period")
    _axes[0].legend()
    _axes[0].grid(True, alpha=0.3)

    # Test period
    _nse_test = _test_metrics["nse"]
    _axes[1].plot(_dates[_train_n:], _test_obs,
                  label="Observed", color="black", linewidth=1.0)
    _axes[1].plot(_dates[_train_n:], _test_pred,
                  label=f"Diff. HBV (NSE={_nse_test:.3f})", color="steelblue",
                  linewidth=0.8, linestyle="--", alpha=0.8)
    _axes[1].set_ylabel("Q (mm/d)")
    _axes[1].set_xlabel("Date")
    _axes[1].set_title("Test Period (unseen data)")
    _axes[1].legend()
    _axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Store for later comparison
    diff_hbv_test_pred = _test_pred
    diff_hbv_test_obs = _test_obs
    diff_hbv_test_metrics = _test_metrics
    return diff_hbv_test_metrics, diff_hbv_test_obs, diff_hbv_test_pred


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Part 2: NN-Augmented HBV (Hybrid Model)

    The differentiable HBV above uses the same equations as the original model --
    we just calibrated it differently (gradient descent instead of SCE-UA). But
    now that we are in a differentiable framework, we can do something much more
    interesting: **replace specific model components with neural networks**.

    ### Why Replace a Component?

    Consider the ET calculation in HBV. The standard formulation uses a simple
    piecewise-linear relationship between soil moisture and ET efficiency:

    $$ET_{actual} = \begin{cases} PET \cdot \frac{SM}{LP \cdot FC} & \text{if } SM < LP \cdot FC \\ PET & \text{otherwise} \end{cases}$$

    This is a crude approximation. Real ET depends on many factors: vegetation
    type, root depth, atmospheric demand, stomatal conductance, etc. A neural
    network could learn a more accurate ET function from data.

    ### The Hybrid Architecture

    We keep the HBV structure (snow, soil moisture, reservoirs) but replace the
    ET calculation with a small neural network:

    ```
    Inputs: [temperature, PET, soil_moisture/FC]
           |
           v
    +-----------------+
    | ET Neural Net   |  <-- Learns ET from features
    | (2-layer MLP)   |
    +-----------------+
           |
           v
       ET_actual
           |
           v (feeds back into HBV)
    [Snow] -> [Soil Moisture] -> [Reservoirs] -> Discharge
    ```

    The key insight: **the neural network is trained end-to-end** with the rest
    of HBV. The loss is on discharge (which we observe), but gradients flow
    backward through the reservoir equations, through the soil moisture update,
    and into the ET network. The network learns to produce ET values that make the
    *overall discharge prediction* accurate.
    """)
    return


@app.cell
def _(nn, torch):
    class HybridHBV(nn.Module):
        """
        Hybrid HBV model with a neural-network-based ET component.

        The snow routine and response routine use standard HBV equations,
        but the ET calculation is replaced by a small MLP that takes
        temperature, PET, and relative soil moisture as inputs.

        This allows the model to learn a more complex ET function while
        maintaining the physical structure of HBV for water routing.
        """

        PARAM_BOUNDS = {
            "TT":    (-3.0,  3.0),
            "CFMAX": (0.5,   8.0),
            "FC":    (50.0,  500.0),
            "BETA":  (1.0,   5.0),
            "K0":    (0.01,  0.5),
            "K1":    (0.001, 0.1),
            "PERC":  (0.0,   5.0),
        }

        def __init__(self, et_hidden_size: int = 16):
            """
            Args:
                et_hidden_size: Hidden layer size for the ET neural network.
            """
            super().__init__()

            # HBV parameters (same as DifferentiableHBV, minus LP which is
            # absorbed into the neural network)
            self.z_TT = nn.Parameter(torch.tensor(0.0))
            self.z_CFMAX = nn.Parameter(torch.tensor(0.0))
            self.z_FC = nn.Parameter(torch.tensor(0.0))
            self.z_BETA = nn.Parameter(torch.tensor(0.0))
            self.z_K0 = nn.Parameter(torch.tensor(0.0))
            self.z_K1 = nn.Parameter(torch.tensor(0.0))
            self.z_PERC = nn.Parameter(torch.tensor(0.0))

            # ET neural network: learns ET as a function of
            # [temperature, PET, relative soil moisture]
            # Output: ET efficiency factor in [0, 1] (via sigmoid)
            self.et_net = nn.Sequential(
                nn.Linear(3, et_hidden_size),
                nn.ReLU(),
                nn.Linear(et_hidden_size, et_hidden_size),
                nn.ReLU(),
                nn.Linear(et_hidden_size, 1),
                nn.Sigmoid(),  # Output in [0, 1]: fraction of PET realized
            )

        def _constrain(self, z, low, high):
            return low + (high - low) * torch.sigmoid(z)

        def get_params(self):
            return {
                "TT": self._constrain(self.z_TT, *self.PARAM_BOUNDS["TT"]).item(),
                "CFMAX": self._constrain(self.z_CFMAX, *self.PARAM_BOUNDS["CFMAX"]).item(),
                "FC": self._constrain(self.z_FC, *self.PARAM_BOUNDS["FC"]).item(),
                "BETA": self._constrain(self.z_BETA, *self.PARAM_BOUNDS["BETA"]).item(),
                "K0": self._constrain(self.z_K0, *self.PARAM_BOUNDS["K0"]).item(),
                "K1": self._constrain(self.z_K1, *self.PARAM_BOUNDS["K1"]).item(),
                "PERC": self._constrain(self.z_PERC, *self.PARAM_BOUNDS["PERC"]).item(),
            }

        def forward(self, precipitation, temperature, pet):
            """
            Run the hybrid HBV simulation.

            Args:
                precipitation: (n_days,) tensor
                temperature: (n_days,) tensor
                pet: (n_days,) tensor

            Returns:
                discharge: (n_days,) tensor
                states: dict including learned ET values
            """
            n_days = precipitation.shape[0]
            dev = precipitation.device

            TT = self._constrain(self.z_TT, *self.PARAM_BOUNDS["TT"])
            CFMAX = self._constrain(self.z_CFMAX, *self.PARAM_BOUNDS["CFMAX"])
            FC = self._constrain(self.z_FC, *self.PARAM_BOUNDS["FC"])
            BETA = self._constrain(self.z_BETA, *self.PARAM_BOUNDS["BETA"])
            K0 = self._constrain(self.z_K0, *self.PARAM_BOUNDS["K0"])
            K1 = self._constrain(self.z_K1, *self.PARAM_BOUNDS["K1"])
            PERC = self._constrain(self.z_PERC, *self.PARAM_BOUNDS["PERC"])

            # Initialize
            snow = torch.zeros(n_days, device=dev)
            soil_moisture = torch.zeros(n_days, device=dev)
            upper_res = torch.zeros(n_days, device=dev)
            lower_res = torch.zeros(n_days, device=dev)
            discharge = torch.zeros(n_days, device=dev)
            et_actual = torch.zeros(n_days, device=dev)

            soil_moisture[0] = FC * 0.5
            upper_res[0] = torch.tensor(10.0, device=dev)
            lower_res[0] = torch.tensor(30.0, device=dev)

            for t in range(1, n_days):
                # --- Snow routine (same as standard HBV) ---
                steepness = 5.0
                snow_frac = torch.sigmoid(-steepness * (temperature[t] - TT))
                rain_frac = 1.0 - snow_frac

                snowfall = snow_frac * precipitation[t]
                rain = rain_frac * precipitation[t]

                melt_potential = CFMAX * torch.relu(temperature[t] - TT)
                melt = torch.min(melt_potential, snow[t - 1] + snowfall)

                snow_t = snow[t - 1] + snowfall - melt
                rain_plus_melt = rain + melt

                # --- Soil moisture routine ---
                sm_frac = torch.clamp(soil_moisture[t - 1] / FC, 0.0, 1.0)
                recharge_frac = sm_frac ** BETA
                recharge = rain_plus_melt * recharge_frac

                # --- NEURAL NETWORK ET ---
                # Instead of the simple LP-based formula, we use a learned function.
                # Input: [temperature, PET, relative soil moisture]
                _et_input = torch.stack([
                    temperature[t],
                    pet[t],
                    sm_frac,
                ]).unsqueeze(0)  # Shape: (1, 3)

                # The network outputs an ET efficiency in [0, 1]
                _et_frac = self.et_net(_et_input).squeeze()

                # Actual ET = efficiency * PET, limited by available water
                et_t = _et_frac * pet[t]
                available = soil_moisture[t - 1] + rain_plus_melt - recharge
                et_t = torch.min(et_t, torch.relu(available))

                sm_t = soil_moisture[t - 1] + rain_plus_melt - recharge - et_t
                sm_t = torch.min(torch.relu(sm_t), FC)

                # --- Response routine (same as standard HBV) ---
                perc_actual = torch.min(PERC, upper_res[t - 1])

                upper_t = upper_res[t - 1] + recharge - perc_actual
                q_upper = K0 * torch.relu(upper_t)
                upper_t = torch.relu(upper_t - q_upper)

                lower_t = lower_res[t - 1] + perc_actual
                q_lower = K1 * torch.relu(lower_t)
                lower_t = torch.relu(lower_t - q_lower)

                q_t = q_upper + q_lower

                # Store
                snow = snow.clone()
                snow[t] = snow_t
                soil_moisture = soil_moisture.clone()
                soil_moisture[t] = sm_t
                upper_res = upper_res.clone()
                upper_res[t] = upper_t
                lower_res = lower_res.clone()
                lower_res[t] = lower_t
                discharge = discharge.clone()
                discharge[t] = q_t
                et_actual = et_actual.clone()
                et_actual[t] = et_t

            states = {
                "snow": snow,
                "soil_moisture": soil_moisture,
                "upper_reservoir": upper_res,
                "lower_reservoir": lower_res,
                "et_actual": et_actual,
            }
            return discharge, states

    hybrid_hbv = HybridHBV(et_hidden_size=16)
    _n_params_hbv = sum(1 for _ in [hybrid_hbv.z_TT, hybrid_hbv.z_CFMAX, hybrid_hbv.z_FC,
                                     hybrid_hbv.z_BETA, hybrid_hbv.z_K0, hybrid_hbv.z_K1,
                                     hybrid_hbv.z_PERC])
    _n_params_nn = sum(p.numel() for p in hybrid_hbv.et_net.parameters())
    _n_total = sum(p.numel() for p in hybrid_hbv.parameters())

    print(f"Hybrid HBV model:")
    print(f"  HBV parameters:     {_n_params_hbv}")
    print(f"  ET network params:  {_n_params_nn}")
    print(f"  Total parameters:   {_n_total}")
    print(f"\nThe ET network replaces the LP-based ET formula with a learned function.")
    return HybridHBV, hybrid_hbv


@app.cell
def _(device, hbv_data, hybrid_hbv, nse_loss, np, plt, torch, true_params):
    # Calibrate the Hybrid HBV

    _precip = torch.tensor(hbv_data["precipitation"].values, dtype=torch.float32, device=device)
    _temp = torch.tensor(hbv_data["temperature"].values, dtype=torch.float32, device=device)
    _pet = torch.tensor(hbv_data["pet"].values, dtype=torch.float32, device=device)
    _q_obs = torch.tensor(hbv_data["discharge"].values, dtype=torch.float32, device=device)

    _train_n = 2000
    _warmup = 365

    hybrid_hbv.to(device)
    _optimizer = torch.optim.Adam(hybrid_hbv.parameters(), lr=0.02)
    _scheduler = torch.optim.lr_scheduler.StepLR(_optimizer, step_size=100, gamma=0.5)

    _n_epochs = 300
    _loss_history = []

    print("Calibrating Hybrid HBV (HBV structure + neural ET)...")
    print(f"  Training on days {_warmup} to {_train_n}")
    print(f"  Epochs: {_n_epochs}")
    print()

    for _epoch in range(_n_epochs):
        hybrid_hbv.train()
        _optimizer.zero_grad()

        _q_pred, _states = hybrid_hbv(
            _precip[:_train_n],
            _temp[:_train_n],
            _pet[:_train_n],
        )

        _loss = nse_loss(_q_pred, _q_obs[:_train_n], warmup=_warmup)
        _loss.backward()
        torch.nn.utils.clip_grad_norm_(hybrid_hbv.parameters(), max_norm=1.0)
        _optimizer.step()
        _scheduler.step()

        _loss_history.append(_loss.item())

        if (_epoch + 1) % 50 == 0 or _epoch == 0:
            print(
                f"  Epoch {_epoch + 1:3d}/{_n_epochs} | "
                f"Loss: {_loss.item():.6f} | NSE: {1.0 - _loss.item():.4f}"
            )

    print(f"\nCalibration complete.")
    print(f"Final NSE (training): {1.0 - _loss_history[-1]:.4f}")

    # --- Plot loss curve ---
    _fig, _ax = plt.subplots(figsize=(10, 4))
    _ax.plot(_loss_history, linewidth=1.5, color="steelblue")
    _ax.set_xlabel("Epoch")
    _ax.set_ylabel("Loss (1 - NSE)")
    _ax.set_title("Hybrid HBV Calibration Progress")
    _ax.grid(True, alpha=0.3)
    _ax.set_yscale("log")
    plt.tight_layout()
    plt.show()

    # Print calibrated HBV parameters
    print("\nCalibrated HBV parameters (Hybrid model):")
    _h_params = hybrid_hbv.get_params()
    for _k in true_params.keys():
        if _k in _h_params:
            print(f"  {_k:>6s} = {_h_params[_k]:.3f}  (true: {true_params[_k]:.3f})")
        elif _k == "LP":
            print(f"  {_k:>6s} = [absorbed into ET neural network]")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Does the Neural Network Learn Reasonable ET?

    Even though the ET network was never directly trained on ET observations
    (it was trained end-to-end through discharge), we can check whether it
    learned a physically reasonable ET function.
    """)
    return


@app.cell
def _(device, hbv_data, hybrid_hbv, np, plt, torch):
    # Evaluate the learned ET function

    hybrid_hbv.eval()
    with torch.no_grad():
        _q_pred, _states = hybrid_hbv(
            torch.tensor(hbv_data["precipitation"].values, dtype=torch.float32, device=device),
            torch.tensor(hbv_data["temperature"].values, dtype=torch.float32, device=device),
            torch.tensor(hbv_data["pet"].values, dtype=torch.float32, device=device),
        )
        _et_learned = _states["et_actual"].cpu().numpy()

    _et_true = hbv_data["et_actual"].values

    # Compare learned ET to true ET
    _fig, _axes = plt.subplots(2, 2, figsize=(14, 10))

    # Time series comparison
    _axes[0, 0].plot(_et_true[365:700], label="True ET", color="black",
                     linewidth=1.0)
    _axes[0, 0].plot(_et_learned[365:700], label="Learned ET", color="green",
                     linewidth=1.0, linestyle="--", alpha=0.8)
    _axes[0, 0].set_ylabel("ET (mm/d)")
    _axes[0, 0].set_title("ET Time Series (sample period)")
    _axes[0, 0].legend()
    _axes[0, 0].grid(True, alpha=0.3)

    # Scatter
    _axes[0, 1].scatter(_et_true[365:], _et_learned[365:],
                        alpha=0.1, s=5, color="green")
    _max_et = max(_et_true[365:].max(), _et_learned[365:].max())
    _axes[0, 1].plot([0, _max_et], [0, _max_et], "k--", linewidth=1.0)
    _corr = np.corrcoef(_et_true[365:], _et_learned[365:])[0, 1]
    _axes[0, 1].set_xlabel("True ET (mm/d)")
    _axes[0, 1].set_ylabel("Learned ET (mm/d)")
    _axes[0, 1].set_title(f"Scatter: r = {_corr:.3f}")
    _axes[0, 1].grid(True, alpha=0.3)

    # ET vs temperature (should increase with temperature)
    _temp_vals = hbv_data["temperature"].values[365:]
    _sort_idx = np.argsort(_temp_vals)
    _window = 50
    _temp_smooth = np.convolve(_temp_vals[_sort_idx], np.ones(_window) / _window, mode="valid")
    _et_smooth = np.convolve(_et_learned[365:][_sort_idx], np.ones(_window) / _window, mode="valid")
    _et_true_smooth = np.convolve(_et_true[365:][_sort_idx], np.ones(_window) / _window, mode="valid")

    _axes[1, 0].plot(_temp_smooth, _et_true_smooth, label="True ET",
                     color="black", linewidth=1.5)
    _axes[1, 0].plot(_temp_smooth, _et_smooth, label="Learned ET",
                     color="green", linewidth=1.5, linestyle="--")
    _axes[1, 0].set_xlabel("Temperature (C)")
    _axes[1, 0].set_ylabel("ET (mm/d)")
    _axes[1, 0].set_title("ET vs Temperature (running average)")
    _axes[1, 0].legend()
    _axes[1, 0].grid(True, alpha=0.3)

    # ET vs soil moisture (should increase with soil moisture up to a point)
    _sm_vals = hbv_data["soil_moisture"].values[365:]
    _sm_sort = np.argsort(_sm_vals)
    _sm_smooth = np.convolve(_sm_vals[_sm_sort], np.ones(_window) / _window, mode="valid")
    _et_sm_smooth = np.convolve(_et_learned[365:][_sm_sort], np.ones(_window) / _window, mode="valid")
    _et_sm_true = np.convolve(_et_true[365:][_sm_sort], np.ones(_window) / _window, mode="valid")

    _axes[1, 1].plot(_sm_smooth, _et_sm_true, label="True ET",
                     color="black", linewidth=1.5)
    _axes[1, 1].plot(_sm_smooth, _et_sm_smooth, label="Learned ET",
                     color="green", linewidth=1.5, linestyle="--")
    _axes[1, 1].set_xlabel("Soil Moisture (mm)")
    _axes[1, 1].set_ylabel("ET (mm/d)")
    _axes[1, 1].set_title("ET vs Soil Moisture (running average)")
    _axes[1, 1].legend()
    _axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle("Does the Neural Network Learn Reasonable ET?", fontsize=14)
    plt.tight_layout()
    plt.show()

    print(f"Correlation between true and learned ET: {_corr:.3f}")
    print("\nThe neural network ET function was NEVER trained on ET observations.")
    print("It learned to produce ET values that make the DISCHARGE prediction accurate.")
    print("That the learned ET is physically reasonable is a strong validation of the hybrid approach.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Part 3: The Physics-Data Spectrum

    We have now explored models at different points on the spectrum from pure
    physics to pure data:

    ```
    Pure Physics <<<------------------------------------------>>> Pure Data

    Traditional     Differentiable     Hybrid HBV      MC-LSTM     Standard
       HBV              HBV          (NN-augmented)               LSTM
    (SCE-UA)        (Grad descent)     (End-to-end)

    |                 |                  |               |             |
    8 params         8 params         ~300 params      ~3K params    ~17K params
    Fixed eqs.       Fixed eqs.       Mixed eqs+NN    Constrained   No physics
    Interpretable    Interpretable    Semi-interp.    Interp. storage Black box
    Extrapolates     Extrapolates     Moderate        Mass-conserved  Poor extrap.
    ```

    ### Key Questions for Choosing Your Position on the Spectrum

    | Question | Favors Physics (left) | Favors Data (right) |
    |----------|----------------------|---------------------|
    | How much training data? | Little data | Lots of data |
    | Need to extrapolate? | Yes (climate change, ungauged) | No (similar to training) |
    | Interpretability required? | Yes (regulatory, scientific) | No (operational forecast) |
    | Which processes are well understood? | Most of them | Few of them |
    | Computational constraints? | Light (single catchment) | Heavy (GPU, regional) |
    | Auxiliary observations available? | No (just Q) | Yes (ET, snow, soil moisture) |
    """)
    return


@app.cell
def _(mpatches, np, plt):
    # Create a visual representation of the physics-data spectrum

    _fig, _ax = plt.subplots(figsize=(16, 8))

    # Define the models and their positions on the spectrum
    _models = [
        {
            "name": "Traditional\nHBV\n(SCE-UA)",
            "x": 0.08,
            "params": "~8",
            "physics": "100%",
            "color": "#2E86AB",
        },
        {
            "name": "Differentiable\nHBV\n(Grad descent)",
            "x": 0.27,
            "params": "~8",
            "physics": "100%",
            "color": "#A23B72",
        },
        {
            "name": "Hybrid HBV\n(NN-augmented)",
            "x": 0.46,
            "params": "~300",
            "physics": "~70%",
            "color": "#F18F01",
        },
        {
            "name": "MC-LSTM\n(Mass-conserving)",
            "x": 0.65,
            "params": "~3K",
            "physics": "~30%",
            "color": "#C73E1D",
        },
        {
            "name": "Standard\nLSTM",
            "x": 0.85,
            "params": "~17K",
            "physics": "0%",
            "color": "#3B1F2B",
        },
    ]

    # Draw gradient background
    _gradient = np.linspace(0, 1, 256).reshape(1, -1)
    _ax.imshow(
        _gradient, aspect="auto", cmap="RdYlBu_r",
        extent=[0, 1, 0, 1], alpha=0.15, zorder=0,
    )

    # Draw the spectrum arrow
    _ax.annotate(
        "", xy=(0.95, 0.12), xytext=(0.05, 0.12),
        arrowprops=dict(arrowstyle="<->", lw=2.5, color="gray"),
    )
    _ax.text(0.05, 0.05, "Pure Physics", fontsize=12, fontweight="bold",
             color="#2E86AB", ha="left")
    _ax.text(0.95, 0.05, "Pure Data", fontsize=12, fontweight="bold",
             color="#3B1F2B", ha="right")

    # Draw model boxes
    for _m in _models:
        # Box
        _box = plt.Rectangle(
            (_m["x"] - 0.07, 0.25), 0.14, 0.5,
            facecolor=_m["color"], alpha=0.15,
            edgecolor=_m["color"], linewidth=2,
            zorder=2,
        )
        _ax.add_patch(_box)

        # Model name
        _ax.text(_m["x"], 0.62, _m["name"], fontsize=10, fontweight="bold",
                 ha="center", va="center", color=_m["color"])

        # Parameters
        _ax.text(_m["x"], 0.35, f"Params: {_m['params']}\nPhysics: {_m['physics']}",
                 fontsize=9, ha="center", va="center", color="gray",
                 style="italic")

        # Vertical line to spectrum
        _ax.plot([_m["x"], _m["x"]], [0.12, 0.25], "--",
                 color=_m["color"], alpha=0.4, linewidth=1)

    # Properties along the top
    _properties = [
        ("Interpretability", 0.08, 0.85, 0.92, 0.85, "decreasing >>>"),
        ("Data requirement", 0.08, 0.88, 0.92, 0.88, "increasing >>>"),
        ("Extrapolation ability", 0.08, 0.82, 0.92, 0.82, "decreasing >>>"),
        ("Flexibility", 0.08, 0.79, 0.92, 0.79, "increasing >>>"),
    ]

    for _label, _x1, _y, _x2, _y2, _direction in _properties:
        _ax.annotate(
            "", xy=(_x2, _y), xytext=(_x1, _y),
            arrowprops=dict(arrowstyle="->", lw=1.0, color="gray", alpha=0.5),
        )
        _ax.text(0.02, _y, _label, fontsize=9, va="center", color="gray",
                 fontweight="bold")
        _ax.text(0.98, _y, _direction, fontsize=8, va="center", color="gray",
                 ha="right", style="italic")

    _ax.set_xlim(0, 1)
    _ax.set_ylim(0, 0.95)
    _ax.axis("off")
    _ax.set_title(
        "The Physics-Data Spectrum for Hydrological Modeling",
        fontsize=15, fontweight="bold", pad=20,
    )

    plt.tight_layout()
    plt.show()

    print("Where on this spectrum should you be for your problem?")
    print("The answer depends on your data, your questions, and your constraints.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Part 4: Comparison and Saving Predictions

    Let us compare the differentiable HBV and hybrid HBV on the test period, and
    save predictions for the grand comparison in NB14.
    """)
    return


@app.cell
def _(compute_all_metrics, device, hbv_data, hybrid_hbv, np, pd, plt, torch):
    # Evaluate hybrid HBV on the test period

    hybrid_hbv.eval()
    with torch.no_grad():
        _q_pred_full, _states_full = hybrid_hbv(
            torch.tensor(hbv_data["precipitation"].values, dtype=torch.float32, device=device),
            torch.tensor(hbv_data["temperature"].values, dtype=torch.float32, device=device),
            torch.tensor(hbv_data["pet"].values, dtype=torch.float32, device=device),
        )
        _q_hybrid_np = _q_pred_full.cpu().numpy()

    _q_obs_np = hbv_data["discharge"].values
    _train_n = 2000

    _hybrid_test_pred = _q_hybrid_np[_train_n:]
    _hybrid_test_obs = _q_obs_np[_train_n:]
    _hybrid_test_metrics = compute_all_metrics(_hybrid_test_obs, _hybrid_test_pred)

    # Summary comparison
    print("=" * 65)
    print("TEST SET COMPARISON: Differentiable Models")
    print("=" * 65)

    _metrics_summary = pd.DataFrame({
        "Metric": ["NSE", "RMSE", "PBIAS (%)", "KGE"],
    })

    _summary = pd.DataFrame({
        "Hybrid HBV": {
            "NSE": _hybrid_test_metrics["nse"],
            "RMSE": _hybrid_test_metrics["rmse"],
            "PBIAS (%)": _hybrid_test_metrics["pbias"],
            "KGE": _hybrid_test_metrics["kge"],
        },
    }).T

    print(_summary.round(4).to_string())

    # Hydrograph comparison
    _fig, _ax = plt.subplots(figsize=(14, 5))
    _dates = hbv_data.index[_train_n:]

    _ax.plot(_dates, _hybrid_test_obs, label="Observed", color="black", linewidth=1.2)
    _ax.plot(_dates, _hybrid_test_pred,
             label=f"Hybrid HBV (NSE={_hybrid_test_metrics['nse']:.3f})",
             color="#F18F01", linewidth=0.8, linestyle="--", alpha=0.8)
    _ax.set_ylabel("Q (mm/d)")
    _ax.set_xlabel("Date")
    _ax.set_title("Test Period: Hybrid HBV")
    _ax.legend()
    _ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    hybrid_test_pred = _hybrid_test_pred
    hybrid_test_obs = _hybrid_test_obs
    hybrid_test_metrics = _hybrid_test_metrics
    return hybrid_test_metrics, hybrid_test_obs, hybrid_test_pred


@app.cell
def _(
    Path,
    diff_hbv_test_metrics,
    diff_hbv_test_obs,
    diff_hbv_test_pred,
    hbv_data,
    hybrid_test_metrics,
    hybrid_test_obs,
    hybrid_test_pred,
    np,
    pd,
    plt,
):
    # Final comparison table

    _comparison = pd.DataFrame({
        "Differentiable HBV": {
            "NSE": diff_hbv_test_metrics["nse"],
            "RMSE": diff_hbv_test_metrics["rmse"],
            "PBIAS (%)": diff_hbv_test_metrics["pbias"],
            "KGE": diff_hbv_test_metrics["kge"],
            "Neg Flow (%)": (diff_hbv_test_pred < 0).mean() * 100,
            "Model Type": "Differentiable physics",
            "Parameters": 8,
        },
        "Hybrid HBV": {
            "NSE": hybrid_test_metrics["nse"],
            "RMSE": hybrid_test_metrics["rmse"],
            "PBIAS (%)": hybrid_test_metrics["pbias"],
            "KGE": hybrid_test_metrics["kge"],
            "Neg Flow (%)": (hybrid_test_pred < 0).mean() * 100,
            "Model Type": "Hybrid (physics + NN)",
            "Parameters": "~300",
        },
    }).T

    print("=" * 65)
    print("FINAL COMPARISON: Differentiable Models")
    print("=" * 65)
    print()
    print(_comparison.to_string())

    # Hydrograph comparison
    _fig, _ax = plt.subplots(figsize=(14, 5))

    _n = min(len(diff_hbv_test_obs), len(hybrid_test_obs))
    _dates = hbv_data.index[2000 : 2000 + _n]

    _ax.plot(_dates, diff_hbv_test_obs[:_n], label="Observed",
             color="black", linewidth=1.2)
    _ax.plot(_dates, diff_hbv_test_pred[:_n],
             label=f"Diff. HBV (NSE={diff_hbv_test_metrics['nse']:.3f})",
             color="#A23B72", linewidth=0.8, linestyle="--", alpha=0.8)
    _ax.plot(_dates, hybrid_test_pred[:_n],
             label=f"Hybrid HBV (NSE={hybrid_test_metrics['nse']:.3f})",
             color="#F18F01", linewidth=0.8, linestyle="--", alpha=0.8)
    _ax.set_ylabel("Q (mm/d)")
    _ax.set_xlabel("Date")
    _ax.set_title("Test Period: Differentiable vs Hybrid HBV")
    _ax.legend()
    _ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # --- Save predictions ---
    _output_dir = Path(__file__).parent.parent / "outputs" / "predictions"
    _output_dir.mkdir(parents=True, exist_ok=True)

    for _name, _pred, _obs in [
        ("diff_hbv", diff_hbv_test_pred, diff_hbv_test_obs),
        ("hybrid_hbv", hybrid_test_pred, hybrid_test_obs),
    ]:
        _n = len(_obs)
        _df = pd.DataFrame({
            "basin_id": np.full(_n, "synthetic_01"),
            "date": hbv_data.index[2000 : 2000 + _n],
            "observed": _obs,
            "predicted": _pred,
            "split": np.full(_n, "test"),
        })
        _df.attrs.update(dataset="NB12 synthetic", lead_days=0)
        _filepath = _output_dir / f"{_name}.parquet"
        _df.to_parquet(_filepath, index=False)
        print(f"Saved: {_filepath}")

    print(f"\nPredictions saved to {_output_dir}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Summary

    ### What We Built

    1. **Differentiable HBV**: The exact same HBV equations, implemented in PyTorch,
       calibrated with gradient descent instead of SCE-UA. Same model, better optimization.

    2. **Hybrid HBV**: The HBV structure with its ET component replaced by a small
       neural network. The NN learns ET from data, while the rest of HBV provides
       physical structure for water routing.

    ### Key Insights

    **Differentiable modeling is not about abandoning physics.** It is about using
    modern optimization tools (automatic differentiation, GPU acceleration) with
    the physical models we already trust. The advantages become dramatic when
    scaling to regional models with hundreds of catchments and thousands of
    parameters -- gradient descent scales far better than SCE-UA.

    **Hybrid models combine the best of both worlds.** Keep the physics you are
    confident in (e.g., water routing), and let data fill in where your equations
    are weakest (e.g., complex ET processes). The neural network components are
    trained end-to-end, learning to complement the physics rather than replace it.

    **The learned neural components can be physically meaningful.** Even though
    the ET network was trained only via discharge error, it learned a function that
    correlates well with the true ET. This is because the physical structure of HBV
    constrains what the network CAN learn -- it must produce ET values that are
    consistent with the rest of the water balance.

    ### Tradeoffs

    | Approach | Strengths | Weaknesses |
    |----------|-----------|------------|
    | **Traditional HBV** | Interpretable, fast, well-understood | Fixed equations may be too simple, slow calibration for many basins |
    | **Differentiable HBV** | Same model + fast calibration, scales to regions | Still limited by fixed equation structure |
    | **Hybrid HBV** | Flexible where needed, physics where trusted | More parameters, less interpretable NN parts |
    | **MC-LSTM** (NB10) | Mass conservation guaranteed, flexible | Less interpretable than HBV, more parameters |
    | **Standard LSTM** (NB06) | Maximum flexibility, best raw accuracy | No physical guarantees, black box |

    ---

    **Next**: The grand comparison (NB14) brings all these models together --
    XGBoost, LSTM, physics-informed, and differentiable -- for a side-by-side
    evaluation.
    """)
    return


if __name__ == "__main__":
    app.run()
