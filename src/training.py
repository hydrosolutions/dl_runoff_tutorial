"""
Training utilities for PyTorch hydrological models.

Provides reusable functions for training loops, evaluation, early stopping,
checkpointing, and physics-informed loss functions. Designed to work with
all model architectures defined in ``src.models``.

Typical usage:
    >>> from src.training import train_model, get_device
    >>> device = get_device()
    >>> history = train_model(model, train_loader, val_loader, optimizer,
    ...                       loss_fn, n_epochs=100, device=device)
"""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------


def get_device() -> torch.device:
    """
    Auto-detect the best available compute device.

    Priority order:
        1. CUDA (NVIDIA GPU) -- fastest for training
        2. MPS (Apple Silicon GPU) -- good acceleration on Mac
        3. CPU -- universal fallback

    Returns:
        torch.device for the best available hardware accelerator.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS device")
    else:
        device = torch.device("cpu")
        print("Using CPU device")
    return device


# ---------------------------------------------------------------------------
# Single-epoch training and evaluation
# ---------------------------------------------------------------------------


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    """
    Run one training epoch over the full dataset.

    Iterates through all batches, computes the loss, and updates model
    weights via backpropagation.

    .. note::
        This function calls ``loss_fn(predictions, targets)`` with two
        positional arguments.  :class:`PhysicsInformedLoss` accepts an
        optional third argument (``precipitation``), which this function
        does **not** provide -- so the physics penalty is silently skipped.
        To use the water-balance penalty, write a custom training loop that
        passes precipitation explicitly (see Notebook 10 for an example).

    Args:
        model: PyTorch model to train.
        dataloader: DataLoader yielding (inputs, targets) or
                     (inputs, static_features, targets) tuples.
        optimizer: Optimizer instance (e.g., Adam).
        loss_fn: Loss function (e.g., nn.MSELoss, NSELoss, QuantileLoss).
                 For :class:`PhysicsInformedLoss`, see the note above.
        device: Device to run computations on.

    Returns:
        Average training loss over all batches.
    """
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:
        # Handle both (X, y) and (X, static, y) formats
        if len(batch) == 3:
            X, static, y = batch
            X = X.to(device)
            static = static.to(device)
            y = y.to(device)
            predictions = model(X, static)
        else:
            X, y = batch
            X = X.to(device)
            y = y.to(device)
            predictions = model(X)

        # Some models return (predictions, extra_info) tuples
        # (e.g., MCLSTMModel returns predictions and cell states)
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        # Ensure predictions and targets have compatible shapes
        predictions = predictions.squeeze(-1)
        y = y.squeeze(-1)

        loss = loss_fn(predictions, y)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping to prevent exploding gradients
        # (common issue with LSTMs on hydrological data)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    """
    Evaluate model on a dataset without updating weights.

    Runs the model in evaluation mode (disables dropout, batchnorm updates)
    and computes the average loss across all batches.

    Args:
        model: PyTorch model to evaluate.
        dataloader: DataLoader yielding (inputs, targets) or
                     (inputs, static_features, targets) tuples.
        loss_fn: Loss function to compute error.
        device: Device to run computations on.

    Returns:
        Average evaluation loss over all batches.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            # Handle both (X, y) and (X, static, y) formats
            if len(batch) == 3:
                X, static, y = batch
                X = X.to(device)
                static = static.to(device)
                y = y.to(device)
                predictions = model(X, static)
            else:
                X, y = batch
                X = X.to(device)
                y = y.to(device)
                predictions = model(X)

            # Handle models that return tuples
            if isinstance(predictions, tuple):
                predictions = predictions[0]

            predictions = predictions.squeeze(-1)
            y = y.squeeze(-1)

            loss = loss_fn(predictions, y)
            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Full training loop
# ---------------------------------------------------------------------------


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    n_epochs: int = 100,
    device: torch.device = torch.device("cpu"),
    patience: int = 10,
    checkpoint_dir: Optional[Path] = None,
    print_every: int = 5,
) -> dict:
    """
    Full training loop with early stopping, LR scheduling, and checkpointing.

    This function orchestrates the complete training process:
    1. Trains the model for up to ``n_epochs`` epochs.
    2. Evaluates on validation data after each epoch.
    3. Reduces learning rate when validation loss plateaus (ReduceLROnPlateau).
    4. Saves the best model checkpoint (lowest validation loss).
    5. Stops early if validation loss has not improved for ``patience`` epochs.

    Args:
        model: PyTorch model to train. Will be moved to ``device``.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        optimizer: Optimizer instance (e.g., torch.optim.Adam).
        loss_fn: Loss function (e.g., nn.MSELoss or PhysicsInformedLoss).
        n_epochs: Maximum number of training epochs.
        device: Device to run computations on.
        patience: Number of epochs without improvement before early stopping.
                  Set to a large value (e.g., 999) to effectively disable.
        checkpoint_dir: Directory to save model checkpoints. If None,
                        defaults to ``models/saved/``.
        print_every: Print training progress every N epochs.

    Returns:
        Dictionary containing training history:
            - ``train_loss``: list of training losses per epoch
            - ``val_loss``: list of validation losses per epoch
            - ``best_epoch``: epoch index with lowest validation loss
            - ``best_val_loss``: lowest validation loss achieved
            - ``lr_history``: list of learning rates per epoch
    """
    # Setup
    model = model.to(device)
    if isinstance(loss_fn, nn.Module):
        loss_fn = loss_fn.to(device)
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else Path("models/saved")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "best_model.pt"

    # Learning rate scheduler: reduce LR when val loss plateaus
    # factor=0.5 halves the LR; patience=5 waits 5 epochs before reducing
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
    )

    # History tracking
    history = {
        "train_loss": [],
        "val_loss": [],
        "lr_history": [],
        "best_epoch": 0,
        "best_val_loss": float("inf"),
    }

    # Early stopping state
    epochs_without_improvement = 0

    print(f"Training for up to {n_epochs} epochs (patience={patience})")
    print(f"Device: {device}")
    print("-" * 60)

    for epoch in range(n_epochs):
        # --- Train ---
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)

        # --- Evaluate ---
        val_loss = evaluate(model, val_loader, loss_fn, device)

        # --- LR scheduling ---
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]["lr"]

        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr_history"].append(current_lr)

        # --- Checkpointing: save if this is the best model so far ---
        if val_loss < history["best_val_loss"]:
            history["best_val_loss"] = val_loss
            history["best_epoch"] = epoch
            epochs_without_improvement = 0

            # Save model checkpoint
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        # --- Progress printing ---
        if (epoch + 1) % print_every == 0 or epoch == 0:
            lr_msg = ""
            if new_lr != current_lr:
                lr_msg = f"  LR: {current_lr:.2e} -> {new_lr:.2e}"
            print(
                f"Epoch {epoch + 1:4d}/{n_epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"Best: {history['best_val_loss']:.6f} (ep {history['best_epoch'] + 1})"
                f"{lr_msg}"
            )

        # --- Early stopping ---
        if epochs_without_improvement >= patience:
            print(
                f"\nEarly stopping at epoch {epoch + 1}. "
                f"No improvement for {patience} epochs."
            )
            break

    # Load the best model weights back into the model
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(
            f"\nLoaded best model from epoch {history['best_epoch'] + 1} "
            f"(val_loss={history['best_val_loss']:.6f})"
        )

    print(f"Checkpoint saved to {checkpoint_path}")
    return history


# ---------------------------------------------------------------------------
# Physics-informed loss
# ---------------------------------------------------------------------------


class NSELoss(nn.Module):
    """
    Nash-Sutcliffe Efficiency loss for hydrological models.

    Computes ``1 - NSE`` so that minimising the loss maximises NSE.
    Optionally combines standard NSE with log-NSE to balance performance
    across high and low flow regimes.

    **Why this matters for low flows:**
    Standard MSE is dominated by large flood peaks because errors are
    squared.  Log-NSE compresses the discharge range so that a 0.1 m³/s
    error at low flow receives comparable weight to a 10 m³/s error at
    high flow.  Combining both produces a model that performs well across
    the full flow range.

    The total loss is::

        L = alpha * (1 - NSE) + (1 - alpha) * (1 - log-NSE)

    Args:
        alpha: Blending weight in [0, 1].
            - ``alpha=1.0`` → pure NSE loss (high-flow focus)
            - ``alpha=0.0`` → pure log-NSE loss (low-flow focus)
            - ``alpha=0.5`` → equal blend (recommended starting point)
        eps: Small constant added before ``log`` to avoid ``log(0)``.
            Default ``0.01`` corresponds to ~0.01 m³/s, below which
            observations are typically unreliable anyway.

    Example:
        >>> loss_fn = NSELoss(alpha=0.5)
        >>> loss = loss_fn(predictions, targets)
    """

    def __init__(self, alpha: float = 0.5, eps: float = 0.01):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = alpha
        self.eps = eps

    @staticmethod
    def _nse_loss(pred: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """1 - NSE, clamped to [0, 2] to keep gradients bounded."""
        ss_res = torch.sum((pred - obs) ** 2)
        ss_tot = torch.sum((obs - obs.mean()) ** 2)
        # Guard against constant observations (ss_tot ≈ 0)
        nse = 1.0 - ss_res / (ss_tot + 1e-10)
        return torch.clamp(1.0 - nse, min=0.0, max=2.0)

    def _log_nse_loss(self, pred: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """1 - NSE computed in log space."""
        # Clamp to non-negative before log to handle normalized data
        # (which can contain negative values after z-score transform)
        log_pred = torch.log(torch.clamp(pred, min=0.0) + self.eps)
        log_obs = torch.log(torch.clamp(obs, min=0.0) + self.eps)
        ss_res = torch.sum((log_pred - log_obs) ** 2)
        ss_tot = torch.sum((log_obs - log_obs.mean()) ** 2)
        nse = 1.0 - ss_res / (ss_tot + 1e-10)
        return torch.clamp(1.0 - nse, min=0.0, max=2.0)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute the blended NSE + log-NSE loss.

        Args:
            predictions: Predicted discharge, shape ``(batch_size,)``.
            targets: Observed discharge, same shape.

        Returns:
            Scalar loss tensor.
        """
        if self.alpha == 1.0:
            return self._nse_loss(predictions, targets)
        if self.alpha == 0.0:
            return self._log_nse_loss(predictions, targets)
        return (
            self.alpha * self._nse_loss(predictions, targets)
            + (1.0 - self.alpha) * self._log_nse_loss(predictions, targets)
        )


class QuantileLoss(nn.Module):
    """
    Quantile (pinball) loss for probabilistic discharge forecasting.

    Instead of predicting a single "best guess", the model outputs one
    value per quantile (e.g., the 10th, 50th, and 90th percentiles).
    This gives calibrated prediction intervals and naturally captures
    low-flow behaviour through the lower quantiles.

    For a single quantile *tau*, the loss is::

        L_tau = mean( max(tau * e, (tau - 1) * e) )    where e = obs - pred

    This is **asymmetric**: for ``tau = 0.1`` (10th percentile), under-
    predictions are penalised 9x more than over-predictions, pushing the
    model toward a value that only 10% of observations fall below.

    When multiple quantiles are supplied, the losses are averaged across
    quantiles so a single model learns the full conditional distribution.

    **Usage with models:**
    The model's output layer should have ``output_size = len(quantiles)``
    instead of 1.  Each output channel corresponds to one quantile.

    Args:
        quantiles: List of quantile levels in (0, 1).
            Default ``[0.1, 0.5, 0.9]`` gives a median prediction with
            an 80% prediction interval.

    Example:
        >>> loss_fn = QuantileLoss(quantiles=[0.1, 0.5, 0.9])
        >>> # model outputs shape (batch_size, 3)
        >>> loss = loss_fn(predictions, targets)
    """

    def __init__(self, quantiles: Optional[list[float]] = None):
        super().__init__()
        if quantiles is None:
            quantiles = [0.1, 0.5, 0.9]
        for q in quantiles:
            if not 0.0 < q < 1.0:
                raise ValueError(f"Quantiles must be in (0, 1), got {q}")
        self.register_buffer("quantiles", torch.tensor(quantiles, dtype=torch.float32))

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute the average pinball loss across all quantiles.

        Args:
            predictions: Shape ``(batch_size, n_quantiles)``.
                Each column is the predicted value for one quantile.
            targets: Shape ``(batch_size,)`` or ``(batch_size, 1)``.
                Observed discharge values.

        Returns:
            Scalar loss tensor.
        """
        # Ensure targets have shape (batch_size, 1) for broadcasting
        if targets.dim() == 1:
            targets = targets.unsqueeze(-1)

        # predictions: (batch_size, n_quantiles)
        # targets:     (batch_size, 1)   → broadcasts across quantiles
        errors = targets - predictions  # (batch_size, n_quantiles)

        # quantiles: (n_quantiles,) → broadcasts across batch
        # Pinball loss: tau * max(e, 0) + (1 - tau) * max(-e, 0)
        #             = max(tau * e, (tau - 1) * e)
        loss = torch.maximum(
            self.quantiles * errors,
            (self.quantiles - 1.0) * errors,
        )
        return loss.mean()


class PhysicsInformedLoss(nn.Module):
    """
    Physics-informed loss for hydrological models.

    Combines standard MSE loss with a water balance penalty that discourages
    predictions where cumulative discharge exceeds cumulative precipitation.
    This is based on the physical constraint that a catchment cannot produce
    more water than it receives (over sufficiently long periods).

    The total loss is:
        L = mse_weight * MSE(pred, obs) + physics_weight * WB_penalty

    Where the water balance penalty is:
        WB_penalty = mean(ReLU(cumsum(pred) - cumsum(precip)))^2

    This penalizes predicted cumulative discharge that exceeds cumulative
    precipitation. The ReLU ensures only violations (excess discharge) are
    penalized -- it is physically fine for discharge to be less than
    precipitation (some water stays in storage or evaporates).

    Reference:
        Hoedt, P.-J., et al. (2021). MC-LSTM: Mass-Conserving LSTM.
        ICML 2021.

    Args:
        mse_weight: Weight for the MSE component. Default: 1.0.
        physics_weight: Weight for the water balance penalty. Default: 0.1.
                        Start small and increase if the model violates
                        water balance too often.

    Example:
        >>> loss_fn = PhysicsInformedLoss(mse_weight=1.0, physics_weight=0.1)
        >>> loss = loss_fn(predictions, targets, precipitation=precip)
    """

    def __init__(self, mse_weight: float = 1.0, physics_weight: float = 0.1):
        super().__init__()
        self.mse_weight = mse_weight
        self.physics_weight = physics_weight
        self.mse = nn.MSELoss()

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        precipitation: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute the combined loss.

        Args:
            predictions: Predicted discharge values, shape (batch_size,) or
                         (batch_size, seq_len).
            targets: Observed discharge values, same shape as predictions.
            precipitation: Precipitation values, same shape as predictions.
                           If None, only MSE is computed (falls back to
                           standard loss -- useful when precip is unavailable).

        Returns:
            Scalar loss tensor.
        """
        # Standard MSE component
        mse_loss = self.mse(predictions, targets)

        if precipitation is None or self.physics_weight == 0.0:
            # No physics penalty when precipitation data is unavailable
            return self.mse_weight * mse_loss

        # Water balance penalty:
        # Cumulative predicted discharge should not exceed cumulative precipitation.
        # We compute this along the last dimension (time or batch).
        cum_pred = torch.cumsum(predictions, dim=-1)
        cum_precip = torch.cumsum(precipitation, dim=-1)

        # ReLU: only penalize where cumulative discharge exceeds cumulative precip
        # (it is fine for discharge < precip due to ET, storage, etc.)
        violation = torch.relu(cum_pred - cum_precip)

        # Mean squared violation as the penalty term
        physics_penalty = torch.mean(violation ** 2)

        total_loss = self.mse_weight * mse_loss + self.physics_weight * physics_penalty
        return total_loss
