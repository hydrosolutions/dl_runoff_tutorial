"""
Deep learning models for runoff forecasting.

Includes:
- LSTMRunoffModel: Standard LSTM for sequence-to-one prediction
- TSMixerModel: MLP-Mixer adapted for time series (Chen et al., 2023)
- SimpleSSM: Minimal state-space model (educational)
- SimpleSSMForecaster: SSM wrapped with an output head for runoff prediction
"""

from typing import Optional

import torch
import torch.nn as nn


class LSTMRunoffModel(nn.Module):
    """
    LSTM-based model for runoff forecasting.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        output_size: int,
        dropout: float = 0.0,
    ):
        """
        Initialize the LSTM model.

        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units in LSTM
            num_layers: Number of LSTM layers
            output_size: Number of output features (forecast horizon)
            dropout: Dropout probability applied between LSTM layers
                     (requires ``num_layers > 1``) and before the output
                     linear layer.  Default 0.0 (no dropout).
        """
        super(LSTMRunoffModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """
        Forward pass through the model.

        Args:
            x: Input tensor of shape (batch_size, seq_length, input_size)

        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        # Initialize hidden state and cell state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))

        # Get output from the last time step
        out = self.drop(out[:, -1, :])
        out = self.fc(out)
        return out


# ---------------------------------------------------------------------------
# TSMixer (Chen et al., 2023)
# ---------------------------------------------------------------------------


class _MixerBlock(nn.Module):
    """Single TSMixer block: time-mixing + feature-mixing with residuals."""

    def __init__(self, seq_length: int, n_features: int, hidden_dim: int, dropout: float):
        super().__init__()
        # Time-mixing: shared MLP applied across the time axis per feature
        self.time_norm = nn.LayerNorm(n_features)
        self.time_mlp = nn.Sequential(
            nn.Linear(seq_length, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, seq_length),
            nn.Dropout(dropout),
        )
        # Feature-mixing: shared MLP applied across features per time step
        self.feat_norm = nn.LayerNorm(n_features)
        self.feat_mlp = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_features),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_length, n_features)
        Returns:
            Same shape as input.
        """
        # Time-mixing: transpose so MLP operates along time dim
        residual = x
        out = self.time_norm(x)
        out = out.transpose(1, 2)          # (batch, features, seq_length)
        out = self.time_mlp(out)
        out = out.transpose(1, 2) + residual  # (batch, seq_length, features)

        # Feature-mixing
        residual = out
        out = self.feat_norm(out)
        out = self.feat_mlp(out) + residual
        return out


class TSMixerModel(nn.Module):
    """
    TSMixer: MLP-Mixer adapted for time series forecasting.

    Alternates between time-mixing (temporal patterns) and feature-mixing
    (cross-variable interactions) using simple MLPs with residual connections.

    Reference:
        Chen, S. et al. (2023). "TSMixer: An All-MLP Architecture for Time
        Series Forecasting." arXiv:2303.06053.

    Args:
        seq_length: Length of input sequences.
        n_features: Number of input features (e.g., precip, temp).
        n_blocks: Number of mixer blocks to stack.
        hidden_dim: Hidden dimension in the MLPs.
        dropout: Dropout rate.
        output_size: Number of output values (1 for single-step forecast).
    """

    def __init__(
        self,
        seq_length: int,
        n_features: int,
        n_blocks: int = 2,
        hidden_dim: int = 32,
        dropout: float = 0.1,
        output_size: int = 1,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            _MixerBlock(seq_length, n_features, hidden_dim, dropout)
            for _ in range(n_blocks)
        ])
        self.norm = nn.LayerNorm(n_features)
        # Output head: flatten last time step and project
        self.head = nn.Linear(n_features, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_length, n_features)
        Returns:
            (batch, output_size)
        """
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        # Use last time step for prediction (like LSTM)
        out = self.head(x[:, -1, :])
        return out


# ---------------------------------------------------------------------------
# Simple State-Space Model (educational implementation)
# ---------------------------------------------------------------------------


class SimpleSSM(nn.Module):
    """
    Minimal discrete state-space model for educational purposes.

    Implements the recurrence:
        x_{k+1} = A_bar * x_k + B_bar * u_k
        y_k     = C * x_k + D * u_k

    where A_bar is stabilised with tanh to keep eigenvalues in (-1, 1).

    This captures the *idea* behind Mamba/S4 without the optimised selective
    scan kernel that requires CUDA.  For real applications, use ``mamba-ssm``.

    Args:
        input_size: Dimension of input u_k.
        state_size: Dimension of hidden state x_k.
        output_size: Dimension of output y_k.
    """

    def __init__(self, input_size: int, state_size: int, output_size: int):
        super().__init__()
        self.state_size = state_size

        # Learnable state-space matrices
        self.A = nn.Parameter(torch.randn(state_size, state_size) * 0.1)
        self.B = nn.Parameter(torch.randn(state_size, input_size) * 0.1)
        self.C = nn.Parameter(torch.randn(output_size, state_size) * 0.1)
        self.D = nn.Parameter(torch.zeros(output_size, input_size))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """
        Args:
            u: (batch, seq_len, input_size)
        Returns:
            (batch, seq_len, output_size)
        """
        batch_size, seq_len, _ = u.shape

        # Stabilise A: eigenvalues stay in (-1, 1) so the system doesn't diverge
        A_bar = torch.tanh(self.A)
        self.A_bar = A_bar  # store for inspection after training

        # Recurrence
        x = torch.zeros(batch_size, self.state_size, device=u.device)
        outputs = []
        for k in range(seq_len):
            u_k = u[:, k, :]                          # (batch, input_size)
            x = x @ A_bar.T + u_k @ self.B.T          # (batch, state_size)
            y_k = x @ self.C.T + u_k @ self.D.T       # (batch, output_size)
            outputs.append(y_k)

        return torch.stack(outputs, dim=1)  # (batch, seq_len, output_size)


class MambaBlock(nn.Module):
    """
    Pure-PyTorch implementation of the Mamba selective SSM block.

    Unlike SimpleSSM where A, B, C are fixed parameters, Mamba computes
    B and C **from the input** at each time step (input-dependent / selective).
    This lets the model dynamically decide what to remember and forget --
    analogous to how LSTM gates are input-dependent.

    The selective scan is implemented as a simple Python loop (no custom
    CUDA kernel), so it runs on CPU, MPS, and CUDA but is slower than the
    official ``mamba-ssm`` package on GPU.

    Reference:
        Gu, A. & Dao, T. (2023). "Mamba: Linear-Time Sequence Modeling
        with Selective State Spaces." arXiv:2312.00752.

    Args:
        d_model: Model dimension (input and output size of the block).
        d_state: SSM state dimension (N in the paper). Default 16.
        d_conv: Width of the 1-D causal convolution. Default 4.
        expand: Expansion factor for the inner dimension. Default 2.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        d_inner = d_model * expand

        # Input projection: project to 2 * d_inner (split into x and z paths)
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)

        # 1-D causal convolution on the x path
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=d_inner, bias=True,
        )

        # SSM parameter projections (input-dependent B, C, and delta)
        self.x_proj = nn.Linear(d_inner, d_state * 2 + 1, bias=False)

        # Learnable log(A) -- initialised with HiPPO-like spacing
        log_A = torch.log(torch.arange(1, d_state + 1, dtype=torch.float32))
        self.log_A = nn.Parameter(log_A.unsqueeze(0).expand(d_inner, -1).clone())

        # D skip connection
        self.D = nn.Parameter(torch.ones(d_inner))

        # Delta (discretisation step) bias and projection
        self.dt_proj = nn.Linear(1, d_inner, bias=True)

        # Output projection
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

        self.norm = nn.LayerNorm(d_model)

    def _selective_scan(
        self, x: torch.Tensor, B: torch.Tensor, C: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor:
        """
        Run the selective scan (discretised SSM recurrence).

        Args:
            x:     (batch, seq_len, d_inner) -- input after conv
            B:     (batch, seq_len, d_state) -- input-dependent B
            C:     (batch, seq_len, d_state) -- input-dependent C
            delta: (batch, seq_len, d_inner) -- discretisation step

        Returns:
            (batch, seq_len, d_inner)
        """
        batch, seq_len, d_inner = x.shape

        # Discretise: A_bar = exp(delta * A), B_bar = delta * B
        A = -torch.exp(self.log_A)  # (d_inner, d_state), negative for stability
        outputs = []
        h = torch.zeros(batch, d_inner, self.d_state, device=x.device)

        for t in range(seq_len):
            dt = delta[:, t, :].unsqueeze(-1)       # (batch, d_inner, 1)
            A_bar = torch.exp(dt * A)                # (batch, d_inner, d_state)
            B_bar = dt * B[:, t, :].unsqueeze(1)     # (batch, 1, d_state) -> broadcast
            x_t = x[:, t, :].unsqueeze(-1)           # (batch, d_inner, 1)

            h = A_bar * h + B_bar * x_t              # (batch, d_inner, d_state)
            y_t = (h * C[:, t, :].unsqueeze(1)).sum(dim=-1)  # (batch, d_inner)
            outputs.append(y_t)

        return torch.stack(outputs, dim=1)  # (batch, seq_len, d_inner)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        residual = x
        x = self.norm(x)

        # Project and split into x-path and z-path (gate)
        xz = self.in_proj(x)
        x_path, z = xz.chunk(2, dim=-1)  # each (batch, seq_len, d_inner)

        # Causal conv on x-path
        x_conv = self.conv1d(x_path.transpose(1, 2))[:, :, :x_path.size(1)]
        x_conv = x_conv.transpose(1, 2)
        x_path = torch.nn.functional.silu(x_conv)

        # Compute input-dependent SSM parameters
        ssm_params = self.x_proj(x_path)  # (batch, seq_len, 2*d_state + 1)
        B = ssm_params[:, :, :self.d_state]
        C = ssm_params[:, :, self.d_state:2 * self.d_state]
        dt_raw = ssm_params[:, :, -1:]  # (batch, seq_len, 1)

        # Discretisation step (softplus to keep positive)
        delta = torch.nn.functional.softplus(self.dt_proj(dt_raw))  # (batch, seq_len, d_inner)

        # Selective scan
        y = self._selective_scan(x_path, B, C, delta)

        # Skip connection with D
        y = y + x_path * self.D

        # Gate with z-path (SiLU activation)
        y = y * torch.nn.functional.silu(z)

        # Output projection + residual
        return self.out_proj(y) + residual


class MambaForecaster(nn.Module):
    """
    Stacked Mamba blocks with an output head for runoff prediction.

    This is the pure-PyTorch equivalent of a model built with ``mamba-ssm``.
    It runs on CPU, MPS, and CUDA (no custom kernels required).

    Args:
        input_size: Number of input features.
        d_model: Internal model dimension.
        d_state: SSM state dimension per block.
        n_layers: Number of stacked Mamba blocks.
        output_size: Number of outputs (1 for runoff).
        head_hidden: Hidden dimension in the output MLP head.
                     Defaults to *d_model*.
    """

    def __init__(
        self,
        input_size: int,
        d_model: int = 32,
        d_state: int = 16,
        n_layers: int = 2,
        output_size: int = 1,
        head_hidden: Optional[int] = None,
    ):
        super().__init__()
        head_hidden = head_hidden or d_model
        self.input_proj = nn.Linear(input_size, d_model)
        self.layers = nn.ModuleList([
            MambaBlock(d_model, d_state=d_state)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, head_hidden),
            nn.ReLU(),
            nn.Linear(head_hidden, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_size)
        Returns:
            (batch, output_size)
        """
        x = self.input_proj(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.head(x[:, -1, :])  # last time step


class SimpleSSMForecaster(nn.Module):
    """
    SSM wrapped with an output head for single-step runoff prediction.

    Runs the SimpleSSM over the input sequence, then takes the last hidden
    state and projects it to a scalar prediction.

    Args:
        input_size: Number of input features.
        state_size: SSM hidden state dimension.
        output_size: Number of outputs (1 for runoff).
    """

    def __init__(self, input_size: int, state_size: int, output_size: int = 1):
        super().__init__()
        self.ssm = SimpleSSM(input_size, state_size, state_size)
        self.head = nn.Sequential(
            nn.Linear(state_size, 32),
            nn.ReLU(),
            nn.Linear(32, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_size)
        Returns:
            (batch, output_size)
        """
        ssm_out = self.ssm(x)           # (batch, seq_len, state_size)
        last = ssm_out[:, -1, :]         # (batch, state_size)
        return self.head(last)           # (batch, output_size)
