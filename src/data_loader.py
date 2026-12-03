"""
Data loading and preprocessing for CAMELS-CH hydrological data.

Handles downloading, loading, splitting, normalizing, and creating
PyTorch-compatible datasets for both tabular (XGBoost) and sequential
(LSTM/Transformer) models.

CAMELS-CH reference:
    Hoege, M., et al. (2023). CAMELS-CH: hydro-meteorological time series
    and landscape attributes for 331 catchments in hydrologic Switzerland.
    ESSD, 15, 5755-5784. https://doi.org/10.5194/essd-15-5755-2023
    Data: https://doi.org/10.5281/zenodo.7784632
"""

from pathlib import Path
from typing import Optional

import camelsch
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# CAMELS-CH Zenodo download URL (concept DOI resolves to latest version)
CAMELS_CH_URL = "https://zenodo.org/api/records/15025258/files/camels_ch.zip/content"

# Default forcing variables used as model inputs
# Note: In CAMELS-CH, precipitation and temperature are observation-based;
# PET comes from PREVAH simulation (column "pet_sim" in raw data, aliased
# to "pet" by load_camels_ch_timeseries for convenience).
DEFAULT_FORCING_VARS = [
    "precipitation",
    "temperature_mean",
    "temperature_min",
    "temperature_max",
    "pet",  # potential evapotranspiration (aliased from pet_sim)
]

# Default target variable
DEFAULT_TARGET = "discharge_spec"  # specific discharge (mm/day)

# Temporal split defaults
DEFAULT_TRAIN_END = "2005-12-31"
DEFAULT_VAL_END = "2010-12-31"
# Test: everything after val_end

# Standard sequence length for LSTM/Transformer models (days)
DEFAULT_SEQ_LENGTH = 365

# ---------------------------------------------------------------------------
# Download & I/O
# ---------------------------------------------------------------------------


def download_camels_ch(
    data_dir: Path,
    url: str = CAMELS_CH_URL,
    force: bool = False,
) -> Path:
    """
    Download and extract CAMELS-CH dataset.

    Thin wrapper around :func:`camelsch.download_camels_ch`.

    Args:
        data_dir: Root data directory (e.g., ``data/raw``).
        url: URL of the CAMELS-CH zip file.
        force: Re-download even if data already exists.

    Returns:
        Path to the extracted dataset directory.
    """
    dest = Path(data_dir) / "CAMELS_CH"
    return camelsch.download_camels_ch(dest=dest, url=url, force=force)


def load_camels_ch_attributes(data_dir: Path) -> pd.DataFrame:
    """
    Load CAMELS-CH catchment attributes (static features).

    Thin wrapper around :func:`camelsch.load_attributes`.

    Args:
        data_dir: Path to extracted CAMELS_CH directory.

    Returns:
        DataFrame of catchment attributes, indexed by basin_id.
    """
    df = camelsch.load_attributes(Path(data_dir))
    # camelsch uses "gauge_id" as index name; normalize to "basin_id"
    df.index.name = "basin_id"
    return df


def load_camels_ch_timeseries(
    data_dir: Path,
    basin_ids: Optional[list] = None,
    forcing_vars: Optional[list] = None,
    target_var: str = DEFAULT_TARGET,
) -> dict:
    """
    Load CAMELS-CH time series data for selected basins.

    Thin wrapper around :func:`camelsch.load_timeseries`.

    Args:
        data_dir: Path to extracted CAMELS_CH directory.
        basin_ids: List of basin IDs to load. If None, loads all available.
        forcing_vars: List of forcing variable names (unused, kept for
            backward compatibility -- camelsch loads all variables).
        target_var: Target variable name (unused, kept for backward compatibility).

    Returns:
        Dictionary mapping basin_id -> DataFrame with datetime index,
        forcing columns, and target column.
    """
    basin_data = camelsch.load_timeseries(Path(data_dir), basin_ids=basin_ids)
    print(f"Loaded time series for {len(basin_data)} basins")
    return basin_data


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


def temporal_split(
    df: pd.DataFrame,
    train_end: str = DEFAULT_TRAIN_END,
    val_end: str = DEFAULT_VAL_END,
) -> dict:
    """
    Split time series into train/validation/test by date.

    This is the standard approach for hydrological time series:
    past for training, recent for validation/testing.

    Args:
        df: DataFrame with datetime index.
        train_end: Last date of training period (inclusive).
        val_end: Last date of validation period (inclusive).

    Returns:
        Dict with keys 'train', 'val', 'test', each a DataFrame.
    """
    train = df.loc[:train_end]
    through_val = df.loc[:val_end]
    val = through_val.iloc[len(train):]
    test = df.iloc[len(through_val):]
    return {"train": train, "val": val, "test": test}


def spatial_split(
    basin_ids: list,
    test_fraction: float = 0.2,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> dict:
    """
    Split basins into train/validation/test groups (leave-basin-out).

    Args:
        basin_ids: List of all basin IDs.
        test_fraction: Fraction of basins for testing.
        val_fraction: Fraction of basins for validation.
        seed: Random seed for reproducibility.

    Returns:
        Dict with keys 'train', 'val', 'test', each a list of basin IDs.
    """
    rng = np.random.RandomState(seed)
    ids = np.array(basin_ids)
    rng.shuffle(ids)

    n = len(ids)
    n_test = max(1, int(n * test_fraction))
    n_val = max(1, int(n * val_fraction))

    test_ids = ids[:n_test].tolist()
    val_ids = ids[n_test : n_test + n_val].tolist()
    train_ids = ids[n_test + n_val :].tolist()

    return {"train": train_ids, "val": val_ids, "test": test_ids}


# ---------------------------------------------------------------------------
# Feature engineering (tabular models like XGBoost)
# ---------------------------------------------------------------------------


def _on_daily_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex dated observations to a complete calendar without filling gaps."""
    days = df.index.normalize()
    if days.hasnans or not days.is_monotonic_increasing or days.has_duplicates:
        raise ValueError("Daily modelling requires sorted, nonmissing dates with at most one row per day.")
    calendar = pd.date_range(days[0], days[-1], freq="D") if len(days) else days
    return df.set_axis(days).reindex(calendar.rename(days.name))


def create_tabular_features(
    df: pd.DataFrame,
    forcing_vars: Optional[list] = None,
    target_var: str = DEFAULT_TARGET,
    lags: Optional[list] = None,
    rolling_windows: Optional[list] = None,
    api_decay: float = 0.9,
) -> pd.DataFrame:
    """
    Create tabular feature matrix for tree-based models (XGBoost).

    Generates lagged features, rolling statistics, and calendar features
    from the time series.

    Args:
        df: DataFrame with forcing/target columns. A DatetimeIndex places lag
            and rolling features on a daily calendar.
        forcing_vars: Forcing variable columns to use.
        target_var: Target variable column.
        lags: List of lag days to create features for.
              Default: [1, 2, 3, 5, 7, 14, 30].
        rolling_windows: List of rolling window sizes (days).
              Default: [3, 7, 14, 30].
        api_decay: Decay coefficient for the Antecedent Precipitation Index.
              Typical range 0.85-0.98.  Lower values (faster decay) suit
              flashy catchments with short memory; higher values (slower
              decay) suit catchments with significant baseflow.  Physically
              related to the recession constant *k* of the catchment.
              Default: 0.9.

    Returns:
        DataFrame with engineered features and target column.
    """
    forcing_vars = forcing_vars or DEFAULT_FORCING_VARS
    lags = lags or [1, 2, 3, 5, 7, 14, 30]
    rolling_windows = rolling_windows or [3, 7, 14, 30]

    # Use only columns that exist in the data
    available_vars = [v for v in forcing_vars if v in df.columns]
    if not available_vars:
        raise ValueError(
            f"None of the forcing variables {forcing_vars} found in columns {df.columns.tolist()}"
        )

    if isinstance(df.index, pd.DatetimeIndex):
        df = _on_daily_calendar(df)
    result = df[available_vars].copy()

    # Target
    if target_var in df.columns:
        result[target_var] = df[target_var]

    # Calendar features (day of year, month)
    if isinstance(df.index, pd.DatetimeIndex):
        result["day_of_year"] = df.index.dayofyear
        result["month"] = df.index.month
        # Cyclical encoding for day_of_year
        result["doy_sin"] = np.sin(2 * np.pi * result["day_of_year"] / 365.25)
        result["doy_cos"] = np.cos(2 * np.pi * result["day_of_year"] / 365.25)

    # Lagged features
    for var in available_vars:
        for lag in lags:
            result[f"{var}_lag{lag}"] = df[var].shift(lag)

    # Rolling statistics
    for var in available_vars:
        for window in rolling_windows:
            result[f"{var}_roll_mean_{window}d"] = df[var].rolling(window).mean()
            result[f"{var}_roll_std_{window}d"] = df[var].rolling(window).std()

    # Antecedent precipitation index (simple exponential decay)
    if "precipitation" in df.columns:
        api = df["precipitation"].copy()
        for i in range(1, 30):
            api += df["precipitation"].shift(i) * (api_decay ** i)
        result["api_30d"] = api

    # Drop rows with NaN from lag/rolling operations
    result = result.dropna()

    return result


# ---------------------------------------------------------------------------
# Sequence creation (LSTM / Transformer)
# ---------------------------------------------------------------------------


def create_sequences(
    df: pd.DataFrame,
    forcing_vars: Optional[list] = None,
    target_var: str = DEFAULT_TARGET,
    seq_length: int = DEFAULT_SEQ_LENGTH,
    stride: int = 1,
    forecast_horizon: int = 0,
) -> tuple:
    """
    Create sliding-window sequences on a daily calendar for LSTM/Transformer models.

    Keep only windows with finite forcing values on every input day and a
    finite target on the specified target day. Missing rows remain gaps on
    the calendar. Columns outside the selected inputs and target are ignored.

    Args:
        df: DataFrame with a sorted DatetimeIndex and at most one row per day.
        forcing_vars: List of forcing variable column names.
        target_var: Target variable column name.
        seq_length: Number of timesteps in each input sequence.
        stride: Step size between consecutive sequences.
        forecast_horizon: Number of days ahead to predict.  ``0`` means the
            target is on the last day of the input window (same-day simulation).
            ``1`` means the next calendar day.

    Returns:
        Tuple of (X, y, dates) where:
            X: np.ndarray of shape (n_samples, seq_length, n_features)
            y: np.ndarray of shape (n_samples,) — target at the forecast time
            dates: list of dates corresponding to each target
    """
    forcing_vars = forcing_vars or DEFAULT_FORCING_VARS
    available_vars = [v for v in forcing_vars if v in df.columns]
    if not available_vars:
        raise ValueError(f"None of {forcing_vars} found in DataFrame columns.")
    if target_var not in df.columns:
        raise ValueError(f"Target '{target_var}' not found in DataFrame columns.")

    if seq_length < 1 or stride < 1 or forecast_horizon < 0:
        raise ValueError("Use a positive sequence length and stride, and a nonnegative forecast horizon.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Daily sequences require a DatetimeIndex.")
    daily = _on_daily_calendar(df)
    features = daily[available_vars].to_numpy(dtype=np.float32, na_value=np.nan)
    targets = daily[target_var].to_numpy(dtype=np.float32, na_value=np.nan)
    valid_inputs = np.isfinite(features).all(axis=1)
    valid_targets = np.isfinite(targets)

    X_list, y_list, date_list = [], [], []
    n_starts = len(daily) - seq_length - forecast_horizon + 1
    for start in range(0, n_starts, stride):
        end = start + seq_length
        target_idx = end - 1 + forecast_horizon
        if valid_targets[target_idx] and valid_inputs[start:end].all():
            X_list.append(features[start:end])
            y_list.append(targets[target_idx])
            date_list.append(daily.index[target_idx])

    X = np.array(X_list, dtype=np.float32).reshape(-1, seq_length, len(available_vars))
    y = np.array(y_list, dtype=np.float32)
    return X, y, date_list


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


class Normalizer:
    """
    Feature normalization with fit/transform interface.

    Supports per-feature z-score normalization (standard) and
    log-transformation for skewed variables like discharge or precipitation.

    When using ``log_zscore``, the *log_columns* parameter controls which
    columns receive the log transform.  Columns not in *log_columns* are
    z-scored directly (no log).  This avoids applying log to variables like
    temperature where it makes no physical sense.
    """

    def __init__(
        self,
        method: str = "zscore",
        log_columns: Optional[list[int]] = None,
    ):
        """
        Args:
            method: 'zscore' for standard normalization, 'log_zscore' for
                    log-transform then zscore on selected columns.
            log_columns: Column indices that should be log-transformed when
                         ``method="log_zscore"``.  If *None* **and**
                         ``method="log_zscore"``, **all** columns are
                         log-transformed (backward-compatible default).
                         Ignored when ``method="zscore"``.
        """
        self.method = method
        self.log_columns = log_columns
        self.mean_ = None
        self.std_ = None
        self.fitted = False

    def _apply_log(self, data: np.ndarray) -> np.ndarray:
        """Apply log1p to the selected columns only."""
        if self.method != "log_zscore":
            return data
        result = data.copy()
        if self.log_columns is None:
            # Backward compat: log all columns
            result = np.log1p(np.maximum(result, 0))
        else:
            for col in self.log_columns:
                result[..., col] = np.log1p(np.maximum(result[..., col], 0))
        return result

    def _invert_log(self, data: np.ndarray) -> np.ndarray:
        """Reverse log1p on the selected columns only."""
        if self.method != "log_zscore":
            return data
        result = data.copy()
        if self.log_columns is None:
            result = np.expm1(result)
        else:
            for col in self.log_columns:
                result[..., col] = np.expm1(result[..., col])
        return result

    def fit(self, data: np.ndarray) -> "Normalizer":
        """Compute normalization statistics from data."""
        transformed = self._apply_log(data)
        self.mean_ = np.nanmean(transformed, axis=0)
        self.std_ = np.nanstd(transformed, axis=0)
        # Avoid division by zero
        self.std_ = np.where(self.std_ == 0, 1.0, self.std_)
        self.fitted = True
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Apply normalization."""
        if not self.fitted:
            raise RuntimeError("Normalizer has not been fitted. Call fit() first.")
        result = self._apply_log(data).astype(np.float32)
        return (result - self.mean_) / self.std_

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Reverse normalization."""
        if not self.fitted:
            raise RuntimeError("Normalizer has not been fitted. Call fit() first.")
        result = data * self.std_ + self.mean_
        return self._invert_log(result)

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)


# ---------------------------------------------------------------------------
# PyTorch Datasets
# ---------------------------------------------------------------------------


class RunoffSequenceDataset(Dataset):
    """
    PyTorch Dataset for sequential (LSTM/Transformer) runoff forecasting.

    Each sample is a (sequence, target) pair where sequence contains
    forcing data over a time window and target is discharge at the final timestep.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        static_features: Optional[np.ndarray] = None,
    ):
        """
        Args:
            X: Input sequences, shape (n_samples, seq_length, n_features).
            y: Targets, shape (n_samples,).
            static_features: Optional static catchment attributes,
                             shape (n_samples, n_static). Broadcast from a single
                             vector if shape is (n_static,).
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

        if static_features is not None:
            if static_features.ndim == 1:
                # Single basin: broadcast to all samples
                static_features = np.tile(static_features, (len(X), 1))
            self.static = torch.tensor(static_features, dtype=torch.float32)
        else:
            self.static = None

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple:
        if self.static is not None:
            return self.X[idx], self.static[idx], self.y[idx]
        return self.X[idx], self.y[idx]


class RunoffTabularDataset(Dataset):
    """
    PyTorch Dataset for tabular (XGBoost-style) runoff forecasting.

    Wraps a feature matrix and target vector for use with DataLoader.
    """

    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> tuple:
        return self.features[idx], self.targets[idx]


# ---------------------------------------------------------------------------
# Prediction I/O (standard format for cross-notebook comparison)
# ---------------------------------------------------------------------------


def save_predictions(
    basin_ids: np.ndarray,
    dates: np.ndarray,
    observed: np.ndarray,
    predicted: np.ndarray,
    split: np.ndarray,
    model_name: str,
    output_dir: Path = Path("outputs/predictions"),
    *,
    dataset: str | None = None,
    lead_days: int | None = None,
) -> Path:
    """
    Save model predictions in the standard format for the grand comparison (NB14).

    Args:
        basin_ids: Array of basin IDs for each prediction.
        dates: Array of dates for each prediction.
        observed: Array of observed discharge values.
        predicted: Array of predicted discharge values.
        split: Array of split labels ('train', 'val', 'test').
        model_name: Name of the model (used in filename).
        output_dir: Directory to save predictions.
        dataset: Identity of the observation dataset used for verification.
        lead_days: Verification lead in days. Use 0 for same-day simulation
            driven by observed meteorology.

    Returns:
        Path to the saved file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(
        {
            "basin_id": basin_ids,
            "date": pd.to_datetime(dates),
            "observed": observed,
            "predicted": predicted,
            "split": split,
        }
    )
    if dataset is not None:
        df.attrs["dataset"] = dataset
    if lead_days is not None:
        df.attrs["lead_days"] = lead_days
    filepath = output_dir / f"{model_name}.parquet"
    df.to_parquet(filepath, index=False)
    print(f"Predictions saved to {filepath}")
    return filepath


def load_predictions(
    model_name: str,
    output_dir: Path = Path("outputs/predictions"),
) -> pd.DataFrame:
    """
    Load predictions for a specific model.

    Args:
        model_name: Name of the model.
        output_dir: Directory containing prediction files.

    Returns:
        DataFrame with columns: basin_id, date, observed, predicted, split.
    """
    filepath = Path(output_dir) / f"{model_name}.parquet"
    if not filepath.exists():
        raise FileNotFoundError(f"No predictions found for '{model_name}' at {filepath}")
    df = pd.read_parquet(filepath)
    required = {"basin_id", "date", "observed", "predicted", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"{filepath.name} is not a point prediction file.")
    return df


def processed_dataset(timeseries: dict[str, pd.DataFrame]) -> str | None:
    """Read provenance shared by all of the processed basins used by a model."""
    sources = {frame.attrs.get("dataset") for frame in timeseries.values()}
    return sources.pop() if len(sources) == 1 else None


def list_available_predictions(
    output_dir: Path = Path("outputs/predictions"),
) -> list:
    """
    List all model names that have saved predictions.

    Args:
        output_dir: Directory containing prediction files.

    Returns:
        List of model name strings.
    """
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return []
    return [f.stem for f in sorted(output_dir.glob("*.parquet"))]
