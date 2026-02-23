"""
Hydrological evaluation metrics for runoff forecasting.

This module provides standard metrics used in hydrology for evaluating
model performance, including Nash-Sutcliffe Efficiency, Kling-Gupta Efficiency,
and flow duration curve analysis.

All functions accept numpy arrays and handle NaN values gracefully.
"""

import numpy as np
from typing import Optional


def nse(observed: np.ndarray, predicted: np.ndarray) -> float:
    """
    Nash-Sutcliffe Efficiency (NSE).

    NSE = 1 - sum((obs - pred)^2) / sum((obs - mean(obs))^2)

    Range: (-inf, 1]. NSE=1 is perfect, NSE=0 is as good as predicting the mean,
    NSE<0 means worse than the mean.

    Args:
        observed: Array of observed streamflow values.
        predicted: Array of predicted streamflow values.

    Returns:
        NSE value (float).
    """
    obs, pred = _mask_valid(observed, predicted)
    if len(obs) == 0:
        return np.nan
    denominator = np.sum((obs - np.mean(obs)) ** 2)
    if denominator == 0:
        return np.nan
    return 1.0 - np.sum((obs - pred) ** 2) / denominator


def nse_log(observed: np.ndarray, predicted: np.ndarray, epsilon: float = 0.01) -> float:
    """
    Nash-Sutcliffe Efficiency on log-transformed flows.

    Emphasizes low-flow performance by applying log transform before computing NSE.
    A small epsilon is added to avoid log(0).

    Args:
        observed: Array of observed streamflow values.
        predicted: Array of predicted streamflow values.
        epsilon: Small constant added before log transform.

    Returns:
        NSE of log-transformed flows.
    """
    obs, pred = _mask_valid(observed, predicted)
    if len(obs) == 0:
        return np.nan
    log_obs = np.log(obs + epsilon)
    log_pred = np.log(np.maximum(pred, 0) + epsilon)
    return nse(log_obs, log_pred)


def kge(observed: np.ndarray, predicted: np.ndarray) -> dict:
    """
    Kling-Gupta Efficiency (KGE) with decomposition.

    KGE = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)

    Where:
        r = Pearson correlation coefficient
        alpha = std(pred) / std(obs)  (variability ratio)
        beta = mean(pred) / mean(obs) (bias ratio)

    Args:
        observed: Array of observed streamflow values.
        predicted: Array of predicted streamflow values.

    Returns:
        Dictionary with keys: 'kge', 'r', 'alpha', 'beta'.
    """
    obs, pred = _mask_valid(observed, predicted)
    if len(obs) < 2:
        return {"kge": np.nan, "r": np.nan, "alpha": np.nan, "beta": np.nan}

    mean_obs = np.mean(obs)
    mean_pred = np.mean(pred)

    if mean_obs == 0 or np.std(obs) == 0:
        return {"kge": np.nan, "r": np.nan, "alpha": np.nan, "beta": np.nan}

    r = np.corrcoef(obs, pred)[0, 1]
    alpha = np.std(pred) / np.std(obs)
    beta = mean_pred / mean_obs

    kge_val = 1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return {"kge": kge_val, "r": r, "alpha": alpha, "beta": beta}


def pbias(observed: np.ndarray, predicted: np.ndarray) -> float:
    """
    Percent bias (PBIAS).

    PBIAS = 100 * sum(pred - obs) / sum(obs)

    Positive values indicate overestimation, negative indicate underestimation.
    Optimal value is 0.

    Args:
        observed: Array of observed streamflow values.
        predicted: Array of predicted streamflow values.

    Returns:
        Percent bias value.
    """
    obs, pred = _mask_valid(observed, predicted)
    if len(obs) == 0 or np.sum(obs) == 0:
        return np.nan
    return 100.0 * np.sum(pred - obs) / np.sum(obs)


def rmse(observed: np.ndarray, predicted: np.ndarray) -> float:
    """
    Root Mean Squared Error.

    Args:
        observed: Array of observed streamflow values.
        predicted: Array of predicted streamflow values.

    Returns:
        RMSE value.
    """
    obs, pred = _mask_valid(observed, predicted)
    if len(obs) == 0:
        return np.nan
    return np.sqrt(np.mean((obs - pred) ** 2))


def mae(observed: np.ndarray, predicted: np.ndarray) -> float:
    """
    Mean Absolute Error.

    Args:
        observed: Array of observed streamflow values.
        predicted: Array of predicted streamflow values.

    Returns:
        MAE value.
    """
    obs, pred = _mask_valid(observed, predicted)
    if len(obs) == 0:
        return np.nan
    return np.mean(np.abs(obs - pred))


def peak_flow_error(observed: np.ndarray, predicted: np.ndarray, top_n: int = 10) -> float:
    """
    Mean percent error for the top-N peak flow events.

    Args:
        observed: Array of observed streamflow values.
        predicted: Array of predicted streamflow values.
        top_n: Number of highest flow events to consider.

    Returns:
        Mean percent error for peak flows.
    """
    obs, pred = _mask_valid(observed, predicted)
    if len(obs) < top_n:
        return np.nan
    peak_indices = np.argsort(obs)[-top_n:]
    obs_peaks = obs[peak_indices]
    pred_peaks = pred[peak_indices]
    # Avoid division by zero
    mask = obs_peaks > 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs(pred_peaks[mask] - obs_peaks[mask]) / obs_peaks[mask]) * 100.0


def flow_duration_curve(values: np.ndarray) -> tuple:
    """
    Compute flow duration curve (FDC).

    Args:
        values: Array of streamflow values.

    Returns:
        Tuple of (exceedance_probabilities, sorted_flows).
        Exceedance probabilities range from ~0 to ~1.
    """
    valid = values[~np.isnan(values)]
    sorted_flows = np.sort(valid)[::-1]
    n = len(sorted_flows)
    exceedance = np.arange(1, n + 1) / (n + 1)
    return exceedance, sorted_flows


def fdc_error(observed: np.ndarray, predicted: np.ndarray, segments: Optional[list] = None) -> dict:
    """
    Flow duration curve error between observed and predicted.

    Computes the mean absolute error of FDCs across specified exceedance
    probability segments (e.g., high flows, mid flows, low flows).

    Args:
        observed: Array of observed streamflow values.
        predicted: Array of predicted streamflow values.
        segments: List of (start, end) exceedance probability tuples.
                  Default: [(0, 0.1), (0.1, 0.9), (0.9, 1.0)] for
                  high, mid, and low flow segments.

    Returns:
        Dictionary with segment-wise FDC errors.
    """
    if segments is None:
        segments = [(0.0, 0.1), (0.1, 0.9), (0.9, 1.0)]

    obs, pred = _mask_valid(observed, predicted)
    if len(obs) == 0:
        return {f"fdc_{s[0]:.1f}_{s[1]:.1f}": np.nan for s in segments}

    exc_obs, fdc_obs = flow_duration_curve(obs)
    exc_pred, fdc_pred = flow_duration_curve(pred)

    # Interpolate predicted FDC to observed exceedance probabilities
    fdc_pred_interp = np.interp(exc_obs, np.sort(exc_pred), fdc_pred[np.argsort(exc_pred)])

    result = {}
    for start, end in segments:
        mask = (exc_obs >= start) & (exc_obs < end)
        if mask.sum() == 0:
            result[f"fdc_{start:.1f}_{end:.1f}"] = np.nan
        else:
            denom = np.mean(fdc_obs[mask]) if np.mean(fdc_obs[mask]) > 0 else 1.0
            result[f"fdc_{start:.1f}_{end:.1f}"] = np.mean(np.abs(fdc_obs[mask] - fdc_pred_interp[mask])) / denom
    return result


def water_balance_error(observed: np.ndarray, predicted: np.ndarray) -> float:
    """
    Water balance error: relative difference in total volume.

    WBE = (sum(pred) - sum(obs)) / sum(obs) * 100

    Similar to PBIAS but specifically framed as a water balance check.

    Args:
        observed: Array of observed streamflow values.
        predicted: Array of predicted streamflow values.

    Returns:
        Water balance error as percentage.
    """
    return pbias(observed, predicted)


def compute_all_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict:
    """
    Compute all standard hydrological metrics.

    Args:
        observed: Array of observed streamflow values.
        predicted: Array of predicted streamflow values.

    Returns:
        Dictionary of all computed metrics.
    """
    kge_result = kge(observed, predicted)
    fdc_result = fdc_error(observed, predicted)

    metrics = {
        "nse": nse(observed, predicted),
        "nse_log": nse_log(observed, predicted),
        "kge": kge_result["kge"],
        "kge_r": kge_result["r"],
        "kge_alpha": kge_result["alpha"],
        "kge_beta": kge_result["beta"],
        "pbias": pbias(observed, predicted),
        "rmse": rmse(observed, predicted),
        "mae": mae(observed, predicted),
        "peak_error_top10": peak_flow_error(observed, predicted, top_n=10),
        "water_balance_error": water_balance_error(observed, predicted),
    }
    metrics.update(fdc_result)
    return metrics


def _mask_valid(observed: np.ndarray, predicted: np.ndarray) -> tuple:
    """Remove NaN values from both arrays (pairwise)."""
    obs = np.asarray(observed, dtype=float).ravel()
    pred = np.asarray(predicted, dtype=float).ravel()
    mask = ~(np.isnan(obs) | np.isnan(pred))
    return obs[mask], pred[mask]
