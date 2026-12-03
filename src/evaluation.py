"""
Model evaluation and comparison utilities for hydrological forecasting.

This module provides tools for evaluating and comparing multiple hydrological
models, including per-basin metric computation, multi-model comparison tables,
bootstrap confidence intervals, statistical significance tests, and temporal
robustness analysis.

It builds on ``src.metrics`` which provides the core metric functions (NSE, KGE,
RMSE, etc.) and uses the standard prediction format established in
``src.data_loader`` (parquet files with columns: basin_id, date, observed,
predicted, split).

Typical usage in a comparison notebook::

    from src.evaluation import compare_models, bootstrap_confidence_intervals

    # Compare all saved models on the test split
    comparison = compare_models("outputs/predictions/")
    print(comparison)

    # Get confidence intervals for a single model
    ci = bootstrap_confidence_intervals(observed, predicted)
    print(f"NSE: {ci['nse_mean']:.3f} [{ci['nse_lower']:.3f}, {ci['nse_upper']:.3f}]")
"""

from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import pandas as pd
from scipy import stats

from src.metrics import compute_all_metrics, kge, nse


# ---------------------------------------------------------------------------
# Per-basin evaluation
# ---------------------------------------------------------------------------


def evaluate_model(
    observed: np.ndarray,
    predicted: np.ndarray,
    basin_ids: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Compute all hydrological metrics, optionally grouped by basin.

    When ``basin_ids`` is provided, metrics are computed independently for
    each unique basin and the result has one row per basin.  When omitted,
    metrics are computed on the full arrays and the result has a single row
    labelled ``"overall"``.

    Args:
        observed: 1-D array of observed streamflow values.
        predicted: 1-D array of predicted streamflow values (same length as
            *observed*).
        basin_ids: Optional 1-D array of basin identifiers, same length as
            *observed*.  If provided, metrics are computed per basin.

    Returns:
        DataFrame with one row per basin (or a single ``"overall"`` row) and
        one column per metric.

    Raises:
        ValueError: If input arrays have mismatched lengths or are empty.

    Example::

        >>> import numpy as np
        >>> from src.evaluation import evaluate_model
        >>> obs = np.array([1.0, 2.0, 3.0, 4.0])
        >>> pred = np.array([1.1, 2.1, 2.9, 4.2])
        >>> df = evaluate_model(obs, pred)
        >>> df.index.tolist()
        ['overall']
    """
    observed = np.asarray(observed, dtype=float).ravel()
    predicted = np.asarray(predicted, dtype=float).ravel()

    if len(observed) == 0:
        raise ValueError("observed array is empty.")
    if len(observed) != len(predicted):
        raise ValueError(
            f"Length mismatch: observed has {len(observed)} values, "
            f"predicted has {len(predicted)}."
        )

    if basin_ids is not None:
        basin_ids = np.asarray(basin_ids).ravel()
        if len(basin_ids) != len(observed):
            raise ValueError(
                f"Length mismatch: basin_ids has {len(basin_ids)} values, "
                f"but observed/predicted have {len(observed)}."
            )
        return _evaluate_per_basin(observed, predicted, basin_ids)

    # Overall evaluation (no basin grouping)
    metrics = compute_all_metrics(observed, predicted)
    df = pd.DataFrame([metrics])
    df.index = pd.Index(["overall"], name="basin_id")
    return df


def _evaluate_per_basin(
    observed: np.ndarray,
    predicted: np.ndarray,
    basin_ids: np.ndarray,
) -> pd.DataFrame:
    """Compute metrics independently for each unique basin."""
    unique_basins = np.unique(basin_ids)
    rows = []
    for bid in unique_basins:
        mask = basin_ids == bid
        obs_basin = observed[mask]
        pred_basin = predicted[mask]
        # Skip basins with insufficient data (need >=2 points for
        # correlation-based metrics like KGE)
        if len(obs_basin) < 2:
            metrics_row = {"basin_id": bid}
            # Return NaN for all metrics
            dummy = compute_all_metrics(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
            metrics_row.update({k: np.nan for k in dummy})
            rows.append(metrics_row)
            continue
        metrics = compute_all_metrics(obs_basin, pred_basin)
        metrics_row = {"basin_id": bid}
        metrics_row.update(metrics)
        rows.append(metrics_row)

    df = pd.DataFrame(rows)
    df = df.set_index("basin_id")
    return df


# ---------------------------------------------------------------------------
# Multi-model comparison
# ---------------------------------------------------------------------------


def align_test_predictions(
    predictions: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Keep shared test basin–dates with finite values and matching observations."""
    keys = ["basin_id", "date"]
    indexed = {}
    common = None
    for name, frame in predictions.items():
        test = frame.loc[frame["split"].eq("test")].copy()
        test["basin_id"] = test["basin_id"].astype("string")
        test["date"] = pd.to_datetime(test["date"], errors="coerce", utc=True).dt.tz_localize(None)
        for column in ("observed", "predicted"):
            test[column] = pd.to_numeric(test[column], errors="coerce")
        test = test.loc[np.isfinite(test[["observed", "predicted"]]).all(axis=1)]
        test = test.dropna(subset=keys).set_index(keys)
        if test.index.has_duplicates:
            raise ValueError(f"{name} has duplicate test basin–dates.")
        indexed[name] = test
        common = test.index if common is None else common.intersection(test.index)

    if common is None or common.empty:
        return {}
    reference = next(iter(indexed.values())).loc[common, "observed"]
    consistent = np.logical_and.reduce(
        [np.isclose(frame.loc[common, "observed"], reference, atol=1e-6) for frame in indexed.values()]
    )
    common = common[consistent].sort_values()
    if common.empty:
        return {}
    return {
        name: frame.loc[common].assign(observed=reference.loc[common]).reset_index()
        for name, frame in indexed.items()
    }


def select_aligned_predictions(
    predictions: dict[str, pd.DataFrame], min_rows: int = 30,
) -> dict[str, pd.DataFrame]:
    """Add models in order of preference while retaining enough shared test rows."""
    selected = {}
    aligned = {}
    for name, frame in predictions.items():
        try:
            candidate = align_test_predictions({**selected, name: frame})
        except ValueError as error:
            print(f"Skipping {name}: {error}")
            continue
        if candidate and len(candidate[name]) >= min_rows:
            selected[name] = frame
            aligned = candidate
    return aligned


def compare_models(
    prediction_dir: Union[str, Path] = "outputs/predictions/",
    aggregate: str = "median_of_basins",
) -> pd.DataFrame:
    """
    Load predictions from all available models and compare their test-set metrics.

    Each parquet file in *prediction_dir* is expected to follow the standard
    format produced by :func:`src.data_loader.save_predictions`::

        basin_id | date | observed | predicted | split

    Only rows with ``split == "test"`` are used for evaluation.

    Args:
        prediction_dir: Path to the directory containing prediction parquet
            files.  Each file's stem is used as the model name.
        aggregate: How to aggregate across basins.

            - ``"median_of_basins"`` (default): compute metrics per basin
              first, then report the median.  This is the standard in
              large-sample hydrology (Kratzert et al., 2019) and avoids
              basins with more data points dominating the result.
            - ``"pooled"``: concatenate all predictions and compute a single
              metric over the pooled set.

    Returns:
        DataFrame with one row per model and metric columns.  The index is the
        model name.

    Raises:
        FileNotFoundError: If *prediction_dir* does not exist.
        ValueError: If no valid prediction files are found or *aggregate* is
            invalid.

    Example::

        >>> comparison = compare_models("outputs/predictions/")
        >>> print(comparison[["nse", "kge", "rmse"]].round(3))
    """
    if aggregate not in ("pooled", "median_of_basins"):
        raise ValueError(
            f"aggregate must be 'pooled' or 'median_of_basins', got '{aggregate}'"
        )

    prediction_dir = Path(prediction_dir)
    if not prediction_dir.exists():
        raise FileNotFoundError(
            f"Prediction directory not found: {prediction_dir}"
        )

    parquet_files = sorted(prediction_dir.glob("*.parquet"))
    if not parquet_files:
        raise ValueError(
            f"No parquet prediction files found in {prediction_dir}"
        )

    rows = []
    for fpath in parquet_files:
        model_name = fpath.stem
        try:
            df = pd.read_parquet(fpath)
        except Exception as e:
            print(f"Warning: could not read {fpath.name}: {e}")
            continue

        # Validate expected columns
        required_cols = {"basin_id", "date", "observed", "predicted", "split"}
        if not required_cols.issubset(df.columns):
            missing = required_cols - set(df.columns)
            print(
                f"Warning: {model_name} is missing columns {missing}, skipping."
            )
            continue

        # Filter to test split
        test_df = df[df["split"] == "test"]
        if test_df.empty:
            print(f"Warning: {model_name} has no test-split data, skipping.")
            continue

        if aggregate == "median_of_basins":
            per_basin = _evaluate_per_basin(
                test_df["observed"].values,
                test_df["predicted"].values,
                test_df["basin_id"].values,
            )
            # Median across basins for each metric
            metrics = per_basin.median(numeric_only=True).to_dict()
        else:
            obs = test_df["observed"].values
            pred = test_df["predicted"].values
            metrics = compute_all_metrics(obs, pred)

        metrics["model"] = model_name
        metrics["n_basins"] = test_df["basin_id"].nunique()
        metrics["n_samples"] = len(test_df)
        rows.append(metrics)

    if not rows:
        raise ValueError(
            "No valid prediction files could be processed. "
            "Check that files have the expected columns: "
            f"{required_cols}"
        )

    result = pd.DataFrame(rows).set_index("model")
    # Move count columns to the end for readability
    count_cols = ["n_basins", "n_samples"]
    metric_cols = [c for c in result.columns if c not in count_cols]
    result = result[metric_cols + count_cols]
    return result


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------


def paired_nse_block_bootstrap(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    block_days: int = 30,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Estimate a 95% interval for mean per-basin NSE gain on fixed gauges.

    Use shared test dates complete across the included basins. Sample the same
    overlapping blocks of consecutive days for both models and every basin.
    Dates outside any full block are excluded from the estimate and interval.
    """
    if block_days < 2 or n_bootstrap < 2:
        raise ValueError("Use at least two days per block and at least two resamples.")

    matched = align_test_predictions({"baseline": baseline, "candidate": candidate})
    if not matched:
        raise ValueError("The models have no matching test observations.")

    reference = matched["baseline"].pivot(index="date", columns="basin_id", values="observed").dropna()
    dates = reference.index
    n_starts = len(dates) - block_days + 1
    if n_starts <= 0 or not dates.equals(dates.normalize()):
        raise ValueError(f"The comparison needs shared daily data and complete {block_days}-day blocks.")
    starts = np.flatnonzero(
        (dates[block_days - 1:] - dates[:n_starts]) == pd.Timedelta(days=block_days - 1)
    )
    blocks = starts[:, None] + np.arange(block_days)
    covered = np.unique(blocks)
    if len(covered) < 2 * block_days:
        raise ValueError(f"The comparison needs at least {2 * block_days} days in complete blocks.")

    observed = reference.to_numpy()
    squared_errors = []
    for frame in matched.values():
        predicted = frame.pivot(index="date", columns="basin_id", values="predicted")
        squared_errors.append((predicted.reindex_like(reference).to_numpy() - observed) ** 2)
    error_gain = squared_errors[0] - squared_errors[1]

    def mean_nse_gain(indices):
        sample = observed[indices]
        variance = sample.var(axis=0)
        if np.any(variance == 0):
            return np.nan
        # NSE(candidate) - NSE(baseline) uses the same denominator in each basin.
        return float(np.mean(error_gain[indices].mean(axis=0) / variance))

    estimate = mean_nse_gain(covered)
    if not np.isfinite(estimate):
        raise ValueError("NSE needs variable observed flows at every included basin.")
    rng = np.random.default_rng(seed)
    n_blocks = (len(covered) + block_days - 1) // block_days
    gains = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        block_ids = rng.integers(len(blocks), size=n_blocks)
        indices = blocks[block_ids].ravel()[:len(covered)]
        gains[i] = mean_nse_gain(indices)
    valid_gains = gains[np.isfinite(gains)]
    if len(valid_gains) < 2:
        raise ValueError("Too few resamples have variable flows at every included basin.")
    lower, upper = np.quantile(valid_gains, [0.025, 0.975])
    return {
        "gain": estimate,
        "lower": float(lower),
        "upper": float(upper),
        "days": len(covered),
        "basins": reference.shape[1],
        "valid_resamples": len(valid_gains),
    }


def bootstrap_confidence_intervals(
    observed: np.ndarray,
    predicted: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """
    Compute bootstrap confidence intervals for NSE and KGE.

    This resamples individual observed–predicted pairs and assumes they are
    independent. For comparing daily runoff simulations, use a paired
    block bootstrap to account for serial dependence.

    Resampling is performed *with replacement* on the paired
    (observed, predicted) values.  For each bootstrap sample the NSE and KGE
    are computed, giving a distribution from which the mean and percentile-based
    confidence interval are extracted.

    Args:
        observed: 1-D array of observed streamflow values.
        predicted: 1-D array of predicted streamflow values.
        n_bootstrap: Number of bootstrap iterations.
        ci: Confidence level (e.g. 0.95 for 95 %).
        seed: Random seed for reproducibility.

    Returns:
        Dictionary with keys:
            - ``nse_mean``, ``nse_lower``, ``nse_upper``
            - ``kge_mean``, ``kge_lower``, ``kge_upper``
            - ``n_bootstrap``, ``ci``

    Raises:
        ValueError: If input arrays are empty or have mismatched lengths.

    Example::

        >>> ci = bootstrap_confidence_intervals(obs, pred, n_bootstrap=500)
        >>> print(f"NSE: {ci['nse_mean']:.3f} "
        ...       f"[{ci['nse_lower']:.3f}, {ci['nse_upper']:.3f}]")
    """
    observed = np.asarray(observed, dtype=float).ravel()
    predicted = np.asarray(predicted, dtype=float).ravel()

    if len(observed) == 0:
        raise ValueError("observed array is empty.")
    if len(observed) != len(predicted):
        raise ValueError(
            f"Length mismatch: observed ({len(observed)}) vs "
            f"predicted ({len(predicted)})."
        )

    rng = np.random.RandomState(seed)
    n = len(observed)

    nse_values = np.full(n_bootstrap, np.nan)
    kge_values = np.full(n_bootstrap, np.nan)

    for i in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        obs_sample = observed[idx]
        pred_sample = predicted[idx]

        nse_values[i] = nse(obs_sample, pred_sample)
        kge_result = kge(obs_sample, pred_sample)
        kge_values[i] = kge_result["kge"]

    # Remove any NaN bootstrap samples (can occur with degenerate resamples)
    nse_valid = nse_values[~np.isnan(nse_values)]
    kge_valid = kge_values[~np.isnan(kge_values)]

    alpha = 1.0 - ci
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)

    return {
        "nse_mean": float(np.mean(nse_valid)) if len(nse_valid) > 0 else np.nan,
        "nse_lower": float(np.percentile(nse_valid, lower_pct)) if len(nse_valid) > 0 else np.nan,
        "nse_upper": float(np.percentile(nse_valid, upper_pct)) if len(nse_valid) > 0 else np.nan,
        "kge_mean": float(np.mean(kge_valid)) if len(kge_valid) > 0 else np.nan,
        "kge_lower": float(np.percentile(kge_valid, lower_pct)) if len(kge_valid) > 0 else np.nan,
        "kge_upper": float(np.percentile(kge_valid, upper_pct)) if len(kge_valid) > 0 else np.nan,
        "n_bootstrap": n_bootstrap,
        "ci": ci,
    }


# ---------------------------------------------------------------------------
# Statistical significance
# ---------------------------------------------------------------------------


def wilcoxon_test(
    metrics_a: np.ndarray,
    metrics_b: np.ndarray,
    alpha: float = 0.05,
) -> dict:
    """
    Paired Wilcoxon signed-rank test comparing two models' per-basin metrics.

    This non-parametric test evaluates whether two sets of paired metric values
    (e.g. per-basin NSE from model A vs. model B) come from the same
    distribution.  It is appropriate when the metric differences are not
    necessarily normally distributed.

    Args:
        metrics_a: 1-D array of per-basin metric values for model A.
        metrics_b: 1-D array of per-basin metric values for model B (same
            length and basin order as *metrics_a*).
        alpha: Significance level (default 0.05).

    Returns:
        Dictionary with keys:
            - ``statistic``: Wilcoxon test statistic.
            - ``p_value``: Two-sided p-value.
            - ``significant``: Boolean, True if p_value < *alpha*.
            - ``alpha``: The significance level used.
            - ``n_pairs``: Number of valid (non-tied) pairs.

    Raises:
        ValueError: If input arrays have mismatched lengths or fewer than 2
            valid (non-tied) pairs.

    Example::

        >>> result = wilcoxon_test(nse_model_a, nse_model_b)
        >>> if result["significant"]:
        ...     print(f"Models differ significantly (p={result['p_value']:.4f})")
    """
    metrics_a = np.asarray(metrics_a, dtype=float).ravel()
    metrics_b = np.asarray(metrics_b, dtype=float).ravel()

    if len(metrics_a) != len(metrics_b):
        raise ValueError(
            f"Length mismatch: metrics_a ({len(metrics_a)}) vs "
            f"metrics_b ({len(metrics_b)})."
        )

    # Remove pairs where both are NaN or values are identical (ties)
    diff = metrics_a - metrics_b
    valid_mask = ~np.isnan(diff) & (diff != 0.0)
    n_valid = valid_mask.sum()

    if n_valid < 2:
        raise ValueError(
            f"Wilcoxon test requires at least 2 non-tied pairs, "
            f"but only {n_valid} found. The models may produce identical "
            f"results or there is insufficient data."
        )

    statistic, p_value = stats.wilcoxon(
        metrics_a[valid_mask],
        metrics_b[valid_mask],
        alternative="two-sided",
    )

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "significant": bool(p_value < alpha),
        "alpha": alpha,
        "n_pairs": int(n_valid),
    }


# ---------------------------------------------------------------------------
# Best model per basin
# ---------------------------------------------------------------------------


def best_model_per_basin(
    prediction_dir: Union[str, Path] = "outputs/predictions/",
    metric: str = "nse",
) -> pd.DataFrame:
    """
    Determine which model performs best for each basin on a given metric.

    All prediction parquet files in *prediction_dir* are loaded, filtered to
    the test split, and evaluated per basin.  For each basin the model with
    the highest metric value is selected.

    .. note::
        For error metrics (RMSE, MAE, PBIAS) where lower is better, this
        function still selects the maximum value.  Use the negated metric or
        pre-process accordingly if needed.

    Args:
        prediction_dir: Path to the directory containing prediction parquet
            files.
        metric: Name of the metric to compare (must be a key returned by
            :func:`src.metrics.compute_all_metrics`).

    Returns:
        DataFrame indexed by ``basin_id`` with columns:
            - ``best_model``: Name of the best-performing model.
            - ``best_metric_value``: The metric value achieved.
            - One column per model containing that model's metric value.

    Raises:
        FileNotFoundError: If *prediction_dir* does not exist.
        ValueError: If no valid prediction files are found or the metric name
            is invalid.

    Example::

        >>> best = best_model_per_basin("outputs/predictions/", metric="nse")
        >>> print(best.head())
    """
    prediction_dir = Path(prediction_dir)
    if not prediction_dir.exists():
        raise FileNotFoundError(
            f"Prediction directory not found: {prediction_dir}"
        )

    parquet_files = sorted(prediction_dir.glob("*.parquet"))
    if not parquet_files:
        raise ValueError(
            f"No parquet prediction files found in {prediction_dir}"
        )

    # Collect per-basin metric for each model
    # basin_metrics[model_name] = pd.Series indexed by basin_id
    basin_metrics: dict[str, pd.Series] = {}

    for fpath in parquet_files:
        model_name = fpath.stem
        try:
            df = pd.read_parquet(fpath)
        except Exception as e:
            print(f"Warning: could not read {fpath.name}: {e}")
            continue

        required_cols = {"basin_id", "observed", "predicted", "split"}
        if not required_cols.issubset(df.columns):
            print(f"Warning: {model_name} missing required columns, skipping.")
            continue

        test_df = df[df["split"] == "test"]
        if test_df.empty:
            print(f"Warning: {model_name} has no test-split data, skipping.")
            continue

        per_basin = evaluate_model(
            test_df["observed"].values,
            test_df["predicted"].values,
            test_df["basin_id"].values,
        )

        if metric not in per_basin.columns:
            available = per_basin.columns.tolist()
            raise ValueError(
                f"Metric '{metric}' not found. Available metrics: {available}"
            )

        basin_metrics[model_name] = per_basin[metric]

    if not basin_metrics:
        raise ValueError(
            "No valid prediction files could be processed."
        )

    # Build comparison DataFrame: rows = basins, columns = models
    comparison = pd.DataFrame(basin_metrics)
    comparison.index.name = "basin_id"

    # Metrics where lower is better (errors); for these, "best" = minimum
    _lower_is_better = {"rmse", "mae", "pbias", "peak_error_top10",
                        "water_balance_error", "fdc_0.0_0.1",
                        "fdc_0.1_0.9", "fdc_0.9_1.0"}

    if metric in _lower_is_better:
        best_fn = comparison.idxmin
        best_val_fn = comparison.min
    else:
        best_fn = comparison.idxmax
        best_val_fn = comparison.max

    # Determine best model per basin
    result = pd.DataFrame(index=comparison.index)
    result["best_model"] = best_fn(axis=1)
    result["best_metric_value"] = best_val_fn(axis=1)

    # Append individual model columns for reference
    for model_name in comparison.columns:
        result[model_name] = comparison[model_name]

    result.index.name = "basin_id"
    return result


# ---------------------------------------------------------------------------
# Temporal robustness test
# ---------------------------------------------------------------------------


def robustness_test(
    basin_data: dict[str, pd.DataFrame],
    model_fn: Callable,
    train_periods: list[tuple[str, str]],
    test_period: tuple[str, str],
    metric: str = "nse",
) -> pd.DataFrame:
    """
    Test model robustness to increasing temporal gaps between train and test.

    For each training period in *train_periods* (which should represent
    progressively older data), the model is trained via *model_fn* and
    evaluated on the fixed *test_period*.  This reveals how much performance
    degrades when the training data becomes more temporally distant from the
    prediction target.

    Args:
        basin_data: Dictionary mapping basin IDs to DataFrames with datetime
            index.  Each DataFrame must contain the columns expected by
            *model_fn*.
        model_fn: A callable with signature::

                model_fn(train_data: dict[str, pd.DataFrame],
                         test_data: dict[str, pd.DataFrame])
                -> tuple[np.ndarray, np.ndarray]

            It receives dictionaries of training and test DataFrames (same
            structure as *basin_data*, but sliced to the relevant periods) and
            returns ``(observed, predicted)`` arrays for the test period.
        train_periods: List of ``(start_date, end_date)`` strings defining
            each training window.  Periods should be ordered from most recent
            to oldest (or vice-versa) to show degradation trends.
        test_period: ``(start_date, end_date)`` tuple defining the fixed test
            window.
        metric: Metric name to track (must be a key in the dict returned by
            :func:`src.metrics.compute_all_metrics`).

    Returns:
        DataFrame with columns:
            - ``train_start``, ``train_end``: Training period boundaries.
            - ``test_start``, ``test_end``: Test period boundaries.
            - ``temporal_gap_days``: Number of days between the end of the
              training period and the start of the test period.
            - ``metric_value``: The computed metric value.
            - ``metric_name``: Name of the metric used.

    Raises:
        ValueError: If *train_periods* is empty or *metric* is invalid.

    Example::

        >>> train_periods = [
        ...     ("2005-01-01", "2010-12-31"),  # recent training
        ...     ("2000-01-01", "2005-12-31"),  # 5-year gap
        ...     ("1995-01-01", "2000-12-31"),  # 10-year gap
        ... ]
        >>> results = robustness_test(
        ...     basin_data, my_model_fn,
        ...     train_periods, ("2015-01-01", "2020-12-31")
        ... )
        >>> print(results[["temporal_gap_days", "metric_value"]])
    """
    if not train_periods:
        raise ValueError("train_periods must not be empty.")

    test_start, test_end = test_period
    test_start_dt = pd.Timestamp(test_start)
    test_end_dt = pd.Timestamp(test_end)

    rows = []
    for train_start, train_end in train_periods:
        train_start_dt = pd.Timestamp(train_start)
        train_end_dt = pd.Timestamp(train_end)

        # Compute temporal gap (days between train end and test start)
        gap_days = (test_start_dt - train_end_dt).days
        if gap_days < 0:
            gap_days = 0  # Overlapping periods: no gap

        # Slice basin data to training and test periods
        train_data = {}
        test_data = {}
        for bid, df in basin_data.items():
            train_slice = df.loc[train_start_dt:train_end_dt]
            test_slice = df.loc[test_start_dt:test_end_dt]
            if len(train_slice) > 0 and len(test_slice) > 0:
                train_data[bid] = train_slice
                test_data[bid] = test_slice

        if not train_data or not test_data:
            print(
                f"Warning: no valid basins for training period "
                f"{train_start} to {train_end}, skipping."
            )
            rows.append({
                "train_start": train_start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "temporal_gap_days": gap_days,
                "metric_value": np.nan,
                "metric_name": metric,
            })
            continue

        try:
            observed, predicted = model_fn(train_data, test_data)
        except Exception as e:
            print(
                f"Warning: model_fn failed for training period "
                f"{train_start} to {train_end}: {e}"
            )
            rows.append({
                "train_start": train_start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "temporal_gap_days": gap_days,
                "metric_value": np.nan,
                "metric_name": metric,
            })
            continue

        all_metrics = compute_all_metrics(
            np.asarray(observed), np.asarray(predicted)
        )

        if metric not in all_metrics:
            available = list(all_metrics.keys())
            raise ValueError(
                f"Metric '{metric}' not found. Available metrics: {available}"
            )

        rows.append({
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "temporal_gap_days": gap_days,
            "metric_value": all_metrics[metric],
            "metric_name": metric,
        })

    return pd.DataFrame(rows)
