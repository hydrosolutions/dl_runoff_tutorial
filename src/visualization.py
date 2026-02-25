"""
Visualization utilities for the DL runoff tutorial.

Provides reusable plotting functions for model comparison, hydrographs,
flow duration curves, and radar charts used in NB07, NB14, and elsewhere.
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_spatial_runoff(data, basemap=True, **kwargs):
    """
    Plot spatial runoff data with optional basemap using contextily.
    
    Args:
        data: Spatial data to plot
        basemap: Whether to add contextily basemap
        **kwargs: Additional plotting arguments
        
    Returns:
        Figure and axes objects
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Add your plotting logic here
    # This is a placeholder for spatial visualization
    
    if basemap:
        # Add basemap using contextily
        # ctx.add_basemap(ax, crs=your_crs, source=ctx.providers.OpenStreetMap.Mapnik)
        pass
    
    return fig, ax


def plot_time_series(dates, values, predictions=None, **kwargs):
    """
    Plot time series of runoff observations and predictions.
    
    Args:
        dates: Array of dates
        values: Array of observed values
        predictions: Optional array of predicted values
        **kwargs: Additional plotting arguments
        
    Returns:
        Figure and axes objects
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(dates, values, label='Observed', linewidth=2)
    
    if predictions is not None:
        ax.plot(dates, predictions, label='Predicted', linewidth=2, linestyle='--')
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Runoff')
    ax.legend()
    ax.grid(True, alpha=0.3)

    return fig, ax


def plot_hydrograph_comparison(dates, observed, predictions, title="Hydrograph Comparison"):
    """
    Plot observed hydrograph against multiple model predictions.

    Args:
        dates: Array of dates for the x-axis.
        observed: Array of observed discharge values.
        predictions: Dict mapping model name to predicted values array.
        title: Plot title.

    Returns:
        Tuple of (fig, ax).
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, observed, "k-", linewidth=1.2, alpha=0.8, label="Observed")

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(predictions), 1)))
    for (name, pred), color in zip(predictions.items(), colors):
        ax.plot(dates, pred, linewidth=0.9, alpha=0.7, color=color, label=name)

    ax.set_xlabel("Date")
    ax.set_ylabel("Discharge (mm/d)")
    ax.set_title(title, fontweight="bold")
    ax.legend(fontsize=8, ncol=max(1, len(predictions) // 4))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax


def plot_fdc_comparison(observed, predictions):
    """
    Plot flow duration curves for observed and multiple model predictions.

    Args:
        observed: Array of observed discharge values.
        predictions: Dict mapping model name to predicted values array.

    Returns:
        Tuple of (fig, ax).
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    def _fdc(values):
        sorted_vals = np.sort(values)[::-1]
        exceedance = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals) * 100
        return exceedance, sorted_vals

    exc, vals = _fdc(observed)
    ax.semilogy(exc, vals, "k-", linewidth=2, label="Observed")

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(predictions), 1)))
    for (name, pred), color in zip(predictions.items(), colors):
        exc_p, vals_p = _fdc(pred)
        ax.semilogy(exc_p, vals_p, linewidth=1.0, alpha=0.7, color=color, label=name)

    ax.set_xlabel("Exceedance Probability (%)")
    ax.set_ylabel("Discharge (mm/d)")
    ax.set_title("Flow Duration Curve Comparison", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    return fig, ax


def plot_scatter(observed, predicted, title="Scatter Plot"):
    """
    Scatter plot of observed vs predicted with 1:1 line.

    Args:
        observed: Array of observed values.
        predicted: Array of predicted values.
        title: Plot title.

    Returns:
        Tuple of (fig, ax).
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(observed, predicted, alpha=0.3, s=10, edgecolors="none")
    lim = max(np.max(observed), np.max(predicted)) * 1.05
    ax.plot([0, lim], [0, lim], "k--", alpha=0.5, label="1:1")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Observed")
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax


def plot_radar_chart(model_data, metric_names):
    """
    Radar (spider) chart comparing models across multiple metrics.

    Args:
        model_data: Dict mapping model name to list of metric values (0-1 scale).
        metric_names: List of metric labels for each axis.

    Returns:
        Tuple of (fig, ax).
    """
    n_metrics = len(metric_names)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(model_data), 1)))
    for (name, values), color in zip(model_data.items(), colors):
        vals = list(values) + [values[0]]  # close the polygon
        ax.plot(angles, vals, "o-", linewidth=1.5, markersize=4,
                label=name, color=color, alpha=0.7)
        ax.fill(angles, vals, alpha=0.05, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_names, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)
    fig.tight_layout()
    return fig, ax


def plot_metric_boxplots(per_basin_df, metrics=None):
    """
    Box plots of per-basin metrics across models.

    Args:
        per_basin_df: DataFrame with columns 'model' and metric columns.
        metrics: List of metric names to plot. Defaults to ['nse', 'kge'].

    Returns:
        Tuple of (fig, axes).
    """
    if metrics is None:
        metrics = ["nse", "kge"]
    metrics = [m for m in metrics if m in per_basin_df.columns]

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5))
    if len(metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        models = sorted(per_basin_df["model"].unique())
        data = [per_basin_df[per_basin_df["model"] == m][metric].dropna().values
                for m in models]
        ax.boxplot(data, labels=models, patch_artist=True)
        ax.set_ylabel(metric.upper())
        ax.set_title(f"Per-Basin {metric.upper()}")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    return fig, axes
