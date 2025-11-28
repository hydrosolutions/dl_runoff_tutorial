"""
Visualization utilities using serena and contextily
"""

import matplotlib.pyplot as plt
import contextily as ctx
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
