"""
Covidex - Covid-19 Data Analysis Toolkit

A comprehensive Python package for analyzing and processing Covid-19 datasets.
Provides tools for data loading, statistical analysis, time series analysis,
and visualization of pandemic data.
"""

from .io import DataLoader, DataPreprocessor
from .analysis import StatisticalAnalyzer, TimeSeriesAnalyzer, DataVisualizer
from .utils import calculate_growth_rate, calculate_moving_average

__version__ = "0.1.0"
__all__ = [
    "DataLoader",
    "DataPreprocessor",
    "StatisticalAnalyzer",
    "TimeSeriesAnalyzer",
    "DataVisualizer",
    "calculate_growth_rate",
    "calculate_moving_average",
]
