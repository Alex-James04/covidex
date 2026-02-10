# Covidex

A comprehensive EXAMPLE Python package for analyzing, visualizing, and processing Covid-19 datasets using NumPy and Pandas.

## Installation

```bash
pip install covidex
```

For development installation:

```bash
pip install -e .
```

## Features

### Data Loading & Processing
- Load Covid-19 data from CSV files with validation
- Clean and preprocess datasets (handle missing values, standardize formats)
- Aggregate data by region, date, or custom criteria

### Statistical Analysis
- Calculate daily/weekly/monthly statistics (cases, deaths, vaccinations)
- Compute moving averages and growth rates
- Generate summary reports for specific time periods or regions

### Time Series Analysis
- Identify trends and patterns in Covid-19 data
- Calculate peak periods and waves
- Detect anomalies in reporting

### Visualization Utilities
- Generate standard plots (time series, bar charts, heatmaps)
- Create comparative visualizations across regions
- Export publication-ready figures

## Quick Start

```python
import pandas as pd
from covidex import DataLoader, StatisticalAnalyzer, TimeSeriesAnalyzer

# Load data
loader = DataLoader('covid_data.csv')
df = loader.load_and_validate()

# Calculate statistics
analyzer = StatisticalAnalyzer(df)
daily_stats = analyzer.calculate_daily_metrics('United States')

# Time series analysis
ts_analyzer = TimeSeriesAnalyzer(df)
peaks = ts_analyzer.find_peak_periods('United States', metric='cases')

print(f"Peak infection periods: {peaks}")
```

## Requirements

- Python >= 3.8
- NumPy >= 1.20.0
- Pandas >= 1.3.0

## License

MIT License
