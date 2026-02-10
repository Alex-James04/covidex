"""Utility functions for Covid-19 data analysis."""

import numpy as np
import pandas as pd


def calculate_growth_rate(current_value, previous_value):
    """
    Calculate percentage growth rate between two values.
    
    Parameters
    ----------
    current_value : float
        Current value
    previous_value : float
        Previous value
        
    Returns
    -------
    float
        Growth rate as percentage
        
    Examples
    --------
    >>> growth = calculate_growth_rate(150, 100)
    >>> print(f"Growth rate: {growth}%")
    50.0
    """
    if previous_value == 0:
        return np.nan
        
    growth_rate = ((current_value - previous_value) / previous_value) * 100
    return growth_rate


def calculate_moving_average(data, window=7):
    """
    Calculate moving average for a series.
    
    Parameters
    ----------
    data : pd.Series or array-like
        Data to smooth
    window : int, optional
        Window size for moving average (default: 7)
        
    Returns
    -------
    pd.Series
        Moving average values
        
    Examples
    --------
    >>> cases = pd.Series([100, 120, 140, 160, 150, 145, 155])
    >>> moving_avg = calculate_moving_average(cases, window=3)
    >>> print(moving_avg)
    """
    if isinstance(data, pd.Series):
        return data.rolling(window=window, min_periods=1).mean()
    else:
        data_series = pd.Series(data)
        return data_series.rolling(window=window, min_periods=1).mean()


def normalize_per_capita(data, population, per=100000):
    """
    Normalize data by population (cases per 100k people by default).
    
    Parameters
    ----------
    data : pd.Series or array-like
        Raw count data
    population : float
        Total population
    per : int, optional
        Per capita base (default: 100000 for per 100k)
        
    Returns
    -------
    pd.Series or np.ndarray
        Normalized per capita values
        
    Examples
    --------
    >>> cases = pd.Series([1000, 2000, 3000])
    >>> population = 5000000
    >>> per_capita = normalize_per_capita(cases, population)
    >>> print(per_capita)
    """
    if population <= 0:
        raise ValueError("Population must be greater than 0")
        
    if isinstance(data, pd.Series):
        return (data / population) * per
    else:
        return (np.array(data) / population) * per


def calculate_reproduction_number(cases, generation_time=5, window=7):
    """
    Estimate effective reproduction number (R_t) using simple method.
    
    Parameters
    ----------
    cases : pd.Series or array-like
        Daily case counts
    generation_time : int, optional
        Serial interval in days (default: 5)
    window : int, optional
        Smoothing window (default: 7)
        
    Returns
    -------
    pd.Series
        Estimated R_t values
        
    Notes
    -----
    This is a simplified estimation method. For production use,
    consider more sophisticated approaches like EpiEstim.
        
    Examples
    --------
    >>> daily_cases = pd.Series([10, 12, 15, 18, 22, 25, 30])
    >>> rt = calculate_reproduction_number(daily_cases)
    >>> print(rt)
    """
    if isinstance(cases, pd.Series):
        cases_smoothed = cases.rolling(window=window, min_periods=1).mean()
    else:
        cases_series = pd.Series(cases)
        cases_smoothed = cases_series.rolling(window=window, min_periods=1).mean()
        
    # Simple R_t estimation: ratio of current to past cases
    rt = cases_smoothed / cases_smoothed.shift(generation_time)
    rt = rt.fillna(1.0)  # Fill initial NaN values with 1.0
    
    return rt


def calculate_positivity_rate(positive_tests, total_tests):
    """
    Calculate test positivity rate.
    
    Parameters
    ----------
    positive_tests : float or pd.Series
        Number of positive tests
    total_tests : float or pd.Series
        Total number of tests conducted
        
    Returns
    -------
    float or pd.Series
        Positivity rate as percentage
        
    Examples
    --------
    >>> positivity = calculate_positivity_rate(50, 1000)
    >>> print(f"Positivity rate: {positivity}%")
    5.0
    """
    if isinstance(positive_tests, pd.Series) and isinstance(total_tests, pd.Series):
        return (positive_tests / total_tests) * 100
    else:
        if total_tests == 0:
            return 0.0
        return (positive_tests / total_tests) * 100


def aggregate_by_week(data, date_column='date', value_columns=None):
    """
    Aggregate daily data into weekly totals.
    
    Parameters
    ----------
    data : pd.DataFrame
        Data to aggregate
    date_column : str, optional
        Column containing dates (default: 'date')
    value_columns : list, optional
        Columns to aggregate (default: all numeric columns)
        
    Returns
    -------
    pd.DataFrame
        Weekly aggregated data
        
    Examples
    --------
    >>> weekly_data = aggregate_by_week(df, value_columns=['cases', 'deaths'])
    >>> print(weekly_data)
    """
    data = data.copy()
    data[date_column] = pd.to_datetime(data[date_column])
    
    if value_columns is None:
        value_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
    # Create week grouping
    data['week'] = data[date_column].dt.to_period('W')
    
    weekly = data.groupby('week')[value_columns].sum().reset_index()
    weekly['week'] = weekly['week'].dt.start_time
    weekly = weekly.rename(columns={'week': date_column})
    
    return weekly


def calculate_cumulative(data):
    """
    Calculate cumulative sum of a series.
    
    Parameters
    ----------
    data : pd.Series or array-like
        Data to accumulate
        
    Returns
    -------
    pd.Series or np.ndarray
        Cumulative values
        
    Examples
    --------
    >>> daily_cases = pd.Series([10, 20, 15, 25])
    >>> cumulative = calculate_cumulative(daily_cases)
    >>> print(cumulative)
    """
    if isinstance(data, pd.Series):
        return data.cumsum()
    else:
        return np.cumsum(data)


def detect_data_quality_issues(data, column, threshold_jump=5.0):
    """
    Detect potential data quality issues (large jumps, negative values).
    
    Parameters
    ----------
    data : pd.DataFrame
        Data to check
    column : str
        Column to check for issues
    threshold_jump : float, optional
        Threshold for detecting large jumps (as multiplier, default: 5.0)
        
    Returns
    -------
    dict
        Dictionary containing quality issue information
        
    Examples
    --------
    >>> issues = detect_data_quality_issues(df, 'cases')
    >>> if issues['has_issues']:
    ...     print(f"Found {len(issues['large_jumps'])} large jumps")
    """
    issues = {
        'has_issues': False,
        'negative_values': [],
        'large_jumps': [],
        'missing_values': []
    }
    
    # Check for negative values
    negative_mask = data[column] < 0
    if negative_mask.any():
        issues['has_issues'] = True
        issues['negative_values'] = data[negative_mask].index.tolist()
        
    # Check for missing values
    missing_mask = data[column].isna()
    if missing_mask.any():
        issues['has_issues'] = True
        issues['missing_values'] = data[missing_mask].index.tolist()
        
    # Check for large jumps
    diff = data[column].diff()
    median_diff = diff.median()
    
    if median_diff > 0:
        large_jump_mask = diff > (median_diff * threshold_jump)
        if large_jump_mask.any():
            issues['has_issues'] = True
            issues['large_jumps'] = data[large_jump_mask].index.tolist()
            
    return issues
