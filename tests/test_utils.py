"""Tests for the utils module."""

import pytest
import pandas as pd
import numpy as np

from covidex.utils import (
    calculate_growth_rate,
    calculate_moving_average,
    normalize_per_capita,
    calculate_positivity_rate,
    aggregate_by_week,
    calculate_cumulative,
    detect_data_quality_issues
)


def test_calculate_growth_rate():
    """Test growth rate calculation."""
    growth = calculate_growth_rate(150, 100)
    assert growth == 50.0
    
    growth = calculate_growth_rate(100, 150)
    assert growth == pytest.approx(-33.333, rel=1e-2)


def test_calculate_growth_rate_zero_previous():
    """Test growth rate with zero previous value."""
    growth = calculate_growth_rate(100, 0)
    assert np.isnan(growth)


def test_calculate_moving_average_series():
    """Test moving average with pandas Series."""
    data = pd.Series([10, 20, 30, 40, 50])
    avg = calculate_moving_average(data, window=3)
    
    assert len(avg) == 5
    assert avg.iloc[2] == 20.0  # (10 + 20 + 30) / 3


def test_calculate_moving_average_array():
    """Test moving average with array."""
    data = [10, 20, 30, 40, 50]
    avg = calculate_moving_average(data, window=3)
    
    assert len(avg) == 5
    assert isinstance(avg, pd.Series)


def test_normalize_per_capita():
    """Test per capita normalization."""
    cases = pd.Series([1000, 2000, 3000])
    population = 100000
    
    per_capita = normalize_per_capita(cases, population, per=100000)
    assert per_capita.iloc[0] == 1000.0
    assert per_capita.iloc[1] == 2000.0


def test_normalize_per_capita_zero_population():
    """Test that zero population raises error."""
    cases = pd.Series([1000, 2000])
    
    with pytest.raises(ValueError, match="Population must be greater than 0"):
        normalize_per_capita(cases, 0)


def test_normalize_per_capita_array():
    """Test per capita normalization with array."""
    cases = np.array([1000, 2000, 3000])
    population = 100000
    
    per_capita = normalize_per_capita(cases, population)
    assert isinstance(per_capita, np.ndarray)
    assert per_capita[0] == 1000.0


def test_calculate_positivity_rate():
    """Test positivity rate calculation."""
    rate = calculate_positivity_rate(50, 1000)
    assert rate == 5.0


def test_calculate_positivity_rate_zero_tests():
    """Test positivity rate with zero tests."""
    rate = calculate_positivity_rate(50, 0)
    assert rate == 0.0


def test_calculate_positivity_rate_series():
    """Test positivity rate with Series."""
    positive = pd.Series([10, 20, 30])
    total = pd.Series([100, 200, 300])
    
    rates = calculate_positivity_rate(positive, total)
    assert len(rates) == 3
    assert rates.iloc[0] == 10.0


def test_aggregate_by_week():
    """Test weekly aggregation."""
    dates = pd.date_range(start='2020-01-01', periods=14, freq='D')
    data = pd.DataFrame({
        'date': dates,
        'cases': [10] * 14,
        'deaths': [1] * 14
    })
    
    weekly = aggregate_by_week(data, value_columns=['cases', 'deaths'])
    
    assert len(weekly) == 2  # 2 weeks
    assert 'cases' in weekly.columns
    assert weekly['cases'].iloc[0] == 70  # 7 days * 10


def test_calculate_cumulative_series():
    """Test cumulative calculation with Series."""
    data = pd.Series([10, 20, 15, 25])
    cumulative = calculate_cumulative(data)
    
    assert cumulative.iloc[0] == 10
    assert cumulative.iloc[1] == 30
    assert cumulative.iloc[3] == 70


def test_calculate_cumulative_array():
    """Test cumulative calculation with array."""
    data = np.array([10, 20, 15, 25])
    cumulative = calculate_cumulative(data)
    
    assert cumulative[0] == 10
    assert cumulative[3] == 70


def test_detect_data_quality_issues_clean():
    """Test quality issue detection with clean data."""
    data = pd.DataFrame({
        'cases': [100, 110, 120, 130, 140]
    })
    
    issues = detect_data_quality_issues(data, 'cases')
    assert issues['has_issues'] is False
    assert len(issues['negative_values']) == 0
    assert len(issues['large_jumps']) == 0


def test_detect_data_quality_issues_negative():
    """Test detection of negative values."""
    data = pd.DataFrame({
        'cases': [100, 110, -50, 130, 140]
    })
    
    issues = detect_data_quality_issues(data, 'cases')
    assert issues['has_issues'] is True
    assert len(issues['negative_values']) > 0


def test_detect_data_quality_issues_missing():
    """Test detection of missing values."""
    data = pd.DataFrame({
        'cases': [100, 110, np.nan, 130, 140]
    })
    
    issues = detect_data_quality_issues(data, 'cases')
    assert issues['has_issues'] is True
    assert len(issues['missing_values']) > 0


def test_detect_data_quality_issues_large_jump():
    """Test detection of large jumps."""
    data = pd.DataFrame({
        'cases': [100, 110, 120, 1000, 1100]  # Large jump at index 3
    })
    
    issues = detect_data_quality_issues(data, 'cases', threshold_jump=5.0)
    assert issues['has_issues'] is True
    assert len(issues['large_jumps']) > 0
