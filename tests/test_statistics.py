"""Tests for the statistics module."""

import pytest
import pandas as pd
import numpy as np

from covidex import StatisticalAnalyzer


@pytest.fixture
def sample_data():
    """Create sample Covid-19 data for testing."""
    dates = pd.date_range(start='2020-01-01', periods=30, freq='D')
    data = pd.DataFrame({
        'date': dates,
        'location': ['United States'] * 15 + ['United Kingdom'] * 15,
        'cases': np.concatenate([
            np.cumsum(np.random.randint(100, 500, 15)),
            np.cumsum(np.random.randint(50, 300, 15))
        ]),
        'deaths': np.concatenate([
            np.cumsum(np.random.randint(1, 20, 15)),
            np.cumsum(np.random.randint(1, 10, 15))
        ])
    })
    return data


def test_statistical_analyzer_initialization(sample_data):
    """Test StatisticalAnalyzer initialization."""
    analyzer = StatisticalAnalyzer(sample_data)
    assert analyzer.data is not None
    assert len(analyzer.data) == len(sample_data)


def test_calculate_daily_metrics(sample_data):
    """Test daily metrics calculation."""
    analyzer = StatisticalAnalyzer(sample_data)
    daily = analyzer.calculate_daily_metrics('United States')
    
    assert 'new_cases' in daily.columns
    assert 'cumulative_cases' in daily.columns
    assert 'new_deaths' in daily.columns
    assert len(daily) == 15  # 15 days for US


def test_calculate_weekly_average(sample_data):
    """Test weekly moving average calculation."""
    analyzer = StatisticalAnalyzer(sample_data)
    weekly_avg = analyzer.calculate_weekly_average('United States', 'cases')
    
    assert len(weekly_avg) == 15
    assert weekly_avg.notna().any()


def test_calculate_weekly_average_invalid_metric(sample_data):
    """Test that invalid metric raises error."""
    analyzer = StatisticalAnalyzer(sample_data)
    
    with pytest.raises(ValueError, match="not found in dataset"):
        analyzer.calculate_weekly_average('United States', 'invalid_metric')


def test_generate_summary_report(sample_data):
    """Test summary report generation."""
    analyzer = StatisticalAnalyzer(sample_data)
    summary = analyzer.generate_summary_report('United States')
    
    assert 'total_cases' in summary
    assert 'total_deaths' in summary
    assert 'average_daily_cases' in summary
    assert 'date_range' in summary
    assert isinstance(summary['total_cases'], int)


def test_generate_summary_report_date_filter(sample_data):
    """Test summary report with date filtering."""
    analyzer = StatisticalAnalyzer(sample_data)
    summary = analyzer.generate_summary_report(
        'United States',
        start_date='2020-01-05',
        end_date='2020-01-10'
    )
    
    assert summary is not None
    assert 'total_cases' in summary


def test_calculate_case_fatality_rate(sample_data):
    """Test case fatality rate calculation."""
    analyzer = StatisticalAnalyzer(sample_data)
    cfr = analyzer.calculate_case_fatality_rate('United States')
    
    assert isinstance(cfr, float)
    assert 0 <= cfr <= 100


def test_calculate_case_fatality_rate_missing_columns():
    """Test CFR calculation with missing columns."""
    data = pd.DataFrame({
        'date': pd.date_range(start='2020-01-01', periods=10),
        'location': ['US'] * 10,
        'cases': [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
        # Missing 'deaths' column
    })
    
    analyzer = StatisticalAnalyzer(data)
    with pytest.raises(ValueError, match="must contain 'cases' and 'deaths'"):
        analyzer.calculate_case_fatality_rate('US')


def test_compare_locations(sample_data):
    """Test location comparison."""
    analyzer = StatisticalAnalyzer(sample_data)
    comparison = analyzer.compare_locations(
        ['United States', 'United Kingdom'],
        'cases'
    )
    
    assert len(comparison) == 2
    assert 'location' in comparison.columns
    assert 'total' in comparison.columns
    assert 'mean' in comparison.columns
    assert 'max' in comparison.columns


def test_compare_locations_empty_list(sample_data):
    """Test comparison with empty location list."""
    analyzer = StatisticalAnalyzer(sample_data)
    comparison = analyzer.compare_locations([], 'cases')
    
    assert len(comparison) == 0
