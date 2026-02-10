"""Tests for the data_loader module."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import tempfile
import os

from covidex import DataLoader


@pytest.fixture
def sample_covid_data():
    """Create sample Covid-19 data for testing."""
    dates = pd.date_range(start='2020-01-01', periods=30, freq='D')
    data = pd.DataFrame({
        'date': dates,
        'location': ['United States'] * 30,
        'cases': np.cumsum(np.random.randint(100, 1000, 30)),
        'deaths': np.cumsum(np.random.randint(1, 50, 30))
    })
    return data


@pytest.fixture
def temp_csv_file(sample_covid_data):
    """Create temporary CSV file with sample data."""
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
        sample_covid_data.to_csv(f, index=False)
        temp_path = f.name
    yield temp_path
    os.unlink(temp_path)


def test_dataloader_initialization():
    """Test DataLoader initialization."""
    loader = DataLoader('test.csv')
    assert loader.filepath == 'test.csv'
    assert loader.date_column == 'date'
    assert loader.data is None


def test_load_and_validate_success(temp_csv_file):
    """Test successful data loading and validation."""
    loader = DataLoader(temp_csv_file)
    df = loader.load_and_validate()
    
    assert df is not None
    assert len(df) == 30
    assert 'date' in df.columns
    assert 'location' in df.columns
    assert 'cases' in df.columns
    assert pd.api.types.is_datetime64_any_dtype(df['date'])


def test_load_and_validate_missing_file():
    """Test that loading non-existent file raises error."""
    loader = DataLoader('nonexistent.csv')
    
    with pytest.raises(FileNotFoundError):
        loader.load_and_validate()


def test_load_and_validate_missing_columns(tmp_path):
    """Test validation fails with missing required columns."""
    # Create CSV with missing required column
    df = pd.DataFrame({
        'date': ['2020-01-01', '2020-01-02'],
        'location': ['US', 'US']
        # Missing 'cases' column
    })
    
    filepath = tmp_path / "invalid.csv"
    df.to_csv(filepath, index=False)
    
    loader = DataLoader(str(filepath))
    with pytest.raises(ValueError, match="Missing required columns"):
        loader.load_and_validate()


def test_get_date_range(temp_csv_file):
    """Test getting date range from data."""
    loader = DataLoader(temp_csv_file)
    loader.load_and_validate()
    
    start, end = loader.get_date_range()
    assert isinstance(start, pd.Timestamp)
    assert isinstance(end, pd.Timestamp)
    assert start < end


def test_get_date_range_no_data():
    """Test that getting date range without loading data raises error."""
    loader = DataLoader('test.csv')
    
    with pytest.raises(ValueError, match="No data loaded"):
        loader.get_date_range()


def test_get_available_locations(temp_csv_file):
    """Test getting list of available locations."""
    loader = DataLoader(temp_csv_file)
    loader.load_and_validate()
    
    locations = loader.get_available_locations()
    assert isinstance(locations, list)
    assert len(locations) > 0
    assert 'United States' in locations


def test_custom_date_column(tmp_path):
    """Test using custom date column name."""
    df = pd.DataFrame({
        'timestamp': ['2020-01-01', '2020-01-02'],
        'location': ['US', 'US'],
        'cases': [100, 200]
    })
    
    filepath = tmp_path / "custom.csv"
    df.to_csv(filepath, index=False)
    
    loader = DataLoader(str(filepath), date_column='timestamp')
    loaded_df = loader.load_and_validate(validate=False)
    
    assert pd.api.types.is_datetime64_any_dtype(loaded_df['timestamp'])
