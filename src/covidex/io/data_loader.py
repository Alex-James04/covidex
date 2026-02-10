"""Module for loading and validating Covid-19 datasets."""

import pandas as pd
import numpy as np


class DataLoader:
    """
    Load and validate Covid-19 data from various file formats.
    
    This class handles reading CSV files containing Covid-19 data
    and performs basic validation to ensure data quality.
    
    Parameters
    ----------
    filepath : str
        Path to the data file
    date_column : str, optional
        Name of the date column (default: 'date')
        
    Attributes
    ----------
    filepath : str
        Path to the loaded file
    data : pd.DataFrame or None
        Loaded data after calling load methods
    """
    
    REQUIRED_COLUMNS = ['date', 'location', 'cases']
    
    def __init__(self, filepath, date_column='date'):
        self.filepath = filepath
        self.date_column = date_column
        self.data = None
        
    def load_and_validate(self, validate=True):
        """
        Load data from file and optionally validate structure.
        
        Parameters
        ----------
        validate : bool, optional
            Whether to validate the data structure (default: True)
            
        Returns
        -------
        pd.DataFrame
            Loaded and validated Covid-19 data
            
        Raises
        ------
        FileNotFoundError
            If the specified file does not exist
        ValueError
            If validation fails
            
        Examples
        --------
        >>> loader = DataLoader('covid_data.csv')
        >>> df = loader.load_and_validate()
        >>> print(df.head())
        """
        try:
            self.data = pd.read_csv(self.filepath)
        except FileNotFoundError:
            raise FileNotFoundError(f"Data file not found: {self.filepath}")
        
        if validate:
            self._validate_data()
            
        # Convert date column to datetime
        if self.date_column in self.data.columns:
            self.data[self.date_column] = pd.to_datetime(self.data[self.date_column])
            
        return self.data
    
    def _validate_data(self):
        """
        Validate that required columns exist in the dataset.
        
        Raises
        ------
        ValueError
            If required columns are missing
        """
        missing_columns = [col for col in self.REQUIRED_COLUMNS 
                          if col not in self.data.columns]
        
        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}. "
                f"Dataset must contain: {self.REQUIRED_COLUMNS}"
            )
    
    def get_date_range(self):
        """
        Get the date range covered by the dataset.
        
        Returns
        -------
        tuple
            (start_date, end_date) as datetime objects
            
        Examples
        --------
        >>> loader = DataLoader('covid_data.csv')
        >>> loader.load_and_validate()
        >>> start, end = loader.get_date_range()
        >>> print(f"Data from {start} to {end}")
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_and_validate() first.")
            
        return (
            self.data[self.date_column].min(),
            self.data[self.date_column].max()
        )
    
    def get_available_locations(self):
        """
        Get list of all locations/regions in the dataset.
        
        Returns
        -------
        list
            Sorted list of unique location names
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_and_validate() first.")
            
        return sorted(self.data['location'].unique().tolist())
