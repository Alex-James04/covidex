"""Module for preprocessing and cleaning Covid-19 data."""

import pandas as pd
import numpy as np


class DataPreprocessor:
    """
    Preprocess and clean Covid-19 datasets.
    
    Handles missing values, outliers, and data standardization.
    
    Parameters
    ----------
    data : pd.DataFrame
        Raw Covid-19 data to preprocess
    """
    
    def __init__(self, data):
        self.data = data.copy()
        
    def handle_missing_values(self, strategy='forward_fill', columns=None):
        """
        Handle missing values in the dataset.
        
        Parameters
        ----------
        strategy : str, optional
            Strategy for handling missing values:
            - 'forward_fill': Use last valid observation
            - 'backward_fill': Use next valid observation
            - 'interpolate': Linear interpolation
            - 'zero': Fill with zeros
            - 'drop': Drop rows with missing values
        columns : list, optional
            Specific columns to process (default: all numeric columns)
            
        Returns
        -------
        pd.DataFrame
            Data with missing values handled
            
        Examples
        --------
        >>> preprocessor = DataPreprocessor(df)
        >>> cleaned_df = preprocessor.handle_missing_values('forward_fill')
        """
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns
            
        if strategy == 'forward_fill':
            self.data[columns] = self.data[columns].fillna(method='ffill')
        elif strategy == 'backward_fill':
            self.data[columns] = self.data[columns].fillna(method='bfill')
        elif strategy == 'interpolate':
            self.data[columns] = self.data[columns].interpolate(method='linear')
        elif strategy == 'zero':
            self.data[columns] = self.data[columns].fillna(0)
        elif strategy == 'drop':
            self.data = self.data.dropna(subset=columns)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
            
        return self.data
    
    def remove_outliers(self, column, method='iqr', threshold=1.5):
        """
        Remove outliers from specified column.
        
        Parameters
        ----------
        column : str
            Column name to check for outliers
        method : str, optional
            Method for outlier detection:
            - 'iqr': Interquartile range method
            - 'zscore': Z-score method
        threshold : float, optional
            Threshold for outlier detection (default: 1.5 for IQR, 3 for z-score)
            
        Returns
        -------
        pd.DataFrame
            Data with outliers removed
        """
        if column not in self.data.columns:
            raise ValueError(f"Column '{column}' not found in dataset")
            
        if method == 'iqr':
            Q1 = self.data[column].quantile(0.25)
            Q3 = self.data[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            self.data = self.data[
                (self.data[column] >= lower_bound) & 
                (self.data[column] <= upper_bound)
            ]
        elif method == 'zscore':
            z_scores = np.abs((self.data[column] - self.data[column].mean()) / 
                            self.data[column].std())
            self.data = self.data[z_scores < threshold]
        else:
            raise ValueError(f"Unknown method: {method}")
            
        return self.data
    
    def aggregate_by_region(self, region_column, date_column='date', 
                           metrics=None):
        """
        Aggregate data by region and date.
        
        Parameters
        ----------
        region_column : str
            Column containing region/location information
        date_column : str, optional
            Column containing dates (default: 'date')
        metrics : list, optional
            List of metric columns to aggregate (default: all numeric)
            
        Returns
        -------
        pd.DataFrame
            Aggregated data grouped by region and date
            
        Examples
        --------
        >>> preprocessor = DataPreprocessor(df)
        >>> aggregated = preprocessor.aggregate_by_region('state')
        """
        if metrics is None:
            metrics = self.data.select_dtypes(include=[np.number]).columns.tolist()
            
        aggregated = self.data.groupby([region_column, date_column])[metrics].sum()
        return aggregated.reset_index()
    
    def standardize_location_names(self, location_column='location', 
                                   mapping=None):
        """
        Standardize location/region names to consistent format.
        
        Parameters
        ----------
        location_column : str, optional
            Column containing location names (default: 'location')
        mapping : dict, optional
            Dictionary mapping old names to new names
            
        Returns
        -------
        pd.DataFrame
            Data with standardized location names
        """
        if mapping:
            self.data[location_column] = self.data[location_column].replace(mapping)
        else:
            # Default: strip whitespace and title case
            self.data[location_column] = (
                self.data[location_column]
                .str.strip()
                .str.title()
            )
            
        return self.data
    
    def filter_by_date_range(self, start_date=None, end_date=None, 
                            date_column='date'):
        """
        Filter data to specific date range.
        
        Parameters
        ----------
        start_date : str or datetime, optional
            Start date (inclusive)
        end_date : str or datetime, optional
            End date (inclusive)
        date_column : str, optional
            Column containing dates (default: 'date')
            
        Returns
        -------
        pd.DataFrame
            Filtered data within date range
        """
        filtered = self.data.copy()
        
        if start_date:
            start_date = pd.to_datetime(start_date)
            filtered = filtered[filtered[date_column] >= start_date]
            
        if end_date:
            end_date = pd.to_datetime(end_date)
            filtered = filtered[filtered[date_column] <= end_date]
            
        self.data = filtered
        return self.data
