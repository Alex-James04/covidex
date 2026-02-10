"""Module for time series analysis of Covid-19 data."""

import pandas as pd
import numpy as np


class TimeSeriesAnalyzer:
    """
    Analyze time series patterns in Covid-19 data.
    
    Identifies trends, peaks, and anomalies in pandemic data over time.
    
    Parameters
    ----------
    data : pd.DataFrame
        Covid-19 data with time series information
    """
    
    def __init__(self, data):
        self.data = data.copy()
        
    def find_peak_periods(self, location, metric='cases', 
                         date_column='date', threshold_percentile=90):
        """
        Identify peak periods for a given metric.
        
        Parameters
        ----------
        location : str
            Location to analyze
        metric : str, optional
            Metric to analyze for peaks (default: 'cases')
        date_column : str, optional
            Column containing dates (default: 'date')
        threshold_percentile : float, optional
            Percentile threshold for defining peaks (default: 90)
            
        Returns
        -------
        pd.DataFrame
            DataFrame containing peak periods with dates and values
            
        Examples
        --------
        >>> ts_analyzer = TimeSeriesAnalyzer(df)
        >>> peaks = ts_analyzer.find_peak_periods('United States', 'cases')
        >>> print(peaks[['date', 'value']])
        """
        location_data = self.data[self.data['location'] == location].copy()
        location_data = location_data.sort_values(date_column)
        
        if metric not in location_data.columns:
            raise ValueError(f"Metric '{metric}' not found in dataset")
            
        threshold = location_data[metric].quantile(threshold_percentile / 100)
        peak_data = location_data[location_data[metric] >= threshold]
        
        peak_data = peak_data[[date_column, metric]].rename(
            columns={metric: 'value'}
        )
        
        return peak_data
    
    def detect_waves(self, location, metric='cases', date_column='date',
                    window=14, threshold_change=0.5):
        """
        Detect wave patterns (periods of sustained increase/decrease).
        
        Parameters
        ----------
        location : str
            Location to analyze
        metric : str, optional
            Metric to analyze (default: 'cases')
        date_column : str, optional
            Column containing dates (default: 'date')
        window : int, optional
            Window size for smoothing (default: 14 days)
        threshold_change : float, optional
            Minimum relative change to define wave (default: 0.5 = 50%)
            
        Returns
        -------
        list
            List of dictionaries containing wave information
            
        Examples
        --------
        >>> ts_analyzer = TimeSeriesAnalyzer(df)
        >>> waves = ts_analyzer.detect_waves('United States')
        >>> for wave in waves:
        ...     print(f"Wave from {wave['start']} to {wave['end']}")
        """
        location_data = self.data[self.data['location'] == location].copy()
        location_data = location_data.sort_values(date_column)
        
        if metric not in location_data.columns:
            raise ValueError(f"Metric '{metric}' not found in dataset")
            
        # Calculate smoothed values
        smoothed = location_data[metric].rolling(window=window, center=True).mean()
        
        # Calculate relative changes
        changes = smoothed.pct_change(periods=window)
        
        # Identify wave starts and ends
        waves = []
        in_wave = False
        wave_start = None
        
        for idx, change in enumerate(changes):
            if not in_wave and change > threshold_change:
                in_wave = True
                wave_start = location_data.iloc[idx][date_column]
            elif in_wave and (change < 0 or idx == len(changes) - 1):
                in_wave = False
                wave_end = location_data.iloc[idx][date_column]
                waves.append({
                    'start': wave_start,
                    'end': wave_end,
                    'peak_value': location_data.loc[
                        (location_data[date_column] >= wave_start) & 
                        (location_data[date_column] <= wave_end),
                        metric
                    ].max()
                })
                
        return waves
    
    def calculate_growth_trends(self, location, metric='cases',
                               date_column='date', periods=[7, 14, 30]):
        """
        Calculate growth trends over different time periods.
        
        Parameters
        ----------
        location : str
            Location to analyze
        metric : str, optional
            Metric to analyze (default: 'cases')
        date_column : str, optional
            Column containing dates (default: 'date')
        periods : list, optional
            List of periods (in days) to calculate growth (default: [7, 14, 30])
            
        Returns
        -------
        dict
            Dictionary with growth rates for each period
            
        Examples
        --------
        >>> ts_analyzer = TimeSeriesAnalyzer(df)
        >>> trends = ts_analyzer.calculate_growth_trends('United States')
        >>> print(f"7-day growth: {trends['7_day_growth']:.2f}%")
        """
        location_data = self.data[self.data['location'] == location].copy()
        location_data = location_data.sort_values(date_column)
        
        if metric not in location_data.columns:
            raise ValueError(f"Metric '{metric}' not found in dataset")
            
        trends = {}
        current_value = location_data[metric].iloc[-1]
        
        for period in periods:
            if len(location_data) > period:
                past_value = location_data[metric].iloc[-period-1]
                
                if past_value > 0:
                    growth_rate = ((current_value - past_value) / past_value) * 100
                    trends[f'{period}_day_growth'] = growth_rate
                else:
                    trends[f'{period}_day_growth'] = np.nan
                    
        return trends
    
    def identify_anomalies(self, location, metric='cases', 
                          date_column='date', method='zscore', threshold=3):
        """
        Identify anomalous data points (potential data errors or unusual events).
        
        Parameters
        ----------
        location : str
            Location to analyze
        metric : str, optional
            Metric to check for anomalies (default: 'cases')
        date_column : str, optional
            Column containing dates (default: 'date')
        method : str, optional
            Method for anomaly detection: 'zscore' or 'iqr' (default: 'zscore')
        threshold : float, optional
            Threshold for anomaly detection (default: 3 for z-score)
            
        Returns
        -------
        pd.DataFrame
            DataFrame containing anomalous data points
            
        Examples
        --------
        >>> ts_analyzer = TimeSeriesAnalyzer(df)
        >>> anomalies = ts_analyzer.identify_anomalies('United States')
        >>> print(f"Found {len(anomalies)} anomalies")
        """
        location_data = self.data[self.data['location'] == location].copy()
        location_data = location_data.sort_values(date_column)
        
        if metric not in location_data.columns:
            raise ValueError(f"Metric '{metric}' not found in dataset")
            
        if method == 'zscore':
            mean = location_data[metric].mean()
            std = location_data[metric].std()
            z_scores = np.abs((location_data[metric] - mean) / std)
            anomalies = location_data[z_scores > threshold]
            
        elif method == 'iqr':
            Q1 = location_data[metric].quantile(0.25)
            Q3 = location_data[metric].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            anomalies = location_data[
                (location_data[metric] < lower_bound) | 
                (location_data[metric] > upper_bound)
            ]
        else:
            raise ValueError(f"Unknown method: {method}")
            
        return anomalies[[date_column, metric]]
    
    def calculate_doubling_time(self, location, metric='cases',
                               date_column='date', recent_days=7):
        """
        Calculate doubling time for exponential growth periods.
        
        Parameters
        ----------
        location : str
            Location to analyze
        metric : str, optional
            Metric to analyze (default: 'cases')
        date_column : str, optional
            Column containing dates (default: 'date')
        recent_days : int, optional
            Number of recent days to use for calculation (default: 7)
            
        Returns
        -------
        float
            Estimated doubling time in days (None if not in growth phase)
            
        Examples
        --------
        >>> ts_analyzer = TimeSeriesAnalyzer(df)
        >>> doubling = ts_analyzer.calculate_doubling_time('United States')
        >>> print(f"Doubling time: {doubling:.1f} days")
        """
        location_data = self.data[self.data['location'] == location].copy()
        location_data = location_data.sort_values(date_column)
        
        if metric not in location_data.columns:
            raise ValueError(f"Metric '{metric}' not found in dataset")
            
        # Get recent data
        recent_data = location_data.tail(recent_days)
        
        if len(recent_data) < 2:
            return None
            
        # Calculate growth rate
        start_value = recent_data[metric].iloc[0]
        end_value = recent_data[metric].iloc[-1]
        
        if start_value <= 0 or end_value <= start_value:
            return None
            
        growth_rate = (end_value / start_value) ** (1 / recent_days) - 1
        
        if growth_rate <= 0:
            return None
            
        doubling_time = np.log(2) / np.log(1 + growth_rate)
        return doubling_time
