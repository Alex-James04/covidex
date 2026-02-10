"""Module for statistical analysis of Covid-19 data."""

import pandas as pd
import numpy as np


class StatisticalAnalyzer:
    """
    Perform statistical analysis on Covid-19 datasets.
    
    Calculates various metrics including daily statistics, growth rates,
    and summary reports for specific regions or time periods.
    
    Parameters
    ----------
    data : pd.DataFrame
        Covid-19 data to analyze
    """
    
    def __init__(self, data):
        self.data = data.copy()
        
    def calculate_daily_metrics(self, location, date_column='date'):
        """
        Calculate daily metrics for a specific location.
        
        Parameters
        ----------
        location : str
            Location/region to analyze
        date_column : str, optional
            Column containing dates (default: 'date')
            
        Returns
        -------
        pd.DataFrame
            DataFrame with daily metrics including new cases, cumulative totals
            
        Examples
        --------
        >>> analyzer = StatisticalAnalyzer(df)
        >>> daily = analyzer.calculate_daily_metrics('United States')
        >>> print(daily[['date', 'new_cases', 'cumulative_cases']])
        """
        location_data = self.data[self.data['location'] == location].copy()
        location_data = location_data.sort_values(date_column)
        
        # Calculate new cases (daily change)
        if 'cases' in location_data.columns:
            location_data['new_cases'] = location_data['cases'].diff().fillna(0)
            location_data['cumulative_cases'] = location_data['cases']
            
        # Calculate new deaths if column exists
        if 'deaths' in location_data.columns:
            location_data['new_deaths'] = location_data['deaths'].diff().fillna(0)
            location_data['cumulative_deaths'] = location_data['deaths']
            
        return location_data
    
    def calculate_weekly_average(self, location, metric='cases', 
                                 window=7, date_column='date'):
        """
        Calculate rolling weekly average for a metric.
        
        Parameters
        ----------
        location : str
            Location/region to analyze
        metric : str, optional
            Metric to calculate average for (default: 'cases')
        window : int, optional
            Window size in days (default: 7)
        date_column : str, optional
            Column containing dates (default: 'date')
            
        Returns
        -------
        pd.Series
            Rolling average values
            
        Examples
        --------
        >>> analyzer = StatisticalAnalyzer(df)
        >>> weekly_avg = analyzer.calculate_weekly_average('United States', 'cases')
        """
        location_data = self.data[self.data['location'] == location].copy()
        location_data = location_data.sort_values(date_column)
        
        if metric not in location_data.columns:
            raise ValueError(f"Metric '{metric}' not found in dataset")
            
        rolling_avg = location_data[metric].rolling(window=window).mean()
        return rolling_avg
    
    def generate_summary_report(self, location=None, start_date=None, 
                               end_date=None, date_column='date'):
        """
        Generate summary statistics report for location and/or time period.
        
        Parameters
        ----------
        location : str, optional
            Specific location to analyze (default: all locations)
        start_date : str or datetime, optional
            Start date for analysis
        end_date : str or datetime, optional
            End date for analysis
        date_column : str, optional
            Column containing dates (default: 'date')
            
        Returns
        -------
        dict
            Dictionary containing summary statistics
            
        Examples
        --------
        >>> analyzer = StatisticalAnalyzer(df)
        >>> summary = analyzer.generate_summary_report('United States')
        >>> print(f"Total cases: {summary['total_cases']}")
        """
        filtered_data = self.data.copy()
        
        # Filter by location
        if location:
            filtered_data = filtered_data[filtered_data['location'] == location]
            
        # Filter by date range
        if start_date:
            start_date = pd.to_datetime(start_date)
            filtered_data = filtered_data[filtered_data[date_column] >= start_date]
        if end_date:
            end_date = pd.to_datetime(end_date)
            filtered_data = filtered_data[filtered_data[date_column] <= end_date]
            
        summary = {}
        
        # Calculate totals and averages
        if 'cases' in filtered_data.columns:
            summary['total_cases'] = int(filtered_data['cases'].max())
            summary['average_daily_cases'] = float(filtered_data['cases'].mean())
            summary['peak_cases'] = int(filtered_data['cases'].max())
            
        if 'deaths' in filtered_data.columns:
            summary['total_deaths'] = int(filtered_data['deaths'].max())
            summary['average_daily_deaths'] = float(filtered_data['deaths'].mean())
            
        summary['date_range'] = (
            filtered_data[date_column].min(),
            filtered_data[date_column].max()
        )
        
        return summary
    
    def calculate_case_fatality_rate(self, location=None):
        """
        Calculate case fatality rate (deaths/cases ratio).
        
        Parameters
        ----------
        location : str, optional
            Specific location to analyze (default: all locations)
            
        Returns
        -------
        float
            Case fatality rate as percentage
            
        Examples
        --------
        >>> analyzer = StatisticalAnalyzer(df)
        >>> cfr = analyzer.calculate_case_fatality_rate('Italy')
        >>> print(f"Case fatality rate: {cfr:.2f}%")
        """
        filtered_data = self.data.copy()
        
        if location:
            filtered_data = filtered_data[filtered_data['location'] == location]
            
        if 'cases' not in filtered_data.columns or 'deaths' not in filtered_data.columns:
            raise ValueError("Dataset must contain 'cases' and 'deaths' columns")
            
        total_cases = filtered_data['cases'].max()
        total_deaths = filtered_data['deaths'].max()
        
        if total_cases == 0:
            return 0.0
            
        cfr = (total_deaths / total_cases) * 100
        return cfr
    
    def compare_locations(self, locations, metric='cases'):
        """
        Compare metric across multiple locations.
        
        Parameters
        ----------
        locations : list
            List of location names to compare
        metric : str, optional
            Metric to compare (default: 'cases')
            
        Returns
        -------
        pd.DataFrame
            Comparison table with statistics for each location
            
        Examples
        --------
        >>> analyzer = StatisticalAnalyzer(df)
        >>> comparison = analyzer.compare_locations(['US', 'UK', 'Italy'], 'cases')
        """
        comparison_data = []
        
        for location in locations:
            location_data = self.data[self.data['location'] == location]
            
            if metric not in location_data.columns:
                continue
                
            stats = {
                'location': location,
                'total': location_data[metric].max(),
                'mean': location_data[metric].mean(),
                'median': location_data[metric].median(),
                'std': location_data[metric].std(),
                'min': location_data[metric].min(),
                'max': location_data[metric].max()
            }
            comparison_data.append(stats)
            
        return pd.DataFrame(comparison_data)
