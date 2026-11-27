"""
Feature engineering for PitGenius ML models.
Transforms raw FastF1 data into ML-ready features.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Engineers features from raw F1 data for ML models."""
    
    def __init__(self):
        self.team_colors = {
            'Red Bull Racing': '#3671C6',
            'Ferrari': '#E8002D',
            'Mercedes': '#27F4D2',
            'McLaren': '#FF8000',
            'Aston Martin': '#229971',
            'Alpine': '#FF87BC',
            'Williams': '#64C4FF',
            'AlphaTauri': '#5E8FAA',
            'Alfa Romeo': '#C92D4B',
            'Haas': '#B6BABD',
            'Kick Sauber': '#52E252',
            'RB': '#6692FF',
        }
    
    def create_race_outcome_features(self, laps_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features for race outcome prediction model.
        
        Features include:
        - Driver and constructor identifiers
        - Grid position
        - Average lap times by sector
        - Tire compound usage
        - Pit stop count and timing
        - Weather conditions
        - Track temperature
        
        Returns DataFrame with one row per driver per race.
        """
        if laps_df is None or len(laps_df) == 0:
            return pd.DataFrame()
        
        # Group by driver and race (season + round + event)
        driver_features = []
        
        for (season, round_num, event_name, driver), group in laps_df.groupby([
            'Season', 'Round', 'EventName', 'Driver'
        ]):
            features = {
                'Season': season,
                'Round': round_num,
                'EventName': event_name,
                'Driver': driver,
                'DriverNumber': group['DriverNumber'].iloc[0],
                'Team': group['Team'].iloc[0] if 'Team' in group.columns else None,
                'GridPosition': group['GridPosition'].iloc[0] if 'GridPosition' in group.columns else None,
                'Position': group['Position'].iloc[0] if 'Position' in group.columns else None,
                'TotalLaps': len(group),
                'PitStops': group['PitOutTime'].notna().sum() if 'PitOutTime' in group.columns else 0,
            }
            
            # Lap time statistics
            if 'LapTime' in group.columns:
                valid_laps = group[group['LapTime'].notna()]
                if len(valid_laps) > 0:
                    features['AvgLapTime'] = valid_laps['LapTime'].dt.total_seconds().mean()
                    features['BestLapTime'] = valid_laps['LapTime'].dt.total_seconds().min()
                    features['LapTimeStd'] = valid_laps['LapTime'].dt.total_seconds().std()
            
            # Sector times
            for sector in ['Sector1Time', 'Sector2Time', 'Sector3Time']:
                if sector in group.columns:
                    valid_sectors = group[group[sector].notna()]
                    if len(valid_sectors) > 0:
                        features[f'Avg{sector}'] = valid_sectors[sector].dt.total_seconds().mean()
                        features[f'Best{sector}'] = valid_sectors[sector].dt.total_seconds().min()
            
            # Tire compound distribution
            if 'Compound' in group.columns:
                for compound in ['Soft', 'Medium', 'Hard', 'Intermediate', 'Wet']:
                    compound_laps = group[group['Compound'] == compound]
                    features[f'{compound}Laps'] = len(compound_laps)
            
            # Track position evolution
            if 'Position' in group.columns:
                positions = group['Position'].dropna()
                if len(positions) > 0:
                    features['StartPosition'] = positions.iloc[0]
                    features['EndPosition'] = positions.iloc[-1]
                    features['PositionGain'] = features['StartPosition'] - features['EndPosition']
            
            driver_features.append(features)
        
        feature_df = pd.DataFrame(driver_features)
        logger.info(f"Created race outcome features for {len(feature_df)} driver-race combinations")
        return feature_df
    
    def create_strategy_features(self, laps_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features for pit strategy / tire degradation model.
        
        Features include:
        - Tire compound
        - Tire age (laps on current tire)
        - Stint length
        - Track temperature
        - Air temperature
        - Lap time delta vs previous lap
        
        Returns DataFrame with one row per lap.
        """
        if laps_df is None or len(laps_df) == 0:
            return pd.DataFrame()
        
        laps = laps_df.copy()
        
        # Calculate tire age per stint
        laps = laps.sort_values(['DriverNumber', 'LapNumber'])
        laps['TireAge'] = laps.groupby(['DriverNumber', 'Stint']).cumcount() + 1
        
        # Calculate lap time delta
        laps['PrevLapTime'] = laps.groupby('DriverNumber')['LapTime'].shift(1)
        if 'LapTime' in laps.columns:
            laps['LapTimeDelta'] = laps['LapTime'].dt.total_seconds() - laps['PrevLapTime'].dt.total_seconds()
        
        # Merge weather data if available
        if weather_df is not None and len(weather_df) > 0:
            # Simple merge on session (could be improved with time-based matching)
            weather_agg = weather_df.groupby(['Season', 'Round', 'SessionName']).agg({
                'TrackTemp': 'mean',
                'AirTemp': 'mean',
                'Humidity': 'mean',
                'WindSpeed': 'mean',
            }).reset_index()
            
            laps = laps.merge(
                weather_agg,
                on=['Season', 'Round', 'SessionName'],
                how='left'
            )
        
        # Select relevant columns
        feature_cols = [
            'Season', 'Round', 'EventName', 'Driver', 'DriverNumber', 'Team',
            'LapNumber', 'Compound', 'TireAge', 'Stint',
            'LapTime', 'LapTimeDelta',
            'TrackTemp', 'AirTemp', 'Humidity', 'WindSpeed'
        ]
        
        available_cols = [col for col in feature_cols if col in laps.columns]
        feature_df = laps[available_cols].copy()
        
        logger.info(f"Created strategy features for {len(feature_df)} laps")
        return feature_df
    
    def create_corner_features(self, telemetry_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Create corner-level features from telemetry data.
        
        Extracts per-corner statistics:
        - Apex speed
        - Entry speed
        - Exit speed
        - Throttle % at apex
        - Brake pressure at apex
        - Steering angle at apex
        
        Returns DataFrame with corner-level metrics.
        """
        corner_features = []
        
        for lap_id, telemetry in telemetry_dict.items():
            if telemetry is None or len(telemetry) == 0:
                continue
            
            # Extract driver and lap number from ID
            parts = lap_id.split('_')
            driver_num = parts[0]
            lap_num = parts[1]
            
            # Basic telemetry statistics
            features = {
                'LapID': lap_id,
                'DriverNumber': driver_num,
                'LapNumber': int(lap_num),
            }
            
            # Speed statistics
            if 'Speed' in telemetry.columns:
                features['AvgSpeed'] = telemetry['Speed'].mean()
                features['MaxSpeed'] = telemetry['Speed'].max()
                features['MinSpeed'] = telemetry['Speed'].min()
            
            # Throttle statistics
            if 'Throttle' in telemetry.columns:
                features['AvgThrottle'] = telemetry['Throttle'].mean()
                features['MaxThrottle'] = telemetry['Throttle'].max()
            
            # Brake usage
            if 'Brake' in telemetry.columns:
                features['BrakeUsage'] = telemetry['Brake'].sum() / len(telemetry)
            
            # Gear statistics
            if 'nGear' in telemetry.columns:
                features['AvgGear'] = telemetry['nGear'].mean()
                features['MaxGear'] = telemetry['nGear'].max()
            
            # RPM statistics
            if 'RPM' in telemetry.columns:
                features['AvgRPM'] = telemetry['RPM'].mean()
                features['MaxRPM'] = telemetry['RPM'].max()
            
            # DRS usage
            if 'DRS' in telemetry.columns:
                features['DRSUsage'] = telemetry['DRS'].sum() / len(telemetry)
            
            corner_features.append(features)
        
        feature_df = pd.DataFrame(corner_features)
        logger.info(f"Created corner features for {len(feature_df)} laps")
        return feature_df
    
    def add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add derived features to an existing feature DataFrame.
        
        Includes:
        - Fuel-adjusted lap times
        - Overtake counts
        - Position delta
        """
        if df is None or len(df) == 0:
            return df
        
        df = df.copy()
        
        # Add fuel adjustment (lap times typically improve as fuel burns off)
        if 'LapNumber' in df.columns and 'LapTime' in df.columns:
            df['FuelAdjustedLapTime'] = df['LapTime'] - (df['LapNumber'] * 0.02)  # Approx 0.02s per lap
        
        # Add overtake count (position changes)
        if 'Position' in df.columns:
            df = df.sort_values(['Driver', 'LapNumber'])
            df['PositionChange'] = df.groupby('Driver')['Position'].diff().abs()
            df['Overtakes'] = df['PositionChange'].fillna(0)
        
        return df
    
    def clean_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and validate feature DataFrame.
        
        - Handle missing values
        - Remove outliers
        - Ensure data types are correct
        """
        if df is None or len(df) == 0:
            return df
        
        df = df.copy()
        
        # Remove rows with missing critical values
        critical_cols = ['Driver', 'Season']
        for col in critical_cols:
            if col in df.columns:
                df = df[df[col].notna()]
        
        # Fill numeric missing values with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isna().sum() > 0:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
        
        # Remove extreme outliers (> 3 std deviations)
        for col in numeric_cols:
            if df[col].std() > 0:
                mean = df[col].mean()
                std = df[col].std()
                df = df[(df[col] >= mean - 3*std) & (df[col] <= mean + 3*std)]
        
        logger.info(f"Cleaned features: {len(df)} rows remaining")
        return df


def main():
    """Test feature engineering."""
    from data_pipeline import PitGeniusDataPipeline
    
    # Initialize pipeline
    pipeline = PitGeniusDataPipeline()
    
    # Load processed data
    data = pipeline.load_processed_data()
    
    if 'laps' in data and len(data['laps']) > 0:
        engineer = FeatureEngineer()
        
        # Create race outcome features
        outcome_features = engineer.create_race_outcome_features(data['laps'])
        print(f"Race outcome features: {len(outcome_features)} rows")
        print(outcome_features.head())
        
        # Create strategy features
        strategy_features = engineer.create_strategy_features(
            data['laps'], 
            data.get('weather')
        )
        print(f"\nStrategy features: {len(strategy_features)} rows")
        print(strategy_features.head())


if __name__ == '__main__':
    main()
