"""
PitGenius Data Pipeline
Pulls F1 data via FastF1 with local caching, processes features for ML models.
Supports incremental updates and automatic season detection from 2024 onward.
"""

import fastf1
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import json
import hashlib
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'
IMAGES_DIR = DATA_DIR / 'images'
CACHE_DIR = RAW_DIR / 'fastf1_http_cache.sqlite'
MANIFEST_FILE = PROCESSED_DIR / 'manifest.json'
EXCLUSION_LOG = PROCESSED_DIR / 'exclusion_log.csv'

# Team colors for dashboard
TEAM_COLORS = {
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

# Tire compound colors
TIRE_COLORS = {
    'Soft': '#e8002d',
    'Medium': '#f1c40f',
    'Hard': '#e8e8e8',
    'Intermediate': '#39b54a',
    'Wet': '#0067ff',
}


class PitGeniusDataPipeline:
    """Main data pipeline for PitGenius."""
    
    def __init__(self, cache_dir: Optional[Path] = None, incremental: bool = False):
        """
        Initialize the data pipeline.
        
        Args:
            cache_dir: Path to FastF1 cache directory. Defaults to data/raw/
            incremental: If True, only fetch sessions not already cached
        """
        self.cache_dir = cache_dir or CACHE_DIR.parent
        self.incremental = incremental
        
        # Enable FastF1 caching
        fastf1.Cache.enable_cache(str(self.cache_dir))
        logger.info(f"FastF1 cache enabled at: {self.cache_dir}")
        
        # Create directories if they don't exist
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        (IMAGES_DIR / 'telemetry').mkdir(parents=True, exist_ok=True)
        (IMAGES_DIR / 'livery').mkdir(parents=True, exist_ok=True)
        
        # Load or create manifest
        self.manifest = self._load_manifest()
        
    def _load_manifest(self) -> Dict:
        """Load the data manifest or create a new one."""
        if MANIFEST_FILE.exists():
            with open(MANIFEST_FILE, 'r') as f:
                return json.load(f)
        return {
            'version': '1.0',
            'files': {},
            'last_updated': None
        }
    
    def _save_manifest(self):
        """Save the current manifest state."""
        self.manifest['last_updated'] = datetime.now().isoformat()
        with open(MANIFEST_FILE, 'w') as f:
            json.dump(self.manifest, f, indent=2)
    
    def _get_file_hash(self, filepath: Path) -> str:
        """Calculate SHA256 hash of a file."""
        sha256_hash = hashlib.sha256()
        with open(filepath, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    
    def get_latest_season(self) -> int:
        """
        Auto-detect the latest available season from FastF1.
        Returns the most recent season with completed races.
        """
        current_year = datetime.now().year
        # Try current year first, then go back if needed
        for year in range(current_year, 2023, -1):
            try:
                schedule = fastf1.get_event_schedule(year)
                if len(schedule) > 0:
                    # Check if any races are completed
                    completed = schedule[schedule['RoundNumber'] > 0]
                    if len(completed) > 0:
                        logger.info(f"Latest available season: {year}")
                        return year
            except Exception as e:
                logger.warning(f"Could not get schedule for {year}: {e}")
                continue
        return 2024  # Fallback to 2024
    
    def get_available_rounds(self, season: int) -> List[int]:
        """Get list of available round numbers for a given season."""
        try:
            schedule = fastf1.get_event_schedule(season)
            return schedule['RoundNumber'].tolist()
        except Exception as e:
            logger.error(f"Error getting rounds for season {season}: {e}")
            return []
    
    def is_session_cached(self, season: int, round_num: int, session_name: str) -> bool:
        """
        Check if a session is already in the FastF1 cache.
        
        Args:
            season: Season year
            round_num: Round number
            session_name: Session name (e.g., 'Race', 'Qualifying', 'FP1')
        
        Returns:
            True if cached, False otherwise
        """
        # FastF1 doesn't expose a direct cache check, so we try to load
        # and catch the exception if it fails
        try:
            session = fastf1.get_session(season, round_num, session_name)
            session.load(telemetry=False, laps=False, weather=False, messages=False)
            return True
        except Exception:
            return False
    
    def fetch_session(
        self, 
        season: int, 
        round_num: int, 
        session_name: str,
        force_refresh: bool = False
    ) -> Optional[fastf1.core.Session]:
        """
        Fetch a session from FastF1 with caching support.
        
        Args:
            season: Season year
            round_num: Round number
            session_name: Session name ('FP1', 'FP2', 'FP3', 'Qualifying', 'Sprint', 'Race')
            force_refresh: If True, ignore cache and refetch
        
        Returns:
            FastF1 Session object or None if fetch fails
        """
        if self.incremental and not force_refresh:
            if self.is_session_cached(season, round_num, session_name):
                logger.info(f"Session {season} R{round_num} {session_name} already cached, skipping")
                return None
        
        try:
            logger.info(f"Fetching {season} R{round_num} {session_name}...")
            session = fastf1.get_session(season, round_num, session_name)
            session.load()
            logger.info(f"Successfully loaded {season} R{round_num} {session_name}")
            return session
        except Exception as e:
            logger.error(f"Failed to fetch {season} R{round_num} {session_name}: {e}")
            return None
    
    def extract_lap_data(self, session: fastf1.core.Session) -> pd.DataFrame:
        """
        Extract comprehensive lap data from a session.
        
        Returns DataFrame with per-driver, per-lap metrics.
        """
        if session is None or session.laps is None or len(session.laps) == 0:
            return pd.DataFrame()
        
        laps = session.laps.copy()
        
        # Add session metadata
        laps['Season'] = session.year
        laps['Round'] = session.event.RoundNumber
        laps['SessionName'] = session.name
        laps['EventName'] = session.event.EventName
        laps['CircuitName'] = session.event.Location
        
        # Calculate gap to pole/leader
        if 'LapTime' in laps.columns:
            fastest_lap = laps['LapTime'].min()
            laps['GapToPole'] = (laps['LapTime'] - fastest_lap).dt.total_seconds()
        
        return laps
    
    def extract_telemetry(self, session: fastf1.core.Session) -> Dict[str, pd.DataFrame]:
        """
        Extract telemetry data for all laps in a session.
        
        Returns dict mapping lap identifier to telemetry DataFrame.
        """
        telemetry_dict = {}
        
        if session is None or session.laps is None or len(session.laps) == 0:
            return telemetry_dict
        
        for _, lap in session.laps.iterrows():
            try:
                tel = lap.get_telemetry()
                if tel is not None and len(tel) > 0:
                    lap_id = f"{lap['DriverNumber']}_{lap['LapNumber']}"
                    telemetry_dict[lap_id] = tel
            except Exception as e:
                logger.warning(f"Could not get telemetry for lap {lap['LapNumber']} of {lap['DriverNumber']}: {e}")
                continue
        
        return telemetry_dict
    
    def extract_weather_data(self, session: fastf1.core.Session) -> pd.DataFrame:
        """Extract weather data from session."""
        if session is None or session.weather_data is None:
            return pd.DataFrame()
        
        weather = session.weather_data.copy()
        weather['Season'] = session.year
        weather['Round'] = session.event.RoundNumber
        weather['SessionName'] = session.name
        
        return weather
    
    def extract_race_control_messages(self, session: fastf1.core.Session) -> pd.DataFrame:
        """Extract race control messages from session."""
        if session is None or session.race_control_messages is None:
            return pd.DataFrame()
        
        messages = session.race_control_messages.copy()
        messages['Season'] = session.year
        messages['Round'] = session.event.RoundNumber
        messages['SessionName'] = session.name
        
        return messages
    
    def fetch_season_data(
        self, 
        season: int, 
        rounds: Optional[List[int]] = None,
        session_types: Optional[List[str]] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch all data for a season (or specific rounds).
        
        Args:
            season: Season year
            rounds: List of round numbers to fetch. If None, fetch all available
            session_types: List of session types to fetch. If None, fetch all
        
        Returns:
            Dict containing 'laps', 'telemetry', 'weather', 'messages' DataFrames
        """
        if rounds is None:
            rounds = self.get_available_rounds(season)
        
        if session_types is None:
            session_types = ['FP1', 'FP2', 'FP3', 'Qualifying', 'Sprint', 'Race']
        
        all_laps = []
        all_telemetry = {}
        all_weather = []
        all_messages = []
        
        for round_num in rounds:
            schedule = fastf1.get_event_schedule(season)
            event = schedule[schedule['RoundNumber'] == round_num].iloc[0]
            
            # Determine which sessions exist for this event
            available_sessions = []
            for session_type in session_types:
                # Sprint weekends only have Sprint, not FP3
                if session_type == 'FP3' and event.get('Sprint', False):
                    continue
                if session_type == 'Sprint' and not event.get('Sprint', False):
                    continue
                available_sessions.append(session_type)
            
            for session_name in available_sessions:
                session = self.fetch_session(season, round_num, session_name)
                
                if session is not None:
                    # Extract data
                    laps = self.extract_lap_data(session)
                    if len(laps) > 0:
                        all_laps.append(laps)
                    
                    telemetry = self.extract_telemetry(session)
                    all_telemetry.update(telemetry)
                    
                    weather = self.extract_weather_data(session)
                    if len(weather) > 0:
                        all_weather.append(weather)
                    
                    messages = self.extract_race_control_messages(session)
                    if len(messages) > 0:
                        all_messages.append(messages)
        
        # Combine all data
        result = {
            'laps': pd.concat(all_laps, ignore_index=True) if all_laps else pd.DataFrame(),
            'telemetry': all_telemetry,
            'weather': pd.concat(all_weather, ignore_index=True) if all_weather else pd.DataFrame(),
            'messages': pd.concat(all_messages, ignore_index=True) if all_messages else pd.DataFrame(),
        }
        
        logger.info(f"Extracted {len(result['laps'])} laps, {len(result['telemetry'])} telemetry slices")
        return result
    
    def save_processed_data(self, data: Dict[str, pd.DataFrame], version: Optional[str] = None):
        """
        Save processed data to Parquet files with versioning.
        
        Args:
            data: Dict containing 'laps', 'weather', 'messages' DataFrames
            version: Version string (e.g., 'v20240101'). If None, uses current date
        """
        if version is None:
            version = f"v{datetime.now().strftime('%Y%m%d')}"
        
        # Save laps
        if 'laps' in data and len(data['laps']) > 0:
            laps_file = PROCESSED_DIR / f'race_laps_{version}.parquet'
            data['laps'].to_parquet(laps_file, index=False)
            
            # Update manifest
            file_hash = self._get_file_hash(laps_file)
            self.manifest['files'][laps_file.name] = {
                'type': 'laps',
                'version': version,
                'hash': file_hash,
                'rows': len(data['laps']),
                'created_at': datetime.now().isoformat()
            }
            logger.info(f"Saved {len(data['laps'])} laps to {laps_file}")
        
        # Save weather
        if 'weather' in data and len(data['weather']) > 0:
            weather_file = PROCESSED_DIR / f'weather_{version}.parquet'
            data['weather'].to_parquet(weather_file, index=False)
            
            file_hash = self._get_file_hash(weather_file)
            self.manifest['files'][weather_file.name] = {
                'type': 'weather',
                'version': version,
                'hash': file_hash,
                'rows': len(data['weather']),
                'created_at': datetime.now().isoformat()
            }
            logger.info(f"Saved weather data to {weather_file}")
        
        # Save messages
        if 'messages' in data and len(data['messages']) > 0:
            messages_file = PROCESSED_DIR / f'messages_{version}.parquet'
            data['messages'].to_parquet(messages_file, index=False)
            
            file_hash = self._get_file_hash(messages_file)
            self.manifest['files'][messages_file.name] = {
                'type': 'messages',
                'version': version,
                'hash': file_hash,
                'rows': len(data['messages']),
                'created_at': datetime.now().isoformat()
            }
            logger.info(f"Saved race control messages to {messages_file}")
        
        self._save_manifest()
    
    def load_processed_data(self, version: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """
        Load processed data from Parquet files.
        
        Args:
            version: Version string to load. If None, loads latest version
        
        Returns:
            Dict containing DataFrames for each data type
        """
        if version is None:
            # Find latest version from manifest
            versions = []
            for filename, info in self.manifest['files'].items():
                if info['type'] == 'laps':
                    versions.append(info['version'])
            if versions:
                version = max(versions)
            else:
                logger.warning("No processed data found")
                return {}
        
        result = {}
        for filename, info in self.manifest['files'].items():
            if info['version'] == version:
                filepath = PROCESSED_DIR / filename
                if filepath.exists():
                    result[info['type']] = pd.read_parquet(filepath)
                    logger.info(f"Loaded {info['type']} from {filename}")
        
        return result


def main():
    """Main entry point for running the data pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description='PitGenius Data Pipeline')
    parser.add_argument('--season', type=int, default=None, help='Season year (default: latest)')
    parser.add_argument('--rounds', type=int, nargs='+', default=None, help='Round numbers to fetch')
    parser.add_argument('--incremental', action='store_true', help='Only fetch uncached sessions')
    parser.add_argument('--version', type=str, default=None, help='Version tag for output files')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = PitGeniusDataPipeline(incremental=args.incremental)
    
    # Determine season
    season = args.season if args.season else pipeline.get_latest_season()
    logger.info(f"Processing season {season}")
    
    # Fetch data
    data = pipeline.fetch_season_data(season, rounds=args.rounds)
    
    # Save processed data
    pipeline.save_processed_data(data, version=args.version)
    
    logger.info("Data pipeline complete!")


if __name__ == '__main__':
    main()
