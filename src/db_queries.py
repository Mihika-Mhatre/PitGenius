"""
Database query module for PitGenius dashboard.
Provides fast queries to the SQLite database instead of calling FastF1 API.
"""

import pandas as pd
from pathlib import Path
import logging
from typing import Optional, List, Dict

from database import (
    init_database, get_events, get_session_id, get_laps, get_telemetry,
    get_lap_id, get_drivers, get_weather, get_race_control_messages,
    get_database_stats
)

logger = logging.getLogger(__name__)


def get_event_schedule(season: int) -> pd.DataFrame:
    """Get event schedule for a season from database."""
    events_df = get_events(season)
    
    if len(events_df) == 0:
        return pd.DataFrame()
    
    # Format to match FastF1 schedule structure
    schedule = pd.DataFrame({
        'RoundNumber': events_df['round_number'],
        'EventName': events_df['event_name'],
        'Location': events_df['location'],
        'Country': events_df['country'],
        'OfficialName': events_df['circuit_name'],
        'EventDate': events_df['event_date'],
        'EventFormat': events_df['event_format']
    })
    
    return schedule


def load_session_data(season: int, round_num: int, session_name: str):
    """Load session data from database (mimics FastF1 session object)."""
    # Initialize database if needed
    init_database()
    
    # Get session ID
    session_id = get_session_id(season, round_num, session_name)
    if session_id is None:
        logger.warning(f"Session not found: {season} R{round_num} {session_name}")
        return None
    
    # Create a mock session object with data from database
    class DatabaseSession:
        def __init__(self, session_id, season, round_num, session_name):
            self.session_id = session_id
            self.season = season
            self.round_num = round_num
            self.session_name = session_name
            self.laps = None
            self.drivers = {}
            self.weather_data = None
            self.race_control_messages = None
            self.event = type('obj', (object,), {'Location': 'Unknown'})()
    
    session = DatabaseSession(session_id, season, round_num, session_name)
    
    # Load laps
    laps_df = get_laps(session_id)
    if len(laps_df) > 0:
        # Convert to FastF1-like structure
        laps_df = laps_df.rename(columns={
            'driver_code': 'Driver',
            'lap_number': 'LapNumber',
            'lap_time': 'LapTime',
            'sector1_time': 'Sector1Time',
            'sector2_time': 'Sector2Time',
            'sector3_time': 'Sector3Time',
            'compound': 'Compound',
            'tyre_life': 'TyreLife',
            'pit_stops': 'PitStops',
            'position': 'Position',
            'gap_to_leader': 'GapToLeader',
            'interval': 'Interval'
        })
        
        # Convert seconds back to timedelta for compatibility
        for col in ['LapTime', 'Sector1Time', 'Sector2Time', 'Sector3Time']:
            if col in laps_df.columns:
                laps_df[col] = laps_df[col].apply(
                    lambda x: pd.Timedelta(seconds=x) if pd.notna(x) and x > 0 else pd.NaT
                )
        
        session.laps = laps_df
    
    # Load drivers
    drivers_df = get_drivers()
    for _, driver in drivers_df.iterrows():
        session.drivers[driver['driver_code']] = type('obj', (object,), {
            'number': driver['driver_number'],
            'full_name': driver['full_name'],
            'team': type('obj', (object,), {
                'name': driver['team_name']
            })
        })()
    
    # Load weather
    weather_df = get_weather(session_id)
    if len(weather_df) > 0:
        session.weather_data = weather_df
    
    # Load race control messages
    messages_df = get_race_control_messages(session_id)
    if len(messages_df) > 0:
        session.race_control_messages = messages_df
    
    # Set event location
    events_df = get_events(season)
    event = events_df[events_df['round_number'] == round_num]
    if len(event) > 0:
        session.event.Location = event.iloc[0]['location']
    
    logger.info(f"Loaded session from database: {len(session.laps) if session.laps else 0} laps")
    return session


def get_lap_telemetry(session_id: int, driver_code: str, lap_number: int) -> Optional[pd.DataFrame]:
    """Get telemetry data for a specific lap from database."""
    lap_id = get_lap_id(session_id, driver_code, lap_number)
    if lap_id is None:
        return None
    
    tel_df = get_telemetry(lap_id)
    if len(tel_df) == 0:
        return None
    
    # Convert to FastF1-like structure
    tel_df = tel_df.rename(columns={
        'distance': 'Distance',
        'speed': 'Speed',
        'throttle': 'Throttle',
        'brake': 'Brake',
        'gear': 'nGear',
        'rpm': 'RPM',
        'drs': 'DRS'
    })
    
    return tel_df


def get_database_info() -> Dict:
    """Get database information for dashboard display."""
    stats = get_database_stats()
    return {
        'total_events': stats.get('events', 0),
        'total_sessions': stats.get('sessions', 0),
        'total_laps': stats.get('laps', 0),
        'total_telemetry_points': stats.get('telemetry', 0),
        'seasons_available': stats('seasons', []),
        'db_size_mb': stats.get('db_size_mb', 0)
    }


if __name__ == '__main__':
    # Test database queries
    init_database()
    
    print("Testing database queries...")
    
    # Get schedule
    schedule = get_event_schedule(2024)
    print(f"Events in 2024: {len(schedule)}")
    
    # Get database stats
    stats = get_database_stats()
    print(f"Database stats: {stats}")
