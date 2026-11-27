"""
ETL Pipeline for PitGenius - Extract, Transform, Load FastF1 data into database.
Populates the database with historical race data for fast dashboard queries.
"""

import sys
from pathlib import Path
import logging
from datetime import datetime
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from database import (
    init_database, insert_event, insert_session, insert_driver,
    insert_laps_batch, insert_telemetry_batch, get_session_id,
    get_lap_id, get_database_stats, clear_database
)

# Import theme from app directory
sys.path.insert(0, str(Path(__file__).parent.parent / 'app'))
from theme import TEAM_COLORS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_and_load_season(season: int, force_refresh: bool = False):
    """Extract and load all data for a season."""
    try:
        import fastf1
    except ImportError:
        logger.error("FastF1 not installed. Run: pip install fastf1")
        return
    
    # Initialize database
    init_database()
    
    if force_refresh:
        logger.info("Clearing existing database...")
        clear_database()
    
    # Enable FastF1 cache
    cache_dir = Path(__file__).parent.parent / 'data' / 'raw'
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    
    logger.info(f"Starting ETL for season {season}")
    
    try:
        # Get event schedule
        schedule = fastf1.get_event_schedule(season, include_testing=False)
        
        # Filter out testing events
        if len(schedule) > 0:
            schedule = schedule[schedule['EventFormat'] != 'testing']
            schedule = schedule[schedule['EventName'] != 'Pre-Season Testing']
        
        logger.info(f"Found {len(schedule)} events for {season}")
        
        for _, event in schedule.iterrows():
            round_num = event['RoundNumber']
            event_name = event['EventName']
            
            logger.info(f"Processing R{round_num}: {event_name}")
            
            # Insert event
            event_data = {
                'season': season,
                'round_number': round_num,
                'event_name': event_name,
                'location': event.get('Location', ''),
                'country': event.get('Country', ''),
                'circuit_name': event.get('OfficialName', ''),
                'event_date': str(event.get('EventDate', '')),
                'event_format': event.get('EventFormat', 'race')
            }
            event_id = insert_event(event_data)
            
            if event_id == -1:
                logger.error(f"Failed to insert event {event_name}")
                continue
            
            # Determine session types
            session_types = ['FP1', 'FP2', 'FP3', 'Qualifying', 'Sprint', 'Race']
            if not event.get('Sprint', False):
                session_types = [s for s in session_types if s != 'Sprint']
            
            # Process each session
            for session_name in session_types:
                logger.info(f"  Processing {session_name}...")
                
                try:
                    # Load session
                    session = fastf1.get_session(season, round_num, session_name)
                    session.load(telemetry=True, laps=True, weather=True, messages=True)
                    
                    # Insert session
                    session_data = {
                        'event_id': event_id,
                        'session_name': session_name,
                        'session_date': str(session.date),
                        'session_type': 'race' if session_name in ['Race', 'Sprint'] else 'practice'
                    }
                    session_id = insert_session(session_data)
                    
                    if session_id == -1:
                        logger.error(f"Failed to insert session {session_name}")
                        continue
                    
                    # Insert drivers from laps dataframe (more reliable than session.drivers)
                    if session.laps is not None and len(session.laps) > 0 and 'Driver' in session.laps.columns:
                        unique_drivers = session.laps['Driver'].unique()
                        for driver_code in unique_drivers:
                            try:
                                # Get driver info from laps
                                driver_laps = session.laps[session.laps['Driver'] == driver_code]
                                team_name = driver_laps['Team'].iloc[0] if 'Team' in driver_laps.columns else 'Unknown'
                                
                                driver_data = {
                                    'driver_code': driver_code,
                                    'driver_number': int(driver_code) if driver_code.isdigit() else None,
                                    'full_name': driver_code,
                                    'team_name': team_name,
                                    'team_color': TEAM_COLORS.get(team_name, '#666666')
                                }
                                insert_driver(driver_data)
                            except Exception as e:
                                logger.warning(f"Error inserting driver {driver_code}: {e}")
                    
                    # Insert laps
                    if session.laps is not None and len(session.laps) > 0:
                        try:
                            laps_df = session.laps.copy()
                            
                            # Check required columns exist
                            required_cols = ['Driver', 'LapNumber', 'LapTime', 'Sector1Time',
                                           'Sector2Time', 'Sector3Time', 'Compound', 'TyreLife',
                                           'PitStops', 'Position']
                            available_cols = [col for col in required_cols if col in laps_df.columns]
                            
                            if len(available_cols) < len(required_cols):
                                logger.warning(f"Missing columns in laps data: {set(required_cols) - set(available_cols)}")
                            
                            # Prepare laps dataframe with available columns
                            laps_to_insert = laps_df[available_cols].copy()
                            
                            # Add optional columns if available
                            for col in ['GapToLeader', 'Interval']:
                                if col in laps_df.columns:
                                    laps_to_insert[col] = laps_df[col]
                            
                            # Convert timedelta to seconds
                            for col in ['LapTime', 'Sector1Time', 'Sector2Time', 'Sector3Time']:
                                if col in laps_to_insert.columns:
                                    laps_to_insert[col] = laps_to_insert[col].apply(
                                        lambda x: x.total_seconds() if pd.notna(x) and hasattr(x, 'total_seconds') else x
                                    )
                            
                            # Rename columns to match database schema
                            col_mapping = {
                                'Driver': 'driver_code',
                                'LapNumber': 'lap_number',
                                'LapTime': 'lap_time',
                                'Sector1Time': 'sector1_time',
                                'Sector2Time': 'sector2_time',
                                'Sector3Time': 'sector3_time',
                                'Compound': 'compound',
                                'TyreLife': 'tyre_life',
                                'PitStops': 'pit_stops',
                                'Position': 'position',
                                'GapToLeader': 'gap_to_leader',
                                'Interval': 'interval'
                            }
                            laps_to_insert = laps_to_insert.rename(columns={k: v for k, v in col_mapping.items() if k in laps_to_insert.columns})
                            
                            # Insert laps
                            insert_laps_batch(laps_to_insert, session_id)
                            
                            # Insert telemetry for selected laps (first 3 laps per driver for performance)
                            logger.info(f"    Loading telemetry for sample laps...")
                            driver_list = list(laps_df['Driver'].unique())[:10]  # Limit to first 10 drivers
                            for driver in driver_list:
                                driver_laps = laps_df[laps_df['Driver'] == driver]
                                for lap_idx in range(min(3, len(driver_laps))):
                                    lap = driver_laps.iloc[lap_idx]
                                    lap_num = lap['LapNumber']
                                    
                                    # Get lap ID
                                    lap_id = get_lap_id(session_id, driver, lap_num)
                                    if lap_id is None:
                                        continue
                                    
                                    # Get telemetry
                                    try:
                                        tel = lap.get_telemetry()
                                        if tel is not None and len(tel) > 0:
                                            # Prepare telemetry dataframe
                                            tel_cols = ['Distance', 'Speed', 'Throttle', 'Brake', 'nGear', 'RPM', 'DRS']
                                            available_tel_cols = [col for col in tel_cols if col in tel.columns]
                                            tel_to_insert = tel[available_tel_cols].copy()
                                            
                                            tel_col_mapping = {
                                                'Distance': 'distance',
                                                'Speed': 'speed',
                                                'Throttle': 'throttle',
                                                'Brake': 'brake',
                                                'nGear': 'gear',
                                                'RPM': 'rpm',
                                                'DRS': 'drs'
                                            }
                                            tel_to_insert = tel_to_insert.rename(columns={k: v for k, v in tel_col_mapping.items() if k in tel_to_insert.columns})
                                            tel_to_insert['driver_code'] = driver
                                            
                                            insert_telemetry_batch(tel_to_insert, lap_id)
                                    except Exception as e:
                                        logger.warning(f"    Error loading telemetry for {driver} lap {lap_num}: {e}")
                        except Exception as e:
                            logger.error(f"    Error processing laps: {e}")
                            import traceback
                            traceback.print_exc()
                    
                    # Insert weather data
                    if session.weather_data is not None and len(session.weather_data) > 0:
                        try:
                            weather_df = session.weather_data.copy()
                            # Map FastF1 weather columns to database schema
                            weather_mapping = {
                                'Time': 'time',
                                'AirTemp': 'air_temp',
                                'TrackTemp': 'track_temp',
                                'Humidity': 'humidity',
                                'Pressure': 'pressure',
                                'WindSpeed': 'wind_speed',
                                'WindDirection': 'wind_direction',
                                'Rainfall': 'rain'
                            }
                            # Rename columns that exist
                            for old_col, new_col in weather_mapping.items():
                                if old_col in weather_df.columns:
                                    weather_df[new_col] = weather_df[old_col]
                            
                            weather_df['session_id'] = session_id
                            
                            # Select only columns that exist in database schema
                            db_weather_cols = ['session_id', 'time', 'air_temp', 'track_temp', 
                                             'humidity', 'pressure', 'wind_speed', 'wind_direction', 'rain']
                            available_weather_cols = [col for col in db_weather_cols if col in weather_df.columns]
                            weather_to_insert = weather_df[available_weather_cols]
                            
                            conn = __import__('database').get_connection()
                            weather_to_insert.to_sql('weather', conn, if_exists='append', index=False)
                            conn.commit()
                            conn.close()
                        except Exception as e:
                            logger.warning(f"Error inserting weather data: {e}")
                    
                    # Insert race control messages
                    if session.race_control_messages is not None and len(session.race_control_messages) > 0:
                        try:
                            messages_df = session.race_control_messages.copy()
                            # Map FastF1 message columns to database schema
                            message_mapping = {
                                'Time': 'time',
                                'Category': 'category',
                                'Message': 'message'
                            }
                            for old_col, new_col in message_mapping.items():
                                if old_col in messages_df.columns:
                                    messages_df[new_col] = messages_df[old_col]
                            
                            messages_df['session_id'] = session_id
                            
                            # Select only columns that exist in database schema
                            db_message_cols = ['session_id', 'time', 'category', 'message']
                            available_message_cols = [col for col in db_message_cols if col in messages_df.columns]
                            messages_to_insert = messages_df[available_message_cols]
                            
                            conn = __import__('database').get_connection()
                            messages_to_insert.to_sql('race_control_messages', conn, if_exists='append', index=False)
                            conn.commit()
                            conn.close()
                        except Exception as e:
                            logger.warning(f"Error inserting race control messages: {e}")
                    
                    logger.info(f"  Completed {session_name}")
                    
                except Exception as e:
                    logger.error(f"  Error processing {session_name}: {e}")
                    continue
        
        # Print final stats
        stats = get_database_stats()
        logger.info("=" * 50)
        logger.info("ETL Complete - Database Statistics:")
        for key, value in stats.items():
            logger.info(f"  {key}: {value}")
        logger.info("=" * 50)
        
    except Exception as e:
        logger.error(f"Error in ETL pipeline: {e}")
        raise


def main():
    """Main entry point for ETL pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description='ETL Pipeline for PitGenius')
    parser.add_argument('--season', type=int, default=2024, help='Season to extract')
    parser.add_argument('--force', action='store_true', help='Force refresh database')
    
    args = parser.parse_args()
    
    logger.info(f"Starting ETL for season {args.season}")
    extract_and_load_season(args.season, force_refresh=args.force)


if __name__ == '__main__':
    main()
