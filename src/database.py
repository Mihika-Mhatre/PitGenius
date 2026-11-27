"""
Database module for PitGenius - SQLite database for F1 data storage.
Provides fast queries and eliminates repeated FastF1 API calls.
"""

import sqlite3
import pandas as pd
from pathlib import Path
from typing import Optional, List, Dict
import logging
from datetime import datetime
import json

logger = logging.getLogger(__name__)

# Database path
BASE_DIR = Path(__file__).parent.parent
DB_PATH = BASE_DIR / 'data' / 'pitgenius.db'


def init_database():
    """Initialize the database with all required tables."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Events table (race weekends)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            season INTEGER NOT NULL,
            round_number INTEGER NOT NULL,
            event_name TEXT NOT NULL,
            location TEXT,
            country TEXT,
            circuit_name TEXT,
            event_date TEXT,
            event_format TEXT,
            UNIQUE(season, round_number)
        )
    ''')
    
    # Sessions table (FP1, FP2, FP3, Qualifying, Sprint, Race)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id INTEGER NOT NULL,
            session_name TEXT NOT NULL,
            session_date TEXT,
            session_type TEXT,
            FOREIGN KEY (event_id) REFERENCES events(id),
            UNIQUE(event_id, session_name)
        )
    ''')
    
    # Drivers table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS drivers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            driver_code TEXT UNIQUE NOT NULL,
            driver_number INTEGER,
            full_name TEXT,
            team_name TEXT,
            team_color TEXT
        )
    ''')
    
    # Laps table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS laps (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            driver_code TEXT NOT NULL,
            lap_number INTEGER NOT NULL,
            lap_time REAL,
            sector1_time REAL,
            sector2_time REAL,
            sector3_time REAL,
            compound TEXT,
            tyre_life INTEGER,
            pit_stops INTEGER,
            position INTEGER,
            gap_to_leader REAL,
            interval REAL,
            FOREIGN KEY (session_id) REFERENCES sessions(id),
            FOREIGN KEY (driver_code) REFERENCES drivers(driver_code)
        )
    ''')
    
    # Telemetry table (sampled data for performance)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lap_id INTEGER NOT NULL,
            driver_code TEXT NOT NULL,
            distance REAL,
            speed REAL,
            throttle REAL,
            brake REAL,
            gear INTEGER,
            rpm REAL,
            drs INTEGER,
            n_gear INTEGER,
            FOREIGN KEY (lap_id) REFERENCES laps(id)
        )
    ''')
    
    # Weather table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS weather (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            time TEXT,
            air_temp REAL,
            track_temp REAL,
            humidity REAL,
            pressure REAL,
            wind_speed REAL,
            wind_direction REAL,
            rain REAL,
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        )
    ''')
    
    # Race control messages table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS race_control_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            time TEXT,
            category TEXT,
            message TEXT,
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        )
    ''')
    
    # Create indexes for performance
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_laps_session ON laps(session_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_laps_driver ON laps(driver_code)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_telemetry_lap ON telemetry(lap_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_sessions_event ON sessions(event_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_events_season ON events(season)')
    
    conn.commit()
    conn.close()
    
    logger.info(f"Database initialized at {DB_PATH}")


def get_connection():
    """Get a database connection."""
    return sqlite3.connect(DB_PATH)


def insert_event(event_data: Dict) -> int:
    """Insert an event into the database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            INSERT OR REPLACE INTO events 
            (season, round_number, event_name, location, country, circuit_name, event_date, event_format)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            event_data['season'],
            event_data['round_number'],
            event_data['event_name'],
            event_data.get('location', ''),
            event_data.get('country', ''),
            event_data.get('circuit_name', ''),
            event_data.get('event_date', ''),
            event_data.get('event_format', 'race')
        ))
        event_id = cursor.lastrowid
        conn.commit()
        return event_id
    except Exception as e:
        logger.error(f"Error inserting event: {e}")
        conn.rollback()
        return -1
    finally:
        conn.close()


def insert_session(session_data: Dict) -> int:
    """Insert a session into the database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            INSERT OR REPLACE INTO sessions 
            (event_id, session_name, session_date, session_type)
            VALUES (?, ?, ?, ?)
        ''', (
            session_data['event_id'],
            session_data['session_name'],
            session_data.get('session_date', ''),
            session_data.get('session_type', 'practice')
        ))
        session_id = cursor.lastrowid
        conn.commit()
        return session_id
    except Exception as e:
        logger.error(f"Error inserting session: {e}")
        conn.rollback()
        return -1
    finally:
        conn.close()


def insert_driver(driver_data: Dict):
    """Insert a driver into the database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            INSERT OR REPLACE INTO drivers 
            (driver_code, driver_number, full_name, team_name, team_color)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            driver_data['driver_code'],
            driver_data.get('driver_number'),
            driver_data.get('full_name', ''),
            driver_data.get('team_name', ''),
            driver_data.get('team_color', '')
        ))
        conn.commit()
    except Exception as e:
        logger.error(f"Error inserting driver: {e}")
        conn.rollback()
    finally:
        conn.close()


def insert_laps_batch(laps_df: pd.DataFrame, session_id: int):
    """Insert multiple laps into the database."""
    conn = get_connection()
    
    try:
        laps_df['session_id'] = session_id
        laps_df.to_sql('laps', conn, if_exists='append', index=False)
        conn.commit()
        logger.info(f"Inserted {len(laps_df)} laps for session {session_id}")
    except Exception as e:
        logger.error(f"Error inserting laps: {e}")
        conn.rollback()
    finally:
        conn.close()


def insert_telemetry_batch(telemetry_df: pd.DataFrame, lap_id: int):
    """Insert telemetry data into the database (sampled for performance)."""
    conn = get_connection()
    
    try:
        # Sample telemetry to reduce storage (every 10th point)
        telemetry_sampled = telemetry_df.iloc[::10].copy()
        telemetry_sampled['lap_id'] = lap_id
        
        telemetry_sampled.to_sql('telemetry', conn, if_exists='append', index=False)
        conn.commit()
        logger.info(f"Inserted {len(telemetry_sampled)} telemetry points for lap {lap_id}")
    except Exception as e:
        logger.error(f"Error inserting telemetry: {e}")
        conn.rollback()
    finally:
        conn.close()


def get_events(season: int) -> pd.DataFrame:
    """Get all events for a season."""
    conn = get_connection()
    
    try:
        query = '''
            SELECT * FROM events 
            WHERE season = ? 
            ORDER BY round_number
        '''
        df = pd.read_sql_query(query, conn, params=(season,))
        return df
    finally:
        conn.close()


def get_session_id(season: int, round_number: int, session_name: str) -> Optional[int]:
    """Get session ID for a specific session."""
    conn = get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            SELECT sessions.id 
            FROM sessions 
            JOIN events ON sessions.event_id = events.id
            WHERE events.season = ? 
            AND events.round_number = ? 
            AND sessions.session_name = ?
        ''', (season, round_number, session_name))
        result = cursor.fetchone()
        return result[0] if result else None
    finally:
        conn.close()


def get_laps(session_id: int, driver_codes: Optional[List[str]] = None) -> pd.DataFrame:
    """Get laps for a session, optionally filtered by drivers."""
    conn = get_connection()
    
    try:
        if driver_codes:
            placeholders = ','.join(['?'] * len(driver_codes))
            query = f'''
                SELECT * FROM laps 
                WHERE session_id = ? 
                AND driver_code IN ({placeholders})
                ORDER BY lap_number
            '''
            df = pd.read_sql_query(query, conn, params=[session_id] + driver_codes)
        else:
            query = '''
                SELECT * FROM laps 
                WHERE session_id = ? 
                ORDER BY lap_number
            '''
            df = pd.read_sql_query(query, conn, params=(session_id,))
        return df
    finally:
        conn.close()


def get_telemetry(lap_id: int) -> pd.DataFrame:
    """Get telemetry data for a specific lap."""
    conn = get_connection()
    
    try:
        query = '''
            SELECT * FROM telemetry 
            WHERE lap_id = ? 
            ORDER BY distance
        '''
        df = pd.read_sql_query(query, conn, params=(lap_id,))
        return df
    finally:
        conn.close()


def get_lap_id(session_id: int, driver_code: str, lap_number: int) -> Optional[int]:
    """Get lap ID for a specific lap."""
    conn = get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            SELECT id FROM laps 
            WHERE session_id = ? 
            AND driver_code = ? 
            AND lap_number = ?
        ''', (session_id, driver_code, lap_number))
        result = cursor.fetchone()
        return result[0] if result else None
    finally:
        conn.close()


def get_drivers() -> pd.DataFrame:
    """Get all drivers."""
    conn = get_connection()
    
    try:
        query = 'SELECT * FROM drivers'
        df = pd.read_sql_query(query, conn)
        return df
    finally:
        conn.close()


def get_weather(session_id: int) -> pd.DataFrame:
    """Get weather data for a session."""
    conn = get_connection()
    
    try:
        query = 'SELECT * FROM weather WHERE session_id = ?'
        df = pd.read_sql_query(query, conn, params=(session_id,))
        return df
    finally:
        conn.close()


def get_race_control_messages(session_id: int) -> pd.DataFrame:
    """Get race control messages for a session."""
    conn = get_connection()
    
    try:
        query = 'SELECT * FROM race_control_messages WHERE session_id = ?'
        df = pd.read_sql_query(query, conn, params=(session_id,))
        return df
    finally:
        conn.close()


def get_database_stats() -> Dict:
    """Get database statistics."""
    conn = get_connection()
    cursor = conn.cursor()
    
    stats = {}
    
    try:
        # Count records in each table
        for table in ['events', 'sessions', 'drivers', 'laps', 'telemetry', 'weather', 'race_control_messages']:
            cursor.execute(f'SELECT COUNT(*) FROM {table}')
            stats[table] = cursor.fetchone()[0]
        
        # Get seasons available
        cursor.execute('SELECT DISTINCT season FROM events ORDER BY season')
        stats['seasons'] = [row[0] for row in cursor.fetchall()]
        
        # Database size
        stats['db_size_mb'] = DB_PATH.stat().st_size / (1024 * 1024)
        
        return stats
    finally:
        conn.close()


def clear_database():
    """Clear all data from database (for testing)."""
    conn = get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute('DELETE FROM telemetry')
        cursor.execute('DELETE FROM race_control_messages')
        cursor.execute('DELETE FROM weather')
        cursor.execute('DELETE FROM laps')
        cursor.execute('DELETE FROM sessions')
        cursor.execute('DELETE FROM drivers')
        cursor.execute('DELETE FROM events')
        conn.commit()
        logger.info("Database cleared")
    finally:
        conn.close()


if __name__ == '__main__':
    # Initialize database
    init_database()
    
    # Print stats
    stats = get_database_stats()
    print("Database Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
