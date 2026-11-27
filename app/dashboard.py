"""
PitGenius Dashboard - Race Engineer Timing Monitor
Streamlit app that mimics an F1 pit wall interface.
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import logging

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from theme import TEAM_COLORS, DRIVER_TEAMS, SECTOR_COLORS, TIRE_COLORS, COLORS, CUSTOM_CSS, FONTS_IMPORT, F1_LOGO_SVG
from auth import init_auth, check_authentication, render_logout_button, is_admin, render_admin_panel

# Database queries (faster than FastF1 API)
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
try:
    from db_queries import get_event_schedule as db_get_event_schedule, load_session_data as db_load_session_data, get_lap_telemetry
    USE_DATABASE = True
    logger.info("Using database for fast queries")
except ImportError:
    USE_DATABASE = False
    logger.warning("Database module not available, falling back to FastF1 API")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / 'models'
DATA_DIR = BASE_DIR / 'data'

# Page config
st.set_page_config(
    page_title="PitGenius",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom CSS and fonts
st.markdown(FONTS_IMPORT, unsafe_allow_html=True)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load all trained fastai models at startup (non-blocking)."""
    models = {
        'outcome_model': None,
        'strategy_model': None,
        'style_classifier': None,
        'livery_classifier': None,
        'loading': False,  # Don't block on loading
        'error': None
    }
    
    # Skip model loading entirely to avoid PyTorch DLL errors
    # Models will be loaded on-demand when needed
    logger.info("Skipping model loading at startup - will load on-demand")
    
    return models


@st.cache_data(ttl=7200)
def get_event_schedule(season: int):
    """Get event schedule for a season (cached for 2 hours)."""
    # Try database first (much faster)
    if USE_DATABASE:
        try:
            from database import init_database
            init_database()
            schedule = db_get_event_schedule(season)
            if len(schedule) > 0:
                logger.info(f"Loaded {len(schedule)} events from database for {season}")
                return schedule
        except Exception as e:
            logger.warning(f"Database query failed, falling back to FastF1: {e}")
    
    # Fallback to FastF1 API
    try:
        import fastf1
        cache_path = DATA_DIR / 'raw'
        cache_path.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(cache_path))
        
        logger.info(f"Fetching schedule for {season} from FastF1 API")
        schedule = fastf1.get_event_schedule(season, include_testing=False)
        
        # Filter out testing events and only keep actual races
        if len(schedule) > 0:
            schedule = schedule[schedule['EventFormat'] != 'testing']
            schedule = schedule[schedule['EventName'] != 'Pre-Season Testing']
        
        logger.info(f"Loaded {len(schedule)} events for {season}")
        return schedule
    except Exception as e:
        logger.error(f"Error getting schedule: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=1800)
def load_session(season: int, round_num: int, session_name: str):
    """Load a session from database or FastF1 cache (cached for 30 min)."""
    # Try database first (much faster)
    if USE_DATABASE:
        try:
            from database import init_database
            init_database()
            session = db_load_session_data(season, round_num, session_name)
            if session is not None:
                logger.info(f"Loaded session from database: {season} R{round_num} {session_name}")
                return session
        except Exception as e:
            logger.warning(f"Database query failed, falling back to FastF1: {e}")
    
    # Fallback to FastF1 API
    try:
        import fastf1
        cache_path = DATA_DIR / 'raw'
        cache_path.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(cache_path))
        
        logger.info(f"Loading {season} R{round_num} {session_name} from FastF1 API")
        session = fastf1.get_session(season, round_num, session_name)
        
        # Load full data including telemetry for accurate display
        session.load(telemetry=True, laps=True, weather=True, messages=True)
        
        logger.info(f"Loaded session with {len(session.laps)} laps")
        return session
    except Exception as e:
        logger.error(f"Error loading session: {e}")
        return None


def format_lap_time(lap_time):
    """Format lap time for display."""
    if pd.isna(lap_time):
        return "--:--.---"
    if hasattr(lap_time, 'total_seconds'):
        total_seconds = lap_time.total_seconds()
    else:
        total_seconds = lap_time
    
    minutes = int(total_seconds // 60)
    seconds = total_seconds % 60
    return f"{minutes}:{seconds:06.3f}"


def get_sector_color(lap_time, best_time, personal_best):
    """Determine sector time color based on F1 convention."""
    if pd.isna(lap_time):
        return SECTOR_COLORS['white']
    
    if hasattr(lap_time, 'total_seconds'):
        lap_seconds = lap_time.total_seconds()
    else:
        lap_seconds = lap_time
    
    if pd.isna(best_time):
        return SECTOR_COLORS['white']
    
    if hasattr(best_time, 'total_seconds'):
        best_seconds = best_time.total_seconds()
    else:
        best_seconds = best_time
    
    # Purple: fastest overall
    if lap_seconds == best_seconds:
        return SECTOR_COLORS['purple']
    # Green: personal best
    elif pd.notna(personal_best) and lap_seconds == personal_best.total_seconds():
        return SECTOR_COLORS['green']
    # Yellow: no improvement
    else:
        return SECTOR_COLORS['yellow']


def render_header(session_name: str, circuit_name: str = "", is_live: bool = False):
    """Render the fixed header with PitGenius branding and status."""
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Use st.html for SVG rendering (Streamlit 1.28+)
        try:
            st.html(f"""
            <div style="display: flex; align-items: center; gap: 1rem; padding: 1rem 0;">
                {F1_LOGO_SVG}
                <h1 style="margin: 0; font-size: 2rem; font-weight: 700; color: #e8e8e8; font-family: 'Barlow Condensed', sans-serif;">
                    PitGenius
                </h1>
            </div>
            """)
        except:
            # Fallback for older Streamlit versions
            st.markdown(f"""
            <div style="display: flex; align-items: center; gap: 1rem; padding: 1rem 0;">
                🏎️
                <h1 style="margin: 0; font-size: 2rem; font-weight: 700; color: #e8e8e8; font-family: 'Barlow Condensed', sans-serif;">
                    PitGenius
                </h1>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        if is_live:
            st.markdown("""
            <div style="text-align: right; padding: 1rem 0;">
                <span style="background-color: #2ecc71; color: #0a0a0a; padding: 0.25rem 0.75rem; 
                      border-radius: 4px; font-weight: 600; animation: blink 1s infinite;">
                    ● LIVE
                </span>
            </div>
            <style>
                @keyframes blink {{
                    50% { opacity: 0.5; }
                }}
            </style>
            """, unsafe_allow_html=True)
        else:
            status_text = f"{circuit_name} - {session_name}" if circuit_name else session_name
            st.markdown(f"""
            <div style="text-align: right; padding: 1rem 0; color: #666666; font-family: 'Barlow Condensed', sans-serif;">
                {status_text}
            </div>
            """, unsafe_allow_html=True)


def render_sidebar():
    """Render the race control panel sidebar."""
    st.sidebar.markdown("### 🏁 Race Control")
    
    # Season selector
    current_year = pd.Timestamp.now().year
    season = st.sidebar.selectbox(
        "Season",
        options=[2024, 2025, current_year],
        index=0,
        key="season_selector"
    )
    
    # Get event schedule
    schedule = get_event_schedule(season)
    
    if len(schedule) > 0:
        # Round selector
        round_options = schedule['RoundNumber'].tolist()
        round_names = [f"R{r} - {schedule[schedule['RoundNumber'] == r]['EventName'].iloc[0]}" 
                       for r in round_options]
        selected_round_idx = st.sidebar.selectbox(
            "Round",
            options=list(range(len(round_names))),
            format_func=lambda i: round_names[i],
            key="round_selector"
        )
        round_num = round_options[selected_round_idx]
        
        # Session type selector
        event = schedule[schedule['RoundNumber'] == round_num].iloc[0]
        session_types = ['FP1', 'FP2', 'FP3', 'Qualifying', 'Sprint', 'Race']
        
        # Filter based on event type
        if not event.get('Sprint', False):
            session_types = [s for s in session_types if s != 'Sprint']
        
        session_name = st.sidebar.selectbox(
            "Session",
            options=session_types,
            key="session_selector"
        )
        
        # Driver multi-select
        st.sidebar.markdown("### Drivers")
        all_drivers = list(DRIVER_TEAMS.keys())
        selected_drivers = st.sidebar.multiselect(
            "Select Drivers",
            options=all_drivers,
            default=all_drivers[:10],
            key="driver_selector"
        )
        
        # Lap range slider
        st.sidebar.markdown("### Lap Range")
        lap_range = st.sidebar.slider(
            "Laps",
            min_value=1,
            max_value=70,
            value=(1, 70),
            key="lap_range"
        )
        
        return season, round_num, session_name, selected_drivers, lap_range
    else:
        st.sidebar.error("No schedule data available")
        return season, None, None, [], (1, 70)


def render_timing_tower(session, selected_drivers):
    """Render the timing tower table."""
    st.markdown("### ⏱️ Timing Tower")
    
    if session is None or session.laps is None or len(session.laps) == 0:
        st.warning("No lap data available for this session")
        return
    
    laps = session.laps.copy()
    
    # Filter by selected drivers
    if selected_drivers:
        laps = laps[laps['Driver'].isin(selected_drivers)]
    
    # Get latest lap for each driver
    latest_laps = laps.groupby('Driver').last().reset_index()
    
    # Sort by position
    if 'Position' in latest_laps.columns:
        latest_laps = latest_laps.sort_values('Position')
    else:
        latest_laps = latest_laps.sort_values('Driver')
    
    # Calculate sector bests
    sector1_best = laps['Sector1Time'].min()
    sector2_best = laps['Sector2Time'].min()
    sector3_best = laps['Sector3Time'].min()
    
    # Create timing tower DataFrame
    timing_data = []
    for _, lap in latest_laps.iterrows():
        driver = lap['Driver']
        team = lap.get('Team', 'Unknown')
        position = lap.get('Position', '-')
        gap = lap.get('GapToLeader', '-')
        interval = lap.get('Interval', '-')
        last_lap = format_lap_time(lap.get('LapTime'))
        
        # Sector times with colors
        s1 = lap.get('Sector1Time')
        s2 = lap.get('Sector2Time')
        s3 = lap.get('Sector3Time')
        
        # Tire compound
        compound = lap.get('Compound', 'Unknown')
        tire_color = TIRE_COLORS.get(compound, '#666666')
        
        # Laps on tire
        laps_on_tire = lap.get('TyreLife', '-')
        
        # Pit stops
        pit_stops = lap.get('PitStops', 0)
        
        timing_data.append({
            'POS': position,
            'DRIVER': driver,
            'TEAM': team,
            'GAP': gap,
            'INT': interval,
            'LAST LAP': last_lap,
            'S1': format_lap_time(s1),
            'S2': format_lap_time(s2),
            'S3': format_lap_time(s3),
            'TIRE': compound,
            'LAPS': laps_on_tire,
            'PITS': pit_stops,
        })
    
    timing_df = pd.DataFrame(timing_data)
    
    # Display with custom styling
    st.dataframe(
        timing_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            'POS': st.column_config.TextColumn('POS', width='small'),
            'DRIVER': st.column_config.TextColumn('DRIVER', width='small'),
            'TEAM': st.column_config.TextColumn('TEAM', width='medium'),
            'GAP': st.column_config.TextColumn('GAP', width='small'),
            'INT': st.column_config.TextColumn('INT', width='small'),
            'LAST LAP': st.column_config.TextColumn('LAST LAP', width='medium'),
            'S1': st.column_config.TextColumn('S1', width='small'),
            'S2': st.column_config.TextColumn('S2', width='small'),
            'S3': st.column_config.TextColumn('S3', width='small'),
            'TIRE': st.column_config.TextColumn('TIRE', width='small'),
            'LAPS': st.column_config.TextColumn('LAPS', width='small'),
            'PITS': st.column_config.TextColumn('PITS', width='small'),
        }
    )


def render_strategy_tab(session, models):
    """Render the strategy tab with stint visualization and pit window simulator."""
    st.markdown("### 🛞 Strategy")
    
    if session is None or session.laps is None or len(session.laps) == 0:
        st.warning("No lap data available for this session")
        return
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("#### Stint Visualization")
        
        # Create stint chart
        laps = session.laps.copy()
        
        # Group by driver and stint
        driver_stints = laps.groupby(['Driver', 'Stint']).agg({
            'LapNumber': ['min', 'max'],
            'Compound': 'first'
        }).reset_index()
        
        driver_stints.columns = ['Driver', 'Stint', 'LapStart', 'LapEnd', 'Compound']
        
        # Plot using matplotlib
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.set_facecolor('#111111')
        fig.patch.set_facecolor('#0a0a0a')
        
        y_pos = 0
        for driver in driver_stints['Driver'].unique():
            driver_data = driver_stints[driver_stints['Driver'] == driver]
            
            for _, stint in driver_data.iterrows():
                compound = stint['Compound']
                color = TIRE_COLORS.get(compound, '#666666')
                
                ax.barh(
                    y_pos,
                    stint['LapEnd'] - stint['LapStart'] + 1,
                    left=stint['LapStart'],
                    height=0.6,
                    color=color,
                    edgecolor='white',
                    linewidth=0.5
                )
            
            # Add driver label
            ax.text(-1, y_pos, driver, color='#e8e8e8', 
                   va='center', ha='right', fontsize=9)
            y_pos += 1
        
        ax.set_xlabel('Lap Number', color='#e8e8e8')
        ax.set_yticks([])
        ax.tick_params(axis='x', colors='#666666')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#2a2a2a')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.markdown("#### Pit Window Simulator")
        
        # Driver selector
        drivers = session.laps['Driver'].unique().tolist()
        selected_driver = st.selectbox("Select Driver", drivers)
        
        # Lap selector
        max_lap = session.laps['LapNumber'].max()
        current_lap = st.slider("Current Lap", 1, int(max_lap), 10)
        
        # Model prediction placeholder
        if models['strategy_model'] is not None:
            st.info("Strategy model loaded - predictions available")
            
            # Placeholder for model predictions
            st.metric("Undercut Window", "Lap 14-16")
            st.metric("Overcut Risk", "Lap 18+")
            st.metric("Optimal Pit", "Lap 15")
        else:
            st.warning("Strategy model not loaded")
            st.metric("Undercut Window", "N/A")
            st.metric("Overcut Risk", "N/A")


def render_telemetry_tab(session):
    """Render the telemetry tab with driver comparison."""
    st.markdown("### 📊 Telemetry")
    
    if session is None or session.laps is None or len(session.laps) == 0:
        st.warning("No lap data available for this session")
        return
    
    # Driver comparison selector
    drivers = session.laps['Driver'].unique().tolist()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        driver_a = st.selectbox("Driver A", drivers, index=0, key="tel_driver_a")
    
    with col2:
        driver_b = st.selectbox("Driver B", drivers, index=min(1, len(drivers)-1), key="tel_driver_b")
    
    with col3:
        max_lap = int(session.laps['LapNumber'].max())
        lap_num = st.number_input("Lap Number", min_value=1, max_value=max_lap, value=1, key="tel_lap_num")
    
    # Get telemetry for selected laps
    try:
        lap_a = session.laps[(session.laps['Driver'] == driver_a) & 
                            (session.laps['LapNumber'] == lap_num)]
        lap_b = session.laps[(session.laps['Driver'] == driver_b) & 
                            (session.laps['LapNumber'] == lap_num)]
        
        if len(lap_a) == 0:
            st.warning(f"No lap data for {driver_a} lap {lap_num}")
            return
        if len(lap_b) == 0:
            st.warning(f"No lap data for {driver_b} lap {lap_num}")
            return
        
        lap_a = lap_a.iloc[0]
        lap_b = lap_b.iloc[0]
        
        # Try database telemetry first
        tel_a = None
        tel_b = None
        
        if USE_DATABASE and hasattr(session, 'session_id'):
            try:
                tel_a = get_lap_telemetry(session.session_id, driver_a, lap_num)
                tel_b = get_lap_telemetry(session.session_id, driver_b, lap_num)
                logger.info(f"Loaded telemetry from database for {driver_a} and {driver_b}")
            except Exception as e:
                logger.warning(f"Database telemetry failed, falling back to FastF1: {e}")
        
        # Fallback to FastF1 get_telemetry
        if tel_a is None:
            try:
                tel_a = lap_a.get_telemetry()
            except:
                pass
        if tel_b is None:
            try:
                tel_b = lap_b.get_telemetry()
            except:
                pass
        
        if tel_a is not None and len(tel_a) > 0 and tel_b is not None and len(tel_b) > 0:
            # Plot telemetry comparison
            import matplotlib.pyplot as plt
            
            fig, axes =	plt.subplots(6, 1, figsize=(14, 10), sharex=True)
            fig.patch.set_facecolor('#000000')
            
            team_a_color = TEAM_COLORS.get(DRIVER_TEAMS.get(driver_a, ''), '#666666')
            team_b_color = TEAM_COLORS.get(DRIVER_TEAMS.get(driver_b, ''), '#666666')
            
            # Speed
            if 'Speed' in tel_a.columns and 'Speed' in tel_b.columns:
                axes[0].plot(tel_a['Distance'], tel_a['Speed'], color=team_a_color, 
                           label=driver_a, linewidth=2)
                axes[0].plot(tel_b['Distance'], tel_b['Speed'], color=team_b_color, 
                           label=driver_b, linewidth=2)
                axes[0].set_ylabel('Speed (km/h)', color='#FFFFFF')
                axes[0].legend(facecolor='#15151E', edgecolor='#2D2D3D', 
                              labelcolor='#FFFFFF')
                axes[0].set_facecolor('#15151E')
            
            # Throttle
            if 'Throttle' in tel_a.columns and 'Throttle' in tel_b.columns:
                axes[1].plot(tel_a['Distance'], tel_a['Throttle'], color=team_a_color, 
                           linewidth=2)
                axes[1].plot(tel_b['Distance'], tel_b['Throttle'], color=team_b_color, 
                           linewidth=2)
                axes[1].set_ylabel('Throttle %', color='#FFFFFF')
                axes[1].set_ylim([0, 100])
                axes[1].set_facecolor('#15151E')
            
            # Brake
            if 'Brake' in tel_a.columns and 'Brake' in tel_b.columns:
                axes[2].plot(tel_a['Distance'], tel_a['Brake'], color=team_a_color, 
                           linewidth=2)
                axes[2].plot(tel_b['Distance'], tel_b['Brake'], color=team_b_color, 
                           linewidth=2)
                axes[2].set_ylabel('Brake', color='#FFFFFF')
                axes[2].set_ylim([0, 1])
                axes[2].set_facecolor('#15151E')
            
            # Gear
            if 'nGear' in tel_a.columns and 'nGear' in tel_b.columns:
                axes[3].plot(tel_a['Distance'], tel_a['nGear'], color=team_a_color, 
                           linewidth=2)
                axes[3].plot(tel_b['Distance'], tel_b['nGear'], color=team_b_color, 
                           linewidth=2)
                axes[3].set_ylabel('Gear', color='#FFFFFF')
                axes[3].set_facecolor('#15151E')
            
            # RPM
            if 'RPM' in tel_a.columns and 'RPM' in tel_b.columns:
                axes[4].plot(tel_a['Distance'], tel_a['RPM'], color=team_a_color, 
                           linewidth=2)
                axes[4].plot(tel_b['Distance'], tel_b['RPM'], color=team_b_color, 
                           linewidth=2)
                axes[4].set_ylabel('RPM', color='#FFFFFF')
                axes[4].set_facecolor('#15151E')
            
            # DRS
            if 'DRS' in tel_a.columns and 'DRS' in tel_b.columns:
                axes[5].plot(tel_a['Distance'], tel_a['DRS'], color=team_a_color, 
                           linewidth=2)
                axes[5].plot(tel_b['Distance'], tel_b['DRS'], color=team_b_color, 
                           linewidth=2)
                axes[5].set_ylabel('DRS', color='#FFFFFF')
                axes[5].set_xlabel('Distance (m)', color='#FFFFFF')
                axes[5].set_facecolor('#15151E')
            
            for ax in axes:
                ax.tick_params(axis='both', colors='#9CA3AF')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_color('#2D2D3D')
                ax.spines['bottom'].set_color('#2D2D3D')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Show lap info
            col1, col2 = st.columns(2)
            with col1:
                st.metric(f"{driver_a} Lap Time", format_lap_time(lap_a.get('LapTime')))
            with col2:
                st.metric(f"{driver_b} Lap Time", format_lap_time(lap_b.get('LapTime')))
        
        else:
            st.warning("Telemetry data not available for selected laps. This may be because:")
            st.markdown("""
            - The ETL pipeline is still running and hasn't loaded telemetry for this lap yet
            - The lap data is not available in the database
            - Try selecting a different lap or driver
            """)
    
    except Exception as e:
        st.error(f"Error loading telemetry: {e}")
        logger.error(f"Telemetry error: {e}")


def render_race_browser_tab():
    """Render the race browser tab for historical data."""
    st.markdown("### 📂 Race Browser")
    
    col1, col2 = st.columns(2)
    
    with col1:
        season = st.selectbox("Season", [2024, 2025], index=0)
    
    with col2:
        schedule = get_event_schedule(season)
        if len(schedule) > 0:
            round_options = schedule['RoundNumber'].tolist()
            round_names = [f"R{r} - {schedule[schedule['RoundNumber'] == r]['EventName'].iloc[0]}" 
                          for r in round_options]
            selected_round_idx = st.selectbox("Race", range(len(round_names)), 
                                             format_func=lambda i: round_names[i])
            round_num = round_options[selected_round_idx]
        else:
            round_num = None
    
    if round_num:
        # Session type pills
        session_types = ['FP1', 'FP2', 'FP3', 'Qualifying', 'Sprint', 'Race']
        event = schedule[schedule['RoundNumber'] == round_num].iloc[0]
        
        if not event.get('Sprint', False):
            session_types = [s for s in session_types if s != 'Sprint']
        
        cols = st.columns(len(session_types))
        selected_session = None
        
        for i, session_type in enumerate(session_types):
            with cols[i]:
                if st.session_state.get(f'browser_session_{session_type}', False):
                    selected_session = session_type
                if st.button(session_type, key=f'browser_{session_type}'):
                    st.session_state[f'browser_session_{session_type}'] = True
                    for s in session_types:
                        if s != session_type:
                            st.session_state[f'browser_session_{s}'] = False
        
        if selected_session:
            st.markdown(f"#### {event['EventName']} - {selected_session}")
            
            with st.spinner("Loading session data..."):
                session = load_session(season, round_num, selected_session)
                
                if session is not None:
                    # Show timing tower
                    render_timing_tower(session, list(DRIVER_TEAMS.keys()))
                    
                    # Show telemetry
                    st.markdown("---")
                    render_telemetry_tab(session)
                else:
                    st.warning("Session data not available in cache")


def render_spotter_cam_tab(models):
    """Render the spotter cam tab for livery classification."""
    st.markdown("### 📷 Spotter Cam")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Drop livery or helmet image here",
            type=['png', 'jpg', 'jpeg'],
            label_visibility="collapsed"
        )
        
        if uploaded_file is not None:
            from PIL import Image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
    
    with col2:
        if uploaded_file is not None and models['livery_classifier'] is not None:
            st.markdown("#### Classification Result")
            
            # Placeholder for model prediction
            st.info("Livery classifier loaded - ready for inference")
            
            # Mock results for demonstration
            st.metric("Prediction", "Red Bull Racing", delta="92% confidence")
            
            # Quick facts panel
            st.markdown("#### Quick Facts")
            st.markdown("**2025 Drivers:** VER, PER")
            st.markdown("**Constructor Points:** 540")
            st.markdown("**Team Color:** #3671C6")
            
        elif uploaded_file is not None:
            st.warning("Livery classifier not loaded")
        else:
            st.markdown("""
            <div style="border: 2px dashed #2a2a2a; padding: 2rem; text-align: center; 
                        color: #666666; border-radius: 8px;">
                DROP LIVERY OR HELMET IMAGE HERE
            </div>
            """, unsafe_allow_html=True)


def render_footer():
    """Render the footer bar."""
    st.markdown("""
    <div style="position: fixed; bottom: 0; left: 0; right: 0; 
                background-color: #111111; border-top: 1px solid #2a2a2a; 
                padding: 0.5rem 1rem; text-align: center; color: #666666; 
                font-size: 0.75rem;">
        PitGenius · Data via FastF1 · Models trained with fastai · Not affiliated with Formula 1 or FOM
    </div>
    """, unsafe_allow_html=True)


def main():
    """Main dashboard entry point."""
    # Initialize authentication
    init_auth()
    
    # Check authentication
    if not check_authentication():
        return
    
    # Load models (non-blocking)
    models = load_models()
    
    # Render sidebar with logout button
    season, round_num, session_name, selected_drivers, lap_range = render_sidebar()
    
    # Add logout button
    render_logout_button()
    
    # Add admin panel if user is admin
    if is_admin(st.session_state.get('username', '')):
        with st.sidebar.expander("👑 Admin Panel"):
            render_admin_panel()
    
    # Load session only when explicitly requested (not on startup)
    session = None
    load_data = st.sidebar.button("Load Session Data", type="primary")
    
    if load_data and round_num and session_name:
        with st.spinner(f"Loading {season} R{round_num} {session_name}..."):
            session = load_session(season, round_num, session_name)
            if session is not None:
                st.success(f"Loaded {len(session.laps)} laps")
            else:
                st.error("Failed to load session data")
    
    # Render header
    circuit_name = ""
    if session is not None:
        circuit_name = session.event.Location
    render_header(session_name or "Select Session", circuit_name, is_live=False)
    
    # Tab navigation
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "⏱️ TIMING TOWER", "🛞 STRATEGY", "📊 TELEMETRY", "📂 RACE BROWSER", "📷 SPOTTER CAM"
    ])
    
    with tab1:
        render_timing_tower(session, selected_drivers)
    
    with tab2:
        render_strategy_tab(session, models)
    
    with tab3:
        render_telemetry_tab(session)
    
    with tab4:
        render_race_browser_tab()
    
    with tab5:
        render_spotter_cam_tab(models)
    
    # Render footer
    render_footer()
    
    # Keyboard shortcuts info
    with st.sidebar.expander("⌨️ Keyboard Shortcuts"):
        st.markdown("""
        - **R**: Refresh data
        - **←**: Previous round
        - **→**: Next round
        - **1-5**: Switch tabs
        """)


if __name__ == '__main__':
    main()
