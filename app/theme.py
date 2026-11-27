"""
PitGenius Theme Configuration
Professional F1 broadcast-style theme for race engineer dashboard.
"""

# F1-style SVG logo (checkered flag pattern)
F1_LOGO_SVG = """
<svg width="32" height="32" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg">
    <rect x="0" y="0" width="8" height="8" fill="#e8002d"/>
    <rect x="8" y="0" width="8" height="8" fill="#ffffff"/>
    <rect x="16" y="0" width="8" height="8" fill="#e8002d"/>
    <rect x="24" y="0" width="8" height="8" fill="#ffffff"/>
    <rect x="0" y="8" width="8" height="8" fill="#ffffff"/>
    <rect x="8" y="8" width="8" height="8" fill="#e8002d"/>
    <rect x="16" y="8" width="8" height="8" fill="#ffffff"/>
    <rect x="24" y="8" width="8" height="8" fill="#e8002d"/>
    <rect x="0" y="16" width="8" height="8" fill="#e8002d"/>
    <rect x="8" y="16" width="8" height="8" fill="#ffffff"/>
    <rect x="16" y="16" width="8" height="8" fill="#e8002d"/>
    <rect x="24" y="16" width="8" height="8" fill="#ffffff"/>
    <rect x="0" y="24" width="8" height="8" fill="#ffffff"/>
    <rect x="8" y="24" width="8" height="8" fill="#e8002d"/>
    <rect x="16" y="24" width="8" height="8" fill="#ffffff"/>
    <rect x="24" y="24" width="8" height="8" fill="#e8002d"/>
</svg>
"""

TEAM_COLORS = {
    'Red Bull Racing': '#0600EF',
    'Ferrari': '#FF2800',
    'Mercedes': '#00D2BE',
    'McLaren': '#FF8700',
    'Aston Martin': '#006F62',
    'Alpine': '#0090FF',
    'Williams': '#005AFF',
    'AlphaTauri': '#2B4562',
    'Alfa Romeo': '#900000',
    'Haas': '#FFFFFF',
    'Kick Sauber': '#52E252',
    'RB': '#6692FF',
}

# Driver codes to team mapping
DRIVER_TEAMS = {
    'VER': 'Red Bull Racing',
    'PER': 'Red Bull Racing',
    'LEC': 'Ferrari',
    'SAI': 'Ferrari',
    'HAM': 'Mercedes',
    'RUS': 'Mercedes',
    'NOR': 'McLaren',
    'PIA': 'McLaren',
    'ALO': 'Aston Martin',
    'STR': 'Aston Martin',
    'GAS': 'Alpine',
    'OCO': 'Alpine',
    'ALB': 'Williams',
    'SAR': 'Williams',
    'TSU': 'RB',
    'RIC': 'RB',
    'BOT': 'Kick Sauber',
    'ZHOU': 'Kick Sauber',
    'MAG': 'Haas',
    'HUL': 'Haas',
}

# Sector time colors (F1 convention)
SECTOR_COLORS = {
    'purple': '#9b59b6',  # Fastest overall
    'green': '#2ecc71',  # Personal best
    'yellow': '#f1c40f', # No improvement
    'white': '#e8e8e8',  # No time set
}

# Tire compound colors
TIRE_COLORS = {
    'Soft': '#e8002d',
    'Medium': '#f1c40f',
    'Hard': '#e8e8e8',
    'Intermediate': '#39b54a',
    'Wet': '#0067ff',
}

# Dashboard colors - F1 broadcast style
COLORS = {
    'background': '#000000',
    'primary_surface': '#15151E',
    'secondary_surface': '#1E1E2E',
    'border': '#2D2D3D',
    'primary_text': '#FFFFFF',
    'muted_text': '#9CA3AF',
    'accent': '#E10600',  # F1 red
    'drs_active': '#00FF87',
    'safety_car': '#FFD700',
    'red_flag': '#E10600',
    'purple': '#9B59B6',
    'green': '#2ECC71',
    'yellow': '#F1C40F',
}

# Custom CSS for Streamlit - Professional F1 broadcast style
CUSTOM_CSS = f"""
<style>
    /* Global styles */
    .stApp {{
        background-color: {COLORS['background']} !important;
    }}
    
    /* Typography - F1 broadcast fonts */
    h1, h2, h3, h4, h5, h6 {{
        color: {COLORS['primary_text']} !important;
        font-family: 'Titillium Web', 'Barlow Condensed', 'Arial', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: 0.5px !important;
    }}
    
    .stMarkdown {{
        color: {COLORS['primary_text']} !important;
    }}
    
    /* Monospace for timing values - F1 timing font */
    .stDataFrame {{
        font-family: 'Titillium Web', 'Arial', sans-serif !important;
        color: {COLORS['primary_text']} !important;
    }}
    
    /* Cards and panels */
    .stDataFrame {{
        background-color: {COLORS['primary_surface']} !important;
        border: 1px solid {COLORS['border']} !important;
        border-radius: 4px !important;
    }}
    
    /* Buttons - F1 style */
    .stButton > button {{
        background-color: {COLORS['accent']} !important;
        border: none !important;
        color: {COLORS['primary_text']} !important;
        font-weight: 600 !important;
        border-radius: 2px !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
    }}
    
    .stButton > button:hover {{
        background-color: #C40000 !important;
    }}
    
    /* Primary button styling */
    .stButton > button[kind="primary"] {{
        background-color: {COLORS['accent']} !important;
    }}
    
    /* Select boxes */
    .stSelectbox > div > div > select,
    .stMultiSelect > div > div > select {{
        background-color: {COLORS['secondary_surface']} !important;
        color: {COLORS['primary_text']} !important;
        border: 1px solid {COLORS['border']} !important;
        border-radius: 2px !important;
    }}
    
    /* Sidebar - F1 pit wall style */
    .css-1d391kg, .css-1lcbmhc {{
        background-color: {COLORS['primary_surface']} !important;
        border-right: 1px solid {COLORS['border']} !important;
    }}
    
    /* Metrics */
    .stMetric {{
        background-color: {COLORS['secondary_surface']} !important;
        border: 1px solid {COLORS['border']} !important;
        border-radius: 4px !important;
    }}
    
    .stMetric delta {{
        color: {COLORS['green']} !important;
    }}
    
    /* Tab bar - F1 navigation style */
    .stTabs [data-baseweb="tab-list"] {{
        background-color: {COLORS['primary_surface']} !important;
        border-bottom: 2px solid {COLORS['accent']} !important;
        gap: 0 !important;
    }}
    
    .stTabs [data-baseweb="tab"] {{
        color: {COLORS['muted_text']} !important;
        background-color: transparent !important;
        border: none !important;
        padding: 12px 24px !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
        font-size: 0.85rem !important;
    }}
    
    .stTabs [data-baseweb="tab"]:hover {{
        color: {COLORS['primary_text']} !important;
        background-color: {COLORS['secondary_surface']} !important;
    }}
    
    .stTabs [aria-selected="true"] {{
        color: {COLORS['primary_text']} !important;
        background-color: {COLORS['secondary_surface']} !important;
        border-bottom: 2px solid {COLORS['accent']} !important;
    }}
    
    /* Remove default Streamlit chrome */
    .stApp header {{
        background-color: {COLORS['primary_surface']} !important;
    }}
    
    /* Warning boxes */
    .stAlert {{
        background-color: {COLORS['secondary_surface']} !important;
        border: 1px solid {COLORS['border']} !important;
        border-radius: 4px !important;
    }}
    
    /* Info boxes */
    .stInfo {{
        background-color: rgba(0, 208, 135, 0.1) !important;
        border: 1px solid {COLORS['drs_active']} !important;
    }}
    
    /* Success boxes */
    .stSuccess {{
        background-color: rgba(46, 204, 113, 0.1) !important;
        border: 1px solid {COLORS['green']} !important;
    }}
    
    /* Error boxes */
    .stError {{
        background-color: rgba(225, 0, 29, 0.1) !important;
        border: 1px solid {COLORS['red_flag']} !important;
    }}
    
    /* Slider */
    .stSlider > div > div > div {{
        background-color: {COLORS['accent']} !important;
    }}
    
    /* Text input */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {{
        background-color: {COLORS['secondary_surface']} !important;
        color: {COLORS['primary_text']} !important;
        border: 1px solid {COLORS['border']} !important;
        border-radius: 2px !important;
    }}
    
    /* Expander */
    .streamlit-expanderHeader {{
        background-color: {COLORS['secondary_surface']} !important;
        border: 1px solid {COLORS['border']} !important;
        border-radius: 4px !important;
    }}
</style>
"""

# Google Fonts import
FONTS_IMPORT = """
<link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@400;600;700&family=IBM+Plex+Sans+Condensed:wght@400;600&family=Roboto+Mono:wght@400;600&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
"""
