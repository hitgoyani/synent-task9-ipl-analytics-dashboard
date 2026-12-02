"""Streamlit entry point for the IPL internship project."""

import streamlit as st

from ipl.dashboard import render


TEAM_COLORS = {
    "Mumbai Indians": {"primary": "#005DA0", "secondary": "#D4A843", "text": "#FFFFFF"},
    "Chennai Super Kings": {"primary": "#F5C518", "secondary": "#0081E9", "text": "#000000"},
    "Royal Challengers Bangalore": {
        "primary": "#C8102E",
        "secondary": "#000000",
        "text": "#FFFFFF",
    },
    "Royal Challengers Bengaluru": {
        "primary": "#C8102E",
        "secondary": "#000000",
        "text": "#FFFFFF",
    },
    "Kolkata Knight Riders": {"primary": "#3A225D", "secondary": "#F5A800", "text": "#FFFFFF"},
    "Delhi Daredevils": {"primary": "#0078BC", "secondary": "#EF1C25", "text": "#FFFFFF"},
    "Delhi Capitals": {"primary": "#0078BC", "secondary": "#EF1C25", "text": "#FFFFFF"},
    "Sunrisers Hyderabad": {"primary": "#F7A721", "secondary": "#E8192C", "text": "#000000"},
    "Rajasthan Royals": {"primary": "#254AA5", "secondary": "#FF69B4", "text": "#FFFFFF"},
    "Kings XI Punjab": {"primary": "#ED1B24", "secondary": "#A7A9AC", "text": "#FFFFFF"},
    "Punjab Kings": {"primary": "#ED1B24", "secondary": "#A7A9AC", "text": "#FFFFFF"},
    "Gujarat Lions": {"primary": "#00ACC1", "secondary": "#F5A623", "text": "#FFFFFF"},
    "Gujarat Titans": {"primary": "#1B254B", "secondary": "#D4A843", "text": "#FFFFFF"},
    "Lucknow Super Giants": {"primary": "#0057B8", "secondary": "#FF6A00", "text": "#FFFFFF"},
    "Rising Pune Supergiant": {"primary": "#7B3F9E", "secondary": "#1EACD5", "text": "#FFFFFF"},
    "Rising Pune Supergiants": {"primary": "#7B3F9E", "secondary": "#1EACD5", "text": "#FFFFFF"},
    "Deccan Chargers": {"primary": "#E97320", "secondary": "#002147", "text": "#FFFFFF"},
    "Pune Warriors": {"primary": "#1C4B9C", "secondary": "#59A608", "text": "#FFFFFF"},
    "Kochi Tuskers Kerala": {"primary": "#EE1B26", "secondary": "#F7A721", "text": "#FFFFFF"},
}
FALLBACK_COLOR = {"primary": "#f59e0b", "secondary": "#3b82f6", "text": "#000000"}


def get_team_color(team_name):
    return TEAM_COLORS.get(team_name, FALLBACK_COLOR)


CSS_VARS = """
:root {
    --bg-base:       #070d1a;
    --bg-surface:    #0d1626;
    --bg-elevated:   #111f38;
    --bg-hover:      #162540;
    --border:        #1a2f4e;
    --border-focus:  #2a4a7f;
    --text-primary:  #f1f5f9;
    --text-secondary:#94a3b8;
    --text-muted:    #475569;
    --accent:        #f59e0b;
    --accent-dim:    #f59e0b22;
    --green:         #22c55e;
    --red:           #ef4444;
    --font-display:  'Outfit', sans-serif;
    --font-body:     'Inter', sans-serif;
    --radius-sm:     6px;
    --radius-md:     10px;
    --radius-lg:     14px;
}
"""


# Initialize Streamlit Page
st.set_page_config(page_title="IPL Live Win Probability Predictor", page_icon="🏏", layout="wide")

# Apply CSS Design System Tokens
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;700;800&family=Inter:wght@400;500;600&display=swap');

{CSS_VARS}

* {{ font-family: var(--font-body); }}
h1, h2, h3, h4 {{ font-family: var(--font-display) !important; }}

/* Main background */
.stApp {{ background-color: var(--bg-base); }}

/* Sidebar */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, var(--bg-surface) 0%, var(--bg-elevated) 100%) !important;
    border-right: 1px solid var(--border) !important;
}}
section[data-testid="stSidebar"] * {{ color: var(--text-primary) !important; }}
section[data-testid="stSidebar"] caption,
section[data-testid="stSidebar"] p {{ color: var(--text-secondary) !important; }}

/* Hide default header */
header[data-testid="stHeader"] {{ background: transparent; }}

/* Metric cards styling */
div[data-testid="stMetric"] {{
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 16px 20px;
    border-top: 1px solid var(--border) !important;
}}
div[data-testid="stMetric"] label {{ color: var(--text-secondary) !important; font-size: 11px !important; text-transform: uppercase; letter-spacing: 0.05em; font-family: var(--font-body) !important; }}
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{ color: var(--accent) !important; font-family: var(--font-display) !important; font-size: 28px !important; font-weight: 700 !important; }}

/* Selectbox, number input, slider labels */
div[data-testid="stWidgetLabel"] p {{ color: var(--text-secondary) !important; font-size: 12px !important; text-transform: uppercase; letter-spacing: 0.04em; }}

/* Input fields */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {{
    background: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
}}

/* Slider */
div[data-testid="stSlider"] div[role="slider"] {{ background: var(--accent) !important; }}

/* Primary button */
div[data-testid="stButton"] > button {{
    background: linear-gradient(135deg, var(--accent), #d97706) !important;
    color: #000 !important;
    font-weight: 700 !important;
    font-size: 16px !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    padding: 14px !important;
    letter-spacing: 0.05em !important;
    transition: all 0.2s ease !important;
}}
div[data-testid="stButton"] > button:hover {{
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(245,158,11,0.4) !important;
}}

/* Expander */
div[data-testid="stExpander"] {{
    background: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
}}

/* Divider */
hr {{ border-color: var(--border) !important; }}

/* Info/error boxes */
div[data-testid="stAlert"] {{ border-radius: var(--radius-md) !important; }}

/* Tab styling */
button[data-baseweb="tab"] {{ color: var(--text-secondary) !important; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color: var(--accent) !important; border-bottom-color: var(--accent) !important; }}

/* Sidebar Radio Group styling to look like links */
section[data-testid="stSidebar"] div[role="radiogroup"] {{
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 0;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    padding: 8px 16px !important;
    background-color: transparent !important;
    border-radius: var(--radius-sm) !important;
    border-left: 4px solid transparent !important;
    margin: 0 !important;
    transition: all 0.2s ease;
    cursor: pointer;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
    background-color: var(--bg-hover) !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] {{
    border-left: 4px solid var(--accent) !important;
    background-color: var(--bg-elevated) !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label [data-baseweb="radio"] div:first-child {{
    display: none !important;
}}
</style>
""",
    unsafe_allow_html=True,
)

render(get_team_color)
