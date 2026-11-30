"""Central configuration for the F1 Win-Probability Engine."""

from __future__ import annotations

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
JOLPICA_CACHE_DIR = RAW_DIR / "jolpica"
FASTF1_CACHE_DIR = RAW_DIR / "fastf1"
WEATHER_CACHE_DIR = RAW_DIR / "weather"
NEWS_CACHE_DIR = RAW_DIR / "news"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RACE_DRIVER_PATH = PROCESSED_DIR / "race_driver.parquet"
FEATURES_PATH = PROCESSED_DIR / "race_driver_features.parquet"
PREDICTIONS_LOG_PATH = DATA_DIR / "predictions_log.csv"

# Data collection window
START_SEASON = 2014
END_SEASON = 2026  # inclusive; collector stops gracefully if season has no races yet
FASTF1_START_SEASON = 2018

# Jolpica-F1 API (Ergast successor)
JOLPICA_BASE_URL = "https://api.jolpi.ca/ergast/f1"
JOLPICA_PAGE_LIMIT = 100
# Conservative throttle (~2.5 req/s) to stay well below 4 req/s burst & 200-500/hr limits
JOLPICA_MIN_REQUEST_INTERVAL_SEC = 0.40
JOLPICA_MAX_RETRIES = 6
JOLPICA_BACKOFF_BASE_SEC = 2.0
JOLPICA_TIMEOUT_SEC = 30

# Open-Meteo API
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OPEN_METEO_TIMEOUT_SEC = 25

# Regulation eras
def get_regulation_era(season: int) -> str:
    """Map a season year to its F1 technical regulation era."""
    if season <= 2021:
        return "hybrid_2014_2021"
    if season <= 2025:
        return "ground_effect_2022_2025"
    return "new_era_2026_plus"


# Elo rating hyperparameters
ELO_INITIAL_RATING = 1500.0
ELO_DRIVER_K = 24.0
ELO_CONSTRUCTOR_K = 28.0
# Between-season mean reversion pulls ratings slightly toward 1500
# Stronger regression on major regulation changes (2022, 2026)
ELO_SEASON_REGRESSION = 0.15
ELO_REG_CHANGE_REGRESSION = 0.45
REG_CHANGE_SEASONS = {2022, 2026}

# Probability post-processing
PROBABILITY_FLOOR = 1e-4

# News adjustment layer (capped log-odds nudges)
NEWS_MAX_ABS_NUDGE = 0.10  # ~±10% relative probability cap per driver
NEWS_LOOKBACK_DAYS = 3
NEWS_SIGNAL_STRENGTH = {
    "driver_health_or_replacement": 0.10,
    "penalty_or_grid_drop": 0.08,
    "reliability_concern": 0.06,
    "upgrade_package": 0.05,
    "weather_warning": 0.04,
    "strategy_or_pace_comment": 0.03,
}

# Verified public RSS feeds (used for live/upcoming predictions only)
NEWS_RSS_FEEDS = [
    {"name": "BBC Sport F1", "url": "https://feeds.bbci.co.uk/sport/formula1/rss.xml"},
    {"name": "Autosport F1", "url": "https://www.autosport.com/rss/f1/news/"},
    {"name": "Motorsport.com F1", "url": "https://www.motorsport.com/rss/f1/news/"},
    {"name": "RaceFans", "url": "https://www.racefans.net/feed/"},
]

# Mechanical retirement keywords in Jolpica status strings
MECHANICAL_DNF_KEYWORDS = (
    "engine",
    "gearbox",
    "transmission",
    "hydraulics",
    "electrical",
    "electronics",
    "power unit",
    "turbo",
    "ers",
    "battery",
    "brakes",
    "suspension",
    "oil",
    "water",
    "fuel",
    "overheating",
    "mechanical",
    "clutch",
    "drivetrain",
    "driveshaft",
    "exhaust",
    "steering",
    "wheel",
    "axle",
    "differential",
    "vibrations",
    "undertray",
    "cooling",
    "pneumatics",
    "radiator",
    "throttle",
    "sensor",
    "technical",
    "retired",
)
