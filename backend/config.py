"""
DisasterSense AI - Configuration Module
Loads settings from environment variables / .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# ---- Database ----
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:password@localhost:5432/disastersense")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", 5432))
DB_NAME = os.getenv("DB_NAME", "disastersense")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "password")

# ---- Twitter API ----
TWITTER_API_KEY = os.getenv("TWITTER_API_KEY", "")
TWITTER_API_SECRET = os.getenv("TWITTER_API_SECRET", "")
TWITTER_ACCESS_TOKEN = os.getenv("TWITTER_ACCESS_TOKEN", "")
TWITTER_ACCESS_SECRET = os.getenv("TWITTER_ACCESS_SECRET", "")
TWITTER_BEARER_TOKEN = os.getenv("TWITTER_BEARER_TOKEN", "")

# ---- Groq API ----
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# ---- Model ----
MODEL_TYPE = os.getenv("MODEL_TYPE", "bert")  # "bert" or "lstm"
MODEL_PATH = os.getenv("MODEL_PATH", str(PROJECT_ROOT / "models" / "saved"))
MAX_SEQ_LEN = 128

# ---- Backend ----
BACKEND_HOST = os.getenv("BACKEND_HOST", "0.0.0.0")
BACKEND_PORT = int(os.getenv("BACKEND_PORT", 8000))

# ---- Pipeline ----
POLLING_INTERVAL = int(os.getenv("POLLING_INTERVAL", 10))

# ---- Retention ----
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", 7))

# ---- Selective Persistence ----
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", 0.80))
URGENCY_THRESHOLD = os.getenv("URGENCY_THRESHOLD", "High")  # Store "High" and "Critical"

# ---- Search keywords for Twitter ----
DISASTER_SEARCH_QUERIES = [
    "flood emergency",
    "earthquake warning",
    "wildfire evacuation",
    "cyclone alert",
    "landslide danger",
    "disaster help",
    "rescue operation",
]
