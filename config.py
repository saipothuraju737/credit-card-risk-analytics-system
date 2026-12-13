"""Central configuration. Values come from environment variables (see .env.example)."""
import os
from pathlib import Path

try:  # optional convenience; the app works without python-dotenv installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover
    pass

BASE_DIR = Path(__file__).resolve().parent


def _path(env_name: str, default: str) -> Path:
    p = Path(os.environ.get(env_name, default))
    return p if p.is_absolute() else BASE_DIR / p


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY") or os.urandom(32).hex()
    ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
    DATA_PATH = _path("DATA_PATH", "data/UCI_Credit_Card.csv")
    MODEL_DIR = _path("MODEL_DIR", "models")
    DATABASE_PATH = _path("DATABASE_PATH", "instance/predictions.db")
    DATABASE_URL = os.environ.get("DATABASE_URL", "")  # PostgreSQL; empty = SQLite at DATABASE_PATH
    ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
    ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")  # empty = History and Bulk CSV are disabled
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("COOKIES_SECURE", "0") == "1"
    PERMANENT_SESSION_LIFETIME = 8 * 60 * 60
    TRUSTED_PROXIES = int(os.environ.get("TRUSTED_PROXIES", 0))
    CSRF_ENABLED = True
    RATE_LIMIT_ENABLED = True
    MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", 10))
    MAX_CONTENT_LENGTH = int(MAX_UPLOAD_MB * 1024 * 1024)
    MAX_BATCH_ROWS = int(os.environ.get("MAX_BATCH_ROWS", 50000))
    COST_FALSE_NEGATIVE = float(os.environ.get("COST_FALSE_NEGATIVE", 2.0))
    COST_FALSE_POSITIVE = float(os.environ.get("COST_FALSE_POSITIVE", 1.0))
    RANDOM_SEED = 42
    TEST_SIZE = 0.20
    JSON_SORT_KEYS = False
