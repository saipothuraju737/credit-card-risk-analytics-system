"""Create the SQLite database:  python -m database.init_db"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
from database.db import init_db

if __name__ == "__main__":
    init_db(Config.DATABASE_PATH)
    print(f"Database ready at {Config.DATABASE_PATH}")
