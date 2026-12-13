"""Alembic environment: uses the same database as the application."""
import sys
from pathlib import Path

from alembic import context

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
from database.db import engine, metadata

with engine(Config.DATABASE_URL or Config.DATABASE_PATH).connect() as connection:
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()
