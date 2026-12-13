# Database

SQLite by default (`DATABASE_PATH`), PostgreSQL when `DATABASE_URL` is set. Migrations: `alembic upgrade head`.

- `predictions`: id, time, source, batch id, model version, class, probability, risk band
- `model_metadata`: model version, name, training time, threshold and test metrics

Customer feature values and uploaded rows are never stored.
