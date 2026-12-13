# Architecture

Browser → Flask (`app.py`) → pages and REST API (`api.py`) → services → model files and database.

| Part | Role |
|---|---|
| `ml/preprocessing.py` | one definition of the schema, validation and pipeline |
| `ml/train_model.py` | training, comparison, threshold; writes `models/` |
| `ml/explain.py` | SHAP explanations |
| `ml/fairness.py`, `ml/tune.py` | offline reports in `reports/`; they do not change the deployed model |
| `services/` | prediction, analytics, retraining |
| `security.py` | login, CSRF, rate limits |
| `database/db.py`, `migrations/` | SQLite or PostgreSQL through SQLAlchemy and Alembic |
