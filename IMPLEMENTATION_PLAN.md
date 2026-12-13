# Implementation plan

Each phase ends with tests passing and the app still starting.

## Already built
1. Data checks and preprocessing pipeline (`ml/preprocessing.py`).
2. Model training and comparison, cost-based threshold (`ml/train_model.py`).
3. Explanations with SHAP and permutation importance (`ml/explain.py`).
4. Flask API, web pages, bulk CSV and prediction history (SQLite).
5. Tests.

## Added in phases 6–13
6. Cleanup: stop tracking `instance/predictions.db-shm` and `-wal`, ignore them, fix the README setup folder name and "zip" wording, add a LICENSE.
7. Deployment files: `render.yaml`, `.python-version`, `gunicorn.conf.py`, `/api/health` as health check, `requirements-dev.txt` for pytest, `DEPLOYMENT.md`.
8. CI: GitHub Actions running pytest, bandit and pip-audit.
9. Login and security: owner login for History and Bulk CSV, CSRF protection, rate limits, `SECURITY.md`.
10. Persistent database: PostgreSQL with migrations, so history survives redeploys.
11. Fairness: metrics by sex, age, education and marital status; test the model without these features.
12. Model quality: hyper-parameter tuning, XGBoost/LightGBM comparison, probability calibration check (report only; the deployed model is unchanged).
13. Documentation: `ARCHITECTURE.md`, `API.md`, `DATABASE.md`.

## Still open
- Screenshots in the README.
- Deciding whether to deploy a tuned model.
- UI tests and monitoring.
