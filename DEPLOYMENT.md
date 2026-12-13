# Deploying to Render

## Update your existing service (recommended)
In the Render dashboard, open the service and set:
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `alembic upgrade head && gunicorn "app:create_app()" -c gunicorn.conf.py`
- **Health check path:** `/api/health`
- **Environment:** `PYTHON_VERSION=3.12.3`, `SECRET_KEY` (long random value), `ADMIN_USERNAME`, `ADMIN_PASSWORD`, `COOKIES_SECURE=1`, `TRUSTED_PROXIES=1`

Then push to the branch Render deploys from.

## New service
Use *New > Blueprint* with `render.yaml`. It creates a second service, not an update of the first.

## Keeping history
Without `DATABASE_URL` the app uses SQLite, which is lost on redeploy unless the service has a persistent disk.
For lasting history create a PostgreSQL database and set `DATABASE_URL` to its connection string.
Check Render's current plan limits and prices before choosing.

## Problems
| Symptom | Fix |
|---|---|
| History / Bulk CSV say "disabled" | set `ADMIN_PASSWORD` |
| Logged out after every restart | set a fixed `SECRET_KEY` |
| Cannot log in on `http://localhost` | set `COOKIES_SECURE=0` |
| Model does not load | use the versions in `requirements.txt` |
