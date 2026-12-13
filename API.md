# API

Responses are `{"status":"ok","data":…}` or `{"status":"error","error":{"code","message"}}`. Request examples are in the README (section 14).

| Endpoint | Access |
|---|---|
| `GET /api/health`, `/api/schema`, `/api/metrics`, `/api/models`, `/api/feature-importance` | public |
| `POST /api/predict` (logged), `POST /api/explain` (not logged) | public, rate limited |
| `POST /api/predict/batch` | login + `X-CSRF-Token` header |
| `GET /api/predictions` | login |
| `POST /api/train`, `GET /api/train/status` | `X-Admin-Token` for starting a run; status is public |

The batch endpoint is used from the logged-in web page. Plain `curl` without a session gets 401 (or 403 if login is disabled).
