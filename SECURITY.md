# Security notes

## In place
- One owner login (environment variables) protects History, Bulk CSV and their APIs. No password means both are disabled.
- CSRF tokens on login, logout and uploads; HttpOnly, SameSite=Lax cookies; Secure when `COOKIES_SECURE=1`.
- Rate limits per IP: login 5 per 5 minutes, predict and explain 60 per minute, batch 10 per minute.
- Retraining needs `ADMIN_TOKEN`. Upload size and type limits, parameterised queries, security headers.

## Limits
- Single account, no password reset or user roles.
- Rate limits are kept in memory per server process and reset on restart.
- `/api/predict`, `/api/explain` and the dashboard statistics are public by design. Predictions from `/api/predict` are logged.
- The model file is a joblib pickle: only load files you trained yourself.
- No penetration test has been done.
