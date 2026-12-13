"""Production server settings. Override with environment variables."""
import os

bind = f"0.0.0.0:{os.getenv('PORT', '5000')}"
# One worker keeps memory low and the rate-limit counts in one place.
workers = int(os.getenv("WEB_CONCURRENCY", "1"))
threads = int(os.getenv("GUNICORN_THREADS", "4"))
timeout = 120
accesslog = "-"
errorlog = "-"
access_log_format = '%(h)s %(t)s "%(m)s %(U)s" %(s)s %(b)s %(L)s'  # path only, no query strings
