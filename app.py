"""Flask application factory.  Run:  python app.py   (development)   or   gunicorn "app:create_app()"  """
from __future__ import annotations

import logging

from flask import Flask, jsonify, render_template, request
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.exceptions import HTTPException

from config import Config
import security
from database import db
from services.analytics_service import AnalyticsService
from services.prediction_service import PredictionService
from services.training_service import TrainingService

PAGES = [("index", "/", "Overview"), ("dashboard", "/dashboard", "Dashboard"), ("predict", "/predict", "Predict"),
         ("batch", "/batch", "Bulk CSV"), ("models", "/models", "Models"), ("explain", "/explainability", "Explainability"),
         ("history", "/history", "History"), ("about", "/about", "About")]
TEMPLATES = {"index": "index.html", "dashboard": "dashboard.html", "predict": "predict.html", "batch": "batch_predict.html",
             "models": "model_metrics.html", "explain": "explainability.html", "history": "history.html", "about": "about.html"}


def create_app(overrides: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    if overrides:
        app.config.update(overrides)
    app.config["MAX_CONTENT_LENGTH"] = int(app.config["MAX_UPLOAD_MB"] * 1024 * 1024)
    logging.basicConfig(level=logging.INFO)

    if app.config["TRUSTED_PROXIES"]:
        n = app.config["TRUSTED_PROXIES"]
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=n, x_proto=n, x_host=n)
    database = app.config["DATABASE_URL"] or app.config["DATABASE_PATH"]
    app.config["DATABASE"] = database
    db.init_db(database)
    security.init_app(app)
    pred = PredictionService(app.config["MODEL_DIR"])
    app.extensions["prediction_service"] = pred
    app.extensions["analytics_service"] = AnalyticsService(app.config["MODEL_DIR"])

    def register():
        if pred.load():
            db.register_model(database, pred.meta)
    app.extensions["register_model"] = register
    register()  # a missing model is NOT fatal: the app starts and reports it clearly
    app.extensions["training_service"] = TrainingService(app.config, on_done=register)

    from api import bp as api_bp
    app.register_blueprint(api_bp)

    for endpoint, path, title in PAGES:
        def view(endpoint=endpoint, title=title):
            return render_template(TEMPLATES[endpoint], title=title)
        app.add_url_rule(path, endpoint, security.login_required(view) if endpoint in ("batch", "history") else view)

    @app.context_processor
    def inject():
        return {"nav_pages": PAGES, "active": request.endpoint, "max_upload_mb": app.config["MAX_UPLOAD_MB"]}

    @app.after_request
    def headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com https://cdn.jsdelivr.net; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
        if request.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.errorhandler(Exception)
    def handle(exc):
        code = exc.code if isinstance(exc, HTTPException) else 500
        if code == 500:
            app.logger.exception("Unhandled error")  # details stay in server logs
        messages = {400: "Bad request.", 404: "Not found.", 405: "Method not allowed.", 413: f"File too large (limit {app.config['MAX_UPLOAD_MB']:g} MB).",
                    415: "Unsupported media type.", 500: "Something went wrong on the server."}
        msg = messages.get(code, "Request could not be completed.")
        if request.path.startswith("/api/"):
            return jsonify({"status": "error", "error": {"code": f"http_{code}", "message": msg}}), code
        return render_template("error.html", title="Error", code=code, message=msg), code

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
