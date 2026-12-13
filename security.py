"""Owner login, CSRF protection and a small in-memory rate limiter."""
from __future__ import annotations

import hmac
import secrets
import threading
import time
from collections import defaultdict, deque
from functools import wraps

from flask import abort, current_app, jsonify, redirect, render_template, request, session, url_for


def _error(code: str, message: str, status: int):
    return jsonify({"status": "error", "error": {"code": code, "message": message}}), status


def csrf_token() -> str:
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(32)
    return session["csrf"]


def _csrf_valid() -> bool:
    given = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
    return bool(given) and hmac.compare_digest(given.encode(), session.get("csrf", "").encode())


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        is_api = request.path.startswith("/api/")
        if not current_app.config["ADMIN_PASSWORD"]:
            message = "This feature is disabled. Set ADMIN_PASSWORD on the server to enable it."
            if is_api:
                return _error("login_disabled", message, 403)
            return render_template("error.html", title="Disabled", code=403, message=message), 403
        if not session.get("logged_in"):
            if is_api:
                return _error("login_required", "Please log in first.", 401)
            return redirect(url_for("login", next=request.path))
        if request.method == "POST" and current_app.config["CSRF_ENABLED"] and not _csrf_valid():
            return _error("csrf_failed", "Security token missing or expired. Reload the page.", 400)
        return view(*args, **kwargs)
    return wrapped


def rate_limit(name: str, limit: int, seconds: int):
    """At most `limit` requests per `seconds` per client IP. Counts are per server process."""
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if current_app.config["RATE_LIMIT_ENABLED"] and request.method == "POST":
                state = current_app.extensions["rate_limit"]
                now = time.monotonic()
                with state["lock"]:
                    hits = state["hits"][(name, request.remote_addr)]
                    while hits and now - hits[0] > seconds:
                        hits.popleft()
                    if len(hits) >= limit:
                        return _error("rate_limited", "Too many requests. Please wait and try again.", 429)
                    hits.append(now)
            return view(*args, **kwargs)
        return wrapped
    return decorator


def _safe_next(target: str) -> str:
    """Only allow redirects to paths on this site."""
    if target.startswith("/") and not target.startswith("//") and "\\" not in target:
        return target
    return "/"


@rate_limit("login", 5, 300)
def login():
    error = None
    if request.method == "POST":
        if current_app.config["CSRF_ENABLED"] and not _csrf_valid():
            abort(400)
        password = current_app.config["ADMIN_PASSWORD"]
        user_ok = hmac.compare_digest(request.form.get("username", "").encode(), current_app.config["ADMIN_USERNAME"].encode())
        pass_ok = hmac.compare_digest(request.form.get("password", "").encode(), password.encode())
        if password and user_ok and pass_ok:
            target = _safe_next(request.args.get("next", "/"))
            session.clear()
            session.permanent = True
            session["logged_in"] = True
            return redirect(target)
        error = "Wrong username or password."
    return render_template("login.html", title="Log in", error=error), (401 if error else 200)


def logout():
    if current_app.config["CSRF_ENABLED"] and not _csrf_valid():
        abort(400)
    session.clear()
    return redirect("/")


def init_app(app):
    app.extensions["rate_limit"] = {"lock": threading.Lock(), "hits": defaultdict(deque)}
    app.add_url_rule("/login", "login", login, methods=["GET", "POST"])
    app.add_url_rule("/logout", "logout", logout, methods=["POST"])

    @app.context_processor
    def inject():
        return {"csrf_token": csrf_token, "logged_in": bool(session.get("logged_in"))}
