import re

import pytest

from database import db


def _token(client, path="/login"):
    return re.search(r'name="csrf-token" content="([^"]+)"', client.get(path).get_data(as_text=True)).group(1)


def _login(client, password="test-password"):
    return client.post("/login?next=/history", data={"username": "admin", "password": password, "csrf_token": _token(client)})


def test_private_pages_need_login(app):
    c = app.test_client()
    for path in ("/history", "/batch"):
        r = c.get(path)
        assert r.status_code == 302 and "/login" in r.headers["Location"]
    assert c.get("/api/predictions").status_code == 401
    assert c.post("/api/predict/batch").status_code == 401


def test_disabled_without_password(app):
    app.config["ADMIN_PASSWORD"] = ""
    c = app.test_client()
    assert c.get("/history").status_code == 403
    assert c.get("/api/predictions").status_code == 403


def test_login_and_logout(app):
    app.config["CSRF_ENABLED"] = True
    c = app.test_client()
    assert _login(c, "wrong").status_code == 401
    r = _login(c)
    assert r.status_code == 302 and r.headers["Location"] == "/history"
    assert c.get("/history").status_code == 200
    assert c.post("/api/predict/batch").status_code == 400  # logged in but no CSRF header
    token = _token(c, "/batch")
    assert c.post("/api/predict/batch", headers={"X-CSRF-Token": token}).get_json()["error"]["code"] == "no_file"
    assert c.post("/logout", data={"csrf_token": token}).status_code == 302
    assert c.get("/history").status_code == 302


@pytest.mark.parametrize("target", ["https://evil.example", "//evil.example", "/\\evil.example"])
def test_no_open_redirect(app, target):
    c = app.test_client()
    r = c.post("/login", query_string={"next": target}, data={"username": "admin", "password": "test-password"})
    assert r.headers["Location"] == "/"


def test_login_is_rate_limited(app):
    app.config["RATE_LIMIT_ENABLED"] = True
    c = app.test_client()
    codes = [c.post("/login", data={"username": "admin", "password": "no"}).status_code for _ in range(6)]
    assert codes == [401] * 5 + [429]


def test_render_database_urls_are_converted():
    assert db.database_url("postgres://u:p@h/d") == "postgresql+psycopg://u:p@h/d"
    assert db.database_url("postgresql://u:p@h/d") == "postgresql+psycopg://u:p@h/d"
