"""Uji kontrak integrasi (jalankan: pytest backend/tests). Membutuhkan: fastapi, httpx, pytest."""
import os

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel

os.environ.setdefault("MAX_UPLOAD_MB", "1")


def make_app(**env):
    for k, v in env.items():
        os.environ[k] = v
    from app.core import integration
    integration._checks.clear()
    integration.register_check("ok", lambda: True)
    app = FastAPI()
    integration.install(app)

    class Login(BaseModel):
        email: str
        password: str

    @app.post("/api/auth/login")
    def login(body: Login):
        return {"ok": True}

    @app.get("/api/forbidden")
    def forbidden():
        raise HTTPException(403)

    @app.get("/api/unauthorized")
    def unauthorized():
        raise HTTPException(401, headers={"WWW-Authenticate": "Bearer"})

    @app.get("/api/boom")
    def boom():
        raise RuntimeError("rahasia internal")

    @app.post("/api/screenings/{sid}/images")
    def upload(sid: str):
        return {"ok": True}

    return app


@pytest.fixture()
def client():
    return TestClient(make_app(CORS_ORIGINS="https://app.example"), raise_server_exceptions=False)


def assert_contract(r, status, code):
    assert r.status_code == status
    body = r.json()
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    assert body["request_id"] == r.headers["x-request-id"]


def test_health_ok_and_degraded(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    from app.core import integration
    integration.register_check("db", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    r = client.get("/api/health")
    assert r.status_code == 503 and r.json()["checks"]["db"] == "fail"
    assert "down" not in r.text            # detail internal tidak bocor
    assert client.get("/health").status_code == 503   # alias SRS OR-03


def test_error_contract(client):
    assert_contract(client.get("/api/forbidden"), 403, "FORBIDDEN")
    assert_contract(client.get("/api/unauthorized"), 401, "UNAUTHORIZED")
    assert_contract(client.get("/api/tidak-ada"), 404, "NOT_FOUND")
    assert_contract(client.get("/api/boom"), 500, "INTERNAL_ERROR")
    assert "rahasia" not in client.get("/api/boom").text


def test_validation_422_has_fields_without_input_values(client):
    r = client.post("/api/auth/login", json={"email": "Budi Santoso"})
    assert_contract(r, 422, "VALIDATION_ERROR")
    fields = [d["field"] for d in r.json()["error"]["details"]]
    assert "password" in fields
    assert "Budi Santoso" not in r.text


def test_request_id_propagation_and_timing(client):
    r = client.get("/api/health", headers={"X-Request-ID": "abc12345-trace"})
    assert r.headers["x-request-id"] == "abc12345-trace"
    assert r.headers["server-timing"].startswith("app;dur=")
    r = client.get("/api/health", headers={"X-Request-ID": "<script>"})   # tidak valid -> diganti
    assert r.headers["x-request-id"] != "<script>"


def test_upload_too_large_returns_413(client):
    big = b"x" * (2 * 1024 * 1024)   # batas 1 MB + 512 KB overhead
    r = client.post("/api/screenings/abc/images", content=big,
                    headers={"Content-Type": "application/octet-stream"})
    assert_contract(r, 413, "PAYLOAD_TOO_LARGE")


def test_cors_allowed_and_blocked_origin(client):
    ok = client.options("/api/auth/login", headers={"Origin": "https://app.example",
                                                    "Access-Control-Request-Method": "POST"})
    assert ok.headers["access-control-allow-origin"] == "https://app.example"
    assert ok.headers["access-control-allow-credentials"] == "true"
    bad = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in bad.headers
    err = client.get("/api/forbidden", headers={"Origin": "https://app.example"})
    assert err.headers["access-control-allow-origin"] == "https://app.example"   # galat pun ber-CORS


def test_wildcard_origin_rejected():
    with pytest.raises(RuntimeError):
        make_app(CORS_ORIGINS="*")
    os.environ["CORS_ORIGINS"] = ""
