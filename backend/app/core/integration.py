"""Lapisan integrasi FE <-> BE (tugas I2, I3, I5, I6).

Pemakaian di app/main.py:

    from app.core.integration import install, register_check
    app = FastAPI(...)
    install(app)                      # CORS, request-id, log, galat seragam, /api/health
    register_check("model", lambda: model_is_loaded())   # opsional: cek tambahan untuk /api/health

Kontrak galat (SRS 5.4) untuk SEMUA respons non-2xx dari API:
    {"error": {"code": "...", "message": "...", "details": [...opsional]}, "request_id": "..."}
"""
from __future__ import annotations

import json
import logging
import os
import re
import socket
import time
import uuid
from typing import Callable
from urllib.parse import urlparse

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("irisvision.http")

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")
_START_TIME = time.time()

_DEFAULT_CODES = {
    400: ("BAD_REQUEST", "Permintaan tidak valid."),
    401: ("UNAUTHORIZED", "Sesi berakhir atau belum masuk. Silakan masuk kembali."),
    403: ("FORBIDDEN", "Akun Anda tidak berhak mengakses fitur ini. Hubungi Admin Faskes bila perlu."),
    404: ("NOT_FOUND", "Data atau halaman yang diminta tidak ditemukan."),
    405: ("METHOD_NOT_ALLOWED", "Metode permintaan tidak diizinkan."),
    409: ("CONFLICT", "Data bertentangan dengan data yang sudah ada."),
    413: ("PAYLOAD_TOO_LARGE", "Ukuran berkas melebihi 10 MB. Ekspor ulang atau kompres foto."),
    415: ("UNSUPPORTED_MEDIA_TYPE", "Format berkas tidak didukung. Unggah foto fundus berformat JPEG atau PNG."),
    422: ("VALIDATION_ERROR", "Data yang dikirim tidak dapat diproses. Periksa isian atau foto, lalu coba lagi."),
    429: ("TOO_MANY_REQUESTS", "Terlalu banyak percobaan, coba lagi beberapa menit lagi."),
    503: ("SERVICE_UNAVAILABLE", "Layanan sementara tidak tersedia. Coba lagi sebentar lagi."),
}


def _max_upload_bytes() -> int:
    return int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024)


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "-")


def error_response(request: Request, status: int, code: str | None = None,
                   message: str | None = None, details: list | None = None,
                   headers: dict | None = None) -> JSONResponse:
    d_code, d_msg = _DEFAULT_CODES.get(status, ("INTERNAL_ERROR" if status >= 500 else "ERROR",
                                                "Terjadi kesalahan pada server. Coba lagi atau hubungi Admin Faskes."
                                                if status >= 500 else "Permintaan tidak dapat diproses."))
    body: dict = {"error": {"code": code or d_code, "message": message or d_msg},
                  "request_id": _request_id(request)}
    if details:
        body["error"]["details"] = details
    hdrs = dict(headers or {})
    hdrs["X-Request-ID"] = _request_id(request)
    return JSONResponse(status_code=status, content=body, headers=hdrs)


# ----------------------------------------------------------------------------- health
_checks: dict[str, Callable[[], object]] = {}


def register_check(name: str, fn: Callable[[], object]) -> None:
    """Daftarkan pemeriksaan kesehatan. fn() melempar exception / mengembalikan False bila gagal."""
    _checks[name] = fn


def _check_db() -> bool:
    url = os.getenv("DATABASE_URL", "")
    p = urlparse(url.replace("+psycopg", "").replace("+asyncpg", ""))
    if not p.hostname:
        raise RuntimeError("DATABASE_URL tidak terisi")
    with socket.create_connection((p.hostname, p.port or 5432), timeout=2):
        return True


def _check_storage() -> bool:
    d = os.getenv("UPLOAD_DIR", "/data/uploads")
    return os.path.isdir(d) and os.access(d, os.W_OK)


def _check_model() -> bool:
    return os.path.isfile(os.getenv("MODEL_PATH", "/app/models/model.onnx"))


# Pemeriksaan bawaan (SRS OR-03: API, database, model). Ganti dengan versi yang lebih dalam via register_check
# (mis. `SELECT 1` lewat engine SQLAlchemy dan status model sudah termuat).
_checks.update({"db": _check_db, "storage": _check_storage, "model": _check_model})

router = APIRouter()


@router.get("/api/health", include_in_schema=False)
@router.get("/health", include_in_schema=False)   # alias: SRS OR-03 menyebut /health
def health():
    results: dict[str, str] = {}
    for name, fn in _checks.items():
        try:
            results[name] = "ok" if fn() is not False else "fail"
        except Exception:  # noqa: BLE001 - jangan bocorkan detail internal ke klien
            logger.warning("health check gagal: %s", name, exc_info=True)
            results[name] = "fail"
    ok = all(v == "ok" for v in results.values())
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ok" if ok else "degraded", "checks": results,
                 "version": os.getenv("APP_VERSION", "dev"),
                 "uptime_s": int(time.time() - _START_TIME)},
        headers={"Cache-Control": "no-store"},
    )


# ----------------------------------------------------------------------------- install
def install(app: FastAPI) -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(message)s")
    max_bytes = _max_upload_bytes()
    # Overhead multipart (boundary + header bagian) ditoleransi 512 KB; ukuran berkas tepat diperiksa di endpoint.
    body_limit = max_bytes + 512 * 1024

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        request.state.request_id = rid
        start = time.perf_counter()
        status = 500
        try:
            # Tolak lebih awal unggahan yang jelas melebihi batas (hemat bandwidth & memori).
            cl = request.headers.get("content-length")
            if (request.method == "POST" and request.url.path.endswith("/images")
                    and cl and cl.isdigit() and int(cl) > body_limit):
                response = error_response(request, 413)
            else:
                response = await call_next(request)
            status = response.status_code
            dur_ms = (time.perf_counter() - start) * 1000
            response.headers["X-Request-ID"] = rid
            response.headers["Server-Timing"] = f"app;dur={dur_ms:.1f}"
            return response
        finally:
            dur_ms = (time.perf_counter() - start) * 1000
            # Hanya path (tanpa query string): query pencarian pasien memuat nama (SRS FR-PAS-09).
            if request.url.path not in ("/api/health", "/health"):
                logger.info(json.dumps({"event": "http", "request_id": rid, "method": request.method,
                                        "path": request.url.path, "status": status,
                                        "duration_ms": round(dur_ms, 1)}))

    @app.exception_handler(StarletteHTTPException)
    async def http_exc(request: Request, exc: StarletteHTTPException):
        detail = exc.detail
        code = message = None
        if isinstance(detail, dict):               # raise HTTPException(403, {"code": "...", "message": "..."})
            code, message = detail.get("code"), detail.get("message")
        elif isinstance(detail, str) and exc.status_code not in _DEFAULT_CODES:
            message = detail
        return error_response(request, exc.status_code, code, message, headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def validation_exc(request: Request, exc: RequestValidationError):
        details = []
        for err in exc.errors():
            loc = [str(p) for p in err.get("loc", ()) if p not in ("body", "query", "path")]
            # Sengaja TIDAK menyertakan nilai input (bisa memuat nama pasien).
            details.append({"field": ".".join(loc) or "-", "message": err.get("msg", "Nilai tidak valid")})
        return error_response(request, 422, details=details)

    @app.exception_handler(Exception)
    async def unhandled_exc(request: Request, exc: Exception):
        logger.exception("unhandled error request_id=%s", _request_id(request))
        return error_response(request, 500)

    app.include_router(router)

    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
    if origins:   # ditambahkan TERAKHIR = lapisan terluar, agar respons galat pun membawa header CORS
        if "*" in origins:
            raise RuntimeError("CORS_ORIGINS tidak boleh '*' karena autentikasi memakai kredensial (cookie).")
        app.add_middleware(
            CORSMiddleware, allow_origins=origins, allow_credentials=True,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID", "Server-Timing", "Content-Disposition"],
            max_age=600,
        )
