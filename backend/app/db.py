"""Database engine, session lifecycle, and health check helpers for IrisVision AI.

Reads `DATABASE_URL` (e.g. `postgresql+psycopg://iris_app:...@localhost:5432/irisvision_ai_v2`).
Designed to degrade cleanly when `DATABASE_URL` is unset so the AI inference API
can still run in stateless mode without breaking existing tests or Railway deploys.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from typing import Any, Generator, Optional

try:
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import Engine
    from sqlalchemy.orm import Session, sessionmaker

    SQLALCHEMY_AVAILABLE = True
except ImportError:  # pragma: no cover - optional in minimal inference-only envs
    create_engine = None  # type: ignore[assignment]
    text = None  # type: ignore[assignment]
    Engine = Any  # type: ignore[misc,assignment]
    Session = Any  # type: ignore[misc,assignment]
    sessionmaker = None  # type: ignore[assignment]
    SQLALCHEMY_AVAILABLE = False


EXPECTED_CLINICAL_TABLES: tuple[str, ...] = (
    "users",
    "faskes_profile",
    "patients",
    "screenings",
    "fundus_images",
    "ai_results",
    "doctor_reviews",
    "activity_logs",
)

_db_state: dict[str, Any] = {
    "url": None,
    "engine": None,
    "session_factory": None,
}


def get_database_url(explicit_url: Optional[str] = None) -> Optional[str]:
    """Return configured database URL from explicit override or environment."""
    raw = explicit_url if explicit_url is not None else os.getenv("DATABASE_URL")
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned or None


def init_db_engine(database_url: Optional[str] = None) -> Optional[Engine]:
    """Initialize global SQLAlchemy engine and session factory if `DATABASE_URL` is set."""
    url = get_database_url(database_url)
    if not url or not SQLALCHEMY_AVAILABLE:
        _db_state["url"] = url
        _db_state["engine"] = None
        _db_state["session_factory"] = None
        return None

    if _db_state["engine"] is not None and _db_state["url"] == url:
        return _db_state["engine"]

    dispose_db_engine()
    engine = create_engine(
        url,
        pool_pre_ping=True,
        future=True,
    )
    _db_state["url"] = url
    _db_state["engine"] = engine
    _db_state["session_factory"] = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    return engine


def dispose_db_engine() -> None:
    """Dispose the active SQLAlchemy engine cleanly on application shutdown."""
    engine = _db_state.get("engine")
    if engine is not None:
        engine.dispose()
    _db_state["engine"] = None
    _db_state["session_factory"] = None
    _db_state["url"] = None


def get_engine() -> Optional[Engine]:
    """Return the active SQLAlchemy engine, lazily initializing if `DATABASE_URL` is set."""
    if _db_state["engine"] is None and get_database_url() is not None:
        return init_db_engine()
    return _db_state["engine"]


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Transactional context manager for background/CLI tasks (seed, audit logging)."""
    if _db_state["session_factory"] is None:
        init_db_engine()
    factory = _db_state["session_factory"]
    if factory is None:
        raise RuntimeError("Database is not configured (set DATABASE_URL and install SQLAlchemy).")

    session: Session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy Session."""
    if _db_state["session_factory"] is None:
        init_db_engine()
    factory = _db_state["session_factory"]
    if factory is None:
        raise RuntimeError("Database is not configured (DATABASE_URL unset or SQLAlchemy missing).")

    db: Session = factory()
    try:
        yield db
    finally:
        db.close()


def check_db_connection(include_schema_check: bool = False) -> dict[str, Any]:
    """Verify PostgreSQL connectivity (`SELECT 1`) and optionally check expected tables."""
    url = get_database_url()
    if not url:
        return {
            "configured": False,
            "connected": False,
            "sqlalchemy_installed": SQLALCHEMY_AVAILABLE,
            "dialect": None,
            "error": None,
        }

    if not SQLALCHEMY_AVAILABLE:
        return {
            "configured": True,
            "connected": False,
            "sqlalchemy_installed": False,
            "dialect": None,
            "error": "SQLAlchemy is not installed in the active environment.",
        }

    engine = get_engine()
    if engine is None:
        return {
            "configured": True,
            "connected": False,
            "sqlalchemy_installed": True,
            "dialect": None,
            "error": "Failed to initialize SQLAlchemy engine.",
        }

    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            result: dict[str, Any] = {
                "configured": True,
                "connected": True,
                "sqlalchemy_installed": True,
                "dialect": engine.dialect.name,
                "error": None,
            }
            if include_schema_check:
                rows = conn.execute(
                    text(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
                    )
                )
                present = {row[0] for row in rows}
                missing = [tbl for tbl in EXPECTED_CLINICAL_TABLES if tbl not in present]
                result["tables_present"] = sorted(present & set(EXPECTED_CLINICAL_TABLES))
                result["missing_tables"] = missing
                result["schema_ready"] = len(missing) == 0
            return result
    except Exception as exc:
        return {
            "configured": True,
            "connected": False,
            "sqlalchemy_installed": True,
            "dialect": engine.dialect.name,
            "error": str(exc),
        }
