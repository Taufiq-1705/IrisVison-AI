"""Unit tests for the PostgreSQL database layer, ORM mapping, and PII audit guardrails."""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db import EXPECTED_CLINICAL_TABLES, check_db_connection, dispose_db_engine
from backend.app.services.audit import (
    assert_no_patient_pii,
    record_activity,
    sanitize_audit_keterangan,
)


def test_audit_pii_redaction_and_validation() -> None:
    """Audit notes must strip patient PII patterns and reject explicit patient names."""
    sanitized = sanitize_audit_keterangan(
        "Screening selesai untuk nama_pasien: Budi Santoso, hasil valid",
        forbidden_terms=("Budi Santoso",),
    )
    assert sanitized is not None
    assert "Budi Santoso" not in sanitized
    assert "[REDACTED_PII]" in sanitized

    with pytest.raises(ValueError):
        assert_no_patient_pii("Pasien Budi Santoso selesai diperiksa", patient_names=["Budi Santoso"])

    assert_no_patient_pii("AI_PREDICT_SUCCESS class=normal conf=0.985", patient_names=["Budi Santoso"])


def test_db_stateless_fallback_when_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    """When DATABASE_URL is unset, DB health reports unconfigured and audit logging is no-op."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    dispose_db_engine()

    status = check_db_connection(include_schema_check=True)
    assert status["configured"] is False
    assert status["connected"] is False

    log_id = record_activity(
        kode_aksi="TEST_STATELESS",
        hasil="berhasil",
        keterangan="stateless check",
        best_effort=True,
    )
    assert log_id is None


def test_orm_models_match_expected_8_tables_and_class_mapping() -> None:
    """ORM metadata must mirror the 8 PostgreSQL tables and map API classes to DB enums."""
    pytest.importorskip("sqlalchemy")
    from backend.app.models import Base, map_api_class_to_db, map_api_probs_to_db

    assert set(Base.metadata.tables.keys()) == set(EXPECTED_CLINICAL_TABLES)
    assert map_api_class_to_db("normal") == "NORMAL"
    assert map_api_class_to_db("cataract") == "KATARAK"
    assert map_api_class_to_db("diabetic_retinopathy") == "DR"
    assert map_api_class_to_db("glaucoma") == "GLAUKOMA"

    mapped_probs = map_api_probs_to_db(
        {"normal": 0.95, "cataract": 0.02, "diabetic_retinopathy": 0.02, "glaucoma": 0.01}
    )
    assert mapped_probs == {"NORMAL": 0.95, "KATARAK": 0.02, "DR": 0.02, "GLAUKOMA": 0.01}
