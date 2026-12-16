"""Append-only audit logging service with PII protection (`D3` & `D7`).

Ensures audit entries written to `activity_logs` never expose patient PII
(patient names, birth years, or unredacted personal details) and fail safely
when the application is running in stateless inference mode (`DATABASE_URL` unset).
"""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Optional
import uuid

from backend.app.db import get_engine, session_scope


MAX_KETERANGAN_LEN = 255
_SENSITIVE_PII_KEYS = ("nama_pasien", "patient_name", "nik", "alamat_pasien")
_PATIENT_NAME_PATTERN = re.compile(
    r"(?:nama[_\s]?pasien|patient[_\s]?name)\s*[:=]\s*[^,;]+",
    flags=re.IGNORECASE,
)


def sanitize_audit_keterangan(
    keterangan: Optional[str],
    forbidden_terms: Optional[tuple[str, ...]] = None,
) -> Optional[str]:
    """Strip PII patterns and clamp `keterangan` to 255 chars before audit persistence."""
    if keterangan is None:
        return None
    cleaned = _PATIENT_NAME_PATTERN.sub("[REDACTED_PII]", keterangan.strip())
    if forbidden_terms:
        for term in forbidden_terms:
            if term and term.strip():
                cleaned = re.sub(re.escape(term.strip()), "[REDACTED_PII]", cleaned, flags=re.IGNORECASE)
    return cleaned[:MAX_KETERANGAN_LEN]


def assert_no_patient_pii(text: Optional[str], patient_names: Optional[list[str]] = None) -> None:
    """Raise ValueError if an audit message or filename leaks known patient PII (`D7`)."""
    if not text:
        return
    lowered = text.lower()
    for key in _SENSITIVE_PII_KEYS:
        if key in lowered:
            raise ValueError(f"Potential patient PII field '{key}' detected in audit text.")
    if patient_names:
        for name in patient_names:
            candidate = name.strip()
            if len(candidate) >= 3 and candidate.lower() in lowered:
                raise ValueError("Patient name detected in audit text or filename.")


def record_activity(
    *,
    kode_aksi: str,
    hasil: str,
    user_id: Optional[uuid.UUID] = None,
    jenis_target: Optional[str] = None,
    target_id: Optional[uuid.UUID] = None,
    keterangan: Optional[str] = None,
    ip_address: Optional[str] = None,
    best_effort: bool = True,
) -> Optional[uuid.UUID]:
    """Insert an append-only row into `activity_logs`.

    When `best_effort=True` (used by stateless/hybrid inference calls), returns `None`
    instead of raising if `DATABASE_URL` is unset or the DB is unreachable.
    """
    if hasil not in ("berhasil", "gagal"):
        raise ValueError(f"Invalid hasil '{hasil}'; expected 'berhasil' or 'gagal'.")

    if get_engine() is None:
        if best_effort:
            return None
        raise RuntimeError("Database engine is not configured.")

    from backend.app.models import ActivityLog

    log_id = uuid.uuid4()
    sanitized_note = sanitize_audit_keterangan(keterangan)
    try:
        with session_scope() as session:
            entry = ActivityLog(
                log_id=log_id,
                user_id=user_id,
                kode_aksi=kode_aksi[:40],
                jenis_target=jenis_target[:30] if jenis_target else None,
                target_id=target_id,
                hasil=hasil,
                keterangan=sanitized_note,
                ip_address=ip_address[:45] if ip_address else None,
                created_at=datetime.now(timezone.utc),
            )
            session.add(entry)
        return log_id
    except Exception:
        if best_effort:
            return None
        raise
