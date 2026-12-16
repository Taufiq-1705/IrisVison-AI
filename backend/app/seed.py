"""Idempotent demo seed CLI (`D4`) aligned with `backend/database/sql/03_dummy_data.sql`.

Usage:
    python -m backend.app.seed --demo
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import sys
import uuid

from backend.app.db import check_db_connection, init_db_engine, session_scope
from backend.app.models import (
    ActivityLog,
    AiResult,
    DoctorReview,
    FaskesProfile,
    FundusImage,
    Patient,
    Screening,
    User,
)


def seed_demo_data() -> dict[str, int]:
    """Insert fictional demo rows matching `03_dummy_data.sql` if not already present."""
    now = datetime.now(timezone.utc)
    inserted: dict[str, int] = {
        "users": 0,
        "faskes_profile": 0,
        "patients": 0,
        "screenings": 0,
        "fundus_images": 0,
        "ai_results": 0,
        "doctor_reviews": 0,
        "activity_logs": 0,
    }

    admin_id = uuid.UUID("11111111-1111-4111-8111-111111111111")
    petugas_id = uuid.UUID("22222222-2222-4222-8222-222222222222")
    dokter_id = uuid.UUID("33333333-3333-4333-8333-333333333333")
    faskes_id = uuid.UUID("44444444-4444-4444-8444-444444444444")
    patient1_id = uuid.UUID("55555555-5555-4555-8555-555555555555")
    patient2_id = uuid.UUID("66666666-6666-4666-8666-666666666666")
    screening_id = uuid.UUID("77777777-7777-4777-8777-777777777777")
    image_id = uuid.UUID("88888888-8888-4888-8888-888888888888")
    result_id = uuid.UUID("99999999-9999-4999-8999-999999999999")
    review_id = uuid.UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
    log_id = uuid.UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")

    with session_scope() as session:
        demo_users = [
            User(
                user_id=admin_id,
                nama_lengkap="Admin Demo",
                email="admin@irisvision.test",
                password_hash="dummy_hash_admin",
                role="admin",
                status="aktif",
                no_str=None,
                created_at=now,
            ),
            User(
                user_id=petugas_id,
                nama_lengkap="Petugas Demo",
                email="petugas@irisvision.test",
                password_hash="dummy_hash_petugas",
                role="petugas",
                status="aktif",
                no_str=None,
                created_at=now,
            ),
            User(
                user_id=dokter_id,
                nama_lengkap="Dokter Demo",
                email="dokter@irisvision.test",
                password_hash="dummy_hash_dokter",
                role="dokter",
                status="aktif",
                no_str=None,
                created_at=now,
            ),
        ]
        for user in demo_users:
            if session.get(User, user.user_id) is None:
                session.add(user)
                inserted["users"] += 1

        if session.query(FaskesProfile).first() is None:
            session.add(
                FaskesProfile(
                    faskes_id=faskes_id,
                    nama_faskes="Klinik Mata Demo",
                    jenis_faskes="klinik",
                    alamat="Ungaran, Kabupaten Semarang",
                    rs_rujukan="RS Mata Demo Semarang",
                    ambang_confidence=Decimal("0.50"),
                    zona_waktu="Asia/Jakarta",
                )
            )
            inserted["faskes_profile"] += 1

        demo_patients = [
            Patient(
                patient_id=patient1_id,
                kode_pasien="PASIEN-001",
                tahun_lahir=1990,
                jenis_kelamin="L",
                created_at=now,
            ),
            Patient(
                patient_id=patient2_id,
                kode_pasien="PASIEN-002",
                tahun_lahir=1985,
                jenis_kelamin="P",
                created_at=now,
            ),
        ]
        for patient in demo_patients:
            if session.get(Patient, patient.patient_id) is None:
                session.add(patient)
                inserted["patients"] += 1

        session.flush()

        if session.get(Screening, screening_id) is None:
            session.add(
                Screening(
                    screening_id=screening_id,
                    patient_id=patient1_id,
                    created_by=petugas_id,
                    status="draft",
                    status_dm="tidak",
                    keluhan=["kabur_bertahap"],
                    catatan_petugas="Pemeriksaan awal untuk pengujian",
                    created_at=now,
                )
            )
            inserted["screenings"] += 1
            session.flush()

        if session.get(FundusImage, image_id) is None:
            session.add(
                FundusImage(
                    image_id=image_id,
                    screening_id=screening_id,
                    sisi_mata="OD",
                    file_path="/uploads/demo/pasien-001-od.jpg",
                    sha256="a" * 64,
                    format="JPEG",
                    lebar_px=1920,
                    tinggi_px=1080,
                    uploaded_at=now,
                )
            )
            inserted["fundus_images"] += 1
            session.flush()

        if session.get(AiResult, result_id) is None:
            session.add(
                AiResult(
                    result_id=result_id,
                    image_id=image_id,
                    model_version="IrisVision-v1",
                    kelas_prediksi="NORMAL",
                    confidence=Decimal("0.950"),
                    probabilitas={
                        "NORMAL": 0.950,
                        "KATARAK": 0.020,
                        "DR": 0.020,
                        "GLAUKOMA": 0.010,
                    },
                    heatmap_path="/uploads/heatmaps/demo-001.jpg",
                    latency_ms=120,
                    created_at=now,
                )
            )
            inserted["ai_results"] += 1

        if session.get(DoctorReview, review_id) is None:
            session.add(
                DoctorReview(
                    review_id=review_id,
                    screening_id=screening_id,
                    reviewer_id=dokter_id,
                    keputusan="setuju",
                    triase_final="rendah",
                    rekomendasi="pantau_rutin",
                    rs_tujuan=None,
                    catatan_dokter="Hasil prediksi AI disetujui untuk pengujian.",
                    reviewed_at=now,
                    updated_at=None,
                )
            )
            inserted["doctor_reviews"] += 1

        if session.get(ActivityLog, log_id) is None:
            session.add(
                ActivityLog(
                    log_id=log_id,
                    user_id=dokter_id,
                    kode_aksi="REVIEW_APPROVED",
                    jenis_target="screenings",
                    target_id=screening_id,
                    hasil="berhasil",
                    keterangan="Dokter menyetujui hasil pemeriksaan demo",
                    ip_address="127.0.0.1",
                    created_at=now,
                )
            )
            inserted["activity_logs"] += 1

    return inserted


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed demo data for IrisVision AI PostgreSQL DB.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Insert fictional demo clinical records (idempotent).",
    )
    args = parser.parse_args()

    if not args.demo:
        parser.print_help()
        return 1

    init_db_engine()
    status = check_db_connection(include_schema_check=True)
    if not status["connected"]:
        print(f"[ERROR] Cannot connect to database: {status.get('error') or 'DATABASE_URL unset'}")
        return 1
    if not status.get("schema_ready", False):
        print(f"[ERROR] Missing tables: {status.get('missing_tables')}. Run Alembic or 02_schema.sql first.")
        return 1

    counts = seed_demo_data()
    print(f"[PASS] Demo seed completed. Inserted rows: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
