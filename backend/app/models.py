"""SQLAlchemy 2.0 ORM models mirroring `backend/database/sql/02_schema.sql`.

Every table name, column name, constraint, foreign key, and index is aligned
1-to-1 with the PostgreSQL 16 clinical schema (`02_schema.sql`) so Alembic
migrations (`D1`) and runtime queries stay consistent.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Optional
import uuid

from sqlalchemy import (
    CHAR,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    literal_column,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# Mapping between API inference class names (`src/config.py`) and DB enum values (`02_schema.sql`)
API_TO_DB_CLASS: dict[str, str] = {
    "normal": "NORMAL",
    "cataract": "KATARAK",
    "diabetic_retinopathy": "DR",
    "glaucoma": "GLAUKOMA",
}
DB_TO_API_CLASS: dict[str, str] = {v: k for k, v in API_TO_DB_CLASS.items()}


def map_api_class_to_db(api_class: str) -> str:
    """Convert API class slug (`diabetic_retinopathy`) to DB enum (`DR`)."""
    normalized = api_class.strip().lower()
    if normalized not in API_TO_DB_CLASS:
        raise ValueError(f"Unsupported API medical class for DB storage: '{api_class}'")
    return API_TO_DB_CLASS[normalized]


def map_api_probs_to_db(api_probs: dict[str, float]) -> dict[str, float]:
    """Convert 4-class API probability dictionary keys to DB enum keys."""
    return {
        map_api_class_to_db(cls_name): round(float(score), 4)
        for cls_name, score in api_probs.items()
        if cls_name.strip().lower() in API_TO_DB_CLASS
    }


class Base(DeclarativeBase):
    """Declarative base for all IrisVision AI clinical ORM models."""


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("role IN ('admin', 'petugas', 'dokter')", name="ck_users_role"),
        CheckConstraint("status IN ('aktif', 'nonaktif')", name="ck_users_status"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    nama_lengkap: Mapped[str] = mapped_column(String(100), nullable=False)
    email: Mapped[str] = mapped_column(String(254), nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(10), nullable=False)
    status: Mapped[str] = mapped_column(String(10), nullable=False)
    no_str: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    created_screenings: Mapped[list["Screening"]] = relationship(
        back_populates="creator",
        foreign_keys="Screening.created_by",
    )
    doctor_reviews: Mapped[list["DoctorReview"]] = relationship(
        back_populates="reviewer",
        foreign_keys="DoctorReview.reviewer_id",
    )
    activity_logs: Mapped[list["ActivityLog"]] = relationship(
        back_populates="user",
        foreign_keys="ActivityLog.user_id",
    )


class FaskesProfile(Base):
    __tablename__ = "faskes_profile"
    __table_args__ = (
        CheckConstraint(
            "jenis_faskes IN ('rumah_sakit', 'klinik', 'puskesmas')",
            name="ck_faskes_jenis",
        ),
        CheckConstraint(
            "ambang_confidence BETWEEN 0 AND 1",
            name="ck_faskes_ambang_confidence",
        ),
        Index("uq_faskes_profile_single_row", literal_column("(TRUE)"), unique=True),
    )

    faskes_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    nama_faskes: Mapped[str] = mapped_column(String(150), nullable=False)
    jenis_faskes: Mapped[str] = mapped_column(String(15), nullable=False)
    alamat: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    rs_rujukan: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ambang_confidence: Mapped[Decimal] = mapped_column(
        Numeric(3, 2),
        nullable=False,
        server_default=text("0.50"),
    )
    zona_waktu: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        server_default=text("'Asia/Jakarta'"),
    )


class Patient(Base):
    __tablename__ = "patients"
    __table_args__ = (
        CheckConstraint("jenis_kelamin IN ('L', 'P')", name="ck_patients_jenis_kelamin"),
    )

    patient_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    kode_pasien: Mapped[str] = mapped_column(String(30), nullable=False, unique=True)
    tahun_lahir: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    jenis_kelamin: Mapped[str] = mapped_column(CHAR(1), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    screenings: Mapped[list["Screening"]] = relationship(back_populates="patient")


class Screening(Base):
    __tablename__ = "screenings"
    __table_args__ = (
        CheckConstraint(
            "status IN ('draft', 'menunggu_dokter', 'selesai')",
            name="ck_screenings_status",
        ),
        CheckConstraint(
            "status_dm IN ('ya', 'tidak', 'tidak_tahu')",
            name="ck_screenings_status_dm",
        ),
        CheckConstraint(
            "jenis_gula_darah IN ('GDS', 'GDP')",
            name="ck_screenings_jenis_gula_darah",
        ),
        CheckConstraint(
            "keluhan <@ ARRAY['kabur_bertahap','turun_mendadak','nyeri_mata',"
            "'mata_merah','kilatan_tirai','floaters','tidak_ada']::TEXT[]",
            name="ck_screenings_keluhan",
        ),
        CheckConstraint(
            "triase_otomatis IN ('rendah', 'sedang', 'darurat')",
            name="ck_screenings_triase_otomatis",
        ),
        Index("idx_screenings_patient", "patient_id"),
        Index("idx_screenings_created_by", "created_by"),
    )

    screening_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    patient_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("patients.patient_id", name="fk_screenings_patient"),
        nullable=False,
    )
    created_by: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.user_id", name="fk_screenings_user"),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    status_dm: Mapped[str] = mapped_column(String(10), nullable=False)
    lama_dm_tahun: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    gula_darah_mgdl: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    jenis_gula_darah: Mapped[Optional[str]] = mapped_column(String(5), nullable=True)
    keluhan: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False)
    catatan_petugas: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    triase_otomatis: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    alasan_triase: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    patient: Mapped["Patient"] = relationship(back_populates="screenings")
    creator: Mapped["User"] = relationship(
        back_populates="created_screenings",
        foreign_keys=[created_by],
    )
    fundus_images: Mapped[list["FundusImage"]] = relationship(back_populates="screening")
    doctor_review: Mapped[Optional["DoctorReview"]] = relationship(back_populates="screening")


class FundusImage(Base):
    __tablename__ = "fundus_images"
    __table_args__ = (
        CheckConstraint("sisi_mata IN ('OD', 'OS')", name="ck_fundus_sisi_mata"),
        CheckConstraint("format IN ('JPEG', 'PNG')", name="ck_fundus_format"),
        UniqueConstraint("screening_id", "sisi_mata", name="uq_fundus_screening_mata"),
    )

    image_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    screening_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("screenings.screening_id", name="fk_fundus_images_screening"),
        nullable=False,
    )
    sisi_mata: Mapped[str] = mapped_column(CHAR(2), nullable=False)
    file_path: Mapped[str] = mapped_column(String(255), nullable=False)
    sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    format: Mapped[str] = mapped_column(String(4), nullable=False)
    lebar_px: Mapped[int] = mapped_column(Integer, nullable=False)
    tinggi_px: Mapped[int] = mapped_column(Integer, nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    screening: Mapped["Screening"] = relationship(back_populates="fundus_images")
    ai_result: Mapped[Optional["AiResult"]] = relationship(back_populates="fundus_image")


class AiResult(Base):
    __tablename__ = "ai_results"
    __table_args__ = (
        CheckConstraint(
            "kelas_prediksi IN ('NORMAL', 'KATARAK', 'DR', 'GLAUKOMA')",
            name="ck_ai_results_kelas",
        ),
        CheckConstraint("confidence BETWEEN 0 AND 1", name="ck_ai_results_confidence"),
    )

    result_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    image_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("fundus_images.image_id", name="fk_ai_results_image"),
        nullable=False,
        unique=True,
    )
    model_version: Mapped[str] = mapped_column(String(30), nullable=False)
    kelas_prediksi: Mapped[str] = mapped_column(String(10), nullable=False)
    confidence: Mapped[Decimal] = mapped_column(Numeric(4, 3), nullable=False)
    probabilitas: Mapped[dict] = mapped_column(JSONB, nullable=False)
    heatmap_path: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    fundus_image: Mapped["FundusImage"] = relationship(back_populates="ai_result")


class DoctorReview(Base):
    __tablename__ = "doctor_reviews"
    __table_args__ = (
        CheckConstraint("keputusan IN ('setuju', 'ubah')", name="ck_doctor_reviews_keputusan"),
        CheckConstraint(
            "triase_final IN ('rendah', 'sedang', 'darurat')",
            name="ck_doctor_reviews_triase_final",
        ),
        CheckConstraint(
            "rekomendasi IN ('pantau_rutin', 'rujuk_terjadwal', 'rujuk_segera')",
            name="ck_doctor_reviews_rekomendasi",
        ),
        CheckConstraint(
            "keputusan <> 'ubah' OR (catatan_dokter IS NOT NULL AND LENGTH(TRIM(catatan_dokter)) > 0)",
            name="chk_doctor_reviews_catatan",
        ),
        Index("idx_doctor_reviews_reviewer", "reviewer_id"),
    )

    review_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    screening_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("screenings.screening_id", name="fk_doctor_reviews_screening"),
        nullable=False,
        unique=True,
    )
    reviewer_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.user_id", name="fk_doctor_reviews_user"),
        nullable=False,
    )
    keputusan: Mapped[str] = mapped_column(String(10), nullable=False)
    triase_final: Mapped[str] = mapped_column(String(10), nullable=False)
    rekomendasi: Mapped[str] = mapped_column(String(20), nullable=False)
    rs_tujuan: Mapped[Optional[str]] = mapped_column(String(150), nullable=True)
    catatan_dokter: Mapped[Optional[str]] = mapped_column(String(1000), nullable=True)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    screening: Mapped["Screening"] = relationship(back_populates="doctor_review")
    reviewer: Mapped["User"] = relationship(
        back_populates="doctor_reviews",
        foreign_keys=[reviewer_id],
    )


class ActivityLog(Base):
    __tablename__ = "activity_logs"
    __table_args__ = (
        CheckConstraint("hasil IN ('berhasil', 'gagal')", name="ck_activity_logs_hasil"),
        Index("idx_activity_logs_user", "user_id"),
    )

    log_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.user_id", name="fk_activity_logs_user"),
        nullable=True,
    )
    kode_aksi: Mapped[str] = mapped_column(String(40), nullable=False)
    jenis_target: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    target_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    hasil: Mapped[str] = mapped_column(String(10), nullable=False)
    keterangan: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    ip_address: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    user: Mapped[Optional["User"]] = relationship(
        back_populates="activity_logs",
        foreign_keys=[user_id],
    )
