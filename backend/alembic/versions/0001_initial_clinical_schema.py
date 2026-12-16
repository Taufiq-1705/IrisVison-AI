"""Initial clinical schema aligned 1-to-1 with `backend/database/sql/02_schema.sql`.

Revision ID: 0001_initial_clinical_schema
Revises: None
Create Date: 2026-12-16
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_clinical_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("nama_lengkap", sa.String(length=100), nullable=False),
        sa.Column("email", sa.String(length=254), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=10), nullable=False),
        sa.Column("status", sa.String(length=10), nullable=False),
        sa.Column("no_str", sa.String(length=30), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("user_id"),
        sa.UniqueConstraint("email"),
        sa.CheckConstraint("role IN ('admin', 'petugas', 'dokter')", name="ck_users_role"),
        sa.CheckConstraint("status IN ('aktif', 'nonaktif')", name="ck_users_status"),
    )

    op.create_table(
        "faskes_profile",
        sa.Column("faskes_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("nama_faskes", sa.String(length=150), nullable=False),
        sa.Column("jenis_faskes", sa.String(length=15), nullable=False),
        sa.Column("alamat", sa.String(length=255), nullable=True),
        sa.Column("rs_rujukan", sa.Text(), nullable=True),
        sa.Column(
            "ambang_confidence",
            sa.Numeric(precision=3, scale=2),
            server_default=sa.text("0.50"),
            nullable=False,
        ),
        sa.Column(
            "zona_waktu",
            sa.String(length=30),
            server_default=sa.text("'Asia/Jakarta'"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("faskes_id"),
        sa.CheckConstraint(
            "jenis_faskes IN ('rumah_sakit', 'klinik', 'puskesmas')",
            name="ck_faskes_jenis",
        ),
        sa.CheckConstraint(
            "ambang_confidence BETWEEN 0 AND 1",
            name="ck_faskes_ambang_confidence",
        ),
    )
    op.create_index(
        "uq_faskes_profile_single_row",
        "faskes_profile",
        [sa.literal_column("(TRUE)")],
        unique=True,
    )

    op.create_table(
        "patients",
        sa.Column("patient_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("kode_pasien", sa.String(length=30), nullable=False),
        sa.Column("tahun_lahir", sa.SmallInteger(), nullable=False),
        sa.Column("jenis_kelamin", sa.CHAR(length=1), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("patient_id"),
        sa.UniqueConstraint("kode_pasien"),
        sa.CheckConstraint("jenis_kelamin IN ('L', 'P')", name="ck_patients_jenis_kelamin"),
    )

    op.create_table(
        "screenings",
        sa.Column("screening_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("patient_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("status_dm", sa.String(length=10), nullable=False),
        sa.Column("lama_dm_tahun", sa.SmallInteger(), nullable=True),
        sa.Column("gula_darah_mgdl", sa.SmallInteger(), nullable=True),
        sa.Column("jenis_gula_darah", sa.String(length=5), nullable=True),
        sa.Column("keluhan", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("catatan_petugas", sa.String(length=500), nullable=True),
        sa.Column("triase_otomatis", sa.String(length=10), nullable=True),
        sa.Column("alasan_triase", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("screening_id"),
        sa.ForeignKeyConstraint(["patient_id"], ["patients.patient_id"], name="fk_screenings_patient"),
        sa.ForeignKeyConstraint(["created_by"], ["users.user_id"], name="fk_screenings_user"),
        sa.CheckConstraint(
            "status IN ('draft', 'menunggu_dokter', 'selesai')",
            name="ck_screenings_status",
        ),
        sa.CheckConstraint(
            "status_dm IN ('ya', 'tidak', 'tidak_tahu')",
            name="ck_screenings_status_dm",
        ),
        sa.CheckConstraint(
            "jenis_gula_darah IN ('GDS', 'GDP')",
            name="ck_screenings_jenis_gula_darah",
        ),
        sa.CheckConstraint(
            "keluhan <@ ARRAY['kabur_bertahap','turun_mendadak','nyeri_mata',"
            "'mata_merah','kilatan_tirai','floaters','tidak_ada']::TEXT[]",
            name="ck_screenings_keluhan",
        ),
        sa.CheckConstraint(
            "triase_otomatis IN ('rendah', 'sedang', 'darurat')",
            name="ck_screenings_triase_otomatis",
        ),
    )
    op.create_index("idx_screenings_patient", "screenings", ["patient_id"], unique=False)
    op.create_index("idx_screenings_created_by", "screenings", ["created_by"], unique=False)

    op.create_table(
        "fundus_images",
        sa.Column("image_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("screening_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("sisi_mata", sa.CHAR(length=2), nullable=False),
        sa.Column("file_path", sa.String(length=255), nullable=False),
        sa.Column("sha256", sa.CHAR(length=64), nullable=False),
        sa.Column("format", sa.String(length=4), nullable=False),
        sa.Column("lebar_px", sa.Integer(), nullable=False),
        sa.Column("tinggi_px", sa.Integer(), nullable=False),
        sa.Column("uploaded_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("image_id"),
        sa.ForeignKeyConstraint(
            ["screening_id"],
            ["screenings.screening_id"],
            name="fk_fundus_images_screening",
        ),
        sa.UniqueConstraint("screening_id", "sisi_mata", name="uq_fundus_screening_mata"),
        sa.CheckConstraint("sisi_mata IN ('OD', 'OS')", name="ck_fundus_sisi_mata"),
        sa.CheckConstraint("format IN ('JPEG', 'PNG')", name="ck_fundus_format"),
    )

    op.create_table(
        "ai_results",
        sa.Column("result_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("image_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model_version", sa.String(length=30), nullable=False),
        sa.Column("kelas_prediksi", sa.String(length=10), nullable=False),
        sa.Column("confidence", sa.Numeric(precision=4, scale=3), nullable=False),
        sa.Column("probabilitas", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("heatmap_path", sa.String(length=255), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("result_id"),
        sa.UniqueConstraint("image_id"),
        sa.ForeignKeyConstraint(
            ["image_id"],
            ["fundus_images.image_id"],
            name="fk_ai_results_image",
        ),
        sa.CheckConstraint(
            "kelas_prediksi IN ('NORMAL', 'KATARAK', 'DR', 'GLAUKOMA')",
            name="ck_ai_results_kelas",
        ),
        sa.CheckConstraint("confidence BETWEEN 0 AND 1", name="ck_ai_results_confidence"),
    )

    op.create_table(
        "doctor_reviews",
        sa.Column("review_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("screening_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("reviewer_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("keputusan", sa.String(length=10), nullable=False),
        sa.Column("triase_final", sa.String(length=10), nullable=False),
        sa.Column("rekomendasi", sa.String(length=20), nullable=False),
        sa.Column("rs_tujuan", sa.String(length=150), nullable=True),
        sa.Column("catatan_dokter", sa.String(length=1000), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("review_id"),
        sa.UniqueConstraint("screening_id"),
        sa.ForeignKeyConstraint(
            ["screening_id"],
            ["screenings.screening_id"],
            name="fk_doctor_reviews_screening",
        ),
        sa.ForeignKeyConstraint(
            ["reviewer_id"],
            ["users.user_id"],
            name="fk_doctor_reviews_user",
        ),
        sa.CheckConstraint("keputusan IN ('setuju', 'ubah')", name="ck_doctor_reviews_keputusan"),
        sa.CheckConstraint(
            "triase_final IN ('rendah', 'sedang', 'darurat')",
            name="ck_doctor_reviews_triase_final",
        ),
        sa.CheckConstraint(
            "rekomendasi IN ('pantau_rutin', 'rujuk_terjadwal', 'rujuk_segera')",
            name="ck_doctor_reviews_rekomendasi",
        ),
        sa.CheckConstraint(
            "keputusan <> 'ubah' OR (catatan_dokter IS NOT NULL AND LENGTH(TRIM(catatan_dokter)) > 0)",
            name="chk_doctor_reviews_catatan",
        ),
    )
    op.create_index("idx_doctor_reviews_reviewer", "doctor_reviews", ["reviewer_id"], unique=False)

    op.create_table(
        "activity_logs",
        sa.Column("log_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("kode_aksi", sa.String(length=40), nullable=False),
        sa.Column("jenis_target", sa.String(length=30), nullable=True),
        sa.Column("target_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("hasil", sa.String(length=10), nullable=False),
        sa.Column("keterangan", sa.String(length=255), nullable=True),
        sa.Column("ip_address", sa.String(length=45), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("log_id"),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"], name="fk_activity_logs_user"),
        sa.CheckConstraint("hasil IN ('berhasil', 'gagal')", name="ck_activity_logs_hasil"),
    )
    op.create_index("idx_activity_logs_user", "activity_logs", ["user_id"], unique=False)

    op.execute(
        """
        CREATE OR REPLACE FUNCTION prevent_activity_logs_change()
        RETURNS TRIGGER AS $$
        BEGIN
            RAISE EXCEPTION
                'activity_logs bersifat append-only: data tidak boleh diubah atau dihapus';
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute(
        """
        CREATE TRIGGER trg_activity_logs_append_only
        BEFORE UPDATE OR DELETE ON activity_logs
        FOR EACH ROW
        EXECUTE FUNCTION prevent_activity_logs_change();
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_activity_logs_append_only ON activity_logs;")
    op.execute("DROP FUNCTION IF EXISTS prevent_activity_logs_change();")
    op.drop_index("idx_activity_logs_user", table_name="activity_logs")
    op.drop_table("activity_logs")
    op.drop_index("idx_doctor_reviews_reviewer", table_name="doctor_reviews")
    op.drop_table("doctor_reviews")
    op.drop_table("ai_results")
    op.drop_table("fundus_images")
    op.drop_index("idx_screenings_created_by", table_name="screenings")
    op.drop_index("idx_screenings_patient", table_name="screenings")
    op.drop_table("screenings")
    op.drop_table("patients")
    op.drop_index("uq_faskes_profile_single_row", table_name="faskes_profile")
    op.drop_table("faskes_profile")
    op.drop_table("users")
