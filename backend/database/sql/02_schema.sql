-- =============================================================================
-- IrisVision AI — Clinical Database Schema (PostgreSQL 16)
-- =============================================================================
-- Execute while connected to database `irisvision_ai_v2` (after `01_setup.sql`).
-- Pure DDL: 8 tables, constraints, indexes, and append-only audit trigger.
-- =============================================================================

CREATE TABLE users (
    user_id UUID PRIMARY KEY,
    nama_lengkap VARCHAR(100) NOT NULL,
    email VARCHAR(254) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(10) NOT NULL
        CHECK (role IN ('admin', 'petugas', 'dokter')),
    status VARCHAR(10) NOT NULL
        CHECK (status IN ('aktif', 'nonaktif')),
    no_str VARCHAR(30),
    created_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE faskes_profile (
    faskes_id UUID PRIMARY KEY,
    nama_faskes VARCHAR(150) NOT NULL,
    jenis_faskes VARCHAR(15) NOT NULL
        CHECK (jenis_faskes IN ('rumah_sakit', 'klinik', 'puskesmas')),
    alamat VARCHAR(255),
    rs_rujukan TEXT,
    ambang_confidence NUMERIC(3,2) NOT NULL DEFAULT 0.50
        CHECK (ambang_confidence BETWEEN 0 AND 1),
    zona_waktu VARCHAR(30) NOT NULL DEFAULT 'Asia/Jakarta'
);

CREATE UNIQUE INDEX uq_faskes_profile_single_row
ON faskes_profile ((TRUE));

CREATE TABLE patients (
    patient_id UUID PRIMARY KEY,
    kode_pasien VARCHAR(30) NOT NULL UNIQUE,
    tahun_lahir SMALLINT NOT NULL,
    jenis_kelamin CHAR(1) NOT NULL
        CHECK (jenis_kelamin IN ('L', 'P')),
    created_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE screenings (
    screening_id UUID PRIMARY KEY,
    patient_id UUID NOT NULL,
    created_by UUID NOT NULL,
    status VARCHAR(20) NOT NULL
        CHECK (status IN ('draft', 'menunggu_dokter', 'selesai')),
    status_dm VARCHAR(10) NOT NULL
        CHECK (status_dm IN ('ya', 'tidak', 'tidak_tahu')),
    lama_dm_tahun SMALLINT,
    gula_darah_mgdl SMALLINT,
    jenis_gula_darah VARCHAR(5)
        CHECK (jenis_gula_darah IN ('GDS', 'GDP')),
    keluhan TEXT[] NOT NULL
        CHECK (
            keluhan <@ ARRAY[
                'kabur_bertahap',
                'turun_mendadak',
                'nyeri_mata',
                'mata_merah',
                'kilatan_tirai',
                'floaters',
                'tidak_ada'
            ]::TEXT[]
        ),
    catatan_petugas VARCHAR(500),
    triase_otomatis VARCHAR(10)
        CHECK (triase_otomatis IN ('rendah', 'sedang', 'darurat')),
    alasan_triase TEXT,
    created_at TIMESTAMPTZ NOT NULL,
    completed_at TIMESTAMPTZ,

    CONSTRAINT fk_screenings_patient
        FOREIGN KEY (patient_id)
        REFERENCES patients(patient_id),

    CONSTRAINT fk_screenings_user
        FOREIGN KEY (created_by)
        REFERENCES users(user_id)
);

CREATE TABLE fundus_images (
    image_id UUID PRIMARY KEY,
    screening_id UUID NOT NULL,
    sisi_mata CHAR(2) NOT NULL
        CHECK (sisi_mata IN ('OD', 'OS')),
    file_path VARCHAR(255) NOT NULL,
    sha256 CHAR(64) NOT NULL,
    format VARCHAR(4) NOT NULL
        CHECK (format IN ('JPEG', 'PNG')),
    lebar_px INTEGER NOT NULL,
    tinggi_px INTEGER NOT NULL,
    uploaded_at TIMESTAMPTZ NOT NULL,

    CONSTRAINT fk_fundus_images_screening
        FOREIGN KEY (screening_id)
        REFERENCES screenings(screening_id),

    CONSTRAINT uq_fundus_screening_mata
        UNIQUE (screening_id, sisi_mata)
);

CREATE TABLE ai_results (
    result_id UUID PRIMARY KEY,
    image_id UUID NOT NULL UNIQUE,
    model_version VARCHAR(30) NOT NULL,
    kelas_prediksi VARCHAR(10) NOT NULL
        CHECK (
            kelas_prediksi IN (
                'NORMAL',
                'KATARAK',
                'DR',
                'GLAUKOMA'
            )
        ),
    confidence NUMERIC(4,3) NOT NULL
        CHECK (confidence BETWEEN 0 AND 1),
    probabilitas JSONB NOT NULL,
    heatmap_path VARCHAR(255),
    latency_ms INTEGER,
    created_at TIMESTAMPTZ NOT NULL,

    CONSTRAINT fk_ai_results_image
        FOREIGN KEY (image_id)
        REFERENCES fundus_images(image_id)
);

CREATE TABLE doctor_reviews (
    review_id UUID PRIMARY KEY,
    screening_id UUID NOT NULL UNIQUE,
    reviewer_id UUID NOT NULL,
    keputusan VARCHAR(10) NOT NULL
        CHECK (keputusan IN ('setuju', 'ubah')),
    triase_final VARCHAR(10) NOT NULL
        CHECK (triase_final IN ('rendah', 'sedang', 'darurat')),
    rekomendasi VARCHAR(20) NOT NULL
        CHECK (
            rekomendasi IN (
                'pantau_rutin',
                'rujuk_terjadwal',
                'rujuk_segera'
            )
        ),
    rs_tujuan VARCHAR(150),
    catatan_dokter VARCHAR(1000),
    reviewed_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ,

    CONSTRAINT fk_doctor_reviews_screening
        FOREIGN KEY (screening_id)
        REFERENCES screenings(screening_id),

    CONSTRAINT fk_doctor_reviews_user
        FOREIGN KEY (reviewer_id)
        REFERENCES users(user_id),

    CONSTRAINT chk_doctor_reviews_catatan
        CHECK (
            keputusan <> 'ubah'
            OR (
                catatan_dokter IS NOT NULL
                AND LENGTH(TRIM(catatan_dokter)) > 0
            )
        )
);

CREATE TABLE activity_logs (
    log_id UUID PRIMARY KEY,
    user_id UUID,
    kode_aksi VARCHAR(40) NOT NULL,
    jenis_target VARCHAR(30),
    target_id UUID,
    hasil VARCHAR(10) NOT NULL
        CHECK (hasil IN ('berhasil', 'gagal')),
    keterangan VARCHAR(255),
    ip_address VARCHAR(45),
    created_at TIMESTAMPTZ NOT NULL,

    CONSTRAINT fk_activity_logs_user
        FOREIGN KEY (user_id)
        REFERENCES users(user_id)
);

CREATE OR REPLACE FUNCTION prevent_activity_logs_change()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION
        'activity_logs bersifat append-only: data tidak boleh diubah atau dihapus';
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_activity_logs_append_only
BEFORE UPDATE OR DELETE ON activity_logs
FOR EACH ROW
EXECUTE FUNCTION prevent_activity_logs_change();

CREATE INDEX idx_screenings_patient
ON screenings (patient_id);

CREATE INDEX idx_screenings_created_by
ON screenings (created_by);

CREATE INDEX idx_doctor_reviews_reviewer
ON doctor_reviews (reviewer_id);

CREATE INDEX idx_activity_logs_user
ON activity_logs (user_id);
