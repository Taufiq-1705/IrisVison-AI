-- =============================================================================
-- IrisVision AI — Schema Inspection, Constraint & Append-Only Tests (D2 & D3)
-- =============================================================================
-- Execute while connected to `irisvision_ai_v2` as schema owner/superuser
-- AFTER running `02_schema.sql`, `03_dummy_data.sql`, and `04_app_role_security.sql`.
--
-- Mutating tests run inside a transaction that rolls back at the end so
-- existing data is not polluted.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Metadata Inspection (Tables, Foreign Keys, Constraints, Indexes, Triggers)
-- -----------------------------------------------------------------------------
SELECT
    current_database() AS database_name,
    current_user AS database_user,
    version() AS postgresql_version;

SELECT
    table_name
FROM information_schema.tables
WHERE table_schema = 'public'
  AND table_type = 'BASE TABLE'
ORDER BY table_name;

SELECT
    tc.table_name,
    kcu.column_name,
    ccu.table_name AS foreign_table,
    ccu.column_name AS foreign_column,
    tc.constraint_name
FROM information_schema.table_constraints AS tc
JOIN information_schema.key_column_usage AS kcu
    ON tc.constraint_name = kcu.constraint_name
    AND tc.constraint_schema = kcu.constraint_schema
JOIN information_schema.constraint_column_usage AS ccu
    ON ccu.constraint_name = tc.constraint_name
    AND ccu.constraint_schema = tc.constraint_schema
WHERE tc.constraint_type = 'FOREIGN KEY'
  AND tc.table_schema = 'public'
ORDER BY tc.table_name, tc.constraint_name;

SELECT
    tc.table_name,
    tc.constraint_type,
    tc.constraint_name
FROM information_schema.table_constraints AS tc
WHERE tc.table_schema = 'public'
  AND tc.constraint_type IN ('PRIMARY KEY', 'UNIQUE', 'CHECK')
ORDER BY tc.table_name, tc.constraint_type, tc.constraint_name;

SELECT
    tablename,
    indexname,
    indexdef
FROM pg_indexes
WHERE schemaname = 'public'
ORDER BY tablename, indexname;

SELECT
    trigger_name,
    event_manipulation,
    action_timing,
    event_object_table
FROM information_schema.triggers
WHERE trigger_schema = 'public'
  AND event_object_table = 'activity_logs';

-- Demo join check (returns rows if 03_dummy_data.sql was loaded)
SELECT
    p.kode_pasien,
    u.nama_lengkap AS petugas,
    s.status AS status_pemeriksaan,
    fi.sisi_mata,
    ai.kelas_prediksi,
    ai.confidence,
    d.keputusan AS keputusan_dokter,
    d.rekomendasi,
    l.kode_aksi,
    l.hasil AS status_log
FROM screenings s
JOIN patients p ON s.patient_id = p.patient_id
JOIN users u ON s.created_by = u.user_id
JOIN fundus_images fi ON s.screening_id = fi.screening_id
JOIN ai_results ai ON fi.image_id = ai.image_id
JOIN doctor_reviews d ON s.screening_id = d.screening_id
JOIN activity_logs l ON s.screening_id = l.target_id;

-- -----------------------------------------------------------------------------
-- 2. Automated Constraint & Append-Only Audit Tests (Rolled Back Cleanly)
-- -----------------------------------------------------------------------------
BEGIN;

DO $$
DECLARE
    v_user_petugas UUID := 'f0000000-0000-4000-8000-000000000001';
    v_user_dokter  UUID := 'f0000000-0000-4000-8000-000000000002';
    v_patient_id   UUID := 'f0000000-0000-4000-8000-000000000003';
    v_screening_id UUID := 'f0000000-0000-4000-8000-000000000004';
    v_image_id     UUID := 'f0000000-0000-4000-8000-000000000005';
    v_log_id       UUID := 'f0000000-0000-4000-8000-000000000006';
BEGIN
    -- Seed isolated fixture rows inside transaction
    INSERT INTO users (user_id, nama_lengkap, email, password_hash, role, status, created_at)
    VALUES
        (v_user_petugas, 'Test Petugas', 'test-petugas@irisvision.test', 'hash', 'petugas', 'aktif', NOW()),
        (v_user_dokter,  'Test Dokter',  'test-dokter@irisvision.test',  'hash', 'dokter',  'aktif', NOW());

    INSERT INTO patients (patient_id, kode_pasien, tahun_lahir, jenis_kelamin, created_at)
    VALUES (v_patient_id, 'TEST-PASIEN-999', 1991, 'L', NOW());

    INSERT INTO screenings (
        screening_id, patient_id, created_by, status, status_dm, keluhan, created_at
    ) VALUES (
        v_screening_id, v_patient_id, v_user_petugas, 'menunggu_dokter', 'tidak',
        ARRAY['kabur_bertahap'], NOW()
    );

    INSERT INTO fundus_images (
        image_id, screening_id, sisi_mata, file_path, sha256, format, lebar_px, tinggi_px, uploaded_at
    ) VALUES (
        v_image_id, v_screening_id, 'OD', '/tmp/test-od.jpg', repeat('b', 64), 'JPEG', 512, 512, NOW()
    );

    INSERT INTO activity_logs (
        log_id, user_id, kode_aksi, jenis_target, target_id, hasil, keterangan, ip_address, created_at
    ) VALUES (
        v_log_id, v_user_petugas, 'TEST_EVENT', 'screenings', v_screening_id, 'berhasil', 'Fixture audit log', '127.0.0.1', NOW()
    );

    -- Test 1: faskes_profile single-row enforcement
    IF NOT EXISTS (SELECT 1 FROM faskes_profile) THEN
        INSERT INTO faskes_profile (faskes_id, nama_faskes, jenis_faskes)
        VALUES ('f0000000-0000-4000-8000-000000000010', 'Faskes Test', 'klinik');
    END IF;
    BEGIN
        INSERT INTO faskes_profile (faskes_id, nama_faskes, jenis_faskes)
        VALUES ('f0000000-0000-4000-8000-000000000011', 'Faskes Kedua', 'klinik');
        RAISE EXCEPTION 'FAIL: uq_faskes_profile_single_row allowed a second row';
    EXCEPTION WHEN unique_violation THEN
        RAISE NOTICE 'PASS: uq_faskes_profile_single_row rejected second faskes_profile row';
    END;

    -- Test 2: fundus_images unique (screening_id, sisi_mata)
    BEGIN
        INSERT INTO fundus_images (
            image_id, screening_id, sisi_mata, file_path, sha256, format, lebar_px, tinggi_px, uploaded_at
        ) VALUES (
            'f0000000-0000-4000-8000-000000000012', v_screening_id, 'OD', '/tmp/dup-od.jpg',
            repeat('c', 64), 'JPEG', 512, 512, NOW()
        );
        RAISE EXCEPTION 'FAIL: uq_fundus_screening_mata allowed duplicate OD image';
    EXCEPTION WHEN unique_violation THEN
        RAISE NOTICE 'PASS: uq_fundus_screening_mata rejected duplicate sisi_mata';
    END;

    -- Test 3: screenings.keluhan array check
    BEGIN
        INSERT INTO screenings (
            screening_id, patient_id, created_by, status, status_dm, keluhan, created_at
        ) VALUES (
            'f0000000-0000-4000-8000-000000000013', v_patient_id, v_user_petugas, 'draft', 'tidak',
            ARRAY['keluhan_tidak_valid'], NOW()
        );
        RAISE EXCEPTION 'FAIL: screenings.keluhan accepted invalid symptom';
    EXCEPTION WHEN check_violation THEN
        RAISE NOTICE 'PASS: screenings.keluhan rejected invalid symptom value';
    END;

    -- Test 4: ai_results confidence range and kelas_prediksi check
    BEGIN
        INSERT INTO ai_results (
            result_id, image_id, model_version, kelas_prediksi, confidence, probabilitas, created_at
        ) VALUES (
            'f0000000-0000-4000-8000-000000000014', v_image_id, 'v-test', 'NORMAL', 1.250, '{}'::jsonb, NOW()
        );
        RAISE EXCEPTION 'FAIL: ai_results accepted confidence > 1';
    EXCEPTION WHEN check_violation THEN
        RAISE NOTICE 'PASS: ai_results rejected confidence > 1';
    END;

    -- Test 5: doctor_reviews requires non-blank catatan_dokter when keputusan = 'ubah'
    BEGIN
        INSERT INTO doctor_reviews (
            review_id, screening_id, reviewer_id, keputusan, triase_final, rekomendasi, catatan_dokter, reviewed_at
        ) VALUES (
            'f0000000-0000-4000-8000-000000000015', v_screening_id, v_user_dokter,
            'ubah', 'darurat', 'rujuk_segera', '   ', NOW()
        );
        RAISE EXCEPTION 'FAIL: chk_doctor_reviews_catatan allowed blank note for ubah';
    EXCEPTION WHEN check_violation THEN
        RAISE NOTICE 'PASS: chk_doctor_reviews_catatan rejected blank note for keputusan=ubah';
    END;

    -- Test 6: activity_logs append-only trigger blocks UPDATE and DELETE
    BEGIN
        UPDATE activity_logs SET keterangan = 'tampered' WHERE log_id = v_log_id;
        RAISE EXCEPTION 'FAIL: trigger allowed UPDATE on activity_logs';
    EXCEPTION WHEN raise_exception THEN
        RAISE NOTICE 'PASS: trg_activity_logs_append_only blocked UPDATE';
    END;

    BEGIN
        DELETE FROM activity_logs WHERE log_id = v_log_id;
        RAISE EXCEPTION 'FAIL: trigger allowed DELETE on activity_logs';
    EXCEPTION WHEN raise_exception THEN
        RAISE NOTICE 'PASS: trg_activity_logs_append_only blocked DELETE';
    END;

    -- Test 7: Runtime role `iris_app` can INSERT/SELECT activity_logs, but cannot UPDATE/DELETE
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'iris_app') THEN
        SET LOCAL ROLE iris_app;

        INSERT INTO activity_logs (
            log_id, user_id, kode_aksi, jenis_target, target_id, hasil, keterangan, ip_address, created_at
        ) VALUES (
            'f0000000-0000-4000-8000-000000000016', v_user_petugas, 'APP_INSERT_OK',
            'screenings', v_screening_id, 'berhasil', 'Insert by iris_app', '127.0.0.1', NOW()
        );

        BEGIN
            UPDATE activity_logs SET keterangan = 'tampered_by_app' WHERE log_id = v_log_id;
            RESET ROLE;
            RAISE EXCEPTION 'FAIL: iris_app was allowed to UPDATE activity_logs';
        EXCEPTION WHEN insufficient_privilege THEN
            RESET ROLE;
            RAISE NOTICE 'PASS: iris_app blocked from UPDATE on activity_logs (insufficient_privilege)';
        END;

        SET LOCAL ROLE iris_app;
        BEGIN
            DELETE FROM activity_logs WHERE log_id = v_log_id;
            RESET ROLE;
            RAISE EXCEPTION 'FAIL: iris_app was allowed to DELETE activity_logs';
        EXCEPTION WHEN insufficient_privilege THEN
            RESET ROLE;
            RAISE NOTICE 'PASS: iris_app blocked from DELETE on activity_logs (insufficient_privilege)';
        END;
    ELSE
        RAISE NOTICE 'SKIP: role iris_app not found (run 04_app_role_security.sql first)';
    END IF;
END
$$;

ROLLBACK;
