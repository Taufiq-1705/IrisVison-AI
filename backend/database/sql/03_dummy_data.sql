
INSERT INTO users (
    user_id,
    nama_lengkap,
    email,
    password_hash,
    role,
    status,
    no_str,
    created_at
)
VALUES
(
    '11111111-1111-4111-8111-111111111111',
    'Admin Demo',
    'admin@irisvision.test',
    'dummy_hash_admin',
    'admin',
    'aktif',
    NULL,
    NOW()
),
(
    '22222222-2222-4222-8222-222222222222',
    'Petugas Demo',
    'petugas@irisvision.test',
    'dummy_hash_petugas',
    'petugas',
    'aktif',
    NULL,
    NOW()
),
(
    '33333333-3333-4333-8333-333333333333',
    'Dokter Demo',
    'dokter@irisvision.test',
    'dummy_hash_dokter',
    'dokter',
    'aktif',
    NULL,
    NOW()
);




SELECT
    user_id,
    nama_lengkap,
    email,
    role,
    status
FROM users
ORDER BY role;




INSERT INTO faskes_profile (
    faskes_id,
    nama_faskes,
    jenis_faskes,
    alamat,
    rs_rujukan
)
VALUES (
    '44444444-4444-4444-8444-444444444444',
    'Klinik Mata Demo',
    'klinik',
    'Ungaran, Kabupaten Semarang',
    'RS Mata Demo Semarang'
);



INSERT INTO patients (
    patient_id,
    kode_pasien,
    tahun_lahir,
    jenis_kelamin,
    created_at
)
VALUES
(
    '55555555-5555-4555-8555-555555555555',
    'PASIEN-001',
    1990,
    'L',
    NOW()
),
(
    '66666666-6666-4666-8666-666666666666',
    'PASIEN-002',
    1985,
    'P',
    NOW()
);



SELECT *
FROM patients;



INSERT INTO screenings (
    screening_id,
    patient_id,
    created_by,
    status,
    status_dm,
    lama_dm_tahun,
    gula_darah_mgdl,
    jenis_gula_darah,
    keluhan,
    catatan_petugas,
    triase_otomatis,
    alasan_triase,
    created_at,
    completed_at
)
VALUES (
    '77777777-7777-4777-8777-777777777777',
    '55555555-5555-4555-8555-555555555555',
    '22222222-2222-4222-8222-222222222222',
    'draft',
    'tidak',
    NULL,
    NULL,
    NULL,
    ARRAY['kabur_bertahap'],
    'Pemeriksaan awal untuk pengujian',
    NULL,
    NULL,
    NOW(),
    NULL
);




SELECT *
FROM screenings;




INSERT INTO fundus_images (
    image_id,
    screening_id,
    sisi_mata,
    file_path,
    sha256,
    format,
    lebar_px,
    tinggi_px,
    uploaded_at
)
VALUES (
    '88888888-8888-4888-8888-888888888888',
    '77777777-7777-4777-8777-777777777777',
    'OD',
    '/uploads/demo/pasien-001-od.jpg',
    repeat('a', 64),
    'JPEG',
    1920,
    1080,
    NOW()
);



SELECT *
FROM fundus_images;



INSERT INTO ai_results (
    result_id,
    image_id,
    model_version,
    kelas_prediksi,
    confidence,
    probabilitas,
    heatmap_path,
    latency_ms,
    created_at
)
VALUES (
    '99999999-9999-4999-8999-999999999999',
    '88888888-8888-4888-8888-888888888888',
    'IrisVision-v1',
    'NORMAL',
    0.950,
    '{
        "NORMAL": 0.950,
        "KATARAK": 0.020,
        "DR": 0.020,
        "GLAUKOMA": 0.010
    }'::jsonb,
    '/uploads/heatmaps/demo-001.jpg',
    120,
    NOW()
);



SELECT *
FROM ai_results;




INSERT INTO doctor_reviews (
    review_id,
    screening_id,
    reviewer_id,
    keputusan,
    triase_final,
    rekomendasi,
    rs_tujuan,
    catatan_dokter,
    reviewed_at,
    updated_at
)
VALUES (
    'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
    '77777777-7777-4777-8777-777777777777',
    '33333333-3333-4333-8333-333333333333',
    'setuju',
    'rendah',
    'pantau_rutin',
    NULL,
    'Hasil prediksi AI disetujui untuk pengujian.',
    NOW(),
    NULL
);




SELECT *
FROM doctor_reviews;



INSERT INTO activity_logs (
    log_id,
    user_id,
    kode_aksi,
    jenis_target,
    target_id,
    hasil,
    keterangan,
    ip_address,
    created_at
)
VALUES (
    'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    '33333333-3333-4333-8333-333333333333',
    'REVIEW_APPROVED',
    'screenings',
    '77777777-7777-4777-8777-777777777777',
    'berhasil',
    'Dokter menyetujui hasil pemeriksaan demo',
    '127.0.0.1',
    NOW()
);



SELECT *
FROM activity_logs;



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
JOIN patients p
    ON s.patient_id = p.patient_id
JOIN users u
    ON s.created_by = u.user_id
JOIN fundus_images fi
    ON s.screening_id = fi.screening_id
JOIN ai_results ai
    ON fi.image_id = ai.image_id
JOIN doctor_reviews d
    ON s.screening_id = d.screening_id
JOIN activity_logs l
    ON s.screening_id = l.target_id;



SELECT
    result_id,
    LENGTH(result_id::TEXT) AS panjang_uuid,
    image_id,
    kelas_prediksi
FROM ai_results;




SELECT
    current_database() AS nama_database,
    inet_server_addr() AS alamat_server,
    inet_server_port() AS port_server,
    version() AS versi_postgresql;




SELECT datname
FROM pg_database
ORDER BY datname;

