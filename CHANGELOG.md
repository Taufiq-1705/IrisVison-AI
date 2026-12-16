# Changelog — IrisVision AI (AI Sentinel)

Seluruh perubahan penting pada proyek ini dicatat di berkas ini mengacu pada standar [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) dan [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Lapisan koneksi PostgreSQL (`DATABASE_URL`), 8 model ORM SQLAlchemy ([backend/app/models.py](backend/app/models.py)), layanan audit *append-only* anti-PII ([backend/app/services/audit.py](backend/app/services/audit.py)), seeder demo ([backend/app/seed.py](backend/app/seed.py)), serta migrasi awal Alembic ([backend/alembic/](backend/alembic/versions/0001_initial_clinical_schema.py)) untuk tugas `D1`, `D4`, dan `D7`.
- Integrasi opsional database ke [app/main.py](app/main.py) (`GET /health`, `GET /api/db/health`, dan audit anonim di `POST /api/v1/predict`) beserta [.env.example](.env.example) dan [tests/test_database_layer.py](tests/test_database_layer.py).
- Skrip keamanan role database least-privilege `iris_app` ([backend/database/sql/04_app_role_security.sql](backend/database/sql/04_app_role_security.sql)) untuk menjamin `activity_logs` hanya bisa `SELECT` dan `INSERT`.
- Skrip inspeksi & pengujian constraint/audit transaksi otomatis ([backend/database/sql/05_verify_and_test.sql](backend/database/sql/05_verify_and_test.sql)).
- Panduan setup PostgreSQL 16 dan sinkronisasi skema ([backend/database/README.md](backend/database/README.md)).
- Utilitas backup & restore PostgreSQL ([scripts/db_backup.ps1](scripts/db_backup.ps1), [scripts/db_restore.ps1](scripts/db_restore.ps1)) serta SOP retensi data ([docs/db_backup_retention.md](docs/db_backup_retention.md)).
- Template Pull Request ([.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md)) dan panduan setup Git Flow ([docs/git_flow_setup.md](docs/git_flow_setup.md)).

### Changed
- Memisahkan query `SELECT` inspeksi dari [backend/database/sql/02_schema.sql](backend/database/sql/02_schema.sql) dan [backend/database/sql/03_dummy_data.sql](backend/database/sql/03_dummy_data.sql) ke `05_verify_and_test.sql` agar file DDL dan seed bersih.
- Menambahkan `backups/`, `*.dump`, dan `*.sql.gz` ke [.gitignore](.gitignore).

## [0.1.0] - 2026-12-14

### Added
- API FastAPI dengan 2-Layer Defense-in-Depth OOD Rejection (`Layer 1 Gatekeeper` + `Layer 2 5-Class MobileNetV2`), Grad-CAM Base64, dan dashboard interaktif (`app/main.py`).
- Bundle deployment mandiri untuk Railway (`deploy_railway/app_standalone.py`, `Dockerfile`, `railway.toml`).
- Pipeline 5-stage hyperparameter tuning resumable (`experiments/tuning_config.json`, `scripts/run_tuning.ps1`, `src/run_tuning_experiments.py`).
- Suite pengujian otomatis `pytest` di `tests/` (`53` kasus uji API, OOD, validasi gambar, bundle parity, dan tuning).
- Skema awal PostgreSQL 8 tabel klinis (`backend/database/sql/01_setup.sql`, `02_schema.sql`, `03_dummy_data.sql`), SRS v2.1, `PEMBAGIAN_TUGAS.md`, dan system map (`map/`).
