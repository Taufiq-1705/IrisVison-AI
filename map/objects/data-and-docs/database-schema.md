---
type: object
cluster: data-and-docs
universe: mixed
status: verified
verified_date: 2026-12-16
verified_commit: 963065b
entity: backend/database/sql/02_schema.sql
description: 8-table PostgreSQL clinical schema + SQLAlchemy ORM, Alembic (`D1`), and optional `app/main.py` wiring
---

# Clinical Database Schema (`backend/database/sql/` & `backend/app/`)

Complete 8-table PostgreSQL 16 SQL schema, least-privilege role security, verification tests, SQLAlchemy ORM (`backend/app/models.py`), Alembic initial migration (`backend/alembic/`), demo seeder (`backend/app/seed.py`), and optional runtime wiring in `app/main.py` (enabled via `DATABASE_URL`; stateless fallback when unset).

## Why this shape

Separates patient/screening records, uploaded fundus image metadata, AI inference outputs, doctor reviews, and append-only audit logs so the clinical web app (`frontend/src/`) and future `backend/app/` can persist screenings cleanly.

## Shape

- `backend/database/sql/01_setup.sql`: initial database/extension setup.
- `backend/database/sql/02_schema.sql`: defines 8 tables — `users`, `faskes_profile`, `patients`, `screenings`, `fundus_images`, `ai_results`, `doctor_reviews`, `activity_logs` — plus `trg_activity_logs_append_only` and indexes.
- `backend/database/sql/03_dummy_data.sql`: sample demo rows aligned with `02_schema.sql`.
- `backend/database/sql/04_app_role_security.sql`: least-privilege `iris_app` runtime role (`SELECT`, `INSERT` only on `activity_logs`).
- `backend/database/sql/05_verify_and_test.sql`: metadata inspection and transactional constraint/append-only negative tests.
- `backend/database/README.md`: PostgreSQL 16 setup, verification, `pg_dump`/`pg_restore` backup guide, and backend sync notes.

Citations: `backend/database/sql/02_schema.sql:8`, `backend/database/sql/02_schema.sql:21`, `backend/database/sql/02_schema.sql:36`, `backend/database/sql/02_schema.sql:45`, `backend/database/sql/02_schema.sql:85`, `backend/database/sql/02_schema.sql:106`, `backend/database/sql/02_schema.sql:131`, `backend/database/sql/02_schema.sql:170`

## Connected to

- **owns:** Canonical relational table names, constraints, and column specs for IrisVision AI clinical persistence.
- **owned-by:** Database, Audit & Configuration stream (`PEMBAGIAN_TUGAS.md` section 3).
- **joins:** [frontend-surfaces.md](../runtime/frontend-surfaces.md), [project-specs.md](project-specs.md).
- **looks-like-but-is-not:** `database/sql/` (old folder path before commit `2ce94f3`); `backend/alembic/` (planned in `PEMBAGIAN_TUGAS.md`, does not exist yet).

## If you change this

- **Hits:** `backend/database/sql/03_dummy_data.sql` (must match column names/constraints), `backend/app/models.py`, `backend/alembic/versions/0001_initial_clinical_schema.py`, `backend/app/seed.py`, `SRS_IrisVision_AI_v2.1.docx` (data dictionary), and future `frontend/src/` clinical endpoints.
- **Does not hit:** `deploy_railway/app_standalone.py`, `src/*.py`, `models/*`, or stateless AI inference tests when `DATABASE_URL` is unset.

## Surfaces

| Surface | Role |
|---|---|
| PostgreSQL 16 (`01_setup.sql` -> `04_app_role_security.sql` or `alembic -c backend/alembic.ini upgrade head`) | creates 8 tables, `iris_app` role, and append-only `activity_logs` trigger |
| `app/main.py` (`GET /health`, `GET /api/db/health`, `POST /api/v1/predict`) | optional `DATABASE_URL` connection + anonymized `activity_logs` audit; stateless fallback when unset |
| `deploy_railway/app_standalone.py` | none (stateless inference) |

## See

- Source DDL & verification: [backend/database/sql/01_setup.sql](../../../backend/database/sql/01_setup.sql), [backend/database/sql/02_schema.sql](../../../backend/database/sql/02_schema.sql), [backend/database/sql/03_dummy_data.sql](../../../backend/database/sql/03_dummy_data.sql), [backend/database/sql/04_app_role_security.sql](../../../backend/database/sql/04_app_role_security.sql), [backend/database/sql/05_verify_and_test.sql](../../../backend/database/sql/05_verify_and_test.sql), [backend/database/README.md](../../../backend/database/README.md)
