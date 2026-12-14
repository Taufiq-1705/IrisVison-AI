---
type: object
cluster: data-and-docs
universe: ghost
status: verified
verified_date: 2026-12-14
verified_commit: 2ce94f3
entity: backend/database/sql/02_schema.sql
description: 8-table PostgreSQL clinical schema (prepared DDL, not yet wired to FastAPI runtime)
---

# Clinical Database Schema (`backend/database/sql/`)

Complete 8-table SQL schema, setup script, and dummy seed data designed for the SRS v2.1 clinical workflow; currently **ghost** (not connected to `app/main.py` or `deploy_railway/`).

## Why this shape

Separates patient/screening records, uploaded fundus image metadata, AI inference outputs, doctor reviews, and append-only audit logs so the clinical web app (`frontend/src/`) and future `backend/app/` can persist screenings cleanly.

## Shape

- `backend/database/sql/01_setup.sql`: initial database/extension setup.
- `backend/database/sql/02_schema.sql`: defines 8 tables — `users`, `faskes_profile`, `patients`, `screenings`, `fundus_images`, `ai_results`, `doctor_reviews`, `activity_logs`.
- `backend/database/sql/03_dummy_data.sql`: sample demo rows aligned with `02_schema.sql`.

Citations: `backend/database/sql/02_schema.sql:6`, `backend/database/sql/02_schema.sql:20`, `backend/database/sql/02_schema.sql:34`, `backend/database/sql/02_schema.sql:45`, `backend/database/sql/02_schema.sql:99`, `backend/database/sql/02_schema.sql:130`, `backend/database/sql/02_schema.sql:165`, `backend/database/sql/02_schema.sql:206`

## Connected to

- **owns:** Canonical relational table names, constraints, and column specs for IrisVision AI clinical persistence.
- **owned-by:** Database, Audit & Configuration stream (`PEMBAGIAN_TUGAS.md` section 3).
- **joins:** [frontend-surfaces.md](../runtime/frontend-surfaces.md), [project-specs.md](project-specs.md).
- **looks-like-but-is-not:** `database/sql/` (old folder path before commit `2ce94f3`); `backend/alembic/` (planned in `PEMBAGIAN_TUGAS.md`, does not exist yet).

## If you change this

- **Hits:** `backend/database/sql/03_dummy_data.sql` (must match column names/constraints), `SRS_IrisVision_AI_v2.1.docx` (data dictionary), and future `backend/app/models.py` + `frontend/src/` payloads (`ai_results`, `fundus_images`, `screenings`).
- **Does not hit:** `app/main.py`, `deploy_railway/app_standalone.py`, `src/*.py`, `models/*`, or any current `pytest` test (`53` cases are stateless).

## Surfaces

| Surface | Role |
|---|---|
| PostgreSQL 16 (manual / future Alembic) | executes `01_setup.sql` -> `02_schema.sql` -> `03_dummy_data.sql` |
| `app/main.py` & `deploy_railway/` | none (stateless inference) |

## See

- Source DDL: [backend/database/sql/01_setup.sql](../../../backend/database/sql/01_setup.sql), [backend/database/sql/02_schema.sql](../../../backend/database/sql/02_schema.sql), [backend/database/sql/03_dummy_data.sql](../../../backend/database/sql/03_dummy_data.sql)
