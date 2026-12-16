---
type: object
cluster: runtime
universe: live
status: verified
verified_date: 2026-12-14
verified_commit: 2ce94f3
entity: app/main.py
description: Modular FastAPI v2.0.0 inference API and built-in dashboard (active production backend)
---

# Inference API (`app/main.py`)

Modular FastAPI v2.0.0 server exposing `GET /health`, `POST /api/v1/predict`, and server-rendered dashboard `GET /`; specified in `backend/back.md`.

## Why this shape

Separates HTTP/CORS/Pydantic contracts from ML primitives in `src/` so training, evaluation, QA robustness, and API serving share one preprocessing and model codebase without code drift.

## Shape

- Startup `lifespan()` loads Layer 1 Gatekeeper (`models/gatekeeper_best.pth`) and Layer 2 5-class model (`models/ai_sentinel_5class_best.pth`, fallback `models/ai_sentinel_best.pth`), `GradCAM` hook, and initializes optional PostgreSQL engine (`backend/app/db.py`) if `DATABASE_URL` is set.
- Endpoints: `GET /health`, `GET /api/db/health`, `POST /api/v1/predict` (returns `200`, `400`, `422 rejected_ood`, or `503` + best-effort anonymized audit log), `GET /` (Tailwind HTML dashboard).
- Index guard: resolves `target_raw_idx = model_classes.index(predicted_class)` before `GradCAM` so `normal` (index `4` in 5-class) never renders `non_fundus` (index `3`).

Citations: `app/main.py:76-140`, `app/main.py:300-350`, `app/main.py:353-506`, `backend/back.md:1-60`

## Connected to

- **owns:** `HealthResponse`, `BlurAssessment`, `PredictionResponse`, built-in HTML dashboard (`GET /`).
- **owned-by:** Repository root runtime (`uvicorn app.main:app`).
- **joins:** [preprocessing-config.md](preprocessing-config.md), [active-models.md](../ml-assets/active-models.md), [tuning-and-qa.md](../ml-assets/tuning-and-qa.md).
- **looks-like-but-is-not:** [railway-bundle.md](railway-bundle.md) (`deploy_railway/app_standalone.py` duplicates inference logic inline with zero `src/` imports); planned `backend/app/` in `PEMBAGIAN_TUGAS.md` (ghost, does not exist yet).

## If you change this

- **Hits:** `deploy_railway/app_standalone.py` (must mirror any contract/threshold/OOD response change), `tests/test_api.py`, `tests/test_image_validation.py`, `tests/test_ood_rejection.py`, `tests/test_standalone_bundle.py`, `backend/back.md`.
- **Does not hit:** `backend/database/sql/` (not wired to `app/main.py`), `frontend/src/` (calls separate `/api/screenings` ghost endpoints), `src/train.py`.

## Surfaces

| Surface | Role |
|---|---|
| `uvicorn app.main:app` | serves HTTP API + `GET /` dashboard |
| `tests/test_api.py`, `tests/test_ood_rejection.py`, `tests/test_image_validation.py` | invokes via FastAPI `TestClient` |
| `tests/test_standalone_bundle.py` | compares predictions against `deploy_railway/app_standalone.py` |

## See

- Source: [app/main.py](../../../app/main.py)
- As-built spec: [backend/back.md](../../../backend/back.md)
