---
type: object
cluster: runtime
universe: mixed
status: verified
verified_date: 2026-12-14
verified_commit: 2ce94f3
entity: frontend/src/App.jsx
description: Three distinct UI surfaces — live built-in dashboard, ghost React clinical app, and leftover HTML prototype
---

# Frontend Surfaces (`GET /` live, `frontend/src/` ghost, `Prototype2.1.html` leftover)

Separates the active server-rendered diagnostic dashboard from the in-progress React clinical web app and the static HTML visual mockup.

## Why this shape

AI/ML inference (`GET /`) shipped first as a single-page dashboard for fast demos, while the multi-role clinical application (Login, Patient Queue, Screening workflow per SRS v2.1) is being built separately in Vite + React.

## Shape

- **Live**: Built-in Tailwind + Fetch API dashboard rendered by `GET /` inside `app/main.py` and `deploy_railway/app_standalone.py`; calls `POST /api/v1/predict` directly.
- **Ghost (`frontend/src/`)**: Vite + React 18 SPA (`App.jsx`, `auth.jsx`, `api.js`, `components/Layout.jsx`, `pages/Login.jsx`, `Queue.jsx`, `Todo.jsx`). `frontend/src/api.js` expects JWT bearer auth (`iris_token`) and clinical endpoints (`/api/screenings`, `/api/patients`, etc.) that do **not** yet exist in `app/main.py`.
- **Leftover (`frontend/IrisVision_AI_Prototype2.1.html`)**: Static single-file HTML mockup used only as visual markup reference for migrating screens into `frontend/src/`.

Citations: `app/main.py:475-733`, `frontend/package.json:1-9`, `frontend/src/api.js:1-41`, `PEMBAGIAN_TUGAS.md:18-30`

## Connected to

- **owns:** Client UI components, Vite build config (`frontend/vite.config.js`), static assets (`frontend/public/assets/`).
- **owned-by:** Frontend & UI/UX stream (`PEMBAGIAN_TUGAS.md` section 1).
- **joins:** [inference-api.md](inference-api.md), [database-schema.md](../data-and-docs/database-schema.md), [project-specs.md](../data-and-docs/project-specs.md).
- **looks-like-but-is-not:** `frontend/front.md` (earlier spec replaced/removed during `ae02628`/`2ce94f3`; live UI lives inside `app/main.py`).

## If you change this

- **Hits:**
  - Editing `GET /` HTML/JS in `app/main.py`: must mirror in `deploy_railway/app_standalone.py` if Railway UI should match; checked by `tests/test_api.py` (`"AI Sentinel" in ui_resp.text`).
  - Editing `frontend/src/api.js`: requires matching backend clinical endpoints once `backend/app/` is implemented.
- **Does not hit:** `src/` ML models, `models/*`, `tests/test_white_box.py`, `tests/test_ood_rejection.py`.

## Surfaces

| Surface | Role |
|---|---|
| `GET /` (`app/main.py`, `deploy_railway/app_standalone.py`) | live interactive demo dashboard |
| `frontend/src/` (`npm run dev` in `frontend/`) | ghost React SPA awaiting clinical backend endpoints |
| `frontend/IrisVision_AI_Prototype2.1.html` | leftover design reference |

## See

- Live UI source: [app/main.py](../../../app/main.py)
- Ghost React API client: [frontend/src/api.js](../../../frontend/src/api.js), [frontend/package.json](../../../frontend/package.json)
- Leftover mockup: [frontend/IrisVision_AI_Prototype2.1.html](../../../frontend/IrisVision_AI_Prototype2.1.html)
