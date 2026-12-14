# System Map — How to Walk & Module Boundaries

Read [AGENTS.md](AGENTS.md) first for universes and name collisions, then open only the cluster or impact row relevant to your task (keep context under ~8,000 tokens).

## Module Division Across the Repository

| Layer | Paths | Universe | Map Card |
|---|---|---|---|
| **Backend Inference API** | `app/main.py`, `backend/back.md` | live | [inference-api.md](objects/runtime/inference-api.md) |
| **Core ML & Preprocessing Modules** | `src/config.py`, `src/preprocess.py`, `src/image_validator.py`, `src/model.py`, `src/dataset.py`, `src/evaluate.py` | live | [preprocessing-config.md](objects/runtime/preprocessing-config.md) |
| **Active Standalone Deployment** | `deploy_railway/` + `src/bundle_models.py` | live (`deploy_hf/` = leftover) | [railway-bundle.md](objects/runtime/railway-bundle.md) |
| **Frontend Surfaces** | `GET /` (`app/main.py`), `frontend/src/` (React), `frontend/IrisVision_AI_Prototype2.1.html` | live / ghost / leftover | [frontend-surfaces.md](objects/runtime/frontend-surfaces.md) |
| **Model Checkpoints & Configs** | `models/gatekeeper_best.pth`, `models/ai_sentinel_5class_best.pth`, `models/*_5class/` vs legacy 4-class folders | live / leftover | [active-models.md](objects/ml-assets/active-models.md), [legacy-models.md](objects/ml-assets/legacy-models.md) |
| **Tuning & Automated Tests** | `src/run_tuning_experiments.py`, `experiments/`, `scripts/run_tuning.ps1`, `tests/*.py` | live | [tuning-and-qa.md](objects/ml-assets/tuning-and-qa.md) |
| **Database DDL** | `backend/database/sql/01_setup.sql`, `02_schema.sql`, `03_dummy_data.sql` | ghost | [database-schema.md](objects/data-and-docs/database-schema.md) |
| **Project Specs & Governance** | `SRS_IrisVision_AI_v2.1.docx`, `PEMBAGIAN_TUGAS.md`, `README.md`, `CONTRIBUTING.md` | live | [project-specs.md](objects/data-and-docs/project-specs.md) |

## Check & Maintenance Rules

- Never hand-edit any `_index.md`; regenerate via `python -I map/_tools/index.py map/objects/runtime map/objects/ml-assets map/objects/data-and-docs map/processes`.
- Verify all links via `python -I map/_tools/links.py map` (and from root via `python -I map/_tools/links.py . --skip .venv --skip DATASETS --skip outputs --skip frontend --skip experiments`).
- Update `verified_commit` and citations when a mapped source file changes.
