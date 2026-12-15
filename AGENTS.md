# IrisVision AI (AI Sentinel)

5-class retinal fundus diagnostic API (`cataract`, `diabetic_retinopathy`, `glaucoma`, `non_fundus`, `normal`) with 2-Layer OOD rejection, Grad-CAM, and standalone Railway bundle.

## Where things live

| Path | Role | Universe |
|---|---|---|
| [map/AGENTS.md](map/AGENTS.md) | System map catalog, name collisions, and impact index | live |
| `app/` & `src/` | Modular FastAPI API (`app/main.py`) and ML/QA Python modules | live |
| `deploy_railway/` | Active single-file standalone Railway deployment + `.pth` bundle | live |
| `models/` | Production configs (`model_config.json`, `gatekeeper_config.json`) + checkpoints | mixed |
| `tests/` | Automated `pytest` suite (`53` cases covering API, OOD, validation, bundle, tuning) | live |
| `experiments/` & `scripts/` | Resumable 5-stage hyperparameter tuning config & local PowerShell runner | live |
| `backend/` & `frontend/` | Specs (`backend/back.md`), SQL DDL (`backend/database/sql/`), React app (`frontend/src/`) | mixed |
| `deploy_hf/` | Superseded Hugging Face bundle archive (not active deploy path) | leftover |
| [SRS_IrisVision_AI_v2.1.docx](SRS_IrisVision_AI_v2.1.docx) | Active SRS v2.1; team task split in [PEMBAGIAN_TUGAS.md](PEMBAGIAN_TUGAS.md) | live |

## Route by task

| If you need to... | Go to | Stop / Check |
|---|---|---|
| Understand repo architecture or live vs archive status | [map/AGENTS.md](map/AGENTS.md) | <= 2 hops to target card |
| Check what a code/config/DB edit will break | [map/effects/CONTEXT.md](map/effects/CONTEXT.md) | Open all listed cards first |
| Inspect inference, validation, or OOD rules | [map/processes/predict-fundus.md](map/processes/predict-fundus.md) | Run `pytest tests/ -v` |
| Rebuild bundle or deploy to Railway | [map/processes/bundle-and-deploy.md](map/processes/bundle-and-deploy.md) | Parity test passes |
| Run 5-stage hyperparameter tuning locally | [map/processes/staged-tuning.md](map/processes/staged-tuning.md) | Never touch `models/` |
| Commit or push changes to GitHub | [CONTRIBUTING.md](CONTRIBUTING.md) & [.agents/rules/git-workflow.md](.agents/rules/git-workflow.md) | `pytest` green + clean `.gitignore` |

## Guardrails

- **Domain lock**: 100% retinal fundus input (`JPEG`/`PNG`, `>= 224x224`, `CONFIDENCE_THRESHOLD = 0.90`).
- **Production safety**: Never overwrite `models/*` or `app/main.py` during experiments; never commit `*.pth`, `DATASETS/`, `.venv/`, or `.agents/skills/`.
- **Verification**: Run `.\.venv\Scripts\pytest.exe tests/ -v` after any code change and `python -I map/_tools/links.py map` after editing `map/`.
