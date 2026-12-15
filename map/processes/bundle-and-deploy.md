---
type: process
universe: live
status: verified
verified_date: 2026-12-14
verified_commit: 2ce94f3
consumes: [../objects/ml-assets/active-models.md, ../objects/runtime/preprocessing-config.md]
produces: [../objects/runtime/railway-bundle.md]
description: Pack active Gatekeeper + 5-class weights into ai_sentinel_bundle.pth and deploy to Railway
---

# bundle-and-deploy

Combines the active Layer 1 Gatekeeper and Layer 2 5-class model into one verified 20 MB `.pth` bundle and deploys `deploy_railway/` to Railway.

## Input → Movement → Output

Reads `models/gatekeeper_best.pth`, `models/gatekeeper_config.json`, `models/ai_sentinel_5class_best.pth`, and `models/model_config.json`. Packs weights and thresholds into `deploy_railway/ai_sentinel_bundle.pth`, verifies `torch.allclose(..., atol=1e-6)` parity, tests `app_standalone.py` against `app/main.py`, and uploads `deploy_railway/` to Railway. Produces a live Railway HTTPS service passing `GET /health`.

## Why this shape

Git hygiene forbids committing `*.pth` files to the main repo, and Railway builds need CPU-only PyTorch without training dependencies. Bundling into `deploy_railway/ai_sentinel_bundle.pth` and deploying with `--path-as-root --no-gitignore` (or `BUNDLE_URL` via GitHub Release) keeps deploys under ~20 MB context without polluting Git.

## Steps

1. Run `.\.venv\Scripts\python.exe src\bundle_models.py --output deploy_railway\ai_sentinel_bundle.pth` to pack & numerically verify both models (`src/bundle_models.py:39-145`).
2. Run `.\.venv\Scripts\pytest.exe tests/test_standalone_bundle.py -v` to confirm zero forbidden imports and prediction parity with `app/main.py` (`tests/test_standalone_bundle.py:29-95`).
3. Deploy from `deploy_railway/` via Railway CLI: `railway up . --path-as-root --no-gitignore` (or connect GitHub with Root Directory `/deploy_railway` + `BUNDLE_URL` env var) (`deploy_railway/README.md:17-50`, `deploy_railway/Dockerfile:1-30`).
4. Confirm Railway health check passes on `GET /health` (`deploy_railway/railway.toml:6-8`).

## If you change this

- **Hits:** `deploy_railway/app_standalone.py`, `deploy_railway/Dockerfile`, `deploy_railway/railway.toml`, `deploy_railway/requirements.txt`, `tests/test_standalone_bundle.py`.
- **Does not hit:** `models/model_config.json`, `app/main.py`, `deploy_hf/` (leftover), `backend/database/sql/`.

## Surfaces

| Surface | Role |
|---|---|
| `src/bundle_models.py` | generates & verifies bundle |
| `deploy_railway/` | Docker build context for Railway |
| `tests/test_standalone_bundle.py` | parity & isolation check |

## See

- Objects: [railway-bundle.md](../objects/runtime/railway-bundle.md), [active-models.md](../objects/ml-assets/active-models.md)
- Source: [src/bundle_models.py](../../src/bundle_models.py), [deploy_railway/README.md](../../deploy_railway/README.md)
