---
type: object
cluster: ml-assets
universe: live
status: verified
verified_date: 2026-12-14
verified_commit: 2ce94f3
entity: models/model_config.json
description: Active 2-layer production models (Gatekeeper + 5-class MobileNetV2 & ResNet-50 archive)
---

# Active Production Models (`gatekeeper_best.pth` & `*_5class`)

Current 100%-fundus 2-layer Defense-in-Depth checkpoints trained on `DATASETS/dataset2_balanced(Updated)` (including `non_fundus` OOD class).

## Why this shape

Separates binary front-door filtering (Layer 1 Gatekeeper, 2 classes) from 5-class medical classification (Layer 2) so non-fundus inputs are rejected before medical softmax normalization, keeping `0.00%` OOD FAR on unseen tests.

## Shape

- **Layer 1 Gatekeeper (`live`)**: `models/gatekeeper_best.pth` (~10 MB, git-ignored) + `models/gatekeeper_config.json` (tracked). Backbone `mobilenet_v2`, 2 classes (`non_eye`, `valid_eye`), `eye_threshold = 0.65`, epoch 10 (`val_accuracy = 1.0`).
- **Layer 2 Active Main Model (`live`)**: `models/ai_sentinel_5class_best.pth` (~10 MB, git-ignored) + `models/model_config.json` (tracked). Backbone `mobilenet_v2`, 5 classes (`cataract`, `diabetic_retinopathy`, `glaucoma`, `non_fundus`, `normal`), epoch 13 (`val_f1_macro = 0.9427`, `val_acc = 0.9307`).
- **Current 5-Class Per-Backbone Archives (`live` reference)**:
  - `models/mobilenetv2_5class/ai_sentinel_mobilenetv2_5class.pth` + `model_config.json` (identical to active production).
  - `models/resnet50_5class/ai_sentinel_resnet50_5class.pth` (~92 MB) + `model_config.json` (epoch 14, `val_f1_macro = 0.9528`, benchmarked in `outputs/model_comparison_report.md`).
- **Bundled Copy (`live`)**: `models/ai_sentinel_bundle.pth` (mirrors `deploy_railway/ai_sentinel_bundle.pth`).

Citations: `models/model_config.json:1-60`, `models/gatekeeper_config.json:1-30`, `models/resnet50_5class/model_config.json:1-60`, `outputs/model_comparison_report.md:1-48`

## Connected to

- **owns:** Production model metadata JSONs and runtime weights.
- **owned-by:** `src/train.py` & `src/train_gatekeeper.py` (writers); `app/main.py` & `src/bundle_models.py` (readers).
- **joins:** [inference-api.md](../runtime/inference-api.md), [railway-bundle.md](../runtime/railway-bundle.md), [bundle-and-deploy.md](../../processes/bundle-and-deploy.md).
- **looks-like-but-is-not:** [legacy-models.md](legacy-models.md) (4-class historical folders without `non_fundus`); `experiments/tuning_runs/*/best_model.pth` (isolated tuning candidates, never auto-promoted).

## If you change this

- **Hits:** `app/main.py` (reloads on startup), `src/bundle_models.py` (MUST re-run to refresh `deploy_railway/ai_sentinel_bundle.pth`), `tests/test_api.py` (asserts `backbone == "mobilenet_v2"`), `tests/test_ood_rejection.py`, `tests/test_standalone_bundle.py`, `README.md`, `backend/back.md`.
- **Does not hit:** `models/gatekeeper_best.pth` (unchanged if only Layer 2 changes), `backend/database/sql/`, `experiments/tuning_config.json`.

## Surfaces

| Surface | Role |
|---|---|
| `app/main.py` | reads `gatekeeper_best.pth`, `ai_sentinel_5class_best.pth`, and JSON configs |
| `src/bundle_models.py` | packs Gatekeeper + Layer 2 into `ai_sentinel_bundle.pth` |
| `src/evaluate.py`, `src/compare_models.py` | evaluates metrics & McNemar comparison |

## See

- Source configs: [models/model_config.json](../../../models/model_config.json), [models/gatekeeper_config.json](../../../models/gatekeeper_config.json)
- 5-class archives: [models/mobilenetv2_5class/model_config.json](../../../models/mobilenetv2_5class/model_config.json), [models/resnet50_5class/model_config.json](../../../models/resnet50_5class/model_config.json)
- Comparison report: [outputs/model_comparison_report.md](../../../outputs/model_comparison_report.md)
