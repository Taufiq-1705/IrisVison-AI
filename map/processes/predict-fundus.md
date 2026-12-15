---
type: process
universe: live
status: verified
verified_date: 2026-12-14
verified_commit: 2ce94f3
consumes: [../objects/runtime/preprocessing-config.md, ../objects/ml-assets/active-models.md]
produces: [../objects/runtime/inference-api.md]
description: End-to-end POST /api/v1/predict pipeline with validation, 2-layer OOD defense, 90% threshold, and Grad-CAM
---

# predict-fundus

Validates an uploaded retinal fundus image, runs 2-layer OOD screening and 5-class inference, applies the 90% confidence threshold, and returns JSON with a Grad-CAM overlay.

## Input → Movement → Output

Receives a multipart `JPEG`/`PNG` image upload (`>= 224x224` px) at `POST /api/v1/predict`. Validates bytes and EXIF, preprocesses uniformly (`ROI + 224x224 + LAB CLAHE`), gates through Layer 1 (`gatekeeper_best.pth`) and Layer 2 (`ai_sentinel_5class_best.pth`), renormalizes the 4 medical classes, and builds a Grad-CAM heatmap. Emits HTTP `200` (`PredictionResponse`), HTTP `422` (`rejected_ood`), or HTTP `400` (technical rejection).

## Why this shape

Separating magic-byte/EXIF security checks, Layer 1 Gatekeeper, and Layer 2 `non_fundus` prevents out-of-domain photos (faces, documents, external camera eyes, solid frames) from forcing a spurious medical softmax diagnosis.

## Steps

1. Validate non-empty bytes, extension/magic-byte parity (`JPEG`/`PNG`), JPEG EOI integrity, resolution `>= 224x224`, and strip EXIF metadata (`app/main.py:205-233`, `src/image_validator.py:97-228`). Failure -> HTTP `400`.
2. Compute Laplacian variance blur metric (`BLUR_LAPLACIAN_THRESHOLD = 100.0`) (`app/main.py:236-252`).
3. Run uniform preprocessing (`safe_crop_fundus_roi` -> `224x224` -> `apply_clahe_lab`) and ImageNet normalization (`app/main.py:349-352`, `src/preprocess.py:132-162`).
4. Run Layer 1 Gatekeeper (`P(valid_eye) < 0.65` -> HTTP `422 rejected_ood`, `rejected_by = "layer1_gatekeeper"`) (`app/main.py:356-379`).
5. Run Layer 2 5-class model (`argmax == non_fundus` or `P(non_fundus) > 0.40` -> HTTP `422 rejected_ood`, `rejected_by = "layer2_5class_non_fundus"`) (`app/main.py:382-416`).
6. Renormalize the 4 medical classes (`cataract`, `diabetic_retinopathy`, `glaucoma`, `normal`), flag `confident` vs `uncertain` at `CONFIDENCE_THRESHOLD = 0.90`, compute Grad-CAM using raw 5-class index `model_classes.index(predicted_class)`, and return JSON (`app/main.py:419-469`).

## If you change this

- **Hits:** `deploy_railway/app_standalone.py` (must stay 100% identical in steps 1–6), `tests/test_api.py`, `tests/test_image_validation.py`, `tests/test_ood_rejection.py`, `tests/test_standalone_bundle.py`, `backend/back.md`.
- **Does not hit:** `backend/database/sql/`, `src/train.py`, `experiments/tuning_config.json`.

## Surfaces

| Surface | Role |
|---|---|
| `app/main.py` | modular local/GPU server |
| `deploy_railway/app_standalone.py` | standalone Railway mirror |
| `tests/test_api.py`, `tests/test_ood_rejection.py` | automated verification |

## See

- Objects: [inference-api.md](../objects/runtime/inference-api.md), [preprocessing-config.md](../objects/runtime/preprocessing-config.md), [active-models.md](../objects/ml-assets/active-models.md)
- Source: [app/main.py](../../app/main.py)
