---
type: object
cluster: runtime
universe: live
status: verified
verified_date: 2026-12-14
verified_commit: 2ce94f3
entity: src/config.py
description: Single source of truth for thresholds, class maps, ROI+CLAHE preprocessing, and FundusImage validation
---

# Preprocessing, Validation & Config (`src/config.py`, `src/preprocess.py`, `src/image_validator.py`)

Shared domain rules, class index mappings (`4`/`5`/Gatekeeper), `FundusImage` security validator, and uniform 100%-fundus ROI crop + LAB CLAHE preprocessing.

## Why this shape

Keeping `safe_crop_fundus_roi()` uniform (ignoring `class_name`, thresholding `border_brightness <= 25.0`) guarantees zero train-vs-inference skew now that all 4 ocular classes (including `cataract`) are 100% retinal fundus imagery.

## Shape

- Class & threshold constants in `src/config.py`: `CLASSES` (4 medical), `CLASSES_5` (`cataract=0, diabetic_retinopathy=1, glaucoma=2, non_fundus=3, normal=4`), `CONFIDENCE_THRESHOLD = 0.90`, `GATEKEEPER_EYE_THRESHOLD = 0.65`, `L2_NON_FUNDUS_THRESHOLD = 0.40`, `MIN_IMAGE_DIMENSION = 224`, `ALLOWED_API_FORMATS = {"JPEG", "PNG"}`, `BLUR_LAPLACIAN_THRESHOLD = 100.0`.
- `FundusImage` in `src/image_validator.py`: magic-byte format detection, truncated JPEG EOI check, resolution `>= 224x224`, EXIF stripping (`stripExif()`), RGBA/Grayscale -> 3-channel BGR normalization.
- `preprocess_image()` in `src/preprocess.py`: `safe_crop_fundus_roi()` -> resize `224x224` -> `apply_clahe_lab(clipLimit=2.0, tileGridSize=(8,8))`.

Citations: `src/config.py:58-146`, `src/preprocess.py:54-140`, `src/image_validator.py:39-244`

## Connected to

- **owns:** All API/OOD thresholds, ImageNet normalization stats, `FundusImage`, `safe_crop_fundus_roi()`, `apply_clahe_lab()`.
- **owned-by:** `src/` core library.
- **joins:** [inference-api.md](inference-api.md), [railway-bundle.md](railway-bundle.md), [active-models.md](../ml-assets/active-models.md), [tuning-and-qa.md](../ml-assets/tuning-and-qa.md).
- **looks-like-but-is-not:** Inline copies inside `deploy_railway/app_standalone.py` (intentionally duplicated to drop `src/`/`pandas`/`matplotlib` imports on Railway — must be synced manually!).

## If you change this

- **Hits:**
  - Changing **CLAHE / ROI crop / `IMAGE_SIZE`**: hits `app/main.py`, `deploy_railway/app_standalone.py`, `src/dataset.py`, `src/train.py`, `src/evaluate.py`, `src/robustness_test.py`, `tests/test_white_box.py`, AND requires retraining active `.pth` checkpoints to preserve train/inference parity.
  - Changing **thresholds (`0.90` / `0.65` / `0.40` / `224`)**: hits `app/main.py`, `deploy_railway/app_standalone.py`, `src/bundle_models.py` (embeds thresholds in bundle), `src/evaluate.py`, `tests/test_api.py`, `tests/test_image_validation.py`, `tests/test_ood_rejection.py`, `tests/test_standalone_bundle.py`, `backend/back.md`, `README.md`.
- **Does not hit:** `backend/database/sql/` (schema stores floats independently), `frontend/src/` (ghost React app).

## Surfaces

| Surface | Role |
|---|---|
| `app/main.py` & `src/*.py` | imports directly |
| `deploy_railway/app_standalone.py` | mirrors constants & functions inline (manual sync required) |
| `tests/test_white_box.py`, `tests/test_image_validation.py` | unit-tests every branch |

## See

- Source: [src/config.py](../../../src/config.py)
- Source: [src/preprocess.py](../../../src/preprocess.py)
- Source: [src/image_validator.py](../../../src/image_validator.py)
