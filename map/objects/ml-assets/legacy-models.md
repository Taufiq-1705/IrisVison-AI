---
type: object
cluster: ml-assets
universe: leftover
status: verified
verified_date: 2026-12-14
verified_commit: 2ce94f3
entity: models/baseline_old_dataset/model_config.json
description: Historical 4-class model archives without OOD non_fundus class (not active in production)
---

# Legacy 4-Class Model Archives (`models/*_old*`, `*_new*`, `*_dataset2_updated*`, `ai_sentinel_best.pth`)

Superseded 4-class checkpoints kept on disk for historical benchmarking and robustness comparisons only; **not** loaded while `models/ai_sentinel_5class_best.pth` exists.

## Why this shape

Preserves earlier experiment generations (`baseline_old_dataset` before cataract fundus replacement, `Retinal Fundus Images` 4-class runs, and `dataset2_balanced(Updated)` 4-class runs) without risking production API overwrites.

## Shape

- `models/baseline_old_dataset/`: 4-class `mobilenet_v2` trained on old pre-update dataset (where `cataract` used external photos).
- `models/mobilenetv2_new_dataset/` & `models/resnet50_new_dataset/`: 4-class models trained only on `DATASETS/Retinal Fundus Images` (`val_acc = 99.40%` / `97.90%`).
- `models/ai_sentinel_best.pth`: MD5 duplicate of `resnet50_new_dataset` (fallback path in `app/main.py` only if `ai_sentinel_5class_best.pth` is missing).
- `models/mobilenetv2_dataset2_updated/` & `models/resnet50_dataset2_updated/`: 4-class models on `dataset2_balanced(Updated)` prior to adding `non_fundus`.
- Matching historical plots/histories live in git-ignored `outputs/baseline_old_dataset/`, `outputs/*_new_dataset/`, `outputs/*_dataset2_updated/`.

Citations: `models/baseline_old_dataset/model_config.json:1-55`, `models/mobilenetv2_new_dataset/model_config.json:1-55`, `models/resnet50_dataset2_updated/model_config.json:1-55`, `app/main.py:101`

## Connected to

- **owns:** Historical 4-class configs and weights.
- **owned-by:** Archived training phases (Phases 1–3 prior to OOD Defense-in-Depth).
- **joins:** [active-models.md](active-models.md) (superseded by).
- **looks-like-but-is-not:** `models/ai_sentinel_5class_best.pth` (active 5-class production model).

## If you change this

- **Hits:** Only `src/robustness_test.py` if explicitly pointed at a legacy checkpoint path.
- **Does not hit:** `app/main.py` (loads `ai_sentinel_5class_best.pth`), `deploy_railway/`, `src/bundle_models.py`, `tests/`.

## Surfaces

| Surface | Role |
|---|---|
| `app/main.py` | fallback only if `ai_sentinel_5class_best.pth` is deleted |
| `src/robustness_test.py` | optional historical benchmark input |

## See

- Configs: [models/baseline_old_dataset/model_config.json](../../../models/baseline_old_dataset/model_config.json), [models/mobilenetv2_new_dataset/model_config.json](../../../models/mobilenetv2_new_dataset/model_config.json), [models/resnet50_dataset2_updated/model_config.json](../../../models/resnet50_dataset2_updated/model_config.json)
