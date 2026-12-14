---
type: object
cluster: ml-assets
universe: live
status: verified
verified_date: 2026-12-14
verified_commit: 2ce94f3
entity: src/run_tuning_experiments.py
description: Isolated 5-stage resumable hyperparameter tuning system and 53-case pytest verification suite
---

# Tuning Pipeline & QA Suite (`experiments/`, `scripts/`, `tests/`)

Isolated, non-destructive 5-stage ablation runner (`src/run_tuning_experiments.py`) plus the 6-file automated `pytest` regression suite (`53` cases).

## Why this shape

Runs long GPU hyperparameter sweeps locally via `scripts/run_tuning.ps1` with epoch-level `state.json` + `last_checkpoint.pth` auto-resume and CUDA OOM recovery while isolating every artifact inside git-ignored `experiments/tuning_runs/` so production models stay untouched.

## Shape

- **Tuning Factory (`live`)**: `experiments/tuning_config.json` (14 staged experiments across S1–S5), `experiments/BUILD_PROGRESS.md` (Phase 1–5 checklist), `src/run_tuning_experiments.py` (AMP FP16, OOM halve-batch/double-accum, TTA 5-view, Temperature Scaling, McNemar), `scripts/run_tuning.ps1` (Windows PowerShell standalone launcher).
- **Tuning Products (git-ignored except summary CSV/MD)**: `experiments/tuning_runs/state.json`, `experiments/tuning_runs/<exp_id>/best_model.pth`, `outputs/tuning_results.csv`, `outputs/tuning_summary.md`.
- **QA & Robustness Suite (`live`)**:
  - `tests/test_api.py`, `tests/test_image_validation.py`, `tests/test_ood_rejection.py`, `tests/test_standalone_bundle.py`, `tests/test_tuning_runner.py`, `tests/test_white_box.py`.
  - `src/robustness_test.py` -> tracked CSV reports in `outputs/robustness/*.csv`.

Citations: `experiments/tuning_config.json:1-220`, `src/run_tuning_experiments.py:1-90`, `scripts/run_tuning.ps1:1-92`, `tests/test_tuning_runner.py:1-120`

## Connected to

- **owns:** Tuning configs, run state/checkpoints (`experiments/tuning_runs/`), automated test suite (`tests/`).
- **owned-by:** ML experimentation & V&V verification layer.
- **joins:** [preprocessing-config.md](../runtime/preprocessing-config.md), [active-models.md](active-models.md), [staged-tuning.md](../../processes/staged-tuning.md).
- **looks-like-but-is-not:** `src/train.py` (writes directly to `models/`); `src/run_tuning_experiments.py` NEVER writes to `models/`.

## If you change this

- **Hits:** `tests/test_tuning_runner.py` (validates all 14 stage IDs and preprocessing/calibration helpers); `outputs/tuning_results.csv` and `outputs/tuning_summary.md` on full runs.
- **Does not hit:** `models/*`, `app/main.py`, `deploy_railway/*` (strict non-destructive isolation).

## Surfaces

| Surface | Role |
|---|---|
| `scripts/run_tuning.ps1` | executes resumable local tuning and logs to `runner.log` |
| `.\.venv\Scripts\pytest.exe tests/ -v` | mandatory pre-commit verification gate (53 tests) |

## See

- Tuning config & progress: [experiments/tuning_config.json](../../../experiments/tuning_config.json), [experiments/BUILD_PROGRESS.md](../../../experiments/BUILD_PROGRESS.md)
- Runner & wrapper: [src/run_tuning_experiments.py](../../../src/run_tuning_experiments.py), [scripts/run_tuning.ps1](../../../scripts/run_tuning.ps1)
- Tests: [tests/test_api.py](../../../tests/test_api.py), [tests/test_ood_rejection.py](../../../tests/test_ood_rejection.py), [tests/test_standalone_bundle.py](../../../tests/test_standalone_bundle.py)
