---
type: process
universe: live
status: verified
verified_date: 2026-12-14
verified_commit: 2ce94f3
consumes: [../objects/ml-assets/tuning-and-qa.md, ../objects/runtime/preprocessing-config.md]
produces: [../objects/ml-assets/tuning-and-qa.md]
description: Execute resumable 5-stage GPU hyperparameter tuning locally without touching production models
---

# staged-tuning

Runs the 5-stage resumable hyperparameter tuning sweep locally on RTX 3050 6GB via PowerShell and outputs a non-destructive winner benchmark report.

## Input → Movement → Output

Reads `experiments/tuning_config.json` and leak-free 5-class splits from `DATASETS/dataset2_balanced(Updated)` (`seed=42`). Trains Stages 1–3 on `mobilenet_v2` (propagating winners by `val_macro_f1`), evaluates Stage 4 TTA + Temperature Scaling, and benchmarks `resnet50` in Stage 5 with epoch-level checkpointing (`state.json` + `last_checkpoint.pth`) and OOM auto-scaling. Emits isolated checkpoints under `experiments/tuning_runs/`, `outputs/tuning_results.csv`, and `outputs/tuning_summary.md`.

## Why this shape

Long GPU sweeps risk interruptions or VRAM OOM on 6 GB laptops and must never corrupt active production checkpoints (`models/*`). Isolating every run under `experiments/tuning_runs/` with atomic `state.json` updates guarantees safe resume and manual promotion review.

## Steps

1. Launch locally from root: `powershell -ExecutionPolicy Bypass -File .\scripts\run_tuning.ps1` (or `--stage 1` / `--dry-run`) (`scripts/run_tuning.ps1:18-88`).
2. Runner skips `COMPLETED` experiments and resumes any interrupted `RUNNING` experiment from `last_checkpoint.pth` (`epoch + 1`) (`src/run_tuning_experiments.py:555-645`, `src/run_tuning_experiments.py:920-975`).
3. On `torch.cuda.OutOfMemoryError`, runner clears CUDA cache, halves `batch_size` (min `4`), doubles `grad_accum_steps`, and retries up to `2` times (`src/run_tuning_experiments.py:720-738`).
4. Review `outputs/tuning_results.csv` and `outputs/tuning_summary.md` (Exact McNemar + ECE + OOD @ 90%); manually decide whether to promote a winner — never auto-overwrite `models/`.

## If you change this

- **Hits:** `experiments/tuning_config.json`, `src/run_tuning_experiments.py`, `scripts/run_tuning.ps1`, `tests/test_tuning_runner.py`.
- **Does not hit:** `models/*`, `app/main.py`, `deploy_railway/*`.

## Surfaces

| Surface | Role |
|---|---|
| `scripts/run_tuning.ps1` | standalone terminal wrapper + `runner.log` |
| `src/run_tuning_experiments.py` | 5-stage AMP FP16 engine |
| `tests/test_tuning_runner.py` | unit/schema verification |

## See

- Objects: [tuning-and-qa.md](../objects/ml-assets/tuning-and-qa.md)
- Source: [src/run_tuning_experiments.py](../../src/run_tuning_experiments.py), [scripts/run_tuning.ps1](../../scripts/run_tuning.ps1)
