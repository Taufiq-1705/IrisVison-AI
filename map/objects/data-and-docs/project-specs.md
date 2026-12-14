---
type: object
cluster: data-and-docs
universe: live
status: verified
verified_date: 2026-12-14
verified_commit: 2ce94f3
entity: PEMBAGIAN_TUGAS.md
description: SRS v2.1, team role division, README, and Git governance rules
---

# Project Specs & Governance (`SRS_IrisVision_AI_v2.1.docx`, `PEMBAGIAN_TUGAS.md`, `CONTRIBUTING.md`)

Authoritative requirements, 5-role team task allocation, repository overview, and Git commit/hygiene policy.

## Why this shape

Anchors cross-role expectations (Frontend, Backend/AI, Database/Audit, ML/V&V, DevOps) and enforces strict Git hygiene so datasets, `.pth` weights, and local skills never bloat the repository.

## Shape

- `SRS_IrisVision_AI_v2.1.docx`: current SRS v2.1 document (replaced deleted `SRSIrisVisionAI.docx` in commit `2ce94f3`).
- `PEMBAGIAN_TUGAS.md`: Sprint S1–S4 task split and DoD across 5 team roles; note that some target paths (`backend/app/`, `backend/alembic/`, `.github/workflows/ci.yml`) are planned/ghost targets not yet created.
- `README.md`: active technical guide for AI Sentinel 2-layer OOD MobileNetV2 API & training commands.
- `CONTRIBUTING.md` & `.agents/rules/git-workflow.md`: Conventional Commits, `.gitignore` rules, pre-commit `pytest` gate, no force-push on `main`.

Citations: `PEMBAGIAN_TUGAS.md:1-94`, `CONTRIBUTING.md:1-120`, `.agents/rules/git-workflow.md:1-25`

## Connected to

- **owns:** Functional/non-functional requirements, DoD gates, Git workflow rules.
- **owned-by:** Whole IrisVision AI team.
- **joins:** [inference-api.md](../runtime/inference-api.md), [database-schema.md](database-schema.md), [frontend-surfaces.md](../runtime/frontend-surfaces.md).
- **looks-like-but-is-not:** `SRSIrisVisionAI.docx` (old v1 filename removed in `2ce94f3`).

## If you change this

- **Hits:** Team sprint deliverables (`PEMBAGIAN_TUGAS.md`), API/validation behavior if SRS thresholds/formats change (`src/config.py`, `src/image_validator.py`), Git commit automation (`.agents/rules/git-workflow.md`, `.gitignore`).
- **Does not hit:** Runtime execution of `app/main.py` or `deploy_railway/app_standalone.py`.

## Surfaces

| Surface | Role |
|---|---|
| Team members (5 roles) | reads requirements, sprint DoD, and Git rules |
| AI coding agents | reads `.agents/rules/git-workflow.md` before every commit/push |

## See

- Specs: [SRS_IrisVision_AI_v2.1.docx](../../../SRS_IrisVision_AI_v2.1.docx), [PEMBAGIAN_TUGAS.md](../../../PEMBAGIAN_TUGAS.md)
- Repo docs & rules: [README.md](../../../README.md), [CONTRIBUTING.md](../../../CONTRIBUTING.md), [.agents/rules/git-workflow.md](../../../.agents/rules/git-workflow.md)
