# IrisVision AI — System Map Catalog

Walkable edit graph for **AI Sentinel (IrisVision AI)**. Source files stay the single source of truth; this map cites them and never replaces them.

## Universes (verified 2026-12-14, `main @ 2ce94f3`)

| Universe | Meaning | Rule |
|---|---|---|
| **live** | Active production, deployment, testing, or current docs | Implement and cite against these |
| **leftover** | Present on disk, superseded by newer path | Touch only if explicitly requested |
| **ghost** | Written/planned asset not yet wired to `app/main.py` | Do not assume runtime integration |

## Name collisions (read before editing)

| Term | Live | Leftover / Ghost |
|---|---|---|
| **Deployment folder** | `deploy_railway/` (active Railway target) | `deploy_hf/` (leftover `.pth` archive) |
| **Main checkpoint** | `models/ai_sentinel_5class_best.pth` (5-class `mobilenet_v2`) | `models/ai_sentinel_best.pth` (leftover 4-class ResNet-50) |
| **Web UI** | `GET /` inside `app/main.py` & `deploy_railway/app_standalone.py` | `frontend/src/` (ghost React app), `frontend/IrisVision_AI_Prototype2.1.html` (leftover mock) |
| **SRS document** | `SRS_IrisVision_AI_v2.1.docx` (root) | `SRSIrisVisionAI.docx` (deleted in commit `2ce94f3`) |
| **Database SQL path** | `backend/database/sql/` (actual path, ghost runtime) | `database/sql/` (old pre-`2ce94f3` path) |

## Where to go

| Shelf | Purpose | Entry |
|---|---|---|
| How to walk & module boundaries | Navigation rules and full repo layer split | [CONTEXT.md](CONTEXT.md) |
| Change-impact index | **"What breaks if I edit X?"** (start here before edits) | [effects/CONTEXT.md](effects/CONTEXT.md) |
| Object cards (nouns) | Runtime, ML checkpoints/QA, database & specs | [objects/CONTEXT.md](objects/CONTEXT.md) |
| Process cards (verbs) | Inference, Railway bundling/deploy, 5-stage tuning | [processes/_index.md](processes/_index.md) |
| Schema & templates | Closed node types and blank starters | [_meta/schema.md](_meta/schema.md) |
