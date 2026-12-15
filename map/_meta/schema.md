# System Map Schema

Defines the closed node types and naming rules for `map/`.

## Closed Node Types

| `type:` | Folder | Template | Required Frontmatter |
|---|---|---|---|
| `object` | `map/objects/<cluster>/` | [../_templates/object.md](../_templates/object.md) | `type`, `cluster`, `universe`, `status`, `verified_date`, `verified_commit`, `entity`, `description` |
| `process` | `map/processes/` | [../_templates/process.md](../_templates/process.md) | `type`, `universe`, `status`, `verified_date`, `verified_commit`, `consumes`, `produces`, `description` |

## Conventions

- **Filenames**: `kebab-case.md` for all cards; `CONTEXT.md` for folder contracts; `_index.md` generated only by `_tools/index.py`.
- **Allowed `universe` values**: `live`, `leftover`, `ghost`, `mixed` (when one card explicitly contrasts live vs leftover/ghost surfaces).
- **Allowed `status` values**: `verified` (must include `verified_date`, `verified_commit`, and `path:line` citations), `stale`, `stub`.
- **Truth rule**: Source code and configs always win over prose; cite exact `path:line` in backticks and use relative Markdown links without line colons so `_tools/links.py` validates every link.
