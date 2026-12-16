# Panduan Git Flow, Branch Protection & Tag Rilis (`D6`)

Dokumen ini melengkapi [CONTRIBUTING.md](../CONTRIBUTING.md) dan [.agents/rules/git-workflow.md](../.agents/rules/git-workflow.md) untuk penerapan alur kerja tim di GitHub (`D6`).

---

## 1. Struktur Branch

| Branch | Fungsi | Aturan |
|---|---|---|
| `main` | Rilis stabil / siap demo & produksi | Terproteksi; hanya menerima merge via Pull Request; wajib lulus `pytest tests/ -v` |
| `develop` | Integrasi antar peran (FE, BE, DB, ML, DevOps) | Terproteksi; tempat penggabungan branch fitur sebelum rilis ke `main` |
| `feat/<nama-fitur>` | Pengembangan fitur baru (mis. `feat/db-alembic`, `feat/be-screenings`) | Dibuat dari `develop` (atau `main` jika belum ada `develop`), digabung via PR |
| `fix/<nama-bug>` | Perbaikan bug terisolasi | Dibuat dari `develop` atau `main` |

---

## 2. Pengaturan Branch Protection di GitHub (Settings → Branches)

Aktifkan rule untuk branch **`main`** (dan **`develop`**):
1. **Require a pull request before merging**: centang (minimal 1 approval reviewer).
2. **Require status checks to pass before merging**: aktifkan setelah workflow CI GitHub Actions tersedia.
3. **Do not allow bypassing the above settings** / **Allow force pushes**: pastikan force-push ke `main` **nonaktif**.

---

## 3. Alur Kerja Harian Anggota Tim

```powershell
# 1. Pastikan repo lokal sinkron
git fetch origin
git checkout develop
git pull --rebase origin develop

# 2. Buat branch fitur baru
git checkout -b feat/db-backup-sop

# 3. Verifikasi sebelum commit
.\.venv\Scripts\pytest.exe tests/ -v
git status

# 4. Commit mengikuti Conventional Commits (lihat CONTRIBUTING.md)
git add backend/database/ docs/ scripts/ .github/ CHANGELOG.md .gitignore
git commit -m "docs(git): add DB backup SOP, PR template, and changelog"

# 5. Push dan buat Pull Request (otomatis memakai .github/PULL_REQUEST_TEMPLATE.md)
git push -u origin feat/db-backup-sop
```

---

## 4. Pembuatan Tag Rilis (`v0.1.0`, `v1.0.0`)

Setelah PR rilis masuk ke `main` dan `CHANGELOG.md` sudah diperbarui:

```powershell
git checkout main
git pull --rebase origin main
git tag -a v0.1.0 -m "Release v0.1.0: AI Sentinel 2-layer OOD API, DB schema, & QA baseline"
git push origin v0.1.0
```
