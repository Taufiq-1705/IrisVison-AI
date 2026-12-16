## Ringkasan Perubahan
<!-- Jelaskan perubahan yang dilakukan dan tujuan PR ini (ikuti Conventional Commits pada judul PR) -->

## Jenis Perubahan
- [ ] `feat`: Fitur baru / endpoint / komponen UI
- [ ] `fix`: Perbaikan bug
- [ ] `data` / `db`: Perubahan skema database, migrasi, atau seed
- [ ] `qa` / `test`: Penambahan atau pembaruan pengujian
- [ ] `docs`: Pembaruan dokumentasi
- [ ] `chore` / `refactor`: Konfigurasi, CI, atau perapihan kode

## Checklist Kualitas & Verifikasi
- [ ] Judul PR mengikuti format Conventional Commits: `<type>(<scope>): <ringkasan singkat>` (lihat `CONTRIBUTING.md`).
- [ ] `.\.venv\Scripts\pytest.exe tests/ -v` lulus tanpa error (`0 failed`).
- [ ] Jika menyentuh `map/`, sudah menjalankan `python -I map/_tools/links.py map` (`0 broken`).
- [ ] Jika menyentuh `backend/database/sql/`, skrip verifikasi `05_verify_and_test.sql` lulus di PostgreSQL 16.
- [ ] `git status` bersih: tidak ada `*.pth`, `*.onnx`, `DATASETS/`, `.env`, `backups/`, atau `*.dump` yang ikut ter-commit.
- [ ] **Audit Privasi (`D7`)**: Tidak ada nama pasien asli atau data pribadi sensitif di log (`activity_logs`), nama file, maupun data uji/seed.
