# Clinical Database (PostgreSQL 16) — Setup & Verification Guide

Direktori ini berisi skema relasional, seed demo, konfigurasi role aplikasi *append-only*, dan skrip verifikasi untuk **IrisVision AI**.

> **Status integrasi runtime:** Modul koneksi database (`backend/app/db.py`), model ORM 8 tabel (`backend/app/models.py`), migrasi Alembic (`backend/alembic/`), seeder (`backend/app/seed.py`), dan audit logger (`backend/app/services/audit.py`) sudah terhubung ke `app/main.py` secara *graceful* (aktif saat `DATABASE_URL` diset; otomatis berjalan dalam mode *stateless* jika `DATABASE_URL` kosong).

---

## Cara Menyambungkan Backend (`app/main.py`) ke PostgreSQL

1. Pastikan dependency terpasang di environment Python:
   ```powershell
   pip install -r requirements.txt
   ```
2. Salin `.env.example` menjadi `.env` (jangan pernah commit `.env`) atau set variabel lingkungan:
   ```powershell
   $env:ALEMBIC_DATABASE_URL = "postgresql+psycopg://postgres:PASSWORD_POSTGRES@localhost:5432/irisvision_ai_v2"
   $env:DATABASE_URL = "postgresql+psycopg://iris_app:CHANGE_ME_LOCAL_DEV_PASSWORD@localhost:5432/irisvision_ai_v2"
   ```
3. Jalankan migrasi Alembic (`D1`) atau skrip SQL (`01` → `04`):
   ```powershell
   alembic -c backend/alembic.ini upgrade head
   ```
4. Isi data demo fiktif via Python seeder (`D4`):
   ```powershell
   python -m backend.app.seed --demo
   ```
5. Jalankan FastAPI dan cek koneksi DB:
   ```powershell
   uvicorn app.main:app --reload
   ```
   Lalu buka `GET /health` (`database_configured: true`, `database_connected: true`) dan `GET /api/db/health` (harus mengembalikan `status: "connected"` dan `schema_ready: true`).

---

## Urutan Eksekusi SQL (`backend/database/sql/`)

Jalankan secara berurutan di PostgreSQL 16:

| Urutan | File | Koneksi DB | Fungsi |
|---|---|---|---|
| 1 | [01_setup.sql](sql/01_setup.sql) | `postgres` (default) | Membuat database `irisvision_ai_v2` |
| 2 | [02_schema.sql](sql/02_schema.sql) | `irisvision_ai_v2` | Membuat 8 tabel, constraint, indeks, dan trigger `trg_activity_logs_append_only` |
| 3 | [03_dummy_data.sql](sql/03_dummy_data.sql) | `irisvision_ai_v2` | Mengisi data uji fiktif (opsional untuk demo/pengujian) |
| 4 | [04_app_role_security.sql](sql/04_app_role_security.sql) | `irisvision_ai_v2` | Membuat role runtime `iris_app` dengan hak `SELECT, INSERT` saja pada `activity_logs` |
| 5 | [05_verify_and_test.sql](sql/05_verify_and_test.sql) | `irisvision_ai_v2` | Menginspeksi metadata serta menguji constraint & proteksi *append-only* (otomatis `ROLLBACK`) |

### Contoh Perintah via `psql`

```powershell
# 1. Buat database
psql -U postgres -v ON_ERROR_STOP=1 -f backend/database/sql/01_setup.sql

# 2. Buat tabel, constraint, indeks, dan trigger
psql -U postgres -d irisvision_ai_v2 -v ON_ERROR_STOP=1 -f backend/database/sql/02_schema.sql

# 3. Isi data dummy fiktif (opsional)
psql -U postgres -d irisvision_ai_v2 -v ON_ERROR_STOP=1 -f backend/database/sql/03_dummy_data.sql

# 4. Buat role aplikasi least-privilege (D3)
psql -U postgres -d irisvision_ai_v2 -v ON_ERROR_STOP=1 -f backend/database/sql/04_app_role_security.sql

# 5. Jalankan verifikasi & uji penolakan constraint/audit (D2 & D3)
psql -U postgres -d irisvision_ai_v2 -v ON_ERROR_STOP=1 -f backend/database/sql/05_verify_and_test.sql
```

> **Catatan keamanan:** Ganti password default `CHANGE_ME_LOCAL_DEV_PASSWORD` pada role `iris_app` setelah eksekusi di lingkungan non-lokal (`ALTER ROLE iris_app WITH PASSWORD '...';`).

---

## Backup & Restore Dasar (`D5`)

```powershell
# Backup terkompresi (.dump)
pg_dump -U postgres -d irisvision_ai_v2 -F c -f irisvision_ai_v2_backup.dump

# Restore ke database kosong
createdb -U postgres irisvision_ai_v2_restore
pg_restore -U postgres -d irisvision_ai_v2_restore --no-owner irisvision_ai_v2_backup.dump
```

---

## Catatan Sinkronisasi dengan Tim Backend (`D1`)

Sebelum menyambungkan database ini ke backend FastAPI / SQLAlchemy + Alembic:

1. **`ambang_confidence`**: `faskes_profile.ambang_confidence` di `02_schema.sql` saat ini memakai `DEFAULT 0.50`, sedangkan threshold produksi API AI di `app/main.py` & `src/config.py` adalah `0.90`.
2. **Format kelas & metrik `ai_results`**: `02_schema.sql` membatasi `kelas_prediksi` ke `'NORMAL' | 'KATARAK' | 'DR' | 'GLAUKOMA'`, sedangkan `POST /api/v1/predict` mengembalikan lowercase (`normal`, `cataract`, `diabetic_retinopathy`, `glaucoma`) beserta `gatekeeper_eye_score`, `non_fundus_score`, dan `blur_assessment`. Sepakati apakah backend melakukan mapping saat menyimpan atau kolom tambahan diperlukan.
3. **Alembic (`D1`)**: Setelah model ORM (`models.py`) dibuat oleh tim Backend, generate migrasi awal Alembic dan pastikan hasilnya identik dengan `02_schema.sql`.
