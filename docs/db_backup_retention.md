# Prosedur Backup, Restore & Retensi Data — IrisVision AI (`D5`)

Dokumen ini menjadi SOP resmi untuk pencadangan database PostgreSQL 16 (`irisvision_ai_v2`), uji pemulihan (*restore*), serta kebijakan retensi data klinis dan sesi aplikasi.

---

## 1. Strategi & Jadwal Backup Database (`pg_dump`)

| Jenis Backup | Frekuensi | Format | Retensi | Lokasi |
|---|---|---|---|---|
| **Backup Harian** | Setiap hari pukul `02:00 WIB` | Custom terkompresi (`-F c`, `.dump`) | **14 hari** (otomatis dibersihkan) | `backups/` (lokal/server, **diabaikan Git**) |
| **Snapshot Sebelum Rilis / Migrasi** | Setiap sebelum `alembic upgrade` atau rilis tag | `.dump` | **90 hari** / arsip terenkripsi | Penyimpanan cadangan terpisah |

### Menjalankan Backup Secara Manual (Windows PowerShell)

```powershell
# Backup standar (menyimpan ke backups/irisvision_ai_v2_YYYYMMDD_HHmmss.dump)
.\scripts\db_backup.ps1

# Backup + langsung uji restore ke database sementara
.\scripts\db_backup.ps1 -VerifyRestore
```

> **Auth tanpa prompt password:** Untuk eksekusi terjadwal, simpan kredensial secara aman di `%APPDATA%\postgresql\pgpass.conf` (Windows) atau `~/.pgpass` (Linux, `chmod 600`) alih-alih menulis password di skrip atau Git.

### Menjadwalkan Backup Otomatis di Windows Task Scheduler

1. Buka **Task Scheduler** → **Create Task**.
2. **Triggers**: Daily pukul `02:00`.
3. **Actions**:
   - Program/script: `powershell.exe`
   - Arguments:
     ```text
     -NoProfile -ExecutionPolicy Bypass -File "D:\Kuliah\IrisVision AI\IrisVison-AI\scripts\db_backup.ps1" -RetentionDays 14
     ```
4. Pada Linux/Docker server, gunakan `cron`:
   ```cron
   0 2 * * * pg_dump -U postgres -d irisvision_ai_v2 -F c -f /var/backups/irisvision/irisvision_$(date +\%Y\%m\%d_\%H\%M\%S).dump
   ```

---

## 2. Prosedur Restore & Uji Pemulihan (`pg_restore`)

> **Penting:** Jangan langsung menimpa database produksi yang aktif. Selalu restore ke database uji/staging terlebih dahulu untuk memverifikasi integritas tabel, constraint, dan trigger `trg_activity_logs_append_only`.

### Restore Menggunakan Skrip Helper

```powershell
.\scripts\db_restore.ps1 `
  -DumpFile .\backups\irisvision_ai_v2_20261216_020000.dump `
  -TargetDatabase irisvision_ai_v2_restore `
  -DropIfExists
```

### Verifikasi Pasca-Restore

Setelah restore selesai, jalankan skrip uji untuk memastikan seluruh tabel, constraint, dan sifat *append-only* `activity_logs` tetap aktif:

```powershell
psql -U postgres -d irisvision_ai_v2_restore -v ON_ERROR_STOP=1 -f backend/database/sql/05_verify_and_test.sql
```

---

## 3. Kebijakan Retensi Foto, Log Audit & Sesi

| Aset Data | Lokasi / Tabel | Kebijakan Retensi & Privasi |
|---|---|---|
| **Log Audit (`activity_logs`)** | PostgreSQL `activity_logs` | **Append-only permanen** selama masa operasional (dilarang `UPDATE`/`DELETE` baik oleh trigger maupun role `iris_app`). Tidak boleh menyimpan nama pasien asli (`D7`). |
| **Citra Fundus & Heatmap** | Storage upload + metadata di `fundus_images` & `ai_results` | Metadata + hash `sha256` disimpan permanen untuk audit klinis; file gambar sementara/draf yang dibatalkan (`status = 'draft'`) dibersihkan berkala sesuai kesepakatan faskes (rekomendasi: 30 hari untuk draf terbengkalai; foto hasil screening selesai disimpan sesuai aturan rekam medis faskes). |
| **Sesi Autentikasi Frontend** | `sessionStorage` (`iris_token` di `frontend/src/api.js`) | Berakhir otomatis saat tab browser ditutup atau saat token JWT kedaluwarsa (`401` memicu penghapusan token). |
| **File Backup `.dump`** | `backups/` | Retensi lokal 14 hari via parameter `-RetentionDays 14`; diabaikan oleh `.gitignore`. |

---

## 4. Checklist Bukti DoD (`D5`)

- [ ] Backup berhasil dijalankan menghasilkan file `.dump` non-kosong.
- [ ] Restore ke database uji (`irisvision_ai_v2_restore`) berhasil tanpa error.
- [ ] Hasil `05_verify_and_test.sql` di database hasil restore menunjukkan seluruh test `PASS`.
- [ ] Jadwal backup otomatis (Task Scheduler / `cron`) terdokumentasi dan teruji.
