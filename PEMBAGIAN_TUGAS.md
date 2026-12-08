# Pembagian Tugas & Rencana Pengembangan IrisVision AI

Dasar: SRS v2.1 + Project Charter (peran anggota). Setiap tugas menyebut **berkas/lokasi**, **hasil yang diharapkan**, dan **kriteria selesai (DoD)**.
Definition of Done proyek: fitur berjalan + tes lulus + bukti tersimpan + versi bertag + dokumentasi cukup + bisa dijalankan ulang dari *clean clone*.

## Peta peran
| Peran | Anggota (menurut Charter) | Fokus |
|---|---|---|
| Frontend & UI/UX | Alodia | Halaman React, tampilan, alur pengguna |
| Backend & AI service | Taufik | API, aturan bisnis, endpoint inferensi, integrasi model |
| Database, Audit & Konfigurasi | Habib | Skema/migrasi, log append-only, Git flow, rilis |
| ML, Pengujian & V&V | Rafiky | Evaluasi model, test, traceability matrix |
| Integrasi & Jaringan/DevOps | Rafi | FE↔BE, upload gambar, Docker, deploy, latensi |

> Tugas lintas peran ditandai (↔). Catatan: model AI (akurasi saat ini ±80%, target ≥90%) dikerjakan paralel oleh tim ML; API sudah memakai adapter sehingga model bisa ditukar tanpa mengubah API.

---
## 1. Frontend (Alodia)
Berkas: `frontend/src`. Acuan tampilan: prototype HTML (salin markup & kelas CSS; CSS sudah di `styles.css`).
| # | Tugas | Acuan prototype → endpoint | DoD |
|---|---|---|---|
| F1 | Jalankan & rapikan **Login/Layout/Antrian** yang sudah ada; uji di Chrome/Edge | `viewLogin`, `viewQueue` | Login 3 role berhasil; antrian tampil dari API |
| F2 | **Screening Baru – Langkah 1** (nama pasien + No. RM + *Cari Pasien* + daftar kandidat nama kembar + anamnesis) | `newScreening`, `cariPasien`, `step1` → `GET /api/patients`, `POST /api/screenings` | Validasi sama dengan prototype (nama tanpa angka, RM unik, minimal 1 keluhan); galat tampil per kolom (`error.field`) |
| F3 | **Langkah 2 – Unggah foto fundus** (slot OD/OS, drag-drop, pesan penolakan merah persisten, "Terverifikasi fundus • ketajaman N") | `pick`, `upErrHtml` → `POST /api/screenings/{id}/images` (multipart) | Foto non-fundus/buram menampilkan `error.title` + `error.message`; foto diterima tampil via `fetchBlobUrl(file_url)` |
| F4 | **Analisis & Ringkasan** (probabilitas 4 kelas, alasan triase T-x, riwayat singkat) | `viewScreening` → `POST …/analyze`, `GET /api/screenings/{id}` | Loader saat analisis; galat 504/500 ramah |
| F5 | **Panel Verifikasi Dokter** (setuju/ubah level, rekomendasi, RS tujuan, catatan) | `saveReview` → `POST …/review` | Aturan: ubah level wajib catatan; hanya role dokter |
| F6 | **Surat rujukan PDF** & tombol CSV (dokter) | → `GET …/letter.pdf`, `GET /api/screenings/export.csv` | Unduh/tampil PDF dengan token (fetch→blob) |
| F7 | **Profil & ubah kata sandi**; **Admin**: kelola pengguna & pengaturan Faskes; **Log aktivitas** | `viewProfile`, `viewAdmin`, `viewLogs` → `/api/me*`, `/api/admin/*` | Admin tidak melihat data pasien |
| F8 | Responsif (≥768 px), aksesibilitas dasar (label, fokus keyboard), penanganan *loading/empty/error* | — | Lolos checklist UI |
| F9 | Ambil ulang screenshot UI untuk SRS (Lampiran/Bab 5) | — | Gambar SRS sesuai aplikasi nyata |

## 2. Backend & AI service (Taufik)
Berkas: `backend/app`.
| # | Tugas | Lokasi | DoD |
|---|---|---|---|
| B1 | Jalankan API, perbaiki bug yang muncul, jalankan `pytest` | semua | 4 tes API lulus (bukan *skipped*) |
| B2 | **Integrasi model nyata**: ekspor model ke ONNX, isi `OnnxClassifier` (praproses *sama persis* dengan pelatihan, urutan kelas `NORMAL,KATARAK,DR,GLAUKOMA`) | `services/classifier.py`, `.env: CLASSIFIER=onnx` | Prediksi API = prediksi notebook untuk 10 gambar uji (selisih < 1e-3); latensi ≤ 1 s CPU |
| B3 | **Grad-CAM/heatmap** (opsional, prioritas Low) simpan ke `heatmap_path`, endpoint ambil heatmap | `AiResult.heatmap_path` | Toggle heatmap di UI berfungsi |
| B4 | Perketat keamanan: *rate limit* login, token *blacklist* saat logout (opsional), header keamanan, validasi ukuran body | `main.py`, `routers/auth.py` | Sesuai NFR-SEC |
| B5 | Endpoint pelengkap: perbarui anamnesis draf (`PUT /api/screenings/{id}`), ubah verifikasi (jika disetujui), paginasi kandidat | `routers/screenings.py` | Tes ditambah |
| B6 | Kalibrasi ambang validator foto (fundus/buram) dengan **foto fundus asli** + dokumentasikan | `services/image_validation.py` | Laporan: berapa % fundus asli lolos / non-fundus ditolak |
| B7 | Dokumentasi API (Swagger sudah otomatis di `/docs`) + contoh request di README | — | Bisa dipakai FE tanpa bertanya |

## 3. Database, Audit & Konfigurasi (Habib)
| # | Tugas | Lokasi | DoD |
|---|---|---|---|
| D1 | **Alembic**: migrasi awal dari `models.py`, ganti `create_all` | `backend/alembic/` | `alembic upgrade head` di DB kosong sukses; `schema.sql` identik |
| D2 | Verifikasi `schema.sql` di PostgreSQL 16 (jalankan, cek constraint/indeks) | `database/schema.sql` | Berjalan tanpa galat; skrip uji constraint |
| D3 | **Log append-only**: role DB aplikasi tanpa `UPDATE/DELETE` pada `activity_logs`; uji penolakan | schema + skrip | Uji AT: runtime tidak bisa ubah/hapus log |
| D4 | Seed & data uji: pasien/screening fiktif untuk demo | `app/seed.py` | `--demo` mengisi data contoh (nama fiktif) |
| D5 | *Backup/restore* `pg_dump` terjadwal + prosedur terdokumentasi; retensi foto & sesi | `docs/` | Restore diuji sekali |
| D6 | **Git flow**: protect `main`, `develop`, `feature/*`, PR template, *commit lint*, tag `v0.1.0`, `CHANGELOG.md` | repo | Aturan cabang aktif; rilis bertag |
| D7 | Pastikan tidak ada nama pasien di log/nama berkas (review kode & query) | `services/audit.py` | Tes `test_api_flow` (bagian log) lulus |

## 4. ML, Pengujian & V&V (Rafiky)
| # | Tugas | DoD |
|---|---|---|
| M1 | Perbaikan model menuju ≥ 90%: *split* **per pasien** (hindari kebocoran), augmentasi, *class balance*, fine-tuning, bandingkan MobileNetV2 vs ResNet-50 | Laporan metrik per kelas (precision, recall, F1, confusion matrix, AUC) |
| M2 | Ekspor model final + `MODEL_VERSION` + *hash* artefak; serahkan ke Backend (B2) | File `.onnx` + catatan praproses |
| M3 | Uji validator foto dengan **foto fundus asli** dan non-fundus (wajah, dokumen, screenshot) + foto buram bertingkat | Tabel hasil + usulan ambang (↔ B6) |
| M4 | Rencana & eksekusi tes: unit (sudah ada), integrasi API, sistem E2E (Playwright/Cypress), regresi, kinerja (API < 2 s) | ≥ 80% kasus jalur kritis lulus; bukti: kasus, hasil aktual, ID cacat |
| M5 | **Traceability matrix**: FR/NFR SRS → modul/endpoint → tes → validasi | Tabel di `docs/` terisi |
| M6 | Validasi dengan pengguna proksi (dokter/dosen): skenario tugas utama tanpa kendala | Catatan umpan balik |

## 5. Integrasi & Jaringan/DevOps (Rafi)
| # | Tugas | DoD |
|---|---|---|
| I1 | Jalankan `docker compose up` dari *clean clone*; perbaiki masalah (port, volume, env) | Panduan README berhasil di 2 komputer berbeda |
| I2 | Integrasi FE↔BE: CORS, proxy Vite, penanganan 401/403/422/5xx seragam, *timeout* & *retry* (hanya GET) | Tidak ada galat CORS; pesan galat konsisten |
| I3 | Upload gambar: batas 10 MB, progres, pembatalan, perilaku jaringan putus | Uji dengan jaringan lambat |
| I4 | **HTTPS** (reverse proxy Caddy/Nginx + sertifikat) untuk demo; konfigurasi produksi `.env` | Akses via `https://` |
| I5 | Ukur latensi (inferensi, API, unggah) & catat sebagai bukti Jarkom (request/response trace, status code) | Tabel latensi di laporan |
| I6 | Deploy demo (server kampus/VPS) + *health check* `/api/health` + log | URL demo hidup saat presentasi |
| I7 | CI GitHub Actions (sudah ada `ci.yml`): pastikan hijau di PR | PR gagal bila tes gagal |

## 6. Dokumentasi & manajemen (semua, dikoordinasi PM)
- Perbarui SRS bila ada perubahan kebutuhan (satu sumber kebenaran) dan tandai di Revision History.
- Laporan akhir: ringkasan eksekutif, dataset & ML, AI & jaringan, arsitektur, testing, V&V, konfigurasi, refleksi etika.
- Demo akhir: problem → ML → software → network (request/response) → testing → V&V → config (tag + changelog + clean clone) → Q&A.

---
## Urutan kerja (usulan)
| Sprint | Tujuan | Tugas utama | Gate |
|---|---|---|---|
| **S1** | Sistem jalan end-to-end dengan model *mock* | B1, I1, I2, D1–D2, F1–F3, M1 (berjalan paralel) | Alur daftar→unggah→analisis tampil di UI |
| **S2** | Alur klinis lengkap | F4–F6, B2 (model nyata), B5, D3, M3 | G5: *AI integrated MVP* |
| **S3** | Admin, keamanan, kualitas | F7–F8, B4, B6, I3–I4, D5, M4 | Semua fitur SRS "Tinggi/Sedang" ada |
| **S4** | Pengujian, V&V, rilis | M4–M6, D6, I5–I7, dokumentasi | G6: paket V&V + *release candidate* → tag `v1.0.0` |

## Risiko utama
1. **Akurasi model** (±80% vs target 90%): jangan menaikkan klaim; laporkan nilai aktual. Perhatikan *recall* kelas patologis.
2. **Validator foto heuristik**: dapat salah tolak/salah terima pada foto asli → kalibrasi (B6/M3) sebelum demo.
3. **Data pribadi**: nama pasien wajib fiktif di demo; jangan taruh di log/nama berkas/commit.
4. **Bagian yang belum dijalankan** (API & frontend ditulis tapi belum dieksekusi di Sprint 0): sisihkan waktu S1 untuk stabilisasi.
