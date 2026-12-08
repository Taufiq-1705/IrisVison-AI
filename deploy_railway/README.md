# Deploy Prototype IrisVision AI ke Railway

Folder `deploy_railway/` adalah **paket ringkas siap pakai** khusus untuk deployment ke **Railway** (`docs.railway.com`).

## Isi Paket
- `app_standalone.py` — **1 file Python mandiri** (FastAPI + UI Dashboard + `FundusImage` + `CLAHE` + `MobileNetV2` + `Grad-CAM`, tanpa pustaka berat seperti `matplotlib`/`pandas`/`scikit-learn`).
- `ai_sentinel_bundle.pth` (**~20 MB**) — **1 file model gabungan** yang memuat:
  1. **Layer 1 Gatekeeper** (`mobilenet_v2`, 2 kelas: `non_eye` vs `valid_eye`)
  2. **Layer 2 Model Utama** (`mobilenet_v2`, 5 kelas: `cataract`, `diabetic_retinopathy`, `glaucoma`, `non_fundus`, `normal`)
- `requirements.txt` — dependency minimal menggunakan PyTorch **CPU-only** (~180 MB, bukan 2,5 GB CUDA) agar build Railway cepat dan hemat RAM/disk.
- `Dockerfile` & `railway.toml` — konfigurasi otomatis port dinamis `${PORT}` Railway dan healthcheck ke `GET /health`.
- `.railwayignore` — daftar file sementara yang diabaikan saat upload CLI, tetapi tetap menyertakan `ai_sentinel_bundle.pth`.

---

## Cara 1 (Paling Cepat & Direkomendasikan): Deploy Langsung via Railway CLI
Cara ini langsung mengunggah isi folder `deploy_railway/` **beserta `ai_sentinel_bundle.pth`** ke Railway tanpa perlu memasukkan file `.pth` ke GitHub utama:

1. Instal Railway CLI (jika belum ada):
   ```powershell
   npm i -g @railway/cli
   ```
2. Masuk ke folder `deploy_railway/` dan login:
   ```powershell
   cd "d:\Project IrisVision\deploy_railway"
   railway login
   railway init
   ```
3. Unggah & deploy (gunakan `--no-gitignore` agar `*.pth` tidak terblokir oleh `.gitignore` root proyek, tetap aman karena disaring oleh `.railwayignore`):
   ```powershell
   railway up --no-gitignore
   ```
4. Buka dashboard Railway -> klik service -> tab **Settings** -> **Networking** -> klik **Generate Domain** untuk mendapatkan URL publik `https://<nama-app>.up.railway.app`.

---

## Cara 2: Deploy Otomatis dari GitHub Repository
Karena aturan repositori utama mengabaikan file `*.pth` di Git, jika Anda menghubungkan repo GitHub langsung ke Railway:

1. Unggah file `deploy_railway/ai_sentinel_bundle.pth` ke **GitHub Releases** (sebagai *Release Asset*) atau penyimpanan cloud dengan *direct download link*.
2. Di dashboard Railway:
   - Klik **New Project** -> **Deploy from GitHub repo** -> pilih `Taufiq-1705/IrisVison-AI`.
   - Buka **Settings** -> ubah **Root Directory** menjadi `/deploy_railway`.
   - Buka tab **Variables** -> tambahkan variabel:
     ```text
     BUNDLE_URL=https://github.com/Taufiq-1705/IrisVison-AI/releases/download/<tag>/ai_sentinel_bundle.pth
     ```
   - Buka **Settings** -> **Networking** -> klik **Generate Domain**.
3. Saat kontainer menyala, `app_standalone.py` otomatis mengunduh `ai_sentinel_bundle.pth` dari `BUNDLE_URL` sebelum membuka trafik `/health`.

---

## Uji Lokal Sebelum Deploy
```powershell
cd "d:\Project IrisVision\deploy_railway"
..\.venv\Scripts\python.exe app_standalone.py
```
Lalu buka `http://localhost:8000` (Dashboard) atau `http://localhost:8000/health`.

Jika suatu saat model di `models/` diperbarui, jalankan ulang bundler dari root proyek:
```powershell
.\.venv\Scripts\python.exe src\bundle_models.py
```
