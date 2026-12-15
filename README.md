# Iris Vision — AI Sentinel (Ocular Disease Classification)

Sistem klasifikasi penyakit mata berbasis PyTorch dan FastAPI khusus **citra retina fundus** dengan arsitektur **2-Layer Defense-in-Depth Out-of-Distribution (OOD) Rejection**:

- **Layer 1 — Binary Gatekeeper (`MobileNetV2`, 2 kelas):** menyaring citra fundus valid (`valid_eye`) vs non-fundus (`non_eye`) dengan ambang batas `P(valid_eye) >= 0.65`.
- **Layer 2 — Model Utama Produksi (`MobileNetV2`, 5 kelas):** mengklasifikasikan 4 kelas penyakit retina fundus (`cataract`, `diabetic_retinopathy`, `glaucoma`, `normal`) serta kelas penolakan `non_fundus` (`P(non_fundus) <= 0.40`).
- **Fitur Klinis & Keamanan:** validasi magic-byte & stripping metadata EXIF (`FundusImage`), pra-pemrosesan ROI fundus seragam (`border_brightness <= 25.0`), penajaman kontras LAB CLAHE `224×224`, deteksi blur (Laplacian variance `< 100.0`), *confidence thresholding* **90%**, dan visualisasi interpretabilitas **Grad-CAM**.
- **Paket Deploy & Eksperimen:** mendukung bundling model tunggal (`deploy_railway/ai_sentinel_bundle.pth`, ~20 MB) siap deploy ke **Railway** serta sistem *5-Stage Resumable Hyperparameter Tuning* lokal yang hemat VRAM (RTX 3050 6GB).

> [!IMPORTANT]
> **Batasan Domain Input:** Sistem ini **hanya menerima citra fundus retina** (`JPEG`/`PNG`, minimal `224×224` px). Foto mata dari kamera eksternal/biasa, wajah, dokumen, objek umum, maupun citra polos/noise akan ditolak dengan **HTTP `422`** (`status: "rejected_ood"`).

---

## Struktur Proyek

```text
Project IrisVision/
├── AGENTS.md                       # Peta routing cepat & guardrails proyek (L0)
├── map/                            # ICM System Map (status live/leftover/ghost & impact index)
│   ├── AGENTS.md                   # Katalog map & daftar name collisions
│   ├── effects/CONTEXT.md          # Peta dampak perubahan (Hits vs Does NOT hit)
│   ├── objects/ & processes/       # Kartu modul & alur kerja terverifikasi
│   └── _tools/                     # links.py (validasi tautan) & index.py
├── app/
│   ├── __init__.py
│   └── main.py                     # FastAPI v2.0.0 (/health, /api/v1/predict, Web UI /)
├── deploy_railway/                 # Paket deploy mandiri ke Railway (CPU PyTorch + 1 file .pth)
│   ├── app_standalone.py           # Server FastAPI 1-file tanpa dependency training/riset
│   ├── ai_sentinel_bundle.pth      # Bundle gabungan Gatekeeper + 5-Class (~20 MB, git-ignored)
│   ├── Dockerfile & railway.toml   # Konfigurasi container & healthcheck /health
│   └── README.md                   # Panduan deploy via Railway CLI & GitHub
├── backend/
│   ├── back.md                     # Spesifikasi arsitektur backend & kontrak API
│   └── database/sql/               # Skema DDL PostgreSQL 8 tabel (01_setup..03_dummy_data.sql)
├── frontend/
│   ├── src/                        # Prototipe aplikasi web klinis React + Vite
│   └── IrisVision_AI_Prototype2.1.html  # Acuan prototipe HTML statis
├── src/
│   ├── __init__.py
│   ├── config.py                   # Path, kelas 4/5/Gatekeeper, threshold (90%/65%/40%)
│   ├── preprocess.py               # safe_crop_fundus_roi() seragam, LAB CLAHE, resize 224x224
│   ├── image_validator.py          # FundusImage (magic-byte, integrity, >=224x224, EXIF strip)
│   ├── dataset.py                  # Pembersihan duplikat, 5-class & Gatekeeper DataLoader RAM
│   ├── audit_dataset.py            # Audit otomatis integritas, MD5, blur, dan EDA visual
│   ├── prepare_ood_data.py         # Persiapan split `non_fundus` (natural + 6 hard-negative)
│   ├── model.py                    # EyeDiseaseClassifier (MobileNetV2, ResNet-50, EfficientNet-B0)
│   ├── train_gatekeeper.py         # Training Layer-1 Binary Gatekeeper (MobileNetV2)
│   ├── train.py                    # Training 2-fase GPU AMP FP16 (5-kelas & 4-kelas)
│   ├── evaluate.py                 # Evaluasi 5-kelas, OOD FAR, confusion matrix, Grad-CAM
│   ├── compare_models.py           # Komparasi 5-kelas MobileNetV2 vs ResNet-50 + Exact McNemar
│   ├── robustness_test.py          # Stress-test kompresi, format, & resolusi (5-kelas + Gatekeeper)
│   ├── bundle_models.py            # Pembuat & verifikator bundle 1-file `.pth` untuk Railway
│   └── run_tuning_experiments.py   # Runner 5-stage hyperparameter tuning resumable & OOM-safe
├── experiments/
│   ├── tuning_config.json          # Matriks 5-stage staged ablation (14 eksperimen, seed=42)
│   └── BUILD_PROGRESS.md           # Pelacak progres pembangunan pipeline tuning
├── scripts/
│   └── run_tuning.ps1              # Wrapper PowerShell lokal untuk menjalankan tuning mandiri
├── tests/                          # Suite pengujian otomatis pytest (57 kasus)
│   ├── test_api.py                 # Uji integrasi end-to-end API (/health, /, /api/v1/predict)
│   ├── test_image_validation.py    # Uji keamanan upload, EXIF strip, & boundary resolusi
│   ├── test_ood_rejection.py       # Uji 2-Layer OOD Rejection (valid fundus vs non-fundus 422)
│   ├── test_standalone_bundle.py   # Uji paritas prediksi & isolasi import deploy_railway/
│   ├── test_tuning_runner.py       # Uji winner inheritance, kalibrasi ECE, & deteksi stale OOM-safe
│   └── test_white_box.py           # Uji white-box logika internal & paritas preprocessing
├── models/
│   ├── ai_sentinel_5class_best.pth # Model produksi aktif (MobileNetV2 5-Class, ~10.0 MB)
│   ├── model_config.json           # Metadata model produksi aktif (MobileNetV2, num_classes=5)
│   ├── gatekeeper_best.pth         # Layer-1 Binary Gatekeeper (MobileNetV2, ~10.0 MB)
│   ├── gatekeeper_config.json      # Metadata Layer-1 Gatekeeper
│   ├── mobilenetv2_5class/         # Arsip checkpoint & config MobileNetV2 5-Class
│   └── resnet50_5class/            # Arsip checkpoint & config ResNet-50 5-Class (benchmark)
├── outputs/
│   ├── model_comparison_report.md  # Laporan komparasi 5-kelas + Exact McNemar
│   └── robustness/                 # CSV laporan benchmark kompresi/format/resolusi
├── SRS_IrisVision_AI_v2.1.docx     # Spesifikasi Kebutuhan Perangkat Lunak (SRS v2.1)
├── PEMBAGIAN_TUGAS.md              # Pembagian peran & rencana sprint tim
├── CONTRIBUTING.md                 # Aturan Git workflow & Conventional Commits
├── .gitignore
└── requirements.txt
```

---

## Setup Lingkungan (Windows 11 Native + CUDA 12.4)

Gunakan Python 3.12 agar kompatibel dengan PyTorch CUDA `cu124`:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

---

## Perintah Utama

```powershell
# 1. Audit Dataset & Persiapan Data OOD (non_fundus)
.\.venv\Scripts\python.exe src/audit_dataset.py
.\.venv\Scripts\python.exe src/prepare_ood_data.py

# 2. Training Layer-1 Binary Gatekeeper (MobileNetV2)
.\.venv\Scripts\python.exe src/train_gatekeeper.py

# 3. Training Model Utama 5-Kelas (MobileNetV2 produksi | ResNet-50 benchmark)
.\.venv\Scripts\python.exe src/train.py --backbone mobilenet_v2 --num-classes 5
.\.venv\Scripts\python.exe src/train.py --backbone resnet50 --num-classes 5

# 4. Evaluasi, Komparasi Model (Exact McNemar), & Robustness Benchmark
.\.venv\Scripts\python.exe src/evaluate.py
.\.venv\Scripts\python.exe src/compare_models.py
.\.venv\Scripts\python.exe src/robustness_test.py

# 5. Staged Hyperparameter Tuning Mandiri (5-Stage Resumable & OOM-Safe, Non-Destruktif)
powershell -ExecutionPolicy Bypass -File .\scripts\run_tuning.ps1 --dry-run
powershell -ExecutionPolicy Bypass -File .\scripts\run_tuning.ps1

# 6. Bundling 1 File .pth untuk Deploy Railway (lihat deploy_railway/README.md)
.\.venv\Scripts\python.exe src/bundle_models.py --output deploy_railway/ai_sentinel_bundle.pth

# 7. Menjalankan Seluruh Suite Pengujian (pytest) & Validasi Link System Map
.\.venv\Scripts\pytest.exe tests/ -v
.\.venv\Scripts\python.exe -I map/_tools/links.py map

# 8. Menjalankan Server FastAPI + Dashboard Web Lokal
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

---

## Ringkasan Performa Model 5-Kelas + Gatekeeper (`dataset2_balanced(Updated)`, `n=898`)

Kedua arsitektur dievaluasi pada *unseen test split* 5-kelas yang identik (`698` citra fundus medis + `200` citra `non_fundus`) bersama Layer-1 Gatekeeper (`MobileNetV2`, `10.0 MB`, `7.71 ms`):

| Model | 5-Class Test Acc | 4-Class Ocular Acc | Macro F1 (5-Cls) | 2-Layer OOD Rejection (FAR) | Valid Fundus Pass | Ukuran Model | Latensi 2-Layer (`batch=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV2 (5-Class) *(Produksi)*** | `93.65%` | `91.83%` | `94.01%` | **`100.00%` (`0.00%`)** | **`100.00%`** | **`10.0 MB`** | **`13.82 ms`** |
| **ResNet-50 (5-Class) *(Benchmark)*** | **`94.43%`** | **`92.84%`** | **`94.76%`** | **`100.00%` (`0.00%`)** | **`100.00%`** | `92.0 MB` | `14.30 ms` |

- **Uji Signifikansi Exact McNemar (`n=898` & subset okular `n=698`):** `p-value = 0.3604` (perbedaan **tidak signifikan secara statistik**, `p >= 0.05`). Oleh karena itu, **MobileNetV2 (5-Class)** dipilih sebagai model produksi default karena ~9× lebih ringan dengan performa setara secara statistik.

---

## Dokumentasi & Navigasi Lanjutan

- **Peta Arsitektur & Dampak Perubahan:** mulai dari [AGENTS.md](AGENTS.md), [map/AGENTS.md](map/AGENTS.md), dan [map/effects/CONTEXT.md](map/effects/CONTEXT.md).
- **Panduan Deploy Cloud:** [deploy_railway/README.md](deploy_railway/README.md).
- **Aturan Kontribusi & Git:** [CONTRIBUTING.md](CONTRIBUTING.md).
