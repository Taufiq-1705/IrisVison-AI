# Backend Architecture & API Specification — AI Sentinel (Iris Vision v2.0.0)

## 1. Arsitektur Layanan Backend
Backend dibangun menggunakan **FastAPI** ([app/main.py](file:///d:/Project%20IrisVision/app/main.py)) dengan dukungan CORS dan *lifespan context manager* untuk memuat dua model PyTorch sekaligus ke GPU CUDA (atau fallback CPU) saat server startup:

1. **Layer 1 — Binary Gatekeeper:**
   - Checkpoint: `models/gatekeeper_best.pth` (`models/gatekeeper_config.json`)
   - Backbone: `mobilenet_v2` (2 kelas: `0: non_eye`, `1: valid_eye`, ~10.0 MB)
   - Ambang batas operasional: `GATEKEEPER_EYE_THRESHOLD = 0.65`
2. **Layer 2 — Main 5-Class Diagnostic Classifier (Produksi):**
   - Checkpoint aktif: `models/ai_sentinel_5class_best.pth` (`models/model_config.json`)
   - Backbone produksi: **`mobilenet_v2`** (5 kelas: `cataract`, `diabetic_retinopathy`, `glaucoma`, `non_fundus`, `normal`, ~10.0 MB)
   - Ambang batas OOD Layer 2: `L2_NON_FUNDUS_THRESHOLD = 0.40`
   - Ambang batas diagnosis konfiden: **`CONFIDENCE_THRESHOLD = 0.90` (90%)**
   - Explainability: `GradCAM` hook dipasang pada blok konvolusi terakhir (`model.get_target_layer_for_cam()`), dilepas otomatis saat shutdown.

> **Batasan Domain Input:** API hanya menerima **citra fundus retina** (`JPEG`/`PNG`, `≥ 224×224` px). Foto mata kamera eksternal/biasa, wajah, dokumen, objek acak, dan citra polos/noise dikategorikan sebagai OOD dan ditolak dengan **HTTP `422`**.

---

## 2. Pipeline Inferensi (`POST /api/v1/predict`)

1. **Validasi Teknis & Keamanan (`FundusImage` — [src/image_validator.py](file:///d:/Project%20IrisVision/src/image_validator.py)):**
   - Cek payload non-kosong (`> 0` byte), ekstensi & signature *magic bytes* (`JPEG`/`PNG`), integritas stream (menolak JPEG terpotong), resolusi minimum `≥ 224×224` px, `Content-Type`, serta menghapus metadata **EXIF/GPS** (`stripExif()`) dan konversi channel RGBA/Grayscale -> 3-channel BGR. Gagal -> **HTTP `400`**.
2. **Penilaian Ketajaman / Blur (`assess_image_blur()`):**
   - Menghitung varians Laplacian pada citra grayscale (`BLUR_LAPLACIAN_THRESHOLD = 100.0`). Citra dengan varians `< 100.0` ditandai `is_blurry: true` beserta catatan peringatan.
3. **Pra-pemrosesan Seragam ([src/preprocess.py](file:///d:/Project%20IrisVision/src/preprocess.py)):**
   - `safe_crop_fundus_roi()` berbasis `border_brightness <= 25.0` (identik antara training & inference, tanpa pengecualian kelas), resize ke `224×224`, penajaman kontras **LAB CLAHE** (`clipLimit=2.0`, `tileGridSize=(8, 8)`), dan normalisasi ImageNet.
4. **Layer 1 — Binary Gatekeeper Check:**
   - Jika `P(valid_eye) < 0.65` -> tolak segera dengan **HTTP `422`** (`status: "rejected_ood"`, `rejected_by: "layer1_gatekeeper"`).
5. **Layer 2 — 5-Class Classifier & OOD Guard:**
   - Jika `argmax == "non_fundus"` atau `P(non_fundus) > 0.40` -> tolak dengan **HTTP `422`** (`status: "rejected_ood"`, `rejected_by: "layer2_5class_non_fundus"`).
6. **Renormalisasi 4 Kelas Medis & Threshold 90%:**
   - Probabilitas 4 kelas penyakit (`cataract`, `diabetic_retinopathy`, `glaucoma`, `normal`) direnormalisasi agar berjumlah `1.0`.
   - `is_confident = (confidence >= 0.90)` menentukan `diagnosis_status` (`"confident"` vs `"uncertain"`).
7. **Grad-CAM Base64 Overlay:**
   - Menghasilkan heatmap `COLORMAP_JET` pada indeks kelas mentah 5-kelas, di-blend (`0.58 * input + 0.42 * heatmap`), dan dikembalikan sebagai `data:image/jpeg;base64,...`.

---

## 3. Spesifikasi Endpoint

### `GET /health`
Memeriksa status kesehatan server, model aktif, status 2-Layer OOD defense, dan perangkat compute.
- **Response `200 OK`:**
```json
{
  "status": "healthy",
  "model_name": "ai_sentinel_5class_best.pth",
  "backbone": "mobilenet_v2",
  "device": "cuda",
  "gpu_name": "NVIDIA GeForce RTX 3050 6GB Laptop GPU",
  "gpu_memory_allocated_mb": 28.4,
  "model_loaded": true,
  "gatekeeper_loaded": true,
  "ood_defense_enabled": true,
  "gatekeeper_threshold": 0.65,
  "l2_non_fundus_threshold": 0.4,
  "confidence_threshold": 0.9,
  "classes": ["cataract", "diabetic_retinopathy", "glaucoma", "normal"],
  "model_classes": ["cataract", "diabetic_retinopathy", "glaucoma", "non_fundus", "normal"],
  "version": "2.0.0"
}
```

### `POST /api/v1/predict`
- **Request:** `multipart/form-data` dengan field `file` (`JPEG`/`PNG`, `≥ 224×224` px).
- **Response `200 OK` (Citra Fundus Valid):**
```json
{
  "status": "success",
  "filename": "fundus_sample.jpg",
  "predicted_class": "normal",
  "confidence": 0.9851,
  "confidence_percentage": "98.51%",
  "confidence_threshold": 0.9,
  "is_confident": true,
  "diagnosis_status": "confident",
  "gatekeeper_eye_score": 0.9964,
  "non_fundus_score": 0.0012,
  "blur_assessment": {
    "laplacian_variance": 215.4,
    "is_blurry": false,
    "threshold": 100.0,
    "warning": null
  },
  "probabilities": {
    "cataract": 0.0021,
    "diabetic_retinopathy": 0.0048,
    "glaucoma": 0.008,
    "normal": 0.9851
  },
  "gradcam_base64": "data:image/jpeg;base64,...",
  "inference_time_ms": 18.4,
  "clinical_notes": null
}
```
- **Response Error:**
  - **`400 Bad Request`:** File 0-byte, format selain `JPEG`/`PNG`, magic-byte spoofing, ekstensi tidak cocok, stream JPEG terpotong, `Content-Type` tidak valid, atau dimensi `< 224×224` px.
  - **`422 Unprocessable Content` (`status: "rejected_ood"`):** Citra valid secara teknis namun terdeteksi bukan citra fundus retina oleh `layer1_gatekeeper` (`P(valid_eye) < 0.65`) atau `layer2_5class_non_fundus` (`argmax == "non_fundus"` atau `P(non_fundus) > 0.40`).
  - **`503 Service Unavailable`:** Checkpoint model utama belum dimuat di server (*degraded mode*).

### `GET /`
Menyajikan antarmuka HTML Diagnostic Dashboard interaktif.
