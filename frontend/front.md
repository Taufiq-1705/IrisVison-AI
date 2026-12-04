# Frontend Architecture — AI Sentinel (Iris Vision Web Dashboard)

## 1. Ringkasan Arsitektur
Antarmuka web diagnostic dashboard disajikan secara langsung (server-rendered single page) oleh endpoint `GET /` pada [app/main.py](file:///d:/Project%20IrisVision/app/main.py).

- **Stack Teknologi:** HTML5, Tailwind CSS (via CDN `https://cdn.tailwindcss.com`), dan Vanilla JavaScript (`Fetch API` + `FileReader`).
- **Tema & Layout:** Dark clinical dashboard (`bg-slate-950`, layout grid 12 kolom responsif: 5 kolom panel upload di kiri, 7 kolom panel hasil diagnostik di kanan).
- **Batasan Input UI:** File picker membatasi tipe file ke `accept="image/jpeg,image/png"` dengan panduan resolusi minimum `≥ 224×224` px dan khusus **citra fundus retina**.

---

## 2. Komponen Antarmuka Utama

| Elemen DOM / Bagian | ID / Selector | Fungsi |
| :--- | :--- | :--- |
| **Header & Status Compute** | `<header>` | Menampilkan judul aplikasi, keterangan *2-Layer Defense-in-Depth* & threshold **90%**, indikator perangkat aktif (GPU CUDA / CPU), serta tautan ke Swagger `/docs`. |
| **Drop Zone Upload** | `#drop-zone`, `#file-input`, `#image-preview` | Mendukung *click-to-browse* dan *drag-and-drop* citra fundus; menampilkan pratinjau gambar secara lokal sebelum dianalisis. |
| **Kontrol Aksi** | `#predict-btn`, `#btn-spinner`, `#clear-btn` | Mengirim gambar ke backend (`POST /api/v1/predict`) dengan indikator loading (`Analyzing...`) dan tombol reset tampilan ke `#empty-state`. |
| **Banner Penolakan OOD** | `#ood-alert`, `#ood-detail`, `#ood-score` | Banner merah (`bg-rose-500/10`) yang muncul saat backend mengembalikan **HTTP `422`** (`status: "rejected_ood"`), menampilkan lapisan penolak (`rejected_by`) dan skor `Gatekeeper Eye Score`. |
| **Kartu Hasil Diagnostik** | `#result-content`, `#res-class`, `#res-conf`, `#res-status-badge` | Menampilkan kelas penyakit terpilih (`cataract`, `diabetic_retinopathy`, `glaucoma`, `normal`), persentase confidence, dan badge **`CONFIDENT (>=90%)`** (hijau) atau **`UNCERTAIN (<90%)`** (kuning/amber). |
| **Catatan Klinis & Metrik Kualitas** | `#res-notes`, `#res-blur`, `#res-gk` | Menampilkan peringatan klinis (confidence `< 90%` dan/atau gambar blur), nilai ketajaman **Laplacian Variance** (`SHARP` vs `BLURRY`, ambang `100.0`), dan **Gatekeeper Eye Score** (%). |
| **Distribusi Probabilitas** | `#prob-bars` | Progress bar horizontal untuk seluruh 4 kelas medis yang sudah direnormalisasi ($\Sigma = 100\%$). |
| **Visualisasi Grad-CAM** | `#res-gradcam`, `#res-timing` | Menampilkan overlay heatmap Grad-CAM (JPEG Base64) untuk kelas prediksi beserta total latensi inferensi dalam milidetik (`ms`). |

---

## 3. Alur Interaksi Client–Server

1. Pengguna memilih atau menjatuhkan file gambar fundus pada `#drop-zone`. `handleFile()` membaca file via `FileReader` untuk pratinjau dan mengaktifkan `#predict-btn`.
2. Saat tombol **Analyze Image** diklik, browser mengirim `multipart/form-data` (`field: file`) ke `POST /api/v1/predict`.
3. Penanganan respons:
   - **HTTP `200 OK` (`status: "success"`):** Menyembunyikan `#empty-state` & `#ood-alert`, lalu memanggil `renderResults(data)` untuk memperbarui diagnosis, badge `>=90%` / `<90%`, peringatan blur/klinis, `Gatekeeper Eye Score`, bar probabilitas 4 kelas, dan gambar `gradcam_base64`.
   - **HTTP `422 Unprocessable Content` (`status: "rejected_ood"`):** Menyembunyikan `#result-content` dan menampilkan `#ood-alert` dengan pesan penolakan (`data.detail`), sumber penolak (`layer1_gatekeeper` atau `layer2_5class_non_fundus`), dan `gatekeeper_eye_score`.
   - **HTTP `400 Bad Request` / `503 Service Unavailable`:** Menampilkan pesan error (`data.detail`) ke pengguna (misal file kosong, format tidak valid, resolusi `< 224×224`, atau model belum dimuat).
