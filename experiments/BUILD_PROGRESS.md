# AI Sentinel — Hyperparameter Tuning System Build Progress

Dokumen ini melacak progres pembangunan sistem *Staged Hyperparameter Tuning* otomatis (Lapis A Anti-Limit & Resume). Jika sesi terhenti karena batas kuota/waktu, lanjutkan dari fase pertama yang belum bertanda `[x]`.

## Build Checklist
- [x] **Phase 1**: Audit struktur proyek, dataset loader, preprocess, dan training script eksisting
  - Split 5-kelas bebas kebocoran diverifikasi melalui `get_5class_split_dataframes(seed=42)` di `src/dataset.py`.
  - Arsitektur `EyeDiseaseClassifier` (`mobilenet_v2` & `resnet50`) di `src/model.py` dan ROI crop `safe_crop_fundus_roi()` di `src/preprocess.py` kompatibel 100% tanpa exception foto kamera pada `cataract`.
  - `.gitignore` diperbarui agar `experiments/tuning_runs/` terisolasi dari repositori utama.
- [x] **Phase 2**: Buat konfigurasi matriks eksperimen `experiments/tuning_config.json`
  - 5 Stage berurutan (`S1_*` s/d `S5_*`, total 14 eksperimen terstruktur) dengan pewarisan pemenang otomatis berbasis `val_macro_f1`.
- [x] **Phase 3**: Buat runner utama `src/run_tuning_experiments.py` (resumable + OOM-safe + CSV/JSON logger)
  - Mendukung AMP FP16, Early Stopping (`patience=7`, `val_macro_f1`), auto-recovery `torch.cuda.OutOfMemoryError` (halving `batch_size` min 4 + doubling `grad_accum_steps`, max 2x retry), pembersihan VRAM antar-run, TTA 5-view, Temperature Scaling (ECE), OOD Rejection @ 90%, dan McNemar test (`outputs/tuning_summary.md`).
- [x] **Phase 4**: Buat wrapper terminal lokal `scripts/run_tuning.ps1` (agar training berjalan mandiri tanpa memakan kuota AI agent)
  - Auto-deteksi `.venv`/`venv`, menjalankan `python -u src/run_tuning_experiments.py --resume`, dan mencatat log ke `experiments/tuning_runs/runner.log`.
- [x] **Phase 5**: Jalankan smoke test `--dry-run` (1 epoch, subset kecil) & verifikasi fitur auto-resume
  - `.\scripts\run_tuning.ps1 --dry-run` mengeksekusi penuh 14 eksperimen (Stage 1–5) dengan `ExitCode=0`.
  - Auto-resume terverifikasi: eksperimen `COMPLETED` otomatis `[SKIP]`, dan interupsi di `epoch 1/2` (`status=RUNNING` + `last_checkpoint.pth`) otomatis dilanjutkan dari `epoch 2/2` hingga `COMPLETED`.
  - `experiments/tuning_runs/state.json` utama tetap bersih (belum dijalankan full training) karena `--dry-run` terisolasi di `experiments/tuning_runs/dry_run/`.

## Guardrails Status
- **Workspace Boundary**: Aktif (`d:\Project IrisVision` saja).
- **Production Model & API Protection**: Aktif (`models/*` dan `app/main.py` **TIDAK** disentuh/ditimpa).
- **Domain Lock**: 100% citra fundus 5-kelas (`cataract`, `diabetic_retinopathy`, `glaucoma`, `non_fundus`, `normal`), prioritas `MobileNetV2` -> benchmark akhir `ResNet-50`.
