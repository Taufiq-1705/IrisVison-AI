# Frontend IrisVision AI (React + Vite)

```bash
npm install
npm run dev        # http://localhost:5173 ; /api diteruskan ke backend (VITE_API_TARGET, default http://localhost:8000)
npm run build
```
Tampilan = CSS prototype (`src/styles.css`) + `src/responsive.css` (responsif, fokus keyboard, *skip link*).

## Peta halaman → SRS → endpoint
| Rute | Berkas | SRS | Endpoint |
|----------|-------------------|-------|----------|
| `/login` | `pages/Login.jsx` | UI-01 | `POST /api/auth/login`, `GET /api/setup/status`, `POST /api/setup` |
| `/` , `/verifikasi` | `pages/Queue.jsx` | UI-02 | `GET /api/screenings(/summary)`, `GET /api/screenings/export.csv` (dokter) |
| `/baru`, `/baru/:id` | `pages/NewScreening.jsx` | UI-03 | `GET /api/patients`, `POST/PUT /api/screenings` |
| `/baru/:id/foto` | `pages/UploadFundus.jsx` | UI-04 | `POST/DELETE /api/screenings/{id}/images`, `POST …/analyze` |
| `/screening/:id` | `pages/ScreeningDetail.jsx` | UI-05 | `GET /api/screenings/{id}`, `POST/PUT …/review` |
| `/screening/:id/surat`, `/surat` | `pages/Letter.jsx`, `Letters.jsx` | UI-06 | `GET …/letter.pdf` |
| `/profil` | `pages/Profile.jsx` | UI-07 | `GET/PATCH /api/me`, `PATCH /api/me/password` |
| `/admin` | `pages/Admin.jsx` | UI-08 | `/api/admin/users*`, `/api/admin/faskes` |
| `/admin/logs` | `pages/Logs.jsx` | UI-09 | `GET /api/admin/logs` |

Catatan teknis
- Token JWT di `sessionStorage` (`src/api.js`); 401 otomatis mengembalikan ke login.
- Foto fundus bersifat privat: dimuat lewat `fetch` + `blob URL` (`useBlobUrl` di `ui.jsx`), bukan `<img src>` langsung.
- Galat API berformat `{error:{code,message,title?,field?}}`; `field` dipetakan ke kolom formulir.
- Aturan validasi klien (nama, No. RM, verifikasi dokter) **cermin** dari backend; backend tetap sumber kebenaran.
- `components/Icon.jsx`: ikon SVG (tanpa emoji).
