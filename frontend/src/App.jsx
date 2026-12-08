import { Navigate, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout.jsx'
import { useAuth } from './auth.jsx'
import Login from './pages/Login.jsx'
import Queue from './pages/Queue.jsx'
import Todo from './pages/Todo.jsx'

function Protected({ roles, children }) {
  const { user, ready } = useAuth()
  if (!ready) return null
  if (!user) return <Navigate to="/login" replace />
  if (roles && !roles.includes(user.role)) return <Navigate to={user.role === 'admin' ? '/admin' : '/'} replace />
  return children
}

export default function App() {
  const { user } = useAuth()
  return (
    <Routes>
      <Route path="/login" element={user ? <Navigate to={user.role === 'admin' ? '/admin' : '/'} replace /> : <Login />} />
      <Route element={<Protected><Layout /></Protected>}>
        <Route path="/" element={<Protected roles={['petugas', 'dokter']}><Queue /></Protected>} />
        <Route path="/baru" element={<Protected roles={['petugas', 'dokter']}><Todo title="Screening Baru (UI-03/UI-04)" owner="Frontend (Alodia) + Integrasi (Rafi)" proto="newScreening → step1() → pick()/sample() → analyze()"
          api={['GET /api/patients?nama=&no_rm=', 'POST /api/screenings', 'POST /api/screenings/{id}/images (multipart: sisi_mata, file)', 'POST /api/screenings/{id}/analyze']} /></Protected>} />
        <Route path="/screening/:id" element={<Protected roles={['petugas', 'dokter']}><Todo title="Ringkasan Pasien & Verifikasi (UI-05)" owner="Frontend (Alodia)" proto="viewScreening, saveReview"
          api={['GET /api/screenings/{id}', 'GET {file_url} (fetchBlobUrl)', 'POST /api/screenings/{id}/review (dokter)', 'GET /api/screenings/{id}/letter.pdf']} /></Protected>} />
        <Route path="/verifikasi" element={<Protected roles={['dokter']}><Todo title="Verifikasi Dokter" owner="Frontend" proto="viewVerif" api={['GET /api/screenings?status=menunggu_dokter']} /></Protected>} />
        <Route path="/profil" element={<Todo title="Profil & Ubah Kata Sandi (UI-07)" owner="Frontend" proto="viewProfile" api={['GET/PATCH /api/me', 'PATCH /api/me/password']} />} />
        <Route path="/admin" element={<Protected roles={['admin']}><Todo title="Administrasi Faskes (UI-08)" owner="Frontend" proto="viewAdmin" api={['GET/POST/PATCH /api/admin/users', 'POST /api/admin/users/{id}/reset-password', 'GET/PUT /api/admin/faskes']} /></Protected>} />
        <Route path="/admin/logs" element={<Protected roles={['admin']}><Todo title="Log Aktivitas (UI-09)" owner="Frontend" proto="viewLogs" api={['GET /api/admin/logs']} /></Protected>} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}
