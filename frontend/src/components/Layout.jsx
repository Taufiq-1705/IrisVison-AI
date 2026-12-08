import { NavLink, Outlet, useNavigate } from 'react-router-dom'
import Icon from './Icon.jsx'
import { useAuth } from '../auth.jsx'
import { ROLE } from '../constants.js'

const NAV = {
  admin: [['/admin', 'Administrasi Faskes', 'building'], ['/admin/logs', 'Log Aktivitas', 'clipboard'], ['/profil', 'Profil Saya', 'user']],
  petugas: [['/', 'Antrian & Riwayat', 'clipboard'], ['/profil', 'Profil Saya', 'user']],
  dokter: [['/', 'Antrian & Riwayat', 'clipboard'], ['/verifikasi', 'Verifikasi Dokter', 'check'], ['/profil', 'Profil Saya', 'user']],
}
const initials = (n) => n.replace(/^dr\.\s*/i, '').split(/\s+/).map((w) => w[0]).slice(0, 2).join('').toUpperCase()

export default function Layout() {
  const { user, faskes, logout } = useAuth()
  const nav = useNavigate()
  return (
    <div className="shell">
      <aside className="side">
        <div className="logo"><img src="/assets/emblem.webp" alt="" style={{ width: 40, height: 40, borderRadius: '50%', flex: 'none' }} />
          <div><b>IrisVision AI</b><small>CDSS V2.1 OCULAR</small></div></div>
        {user.role !== 'admin' && <button className="btn block" onClick={() => nav('/baru')}><Icon name="plus" /> Screening Baru</button>}
        {NAV[user.role].map(([to, label, icon]) => (
          <NavLink key={to} to={to} end className={({ isActive }) => 'nav' + (isActive ? ' on' : '')}><Icon name={icon} /> {label}</NavLink>))}
      </aside>
      <div className="main">
        <div className="top">
          <span className="fk"><Icon name="building" /> {faskes?.nama_faskes}</span>
          <div className="usr"><div><b>{user.nama_lengkap}</b><span className="chip">{ROLE[user.role]}</span></div>
            <div className="av">{initials(user.nama_lengkap)}</div>
            <button className="btn red sm" onClick={async () => { await logout(); nav('/login') }}>Keluar</button></div>
        </div>
        <div className="page"><Outlet /></div>
      </div>
    </div>
  )
}
