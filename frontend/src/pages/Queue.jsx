import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api.js'
import { LevelBadge, StatusBadge } from '../components/Badges.jsx'
import { KELAS, fmtDate } from '../constants.js'

// Port dari viewQueue() di prototype. TODO(Frontend): tambah filter tanggal, tombol CSV (dokter), pita 'Darurat' berwarna.
export default function Queue() {
  const [sum, setSum] = useState(null)
  const [rows, setRows] = useState({ items: [], total: 0 })
  const [flt, setFlt] = useState({ q: '', level: '', status: '', page: 1 })
  const [loading, setLoading] = useState(true)
  const [err, setErr] = useState('')

  const load = useCallback(() => {
    const p = new URLSearchParams({ page: flt.page, page_size: 10 })
    ;['q', 'level', 'status'].forEach((k) => flt[k] && p.set(k, flt[k]))
    setLoading(true)
    Promise.all([api('/api/screenings/summary'), api('/api/screenings?' + p)])
      .then(([s, r]) => { setSum(s); setRows(r); setErr('') })
      .catch((e) => setErr(e.message)).finally(() => setLoading(false))
  }, [flt])
  useEffect(load, [load])

  return (
    <>
      <div className="eyebrow">Pusat layanan oftalmologi • Triage real-time</div>
      <h1>Antrian &amp; Riwayat Screening</h1>
      {sum && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: 14, margin: '14px 0' }}>
          <div className="card"><div className="small">PERLU TINDAKAN KLINIS</div><h2>{sum.menunggu_dokter} Pasien</h2></div>
          <div className="card"><div className="small">SEGERA TANGANI / RUJUK</div><h2>{sum.darurat_menunggu} Pasien</h2></div>
          <div className="card"><div className="small">SESI HARI INI</div><h2>{sum.selesai_hari_ini} Pasien</h2></div>
        </div>)}
      <div className="card" style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 12 }}>
        <input className="inp" style={{ maxWidth: 280 }} placeholder="Cari nama pasien atau no. RM" value={flt.q} onChange={(e) => setFlt({ ...flt, q: e.target.value, page: 1 })} />
        <select className="inp" style={{ maxWidth: 160 }} value={flt.level} onChange={(e) => setFlt({ ...flt, level: e.target.value, page: 1 })}>
          <option value="">Semua risiko</option><option value="rendah">Rendah</option><option value="sedang">Sedang</option><option value="darurat">Darurat</option></select>
        <select className="inp" style={{ maxWidth: 180 }} value={flt.status} onChange={(e) => setFlt({ ...flt, status: e.target.value, page: 1 })}>
          <option value="">Semua status</option><option value="draft">Draft</option><option value="menunggu_dokter">Menunggu Dokter</option><option value="selesai">Selesai</option></select>
      </div>
      {err && <div className="alert a-err">{err}</div>}
      <div className="card" style={{ overflow: 'auto' }}>
        <table className="t">
          <thead><tr><th>Waktu</th><th>Nama Pasien</th><th>Hasil AI</th><th>Level</th><th>Status</th><th>Pembuat</th><th /></tr></thead>
          <tbody>
            {!loading && rows.items.length === 0 && <tr><td colSpan="7" className="small">Belum ada screening. Klik “+ Screening Baru”.</td></tr>}
            {rows.items.map((r) => (
              <tr key={r.screening_id}>
                <td>{fmtDate(r.created_at)}</td>
                <td><b>{r.patient.nama_pasien}</b>{r.patient.no_rm && <div className="small mono">{r.patient.no_rm}</div>}</td>
                <td>{r.hasil.map((h) => <div key={h.sisi}>{h.sisi}: {KELAS[h.kelas]} ({(h.confidence * 100).toFixed(1)}%)</div>)}{r.hasil.length === 0 && <span className="small">Belum dianalisis</span>}</td>
                <td><LevelBadge level={r.level_final || r.level_otomatis} /></td>
                <td><StatusBadge status={r.status} /></td>
                <td>{r.dibuat_oleh}</td>
                <td><Link className="btn sm" to={`/screening/${r.screening_id}`}>Buka ›</Link></td>
              </tr>))}
          </tbody>
        </table>
        <div className="small" style={{ marginTop: 10, display: 'flex', justifyContent: 'space-between' }}>
          <span>Total {rows.total} screening</span>
          <span>
            <button className="btn sec sm" disabled={flt.page <= 1} onClick={() => setFlt({ ...flt, page: flt.page - 1 })}>‹</button>{' '}
            Hal. {flt.page}{' '}
            <button className="btn sec sm" disabled={flt.page * 10 >= rows.total} onClick={() => setFlt({ ...flt, page: flt.page + 1 })}>›</button>
          </span>
        </div>
      </div>
    </>
  )
}
