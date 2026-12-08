// Halaman penanda: tampilan referensi ada di prototype (IrisVision_AI_Prototype.html), fungsi yang harus diport tertulis di bawah.
export default function Todo({ title, owner, proto, api }) {
  return (
    <div className="card" style={{ maxWidth: 760 }}>
      <div className="eyebrow">Belum diimplementasikan</div>
      <h2>{title}</h2>
      <p><b>Penanggung jawab:</b> {owner}</p>
      <p><b>Acuan prototype:</b> <code>{proto}</code> (lihat fungsi tersebut di file prototype HTML; salin markup &amp; kelas CSS-nya).</p>
      <p><b>Endpoint backend yang dipakai:</b></p>
      <ul>{api.map((a) => <li key={a}><code>{a}</code></li>)}</ul>
    </div>
  )
}
