export const LVL = { rendah: 'Rendah', sedang: 'Sedang', darurat: 'Darurat' }
export const STATUS = { draft: 'Draft', menunggu_dokter: 'Menunggu Dokter', selesai: 'Selesai' }
export const ROLE = { admin: 'Admin Faskes', petugas: 'Petugas', dokter: 'Dokter' }
export const KELAS = { NORMAL: 'Normal', KATARAK: 'Katarak', DR: 'Diabetic Retinopathy', GLAUKOMA: 'Glaukoma' }
export const KELUHAN = {
  kabur_bertahap: 'Pandangan kabur bertahap', turun_mendadak: 'Penurunan penglihatan mendadak', nyeri_mata: 'Nyeri pada bola mata',
  mata_merah: 'Mata merah berulang', kilatan_tirai: 'Kilatan cahaya atau bayangan seperti tirai', floaters: 'Bintik melayang (floaters)',
  tidak_ada: 'Tidak ada keluhan mata',
}
export const fmtDate = (iso) => new Date(iso).toLocaleString('id-ID', { day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })
