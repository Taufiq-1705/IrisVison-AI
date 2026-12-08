import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// /api diteruskan ke backend FastAPI (lokal: http://localhost:8000; docker: http://api:8000)
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { '/api': process.env.VITE_API_TARGET || 'http://localhost:8000' } },
})
