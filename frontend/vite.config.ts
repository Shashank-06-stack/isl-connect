import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const BACKEND = process.env.ISL_BACKEND ?? 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': BACKEND,
      '/assets/signs': BACKEND,
      '/ws': { target: BACKEND.replace(/^http/, 'ws'), ws: true },
    },
  },
  build: { assetsDir: 'static', outDir: 'dist', emptyOutDir: true },
})
