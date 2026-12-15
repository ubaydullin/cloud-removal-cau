import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  worker: { format: 'es' },               // the map worker is an ES module
  build: { chunkSizeWarningLimit: 1300 }, // the map library is one lazy chunk
})
