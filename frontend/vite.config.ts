import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import { credoSupervisor } from './dev-supervisor.ts'

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    // Lets the UI start/restart a stopped Credo backend and the Ollama daemon.
    credoSupervisor(),
  ],
  server: {
    port: 5173,
    open: true,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
      '/health': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
      '/lake': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})
