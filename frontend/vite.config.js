import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/predict':          'http://localhost:8000',
      '/batch_predict':    'http://localhost:8000',
      '/pipeline_run':     'http://localhost:8000',
      '/pipeline_run_sse': 'http://localhost:8000',
      '/metrics':          'http://localhost:8000',
      '/health':           'http://localhost:8000',
    },
  },
})
