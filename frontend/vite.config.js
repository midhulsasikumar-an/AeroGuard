import react from '@vitejs/plugin-react'
import { execSync } from 'node:child_process'
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { defineConfig } from 'vite'

// Write public/build-info.json at build time so the status strip can show
// real provenance: git short hash (or GITHUB_SHA in CI), build date, and the
// data export date read from the provenance JSON.
function buildInfo() {
  return {
    name: 'aeroguard-build-info',
    closeBundle() {
      let hash = 'unknown'
      try {
        hash = process.env.GITHUB_SHA
          ? String(process.env.GITHUB_SHA).slice(0, 7)
          : execSync('git rev-parse --short HEAD', { encoding: 'utf8' }).trim()
      } catch {
        hash = 'unknown'
      }
      let dataExported = 'unknown'
      try {
        const metrics = JSON.parse(
          readFileSync(resolve(__dirname, 'public/data/model_metrics.json'), 'utf8'),
        )
        if (metrics.exported_at) {
          dataExported = String(metrics.exported_at).slice(0, 10)
        }
      } catch {
        dataExported = 'unknown'
      }
      const info = {
        git_hash: hash,
        build_date: new Date().toISOString(),
        data_exported: dataExported,
      }
      mkdirSync(resolve(__dirname, 'dist'), { recursive: true })
      writeFileSync(
        resolve(__dirname, 'dist/build-info.json'),
        JSON.stringify(info, null, 2),
      )
    },
  }
}

// Base path: GitHub Pages serves the site under /AeroGuard/. Set VITE_BASE
// for the pages build (see "build:pages" script); defaults to "/" for dev.
// https://vite.dev/config/
export default defineConfig({
  base: process.env.VITE_BASE || '/',
  plugins: [react(), buildInfo()],
  build: {
    // No source maps in production builds (keeps dist small; no local paths).
    sourcemap: false,
  },
})

