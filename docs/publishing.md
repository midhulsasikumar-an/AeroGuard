# Publishing — Static Frontend on GitHub Pages

The AeroGuard frontend is deployed as a static site (no backend) to:

**https://midhulsasikumar-an.github.io/AeroGuard/**

## One-time GitHub settings (required before the first deploy works)

1. **Settings → Pages → Build and deployment → Source** = **GitHub Actions**
   (not "Deploy from a branch").
2. **Settings → General → Default branch** = `Version1` (the workflow triggers
   on pushes to `Version1`).
3. **Repo visibility**: public repos get Pages free on the github.io domain.
   For a **private** repo, Pages requires GitHub Pro/Team and the URL is the
   same but serving may need enabling. The repo
   `midhulsasikumar-an/AeroGuard` is public, so no extra setting is needed.
4. Confirm **Settings → Actions → General → Workflow permissions** allows
   "Read and write permissions" or at least does not block the workflow's
   explicit `permissions:` block (the workflow declares its own scopes:
   contents read, pages write, id-token write).

## How deploys trigger

`.github/workflows/deploy-pages.yml` runs when:

- a push to `Version1` touches `frontend/**` or the workflow file itself, or
- someone clicks **Run workflow** (workflow_dispatch) on the Actions page.

Pipeline: checkout → setup-node 24 (npm cache from
`frontend/package-lock.json`) → `npm ci` in `frontend/` →
`npm run build:pages` (Vite `base=/AeroGuard/`, no sourcemaps,
`build-info.json` written into `dist/`) → upload `frontend/dist` as the Pages
artifact → deploy with `actions/deploy-pages@v4`.

Hashes, base path and routing:

- All asset and data URLs go through Vite's `base` (`/AeroGuard/`) and
  `import.meta.env.BASE_URL`.
- Routing is `HashRouter` — every route is `/#/<path>`, so no server-side
  404 handling is needed for deep links.
- `dist/build-info.json` records the git short hash (`GITHUB_SHA` in CI),
  the build date, and the data export date from
  `frontend/public/data/model_metrics.json`; the status strip shows
  "Static demo - build <hash> - data exported <date>".

## Redeploy and rollback

- **Redeploy same commit:** Actions → "Deploy frontend to GitHub Pages" →
  Run workflow (workflow_dispatch).
- **Redeploy new content:** push to `Version1` touching `frontend/**`.
- **Rollback:** find the earlier successful run in Actions, or merge/revert on
  `Version1` and push; each deploy fully replaces the Pages artifact. The
  build hash in the status strip identifies exactly what is served.

## Demo-day offline fallback

If GitHub Pages is unreachable during a demo, build and serve locally:

```powershell
cd frontend
npm ci
npm run build:pages
npx vite preview --outDir dist
# or any static file server rooted at frontend/dist
```

All data JSON ships inside `dist/data/` and fonts are self-hosted, so the
local build needs no internet. Serve under `/AeroGuard/` for identical
behavior to the published site (the Playwright check in this repo does
exactly that).

## Limitations

- **Static only.** The site displays data exported on the build date
  (`data_exported` in the status strip). There is no backend, no live
  inference, and no database. Stage 9 will introduce the real API layer.
- Re-exporting data (`ml/export/export_ui_data.py`) changes the numbers
  shown only after the next Pages deploy.
- The site is a research prototype over simulated NASA C-MAPSS data; see the
  in-app Validation & Limits page.
