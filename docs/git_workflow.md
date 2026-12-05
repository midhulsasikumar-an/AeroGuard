# Git Workflow

This document defines the branch strategy and merge rules for AeroGuard.

## Branch Structure

| Branch | Purpose | Protection |
|--------|---------|------------|
| `main` | **Frozen snapshot** — the initial commit that represents the project state at the end of Stage 3. Never committed to or pushed again. | Local pre-push hook blocks pushes to `main` unless `ALLOW_MAIN_PUSH=1`. |
| `Version1` | **Integration branch** — only successful, tested work is merged here. All PRs target `Version1`. | Push allowed; merges use `--no-ff`. |
| `stage-4-xgboost`, `ui-3-evidence`, etc. | **Working branches** — created from `Version1` for each stage/task. | Force-push allowed locally; never pushed to `main`. |

## Workflow

```
main (frozen snapshot)
  └── Version1 (integration)
        ├── stage-4-xgboost → PR → Version1
        ├── ui-3-evidence   → PR → Version1
        └── ...             → PR → Version1
```

1. All new work starts from `Version1`.
2. Work is done on a feature branch (e.g., `stage-4-xgboost`).
3. When the feature is complete, open a PR to `Version1`.
4. The PR must pass the **Success Checklist** (see below).
5. Merge with `--no-ff` into `Version1`.
6. `main` is never touched again.

## Success Checklist (ALL must pass before merging to Version1)

- [ ] **Tests pass**: `python -m pytest -q` (all green)
- [ ] **Frontend build passes**: `npm run build` in `frontend/` (if UI work)
- [ ] **Browser console clean**: No errors/warnings on every route (UI work only)
- [ ] **Evidence exists**: Report files, metrics, figures, registry entries created
- [ ] **aeroguard.md updated**: Progress Log entry added with real date, files changed, metrics, decisions
- [ ] **No file over 50 MB**: `git ls-files` + history check confirms
- [ ] **No secrets or raw data**: `kaggle.json`, `.env`, API keys, passwords absent; `CMAPSSData/`, `dataset/raw/`, `dataset/processed/` in `.gitignore`
- [ ] **Working tree clean**: `git status` shows nothing uncommitted
- [ ] **aeroguard.md updated**: Progress Log entry with real date, files changed, metrics, decisions

## Merge Rules

- Merge with `--no-ff` to preserve branch topology.
- Only merge when **ALL** checklist items pass.
- Failed work is **not merged**; close the PR and discard the branch.
- No direct commits to `Version1`; all changes come via PR.

## Local Pre-push Hook (main freeze)

A local Git hook at `.git/hooks/pre-push` blocks any push to `main` unless the environment variable `ALLOW_MAIN_PUSH=1` is set.

The hook is **local only** (not tracked in the repo). It reads ref lines from stdin and exits with code 1 for `main` pushes, 0 for others.

To override (e.g., to push the initial snapshot), run:

```bash
ALLOW_MAIN_PUSH=1 git push -u origin main
```

## Tagging

Each frozen snapshot on `main` is tagged:

```
snapshot-<YYYY-MM-DD>
```

Tags are pushed with `git push origin <tagname>`.

## Remote

- `origin`: https://github.com/midhulsasikumar-an/AeroGuard.git
- No tokens in URLs. Authentication via SSH key or GitHub CLI.

## Notes

- The pre-push hook is **local only** (`.git/hooks/pre-push`) and not committed to the repo. Each developer must install it.
- `kaggle.json` and `.env` are in `.gitignore`. Never commit credentials.
- Large files (>50 MB) are not committed. Use `ml/saved_models/` for model artifacts (under 50 MB).
- Frontend build output (`frontend/dist/`) and `node_modules/` are in `.gitignore`.