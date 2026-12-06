# Model Artifact Policy

Applies from the `stage-4-cleanup` branch onward.

## Committed model files (ml/saved_models/)

All files in `ml/saved_models/` are under 25 MB and are committed so a fresh
clone can run local inference without retraining:

| File | Size | Contents |
|---|---|---|
| `rf_fd001.joblib` | 18.27 MB | Trained RandomForestRegressor (Stage 3) |
| `rf_fd001_meta.json` | < 0.01 MB | Hyperparameters, features, val/test metrics, `model_file_sha256` |
| `xgb_fd001.json` | 0.39 MB | Trained XGBRegressor (Stage 4, native JSON weights) |
| `xgb_fd001_meta.json` | < 0.01 MB | Search budget, hyperparameters, stability, `model_file_sha256` |

- Integrity: each meta file records the SHA-256 of its model file
  (`model_file_sha256`). Verify after clone/checkout before serving:
  `sha256sum ml/saved_models/rf_fd001.joblib` must equal the meta value.
- Size limit: do **not** commit any model file ≥ 50 MB (repo rule), and keep
  the whole directory comfortably small; today the total is ~18.7 MB.
- Format rule (aeroguard.md rule 14): models are weights + config, not pickles.
  RF remains a joblib bundle for scikit-learn compatibility; XGBoost uses its
  native JSON format. Any future model (LSTM) will be a `state_dict` + config.

## Not committed (and why)

| Path | Reason |
|---|---|
| `dataset/processed/FD001/scaler.joblib` (~0 MB) | Lives under `dataset/processed/`, which stays ignored to keep raw/processed data out of git. **A fresh clone must re-run the Stage 2 pipeline (`python -m ml.preprocessing.pipeline --subset FD001`) to regenerate scaler + processed data before inference.** This is the documented plan; if inference-without-reprocessing is ever needed, move the scaler into `ml/saved_models/` in a later change. |
| `venv/`, `frontend/dist/`, logs | Standard build artifacts. |

## If a future model file exceeds 25 MB

1. Do not commit it; keep it out of git (add a specific ignore rule if needed).
2. Document the file name, size and SHA-256 in `ml/saved_models/README.md` and
   in the model's meta JSON.
3. Provide a regeneration path (training script + seed + data version) so any
   developer can reproduce it locally, or a private release-artifact channel if
   the team agrees one is needed.
