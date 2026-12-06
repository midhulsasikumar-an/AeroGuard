# XGBoost Report — FD001 (Stage 4)

## 1. Search budget (honest reporting)

- **XGBoost search: 40 random configurations** (seed 42) with `learning_rate` fixed at
  0.05, up to 1000 trees, and the number of trees chosen automatically by
  **early stopping (30 rounds) on the validation set**. The best config was selected by
  val RMSE on all rows.
- **Random Forest (Stage 3) used a 108-config exhaustive grid search.**
- **These search budgets are NOT comparable** (40 random configs with early stopping
  vs. 108-config grid). No claim of equal tuning effort is made.
- A partial exhaustive-grid exploration (1,728 completed configs, including the full
  `n_estimators=100` block and parts of 200/300) ran before this random search and was
  **ABORTED per scope decision**; its results are archived in
  `reports/results/xgb_tuning_aborted_grid.csv` and were **NOT used to pick the final
  model**.
- **Validation is used for both early stopping and model selection**, so reported val
  metrics may be slightly optimistic. **The test set was untouched** until the final
  evaluation in `evaluate_test.py` (XGBoost contacted the test set exactly once).

## 2. Data and features

- Same Stage 2 preprocessing and splits as the RF baseline (80/20 by engine, seed 42).
- 34 features: 17 scaled sensor/settings columns + 17 rolling means.
- Target: `rul_capped` (cap = 125).
- Train: 16,445 rows / Val: 4,186 rows / Test: 100 engines (last-cycle rows).

## 3. Chosen hyperparameters

| Parameter | Value |
|---|---|
| max_depth | 6 |
| min_child_weight | 3 |
| subsample | 0.8 |
| colsample_bytree | 0.6 |
| reg_lambda | 5.0 |
| learning_rate | 0.05 (fixed) |
| **n_estimators (chosen by early stopping on val)** | **67** |

Model file: `ml/saved_models/xgb_fd001.json` — **0.39 MB** (well under the 50 MB limit).
`tree_method="hist"`, `n_jobs=3`, `random_state=42`.

## 4. Validation metrics

| Metric | Val all rows | Val last-cycle |
|---|---|---|
| RMSE | 19.0489 | 5.9274 |
| MAE | 14.1305 | 5.9096 |
| NASA score | 54,841.6 | 16.1530 |

> **Note on val last-cycle:** every val last-cycle RUL target is **0** by construction
> (the capped target reaches 0 at each engine's final cycle), so last-cycle metrics
> measure proximity to 0, not general RUL accuracy.

**Stability (5 seeds: 42, 1, 2, 3, 4; final config, n_estimators=67):**
val RMSE = **19.0901 ± 0.0428**, val last-cycle RMSE = **5.9895 ± 0.0576**
(mean ± std, ddof=1). Variance across seeds is small.

**Ablation (adding `cycle` as a 35th feature — *not* the main model; `cycle` is an
identifier, not a sensor):** val RMSE = 17.4892 (vs. 19.0489 without), val last-cycle
RMSE = 6.2382. Labelled as an ablation only.

## 5. Test set results (100 engines, last-cycle) — evaluated once

| Model | Target | RMSE | MAE | NASA |
|---|---|---|---|---|
| RandomForest | True RUL | **18.2911** | 13.0262 | 942.12 |
| **XGBoost** | **True RUL** | **18.3433** | 13.0612 | 1038.71 |
| LinearRegression | True RUL | 21.8383 | 17.3623 | 1363.46 |
| Mean predictor | True RUL | 43.0308 | 35.9000 | 33,181.36 |
| RandomForest | Capped RUL | **17.2952** | 11.9562 | 909.30 |
| **XGBoost** | **Capped RUL** | **17.3488** | 11.9912 | 1006.00 |
| LinearRegression | Capped RUL | 20.9063 | 16.3718 | 1312.99 |
| Mean predictor | Capped RUL | 41.9010 | 34.8300 | 32,903.65 |

### Paired bootstrap: RF vs XGBoost (test RMSE vs true RUL)

- Method: paired resampling of the 100 test engines, **1,000 resamples, seed 42**,
  95% percentile interval.
- Difference (RMSE_RF − RMSE_XGB) = **−0.0522**
- 95% CI: **[−0.4865, +0.4349]**
- **The interval includes 0 → no clear difference between RF and XGBoost** on this
  test set. XGBoost's small nominal advantage/disadvantage is within noise.

## 6. Interpretation

1. **XGBoost ≈ Random Forest.** Both tree ensembles reach test RMSE ≈ 18.3 vs true
   RUL, and the paired bootstrap finds no clear difference. The Linear baseline
   (21.84) and Mean predictor (43.03) are clearly worse.
2. **Early stopping chose 67 trees** (out of a 1000-tree budget) at lr=0.05 — the
   model is small (0.39 MB) and fast (~0.8 s to train).
3. **Val used for early stopping + selection** means val numbers are optimistic;
   the honest estimate of generalization is the test row above.
4. The aborted 1,728-config exhaustive grid had found a comparable best val RMSE
   (19.0358) — consistent with the random search result, but that grid was not used
   for the final choice, per the Stage 4 scope decision.

## 7. Artifacts

| File | Description |
|---|---|
| `ml/saved_models/xgb_fd001.json` | Final XGBoost model (0.39 MB) |
| `ml/saved_models/xgb_fd001_meta.json` | Metadata incl. search budget, stability, SHA-256 |
| `reports/results/xgb_tuning.csv` | 40 random-search rows (incremental, resume-safe) |
| `reports/results/xgb_tuning_aborted_grid.csv` | Archived 1,728-row exhaustive grid (NOT used) |
| `reports/results/xgb_predictions_val.csv` / `_val_last.csv` | Val predictions |
| `reports/results/xgb_predictions_test.csv` | Test predictions |
| `reports/results/xgb_feature_importances.csv` | Gain-based importances |
| `reports/results/xgb_stability.csv` | 5-seed stability rows |
| `reports/figures/pred_vs_true_scatter.png` | incl. XGBoost panel |
| `reports/figures/error_histograms.png` | incl. XGBoost panel |
| `reports/figures/feature_importances_top15.png` | RF importances (unchanged) |
| `reports/figures/per_engine_error_by_rul.png` | incl. XGBoost row |
| `reports/figures/val_metrics_comparison.png` | incl. XGBoost bar |
