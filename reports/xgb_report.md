# XGBoost Report — FD001 (Stage 4)

## 1. Search budget (honest reporting)

- **XGBoost search: 40 random configurations** (seed 42) with `learning_rate` fixed at
  0.05, up to 1000 trees, and the number of trees chosen automatically by
  **early stopping (30 rounds) on the validation set**. The best config was selected by
  val RMSE on all rows.
- **Random Forest (Stage 3) used a 108-config exhaustive grid search.**
- **These search budgets are NOT comparable** (40 random configs with early stopping
  vs. 108-config grid). No claim of equal tuning effort is made.
- **A full exhaustive grid (3×4×4×2×2×3×3 = 1,728 configs) was run first and
  COMPLETED**; its results are kept in `reports/results/xgb_tuning_full_grid.csv`.
  **The final model was NOT selected from it** — it comes from the 40-config random
  search with early stopping below. **Disclosure:** the random-search ranges
  (max_depth [3,4,5,6,8], min_child_weight [1,3,5,10], subsample [0.7,0.8,1.0],
  colsample_bytree [0.6,0.8,1.0], reg_lambda [1,5,10,20]) were chosen **after seeing
  part of the grid results**, so the two searches are not independent.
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
4. The full 1,728-config exhaustive grid found a best val RMSE of 19.0358
   (`n_estimators=100, max_depth=6, learning_rate=0.05, subsample=0.8,
   colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0`) — very close to the
   random search's 19.0489. The final model was **not** selected from the grid;
   see the sensitivity comparison below.

## 2b. Sensitivity check: full grid vs random search (comparison only)

Computed from `reports/results/xgb_tuning_full_grid.csv` (1,728 rows) and
`reports/results/xgb_tuning.csv` (40 rows); script:
`reports/results/sensitivity_check.py`. No model was retrained or changed.

| Search | Best val RMSE (all rows) | Best config |
|---|---|---|
| Full grid (1,728) | **19.0358** | n_estimators=100, max_depth=6, lr=0.05, subsample=0.8, colsample=0.8, mcw=1, lambda=1.0 |
| Random search (40) | **19.0489** | max_depth=6, mcw=3, subsample=0.8, colsample=0.6, lambda=5.0, 67 trees (early stopping) |

- **Percentile rank of the chosen config among the 1,728 grid configs: 99.9**
  (1,726 grid configs worse, 2 better; gap to grid best = **+0.0131 RMSE**).
- **Are the two val RMSEs measured identically?** The **number is computed
  identically**: both use the same 4,186-row validation set (Stage 2 split) and
  the same RMSE formula (`sqrt(mean((y_true − y_pred)²))` from
  `ml/evaluation/metrics.py`) over all val rows. The **protocol differs**: the
  grid fitted fixed tree counts (100/200/300) with val used for selection only,
  while the random search let val also choose the number of trees (early
  stopping, patience 30) before selection. The random-search val RMSE therefore
  carries a slightly stronger optimistic bias (val influences both tree count
  and config choice), and the two CSVs are not apples-to-apples in tree-count
  policy. Given the 0.0131 RMSE gap (~0.07%), both searches agree that
  performance saturates around val RMSE ≈ 19.0 for this feature set.

## 7. Artifacts

| File | Description |
|---|---|
| `ml/saved_models/xgb_fd001.json` | Final XGBoost model (0.39 MB) |
| `ml/saved_models/xgb_fd001_meta.json` | Metadata incl. search budget, stability, SHA-256 |
| `reports/results/xgb_tuning.csv` | 40 random-search rows (incremental, resume-safe) |
| `reports/results/xgb_tuning_full_grid.csv` | Full 1,728-config exhaustive grid (completed first; NOT used for selection) |
| `reports/results/xgb_predictions_val.csv` / `_val_last.csv` | Val predictions |
| `reports/results/xgb_predictions_test.csv` | Test predictions |
| `reports/results/xgb_feature_importances.csv` | Gain-based importances |
| `reports/results/xgb_stability.csv` | 5-seed stability rows |
| `reports/figures/pred_vs_true_scatter.png` | incl. XGBoost panel |
| `reports/figures/error_histograms.png` | incl. XGBoost panel |
| `reports/figures/feature_importances_top15.png` | RF importances (unchanged) |
| `reports/figures/per_engine_error_by_rul.png` | incl. XGBoost row |
| `reports/figures/val_metrics_comparison.png` | incl. XGBoost bar |
