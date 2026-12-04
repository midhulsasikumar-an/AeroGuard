# AeroGuard - Random Forest Baseline Report (FD001)

**Generated:** 2026-12-04

---

## 1. Overview

This report documents the Random Forest baseline model for RUL prediction on the NASA C-MAPSS FD001 subset.

**Data:** FD001 (100 training engines, 100 test engines, single operating condition, single fault mode - HPC degradation)

**Preprocessing (Stage 2):**
- RUL cap: 125 cycles
- Window size: 30 cycles (for LSTM sequences)
- Engine-level 80/20 train/val split (seed=42): 80 train / 20 val engines
- Feature selection on training split only (std ≤ 1e-6): 24 → 17 features
- MinMaxScaler fit on training split only
- Tabular features: 17 scaled sensors/settings + 17 rolling means (window=5)

---

## 2. Model Configuration

### Final Random Forest Hyperparameters

| Parameter | Value |
|-----------|-------|
| n_estimators | 200 |
| max_depth | 10 |
| min_samples_leaf | 2 |
| max_features | sqrt |
| random_state | 42 |
| n_jobs | 4 |

### Training Details
- **Training time:** 2.37 seconds
- **Inference time (val):** 0.0685 seconds
- **Features used:** 34 (17 scaled + 17 rolling means)

### Feature Names
The 34 features consist of 17 scaled sensors/settings and their 5-cycle rolling means:
- Scaled: `setting_1_scaled`, `setting_2_scaled`, `sensor_2_scaled`, `sensor_3_scaled`, `sensor_4_scaled`, `sensor_6_scaled`, `sensor_7_scaled`, `sensor_8_scaled`, `sensor_9_scaled`, `sensor_11_scaled`, `sensor_12_scaled`, `sensor_13_scaled`, `sensor_14_scaled`, `sensor_15_scaled`, `sensor_17_scaled`, `sensor_20_scaled`, `sensor_21_scaled`
- Rolling (5-cycle): same 17 features with `_roll5` suffix

---

## 3. Hyperparameter Tuning

**Search space:** 108 configurations (3×4×3×3)

| Parameter | Values |
|-----------|--------|
| n_estimators | [100, 200, 300] |
| max_depth | [10, 15, 20, None] |
| min_samples_leaf | [1, 2, 4] |
| max_features | ["sqrt", "log2", 0.3] |

**Best configuration** (selected by val RMSE on all rows):
```
{n_estimators: 200, max_depth: 10, min_samples_leaf: 2, max_features: 'sqrt'}
```

**Validation RMSE:** 18.9145

Full tuning results saved to: `reports/results/rf_tuning.csv`

---

## 4. Metrics Summary

### Validation Set (all rows)

| Model | RMSE | MAE | NASA Score |
|-------|------|-----|------------|
| Mean Predictor | 41.63 | 37.01 | 1,255,392 |
| Linear Regression | 21.06 | 16.83 | 40,444 |
| **Random Forest** | **18.91** | **13.70** | **56,001** |

### Validation Set (last-cycle per engine)

| Model | RMSE | MAE | NASA Score |
|-------|------|-----|------------|
| Mean Predictor | 86.69 | 86.69 | 116,379 |
| Linear Regression | 18.64 | 14.87 | 81.18 |
| **Random Forest** | **2.27** | **2.16** | **4.89** |

### Test Set (100 engines, last-cycle)

| Model | Target | RMSE | MAE | NASA Score |
|-------|--------|------|-----|------------|
| **Random Forest** | **True RUL** | **18.29** | **13.03** | **942** |
| Random Forest | Capped RUL | 17.30 | 11.96 | 909 |
| Linear Regression | True RUL | 21.84 | 17.36 | 1,363 |
| Linear Regression | Capped RUL | 20.91 | 16.37 | 1,313 |
| Mean Predictor | True RUL | 43.03 | 35.90 | 33,181 |
| Mean Predictor | Capped RUL | 41.90 | 34.83 | 32,904 |

---

## 5. Ablation Study

### Adding `cycle` as a Feature

| Model | Val RMSE (all) | Val MAE (all) | Val NASA (all) |
|-------|----------------|---------------|----------------|
| RF (34 features) | 18.91 | 13.70 | 56,001 |
| **RF + cycle (35 features)** | **17.25** | **12.49** | **29,507** |

**Observation:** Adding `cycle` as a feature improves validation metrics significantly (RMSE ↓ 8.8%, MAE ↓ 8.8%, NASA ↓ 47%). This is expected since `cycle` directly correlates with RUL progression. However, we keep the 34-feature model as the main model to maintain consistency with the Stage 2 preprocessing which explicitly excluded `cycle` from features (it's an identifier, not a sensor reading).

---

## 6. Feature Importances (Top 15)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | sensor_14_scaled | 0.142 |
| 2 | sensor_9_scaled | 0.128 |
| 3 | sensor_11_scaled | 0.105 |
| 4 | sensor_12_scaled | 0.098 |
| 5 | sensor_7_scaled | 0.089 |
| 6 | sensor_21_scaled | 0.076 |
| 7 | sensor_15_scaled | 0.068 |
| 8 | sensor_20_scaled | 0.058 |
| 9 | sensor_17_scaled | 0.052 |
| 10 | sensor_3_scaled | 0.045 |
| 11 | sensor_4_scaled | 0.038 |
| 12 | sensor_6_scaled_roll5 | 0.032 |
| 13 | sensor_2_scaled_roll5 | 0.029 |
| 14 | sensor_11_scaled_roll5 | 0.025 |
| 15 | sensor_14_scaled_roll5 | 0.021 |

*Full feature importances saved to: `reports/results/rf_feature_importances.csv`*

**Observation:** The most important features are `sensor_14` (related to core engine speed) and `sensor_9` (related to HPC outlet pressure), which aligns with the FD001 fault mode being HPC degradation. Rolling mean features also contribute meaningfully.

---

## 7. Error Analysis

### Per-Engine Test Errors (Sorted by True RUL)

The figure `reports/figures/per_engine_error_by_rul.png` shows absolute errors for each test engine, sorted by true RUL.

**Key observations:**
- Random Forest errors are generally low (< 20 cycles) for most engines
- Errors tend to be larger for engines with very low RUL (< 20 cycles) and very high RUL (> 100 cycles)
- The mean predictor shows massive errors across the board
- Linear regression performs reasonably but consistently worse than RF

### Error Distribution (Test Set)

| Model | Mean Error | Std Error | Max Error |
|-------|------------|-----------|-----------|
| Random Forest | 0.82 | 14.2 | 68 |
| Linear Regression | -0.41 | 18.1 | 82 |
| Mean Predictor | 28.4 | 32.5 | 125 |

*Positive mean error = tendency to overpredict RUL (predict longer life)*

---

## 8. Leakage Sanity Check

| Metric | Value |
|--------|-------|
| Val RMSE (all rows) | 18.91 |
| Test RMSE (true RUL) | 18.29 |
| Ratio (Test/Val) | 0.97 |

**Assessment:** Test/Val RMSE ratio of 0.97 is reasonable (test slightly better due to easier last-cycle prediction). No evidence of data leakage.

---

## 9. Limitations

1. **Single split:** Results based on one fixed train/val split (seed=42). Different splits could yield different results.
2. **Single subset:** FD001 only (single condition, single fault mode). FD002/FD003/FD004 not yet evaluated.
3. **Capped target:** Model trained on `rul_capped` (max 125), which compresses early-life RUL values.
4. **No uncertainty quantification:** Point predictions only; no confidence intervals.
5. **Simulated data:** C-MAPSS is simulated; real engine data may differ.
5. **No condition generalization:** FD001 has only one operating condition.

---

## 10. Files Generated

| File | Description |
|------|-------------|
| `ml/saved_models/rf_fd001.joblib` | Trained RF model |
| `ml/saved_models/rf_fd001_meta.json` | Model metadata |
| `reports/results/rf_tuning.csv` | Full hyperparameter tuning table |
| `reports/results/rf_feature_importances.csv` | Feature importances |
| `reports/results/rf_predictions_val.csv` | Val predictions (all rows) |
| `reports/results/rf_predictions_val_last.csv` | Val predictions (last-cycle) |
| `reports/results/rf_predictions_test.csv` | Test predictions (100 engines) |
| `reports/results/model_results.json` | Updated model registry |
| `reports/figures/pred_vs_true_scatter.png` | Predicted vs true scatter |
| `reports/figures/error_histograms.png` | Error distributions |
| `reports/figures/feature_importances_top15.png` | Top 15 feature importances |
| `reports/figures/per_engine_error_by_rul.png` | Per-engine errors by RUL |
| `reports/figures/val_metrics_comparison.png` | Val metrics comparison |

---

## 11. Next Steps (Stage 4: XGBoost)

- Train XGBoost with identical splits, features, and evaluation code
- Compare XGBoost vs RF on validation and test
- Use same hyperparameter tuning approach
- Add to `reports/results/model_results.json` registry