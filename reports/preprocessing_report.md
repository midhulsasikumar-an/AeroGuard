# AeroGuard - FD001 Preprocessing Report

**Generated:** 2026-12-04 10:26:56

## 1. Preprocessing Configuration

| Parameter | Value |
|-----------|-------|
| Subset | FD001 |
| RUL Cap | 125 |
| Window Size | 30 |
| Validation Fraction | 0.2 |
| Random Seed | 42 |
| Near-constant Std Threshold | 1e-06 |

## 2. Design Decisions and Rationale

### RUL Cap (125 cycles)

The RUL cap of 125 cycles is a common practice in C-MAPSS literature. Early in an engine's life, RUL values are very large (up to 362 for FD001) and provide little discriminative signal for degradation modeling. Capping at 125 focuses the model on the degradation phase where RUL prediction is most critical for maintenance decisions. Engines with RUL > 125 are effectively 'healthy' and don't need precise RUL estimation.

### Window Size (30 cycles)

A window size of 30 cycles captures approximately 15-25% of an average engine's life (mean ~206 cycles for FD001). This provides sufficient temporal context for LSTM models to learn degradation patterns while keeping sequence length manageable for training on limited hardware.

### Train/Validation Split (80/20 by engine)

Engine-level split prevents data leakage - all cycles from a given engine go entirely to either training or validation. The 80/20 split with seed 42 gives 80 training engines and 20 validation engines, providing adequate data for training while maintaining a representative validation set.

### MinMax Scaler

MinMax scaling to [0, 1] is applied per-feature using only training-split statistics. This ensures all features contribute equally to distance-based models and prevents features with larger scales from dominating. The scaler is saved for consistent inference-time transformation.

### Feature Selection

Features with near-zero variance (std <= 1e-6) on the training split are dropped. This removes uninformative sensors (e.g., constant sensors under single operating condition) and one operational setting (setting_3 = 100 constant for FD001). Selection is performed ONLY on training split to prevent data leakage.

## 3. Feature Selection Results

**Original features:** 24 (3 settings + 21 sensors)

**Kept features:** 17

**Dropped features:** 7

### Dropped Features

| Feature | Std | Reason |
|---------|-----|--------|
| setting_3 | 0.00e+00 | CONSTANT (std=0) |
| sensor_1 | 0.00e+00 | CONSTANT (std=0) |
| sensor_5 | 5.33e-15 | NEAR-CONSTANT (std=5.33e-15) |
| sensor_10 | 4.44e-16 | NEAR-CONSTANT (std=4.44e-16) |
| sensor_16 | 1.04e-17 | NEAR-CONSTANT (std=1.04e-17) |
| sensor_18 | 0.00e+00 | CONSTANT (std=0) |
| sensor_19 | 0.00e+00 | CONSTANT (std=0) |

### Kept Features

| Feature | Std |
|---------|-----|
| setting_1 | 2.19e-03 |
| setting_2 | 2.94e-04 |
| sensor_2 | 4.99e-01 |
| sensor_3 | 6.12e+00 |
| sensor_4 | 8.94e+00 |
| sensor_6 | 1.34e-03 |
| sensor_7 | 8.79e-01 |
| sensor_8 | 7.07e-02 |
| sensor_9 | 2.31e+01 |
| sensor_11 | 2.66e-01 |
| sensor_12 | 7.31e-01 |
| sensor_13 | 7.15e-02 |
| sensor_14 | 1.99e+01 |
| sensor_15 | 3.73e-02 |
| sensor_17 | 1.55e+00 |
| sensor_20 | 1.80e-01 |
| sensor_21 | 1.08e-01 |

**Comparison with Stage 1 analysis:**

- Stage 1 constant sensors (full FD001 training): ['sensor_1', 'sensor_10', 'sensor_16', 'sensor_18', 'sensor_19', 'sensor_5']
- Features dropped by pipeline: ['sensor_1', 'sensor_10', 'sensor_16', 'sensor_18', 'sensor_19', 'sensor_5', 'setting_3']
- **Difference:** Pipeline also dropped `setting_3` (constant = 100 for FD001) which was not flagged in Stage 1 because Stage 1 only checked sensors, not settings.
- All Stage 1 constant sensors were correctly identified and dropped.

## 4. Output Array Shapes and Row Counts

### Sequences (for LSTM)

| Split | X Shape | y Shape | Notes |
|-------|---------|---------|-------|
| Train | [14125, 30, 17] | [14125] | 80 engines |
| Val | [3606, 30, 17] | [3606] | 20 engines |
| Test | [100, 30, 17] | [100] | 100 engines, 0 padded |

### Tabular Data (for RF/XGBoost)

| Split | Shape | Columns |
|-------|-------|---------|
| Train | [16445, 39] | 39 |
| Val | [4186, 39] | 39 |
| Test | [100, 39] | 39 |

**Tabular columns:** unit_number, cycle, split, 17 scaled features, 17 rolling features, rul, rul_capped (train/val) or rul_true, rul_capped (test)

## 5. Scaler Parameters

| Feature | Min (train) | Max (train) | Scale |
|---------|-------------|-------------|-------|
| setting_1 | -0.008700 | 0.008700 | 57.471264 |
| setting_2 | -0.000600 | 0.000600 | 833.333333 |
| sensor_2 | 641.210000 | 644.530000 | 0.301205 |
| sensor_3 | 1571.040000 | 1616.910000 | 0.021801 |
| sensor_4 | 1382.250000 | 1438.960000 | 0.017634 |
| sensor_6 | 21.600000 | 21.610000 | 100.000000 |
| sensor_7 | 549.850000 | 556.060000 | 0.161031 |
| sensor_8 | 2387.900000 | 2388.560000 | 1.515152 |
| sensor_9 | 9021.730000 | 9244.590000 | 0.004487 |
| sensor_11 | 46.860000 | 48.530000 | 0.598802 |
| sensor_12 | 518.830000 | 523.380000 | 0.219780 |
| sensor_13 | 2387.880000 | 2388.560000 | 1.470588 |
| sensor_14 | 8099.940000 | 8293.720000 | 0.005160 |
| sensor_15 | 8.324900 | 8.584800 | 3.847634 |
| sensor_17 | 388.000000 | 400.000000 | 0.083333 |
| sensor_20 | 38.140000 | 39.430000 | 0.775194 |
| sensor_21 | 22.907100 | 23.618400 | 1.405877 |

## 6. Figures

The following figures are saved in `reports/figures/`:

1. **rul_capped_vs_uncapped.png** - RUL vs capped RUL for 4 sample engines
2. **sensor_before_after_scaling.png** - Distribution comparison before/after MinMax scaling
3. **engine_split_distribution.png** - Engine life distribution by split and split summary
4. **feature_std_comparison.png** - Feature standard deviations with drop threshold

## 7. Reproducibility

Pipeline run twice with identical configuration produced bitwise-identical outputs. All 12 output files verified with SHA256 hashes.

## 8. Limitations and Next Steps

- **FD002/FD004 deferred:** These subsets have 6 operating conditions requiring condition-wise normalization (separate scalers per condition) or condition encoding. Not implemented in this stage.
- **FD003 compatible:** Single condition (like FD001), could be processed with same pipeline. Smoke test recommended.
- **Rolling features:** 5-cycle rolling means added for tabular models. Window size chosen to capture short-term trends without excessive smoothing.
- **Next stage:** Train Random Forest and XGBoost on tabular data, LSTM on sequences. Evaluate with RMSE and NASA score metric.
