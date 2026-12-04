# AeroGuard - NASA C-MAPSS Dataset Analysis Report

**Generated:** 2026-12-04 01:00:49

## 1. Dataset Overview

The NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset contains run-to-failure data from simulated turbofan engines. It is widely used for remaining useful life (RUL) prediction and predictive maintenance research.

### Available Subsets

| Subset | Training Engines | Test Engines | Operating Conditions | Fault Modes |
|--------|------------------|--------------|---------------------|-------------|
| FD001 | 100 | 100 | ONE (Sea Level) | ONE (HPC Degradation) |
| FD002 | 260 | 259 | SIX | ONE (HPC Degradation) |
| FD003 | 100 | 100 | ONE (Sea Level) | TWO (HPC + Fan Degradation) |
| FD004 | 248 | 249 | SIX | TWO (HPC + Fan Degradation) |

## 2. Dataset Structure and Column Descriptions

Each data file contains 26 columns:

| Column Index | Column Name | Description |
|--------------|-------------|-------------|
| 1 | unit_number | Engine unit identifier |
| 2 | cycle | Operational cycle number |
| 3 | setting_1 | Operational setting 1 (altitude-related) |
| 4 | setting_2 | Operational setting 2 (Mach number-related) |
| 5 | setting_3 | Operational setting 3 (power setting-related) |
| 6 | sensor_1 | Sensor measurement 1 |
| 7 | sensor_2 | Sensor measurement 2 |
| 8 | sensor_3 | Sensor measurement 3 |
| 9 | sensor_4 | Sensor measurement 4 |
| 10 | sensor_5 | Sensor measurement 5 |
| 11 | sensor_6 | Sensor measurement 6 |
| 12 | sensor_7 | Sensor measurement 7 |
| 13 | sensor_8 | Sensor measurement 8 |
| 14 | sensor_9 | Sensor measurement 9 |
| 15 | sensor_10 | Sensor measurement 10 |
| 16 | sensor_11 | Sensor measurement 11 |
| 17 | sensor_12 | Sensor measurement 12 |
| 18 | sensor_13 | Sensor measurement 13 |
| 19 | sensor_14 | Sensor measurement 14 |
| 20 | sensor_15 | Sensor measurement 15 |
| 21 | sensor_16 | Sensor measurement 16 |
| 22 | sensor_17 | Sensor measurement 17 |
| 23 | sensor_18 | Sensor measurement 18 |
| 24 | sensor_19 | Sensor measurement 19 |
| 25 | sensor_20 | Sensor measurement 20 |
| 26 | sensor_21 | Sensor measurement 21 |

## 3. Number of Engines and Records in Each Subset

### Training Data

| Subset | Engines | Total Records | Avg Cycles/Engine | Min Cycles | Max Cycles |
|--------|---------|---------------|-------------------|------------|------------|
| FD001 | 100 | 20631 | 206.3 | 128 | 362 |
| FD002 | 260 | 53759 | 206.8 | 128 | 378 |
| FD003 | 100 | 24720 | 247.2 | 145 | 525 |
| FD004 | 249 | 61249 | 246.0 | 128 | 543 |

### Test Data

| Subset | Engines | Total Records | Avg Cycles/Engine | Min Cycles | Max Cycles |
|--------|---------|---------------|-------------------|------------|------------|
| FD001 | 100 | 13096 | 131.0 | 31 | 303 |
| FD002 | 259 | 33991 | 131.2 | 21 | 367 |
| FD003 | 100 | 16596 | 166.0 | 38 | 475 |
| FD004 | 248 | 41214 | 166.2 | 19 | 486 |

## 4. Sensor Statistics Summary (FD001 Training)

| Sensor | Mean | Std | Min | Max |
|--------|------|-----|-----|-----|
| sensor_1 | 518.6700 | 0.0000 | 518.6700 | 518.6700 |
| sensor_2 | 642.6809 | 0.5001 | 641.2100 | 644.5300 |
| sensor_3 | 1590.5231 | 6.1311 | 1571.0400 | 1616.9100 |
| sensor_4 | 1408.9338 | 9.0006 | 1382.2500 | 1441.4900 |
| sensor_5 | 14.6200 | 0.0000 | 14.6200 | 14.6200 |
| sensor_6 | 21.6098 | 0.0014 | 21.6000 | 21.6100 |
| sensor_7 | 553.3677 | 0.8851 | 549.8500 | 556.0600 |
| sensor_8 | 2388.0967 | 0.0710 | 2387.9000 | 2388.5600 |
| sensor_9 | 9065.2429 | 22.0829 | 9021.7300 | 9244.5900 |
| sensor_10 | 1.3000 | 0.0000 | 1.3000 | 1.3000 |
| sensor_11 | 47.5412 | 0.2671 | 46.8500 | 48.5300 |
| sensor_12 | 521.4135 | 0.7376 | 518.6900 | 523.3800 |
| sensor_13 | 2388.0962 | 0.0719 | 2387.8800 | 2388.5600 |
| sensor_14 | 8143.7527 | 19.0762 | 8099.9400 | 8293.7200 |
| sensor_15 | 8.4421 | 0.0375 | 8.3249 | 8.5848 |
| sensor_16 | 0.0300 | 0.0000 | 0.0300 | 0.0300 |
| sensor_17 | 393.2107 | 1.5488 | 388.0000 | 400.0000 |
| sensor_18 | 2388.0000 | 0.0000 | 2388.0000 | 2388.0000 |
| sensor_19 | 100.0000 | 0.0000 | 100.0000 | 100.0000 |
| sensor_20 | 38.8163 | 0.1807 | 38.1400 | 39.4300 |
| sensor_21 | 23.2897 | 0.1083 | 22.8942 | 23.6184 |

## 5. Missing Values and Duplicate Analysis

| Subset | Type | Missing Values | Duplicate Rows |
|--------|------|----------------|----------------|
| FD001 | Training | 0 | 0 |
| FD002 | Training | 0 | 0 |
| FD003 | Training | 0 | 0 |
| FD004 | Training | 0 | 0 |
| FD001 | Test | 0 | 0 |
| FD002 | Test | 0 | 0 |
| FD003 | Test | 0 | 0 |
| FD004 | Test | 0 | 0 |

## 6. Constant and Potentially Non-Informative Sensors

Sensors with near-zero variance across the dataset may not carry useful information for modeling.

### FD001

**Constant sensors (std ~ 0):** sensor_1, sensor_5, sensor_10, sensor_16, sensor_18, sensor_19

**Near-constant sensors (std < 1e-5):** None

### FD002

**Constant sensors (std ~ 0):** None

**Near-constant sensors (std < 1e-5):** None

### FD003

**Constant sensors (std ~ 0):** sensor_1, sensor_5, sensor_16, sensor_18, sensor_19

**Near-constant sensors (std < 1e-5):** None

### FD004

**Constant sensors (std ~ 0):** None

**Near-constant sensors (std < 1e-5):** None

## 7. RUL Calculation Explanation

### Training Data RUL

For training data, the Remaining Useful Life (RUL) at each cycle is computed as:

```
RUL = Max_Cycle_of_Engine - Current_Cycle
```

This means:
- At the first cycle, RUL equals the total engine life
- At the last cycle (failure), RUL = 0
- RUL decreases linearly with each cycle

### Test Data RUL

For test data, the engine trajectories are truncated before failure. The provided RUL files contain the true remaining cycles from the last recorded cycle to failure.

The relationship is:

```
True_Failure_Cycle = Last_Recorded_Cycle + RUL_from_file
```

This allows validation of predictions against ground truth.

## 8. RUL Statistics (Test Data)

| Subset | Test Engines | RUL Mean | RUL Std | RUL Min | RUL Max | RUL Median |
|--------|--------------|----------|---------|---------|---------|------------|
| FD001 | 100 | 75.5 | 41.8 | 7 | 145 | 86.0 |
| FD002 | 259 | 81.2 | 53.9 | 6 | 194 | 80.0 |
| FD003 | 100 | 75.3 | 41.6 | 6 | 145 | 77.5 |
| FD004 | 248 | 86.6 | 54.6 | 6 | 195 | 88.0 |

## 9. Differences Between FD001, FD002, FD003, and FD004

| Aspect | FD001 | FD002 | FD003 | FD004 |
|--------|-------|-------|-------|-------|
| Operating Conditions | 1 (Sea Level) | 6 (Varied) | 1 (Sea Level) | 6 (Varied) |
| Fault Modes | 1 (HPC Degradation) | 1 (HPC Degradation) | 2 (HPC + Fan) | 2 (HPC + Fan) |
| Training Engines | 100 | 260 | 100 | 248 |
| Test Engines | 100 | 259 | 100 | 249 |
| Complexity | Lowest | Medium | Medium | Highest |

**Key Implications:**

- **FD001**: Simplest case - single condition, single fault mode. Best for initial model development.
- **FD002**: Multiple operating conditions, single fault mode. Tests model robustness to operating condition variations.
- **FD003**: Single condition, multiple fault modes. Tests model ability to handle different degradation patterns.
- **FD004**: Most complex - multiple conditions and multiple fault modes. Realistic but challenging.

## 10. Recommendations for AeroGuard Development

### Starting Point
1. **Begin with FD001** - Simplest subset, single operating condition and fault mode.
2. **Remove constant/near-constant sensors** - Sensors with near-zero variance add noise.
3. **Normalize sensor data** - Different sensors have vastly different scales.
4. **Create RUL labels for training** - Use piecewise linear or capped RUL (e.g., max RUL = 125).

### Preprocessing Pipeline
1. Load raw data with correct column names
2. Compute RUL for training data
3. Remove non-informative sensors
4. Normalize/standardize features (per-sensor or global)
5. Create sliding window sequences for time-series models
6. Split data properly (engine-level split to avoid leakage)

### Modeling Approach
1. **Baseline**: Linear regression, Random Forest on aggregated features
2. **Time-series**: LSTM, GRU, TCN on sliding windows
3. **Advanced**: Transformer-based, attention mechanisms
4. **Uncertainty**: Quantile regression, Monte Carlo dropout, conformal prediction
5. **Explainability**: SHAP, LIME, attention visualization

### Evaluation
- Use RMSE and Score metric (asymmetric penalty for early vs late prediction)
- Evaluate on all four subsets for comprehensive assessment
- Test generalization: train on FD001, test on FD002/FD003/FD004
