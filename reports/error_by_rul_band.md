# Error by True Capped-RUL Band — RF and XGBoost (FD001)

Comparison only. Uses the prediction CSVs already produced by Stages 3–4
(`reports/results/{rf,xgboost}_predictions_{val,test}.csv`). No model was
retrained, retuned, and no prediction or metric was recomputed from data.
Bands are defined on **true capped RUL**: 0–30, 31–60, 61–90, 91–125.
Signed error = `predicted − true` (positive = over-prediction of remaining life,
i.e. maintenance scheduled later than the true condition warrants).

- Validation: **all rows** (4,186; band column `true` = `rul_capped`).
- Test: **last-cycle** (100 engines; band column `capped_rul`).
- Script: `ml/analysis/error_by_rul_band.py`; raw JSON:
  `reports/results/error_by_rul_band.json`; figure:
  `reports/figures/error_by_rul_band.png`; also appended to
  `reports/results/model_results.json` under `error_by_rul_band`.

## Validation (all rows)

| Band | n | RF RMSE | RF signed | XGB RMSE | XGB signed |
|---|---|---|---|---|---|
| 0–30   | 620  | 11.2852 | +5.3428 | 12.0249 | +7.3346 |
| 31–60  | 600  | 29.5275 | +16.3297 | 29.0982 | +16.1941 |
| 61–90  | 600  | 25.9910 | +12.9362 | 25.8935 | +12.1453 |
| 91–125 | 2366 | 14.3934 | −7.9274 | 14.8103 | −8.6506 |

## Test (last-cycle, 100 engines)

| Band | n | RF RMSE | RF signed | XGB RMSE | XGB signed |
|---|---|---|---|---|---|
| 0–30   | 25 | 15.2214 | +7.6916 | 16.6246 | +9.4814 |
| 31–60  | 14 | 14.7674 | +7.8588 | 15.0441 | +8.7397 |
| 61–90  | 15 | 28.7423 | +14.7677 | 28.2955 | +14.7111 |
| 91–125 | 46 | 13.7329 | −1.6097 | 13.1963 | −1.2420 |

## Reading

1. **Mid-life engines (31–90) are the weak spot for both models** — RMSE 25–30
   with strong **positive** signed error (~+12 to +16 cycles): both models
   systematically over-predict remaining life in the middle of the degradation
   trajectory. The 125-cycle cap cannot explain this (bands are on true capped
   RUL ≤ 90); it reflects the difficulty of the transition region.
2. **Early-life (91–125) errors are negative** (−1.2 to −8.7): both models
   under-predict RUL for healthy engines — conservative for maintenance
   scheduling, but partly an artefact of the capped target compressing the
   91–125 range toward 125.
3. **Near-failure engines (0–30)**: RF is better on validation (RMSE 11.3 vs
   12.0) and on test (15.2 vs 16.6); both over-predict by +5 to +9 cycles,
   i.e. they tend to think a near-failure engine still has some life left.
4. **RF vs XGBoost differences are small everywhere** (≤ 1.6 RMSE per band),
   consistent with the Stage 4 paired bootstrap ("no clear difference").
5. **Test n is small** (14–46 engines per band) — test band numbers are
   indicative only; validation bands (600–2,366 rows) are the reliable ones.
6. All val last-cycle RUL targets are 0 by construction, so the val all-rows
   bands (used here) are the meaningful validation breakdown.

## Caveats

- Bands on *capped* true RUL; uncapped behaviour above 125 is not analysed.
- Signed error is a mean — it can hide offsetting within-band biases.
- C-MAPSS is simulated data; these are research observations, not operational
  maintenance guidance.
