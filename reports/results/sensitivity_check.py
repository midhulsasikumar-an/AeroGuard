"""STEP 2 sensitivity check: full grid vs random search (comparison only)."""
import pandas as pd

grid = pd.read_csv("reports/results/xgb_tuning_full_grid.csv")
rand = pd.read_csv("reports/results/xgb_tuning.csv")
print("grid rows:", len(grid), "| random rows:", len(rand))

g_best = grid.loc[grid["val_rmse"].idxmin()]
r_best = rand.loc[rand["val_rmse"].idxmin()]
print()
print("GRID best val_rmse:", round(g_best["val_rmse"], 4))
gcfg = {k: g_best[k] for k in ["n_estimators", "max_depth", "learning_rate",
                               "subsample", "colsample_bytree",
                               "min_child_weight", "reg_lambda"]}
print("  config:", gcfg)
print()
print("RANDOM best val_rmse:", round(r_best["val_rmse"], 4))
rcfg = {k: r_best[k] for k in ["max_depth", "min_child_weight", "subsample",
                               "colsample_bytree", "reg_lambda",
                               "n_estimators_chosen"]}
print("  config:", rcfg)
print()

chosen = 19.048863181171814  # registry xgb_fd001 val_all_metrics.rmse
n_worse = int((grid["val_rmse"] > chosen).sum())
n_better = int((grid["val_rmse"] < chosen).sum())
pct = 100.0 * n_worse / len(grid)
gap = chosen - float(g_best["val_rmse"])
print(f"Chosen-config val_rmse {chosen:.4f} vs {len(grid)} grid configs:")
print(f"  grid configs WORSE than chosen: {n_worse}")
print(f"  grid configs BETTER than chosen: {n_better}")
print(f"  percentile rank: {pct:.1f} (chosen beats {pct:.1f}% of grid)")
print(f"  gap to grid best: {gap:+.4f} RMSE")
print()
print("grid columns:", list(grid.columns))
print("random columns:", list(rand.columns))
