"""
AeroGuard XGBoost Training

XGBoost Regressor with random-search hyperparameter tuning on the validation set.
Uses the same train/val split from Stage 2.

Search budget (Stage 4): exactly 40 random configurations (seed 42) drawn from
a small search space, with learning_rate fixed at 0.05 and the number of trees
chosen automatically by early stopping (30 rounds) on the validation set.

Note on honest reporting: the validation set is used for BOTH early stopping
and model selection, so reported val metrics may be slightly optimistic. The
test set was untouched until the final evaluation in evaluate_test.py.

A previous exhaustive grid (3x4x4x2x2x3x3 = 1,728 configs) was run first and
completed; its results live in xgb_tuning_full_grid.csv and are NOT used to
pick the final model. The random-search ranges below were chosen after seeing
part of the grid results (disclosed).
"""

import time
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple

import xgboost as xgb

from ml.training.data import load_and_prepare, DataBundle
from ml.evaluation.metrics import all_metrics
from ml.preprocessing.config import PreprocessingConfig


# --- Search configuration -----------------------------------------------------
SEARCH_SPACE: Dict[str, List] = {
    "max_depth": [3, 4, 5, 6, 8],
    "min_child_weight": [1, 3, 5, 10],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [1.0, 5.0, 10.0, 20.0],
}
FIXED_PARAMS: Dict[str, Any] = {"learning_rate": 0.05}
N_RANDOM_CONFIGS = 40
MAX_ESTIMATORS = 1000
EARLY_STOPPING_ROUNDS = 30
N_JOBS = 3
SEED = 42
STABILITY_SEEDS = [42, 1, 2, 3, 4]

TUNING_CSV = Path("reports/results/xgb_tuning.csv")
TIME_BUDGET_MIN = 25.0  # stop search if projected total exceeds this


# --- Helpers -------------------------------------------------------------------
def config_key(cfg: Dict[str, Any]) -> str:
    """Stable string key for a search config (for CSV resume/dedup)."""
    return (
        f"max_depth={cfg['max_depth']};"
        f"min_child_weight={cfg['min_child_weight']};"
        f"subsample={cfg['subsample']};"
        f"colsample_bytree={cfg['colsample_bytree']};"
        f"reg_lambda={cfg['reg_lambda']}"
    )


def sample_random_configs(n_configs: int, seed: int = SEED) -> List[Dict[str, Any]]:
    """Draw n unique random configs from SEARCH_SPACE (numpy RandomState, seed fixed)."""
    rng = np.random.RandomState(seed)
    space_size = 1
    for v in SEARCH_SPACE.values():
        space_size *= len(v)
    n_draw = min(n_configs, space_size)
    seen = set()
    configs: List[Dict[str, Any]] = []
    while len(configs) < n_draw:
        cfg = {k: v[rng.randint(len(v))] for k, v in SEARCH_SPACE.items()}
        key = config_key(cfg)
        if key in seen:
            continue
        seen.add(key)
        configs.append(cfg)
    return configs


def load_completed_configs() -> set:
    """Read xgb_tuning.csv (if present) and return set of completed config keys."""
    done = set()
    if TUNING_CSV.exists():
        df = pd.read_csv(TUNING_CSV)
        for _, row in df.iterrows():
            key = (
                f"max_depth={int(row['max_depth'])};"
                f"min_child_weight={int(row['min_child_weight'])};"
                f"subsample={row['subsample']};"
                f"colsample_bytree={row['colsample_bytree']};"
                f"reg_lambda={row['reg_lambda']}"
            )
            done.add(key)
    return done


def append_row_to_csv(row: Dict[str, Any]) -> None:
    """Append one tuning row to xgb_tuning.csv immediately (creates file+header)."""
    TUNING_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(TUNING_CSV, mode="a", header=not TUNING_CSV.exists(), index=False)


def train_with_early_stopping(bundle: DataBundle, cfg: Dict[str, Any],
                              n_jobs: int = N_JOBS, seed: int = SEED):
    """Train one config with early stopping on val. Returns (model, train_time, n_trees)."""
    params = dict(cfg)
    params.update(FIXED_PARAMS)
    model = xgb.XGBRegressor(
        n_estimators=MAX_ESTIMATORS,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        tree_method="hist",
        n_jobs=n_jobs,
        random_state=seed,
        verbosity=0,
        **params,
    )
    start = time.perf_counter()
    model.fit(
        bundle.X_train, bundle.y_train,
        eval_set=[(bundle.X_val, bundle.y_val)],
        verbose=False,
    )
    train_time = time.perf_counter() - start
    n_trees = int(model.best_iteration) + 1  # trees actually used
    return model, train_time, n_trees


def predict_at_best(model, X: np.ndarray, n_trees: int) -> np.ndarray:
    """Predict using only the first n_trees (best-iteration) trees."""
    return model.predict(X, iteration_range=(0, n_trees))


# --- Search --------------------------------------------------------------------
def run_random_search(bundle: DataBundle, n_configs: int = N_RANDOM_CONFIGS,
                      seed: int = SEED, enforce_budget: bool = True) -> pd.DataFrame:
    """
    Random search with early stopping; appends each result to xgb_tuning.csv
    immediately after it finishes. Skips configs already present (resume-safe).
    Returns the full tuning DataFrame (existing + new rows).
    """
    configs = sample_random_configs(n_configs, seed)
    done = load_completed_configs()
    todo = [(i, c) for i, c in enumerate(configs) if config_key(c) not in done]

    print(f"Random search: {len(configs)} planned configs, "
          f"{len(done)} already in {TUNING_CSV.name}, {len(todo)} to run "
          f"(lr={FIXED_PARAMS['learning_rate']}, up to {MAX_ESTIMATORS} trees, "
          f"early_stopping_rounds={EARLY_STOPPING_ROUNDS})")
    print("=" * 110)
    header = (f"{'#':>3} {'Config':<78} {'ValRMSE':>8} {'ValMAE':>8} "
              f"{'Trees':>5} {'Time(s)':>7} {'Elapsed':>8} {'ETA':>8}")
    print(header)
    print("-" * 110)

    t_start = time.perf_counter()
    per_config_times: List[float] = []

    for seq, (orig_i, cfg) in enumerate(todo, start=1):
        model, train_time, n_trees = train_with_early_stopping(bundle, cfg)

        val_all = all_metrics(bundle.y_val, predict_at_best(model, bundle.X_val, n_trees))
        val_last = all_metrics(bundle.y_val_last, predict_at_best(model, bundle.X_val_last, n_trees))

        row = {
            **cfg,
            "learning_rate": FIXED_PARAMS["learning_rate"],
            "n_estimators_chosen": n_trees,
            "val_rmse": val_all["rmse"],
            "val_mae": val_all["mae"],
            "val_nasa": val_all["nasa_score"],
            "val_last_rmse": val_last["rmse"],
            "val_last_mae": val_last["mae"],
            "val_last_nasa": val_last["nasa_score"],
            "train_time_sec": train_time,
        }
        append_row_to_csv(row)

        per_config_times.append(train_time)
        elapsed = time.perf_counter() - t_start
        avg = float(np.mean(per_config_times))
        remaining = len(todo) - seq
        eta_sec = avg * remaining
        eta_str = f"{eta_sec/60:.1f}m"

        print(f"{seq:>3} {config_key(cfg):<78} {val_all['rmse']:>8.4f} {val_all['mae']:>8.4f} "
              f"{n_trees:>5} {train_time:>7.2f} {elapsed/60:>7.1f}m {eta_str:>8}")

        # Budget guard: after first 5 configs, stop if projected total > budget
        if enforce_budget and seq == 5:
            projected_total_min = (elapsed + eta_sec) / 60.0
            if projected_total_min > TIME_BUDGET_MIN:
                print(f"\nSTOP: projected total search time {projected_total_min:.1f} min "
                      f"exceeds {TIME_BUDGET_MIN:.0f}-minute budget after 5 configs.")
                print("Results so far are saved incrementally in "
                      f"{TUNING_CSV} and can be resumed.")
                return pd.read_csv(TUNING_CSV)

    print("-" * 110)
    tuning_df = pd.read_csv(TUNING_CSV)
    best_idx = tuning_df["val_rmse"].idxmin()
    best_row = tuning_df.loc[best_idx]
    print(f"Search complete: {len(tuning_df)} total rows in {TUNING_CSV.name}")
    print(f"Best config by val RMSE: {config_key({k: best_row[k] for k in SEARCH_SPACE})} "
          f"(n_trees={int(best_row['n_estimators_chosen'])}, "
          f"val_rmse={best_row['val_rmse']:.4f})")
    return tuning_df


def select_best_config(tuning_df: pd.DataFrame) -> Tuple[Dict[str, Any], int]:
    """Select best config by val RMSE on ALL rows. Returns (config, n_trees)."""
    best = tuning_df.loc[tuning_df["val_rmse"].idxmin()]
    cfg = {
        "max_depth": int(best["max_depth"]),
        "min_child_weight": int(best["min_child_weight"]),
        "subsample": float(best["subsample"]),
        "colsample_bytree": float(best["colsample_bytree"]),
        "reg_lambda": float(best["reg_lambda"]),
    }
    n_trees = int(best["n_estimators_chosen"])
    return cfg, n_trees


def fit_final_model(bundle: DataBundle, cfg: Dict[str, Any], n_trees: int,
                    n_jobs: int = N_JOBS, seed: int = SEED):
    """Fit final model on TRAIN ONLY with the chosen number of trees (no early stopping)."""
    params = dict(cfg)
    params.update(FIXED_PARAMS)
    model = xgb.XGBRegressor(
        n_estimators=n_trees,
        tree_method="hist",
        n_jobs=n_jobs,
        random_state=seed,
        verbosity=0,
        **params,
    )
    start = time.perf_counter()
    model.fit(bundle.X_train, bundle.y_train)
    train_time = time.perf_counter() - start
    return model, train_time


def run_stability(bundle: DataBundle, cfg: Dict[str, Any], n_trees: int) -> Dict[str, Any]:
    """Train the final config with 5 different seeds; report mean +- std on val."""
    rows = []
    print(f"\n--- Stability run: {len(STABILITY_SEEDS)} seeds, final config, "
          f"n_trees={n_trees} ---")
    for seed in STABILITY_SEEDS:
        model, train_time = fit_final_model(bundle, cfg, n_trees, seed=seed)
        m_all = all_metrics(bundle.y_val, model.predict(bundle.X_val))
        m_last = all_metrics(bundle.y_val_last, model.predict(bundle.X_val_last))
        rows.append({
            "seed": seed,
            "val_rmse": m_all["rmse"], "val_mae": m_all["mae"],
            "val_last_rmse": m_last["rmse"], "val_last_mae": m_last["mae"],
            "train_time_sec": train_time,
        })
        print(f"  seed={seed:>2}: val_rmse={m_all['rmse']:.4f} "
              f"val_last_rmse={m_last['rmse']:.4f} ({train_time:.2f}s)")

    df = pd.DataFrame(rows)
    summary = {
        "seeds": STABILITY_SEEDS,
        "n_trees": n_trees,
        "val_rmse_mean": float(df["val_rmse"].mean()),
        "val_rmse_std": float(df["val_rmse"].std(ddof=1)),
        "val_last_rmse_mean": float(df["val_last_rmse"].mean()),
        "val_last_rmse_std": float(df["val_last_rmse"].std(ddof=1)),
        "per_seed": rows,
    }
    print(f"  Stability summary: val_rmse={summary['val_rmse_mean']:.4f}"
          f"+-{summary['val_rmse_std']:.4f}  "
          f"val_last_rmse={summary['val_last_rmse_mean']:.4f}"
          f"+-{summary['val_last_rmse_std']:.4f}")
    return summary


# --- Main pipeline ---------------------------------------------------------------
def run_xgboost_training(run_stability_check: bool = True):
    """Main entry point for XGBoost training."""
    config = PreprocessingConfig()
    processed_dir = Path("dataset/processed/FD001")
    output_dir = Path("reports/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path("ml/saved_models")
    model_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading data...")
    bundle = load_and_prepare(processed_dir, "rul_capped")
    print(f"Train: {bundle.X_train.shape}, Val: {bundle.X_val.shape}, "
          f"Test: {bundle.X_test.shape} (test untouched until evaluate_test.py)")

    # Random search (resume-safe, incremental CSV)
    tuning_df = run_random_search(bundle)
    best_cfg, n_trees = select_best_config(tuning_df)
    print(f"\nSelected config: {config_key(best_cfg)}, learning_rate="
          f"{FIXED_PARAMS['learning_rate']}, n_trees={n_trees}")

    # Final model: train-only fit with chosen tree count
    print("\nTraining final model on train set (no early stopping, "
          f"n_estimators={n_trees})...")
    best_model, final_train_time = fit_final_model(bundle, best_cfg, n_trees)

    val_all_metrics, val_preds, val_infer_time = evaluate_model(
        best_model, bundle.X_val, bundle.y_val, "XGB")
    val_last_metrics, val_last_preds, _ = evaluate_model(
        best_model, bundle.X_val_last, bundle.y_val_last, "XGB (last)")

    print(f"\nFinal model evaluation:")
    print(f"  Val all:  RMSE={val_all_metrics['rmse']:.4f} "
          f"MAE={val_all_metrics['mae']:.4f} NASA={val_all_metrics['nasa_score']:.4f}")
    print(f"  Val last: RMSE={val_last_metrics['rmse']:.4f} "
          f"MAE={val_last_metrics['mae']:.4f} NASA={val_last_metrics['nasa_score']:.4f} "
          f"(note: all val last-cycle RUL targets are 0 by construction)")
    print(f"  Train time: {final_train_time:.2f}s, Infer time: {val_infer_time:.4f}s")

    # Stability run (5 seeds)
    stability = run_stability(bundle, best_cfg, n_trees) if run_stability_check else None

    # Ablation: adding cycle as feature (labelled as ablation, not main model)
    print("\n--- Ablation: adding cycle as feature (NOT the main model) ---")
    train_df = pd.read_parquet("dataset/processed/FD001/tabular_train.parquet")
    val_df = pd.read_parquet("dataset/processed/FD001/tabular_val.parquet")
    with open("ml/saved_models/rf_fd001_meta.json") as f:
        rf_meta = json.load(f)
    feature_cols = rf_meta["feature_names"]
    ablation_features = feature_cols + ["cycle"]

    X_train_abl = train_df[ablation_features].values
    y_train = train_df["rul_capped"].values
    X_val_abl = val_df[ablation_features].values
    y_val = val_df["rul_capped"].values
    val_last_df = val_df.sort_values("cycle").groupby("unit_number").last().reset_index()
    X_val_last_abl = val_last_df[ablation_features].values
    y_val_last = val_last_df["rul_capped"].values

    abl_model = xgb.XGBRegressor(
        n_estimators=n_trees,
        tree_method="hist",
        n_jobs=N_JOBS,
        random_state=SEED,
        verbosity=0,
        **best_cfg,
        **FIXED_PARAMS,
    )
    start = time.perf_counter()
    abl_model.fit(X_train_abl, y_train)
    abl_train_time = time.perf_counter() - start

    abl_val_metrics, _, _ = evaluate_model(abl_model, X_val_abl, y_val, "XGB+cycle")
    abl_val_last_metrics, _, _ = evaluate_model(abl_model, X_val_last_abl, y_val_last,
                                                "XGB+cycle (last)")
    print(f"  With cycle - Val all:  RMSE={abl_val_metrics['rmse']:.4f} "
          f"MAE={abl_val_metrics['mae']:.4f} NASA={abl_val_metrics['nasa_score']:.4f}")
    print(f"  With cycle - Val last: RMSE={abl_val_last_metrics['rmse']:.4f} "
          f"MAE={abl_val_last_metrics['mae']:.4f} NASA={abl_val_last_metrics['nasa_score']:.4f}")
    print(f"  Train time: {abl_train_time:.2f}s")

    # Save final model
    model_path = model_dir / "xgb_fd001.json"
    best_model.save_model(str(model_path))
    model_size_mb = Path(model_path).stat().st_size / 1024 / 1024
    print(f"\nModel saved to {model_path} ({model_size_mb:.2f} MB)")

    # Metadata
    meta = {
        "model_type": "XGBRegressor",
        "subset": "FD001",
        "target": "rul_capped",
        "hyperparameters": {**best_cfg, **FIXED_PARAMS,
                            "n_estimators": n_trees},
        "n_estimators_chosen_by": (f"early_stopping_rounds={EARLY_STOPPING_ROUNDS} "
                                   f"on validation set during search"),
        "search": {
            "type": "random",
            "n_configs": N_RANDOM_CONFIGS,
            "seed": SEED,
            "learning_rate_fixed": FIXED_PARAMS["learning_rate"],
            "max_estimators": MAX_ESTIMATORS,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "early_stopping_set": "validation (all rows)",
            "selection_metric": "val_rmse (all rows)",
            "note": ("Validation is used for both early stopping and selection; "
                     "val metrics may be slightly optimistic. A full exhaustive grid "
                     "(3x4x4x2x2x3x3 = 1,728 configs) was run first and COMPLETED "
                     "(xgb_tuning_full_grid.csv); the final model was NOT selected from "
                     "it - it comes from this 40-config random search with early stopping, "
                     "whose ranges were chosen after seeing part of the grid results "
                     "(disclosed). Search budgets are not comparable to the RF "
                     "108-config grid search."),
        },
        "feature_names": feature_cols,
        "n_features": len(feature_cols),
        "seed": SEED,
        "n_jobs": N_JOBS,
        "train_time_sec": final_train_time,
        "infer_time_sec": val_infer_time,
        "val_metrics": val_all_metrics,
        "val_last_metrics": val_last_metrics,
        "val_last_note": "all val last-cycle RUL targets are 0 (capped target reaches 0)",
        "stability_run": stability,
        "ablation_with_cycle": {
            "label": "ablation - cycle is an identifier, not a sensor",
            "val_all_metrics": abl_val_metrics,
            "val_last_metrics": abl_val_last_metrics,
            "train_time_sec": abl_train_time,
        },
        "model_file_size_mb": model_size_mb,
        "library_versions": {
            "xgboost": xgb.__version__,
            "sklearn": __import__("sklearn").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_file_sha256": None,
    }
    with open(model_path, "rb") as f:
        meta["model_file_sha256"] = hashlib.sha256(f.read()).hexdigest()

    meta_path = model_dir / "xgb_fd001_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata saved to {meta_path}")

    # Val predictions
    val_pred_df = pd.DataFrame({
        "unit_number": bundle.val_units,
        "cycle": val_df["cycle"].values,
        "true": bundle.y_val,
        "predicted": val_preds,
    })
    val_pred_df.to_csv(output_dir / "xgb_predictions_val.csv", index=False)

    val_last_pred_df = pd.DataFrame({
        "unit_number": bundle.val_last_units,
        "cycle": bundle.val_last_cycles,
        "true": bundle.y_val_last,
        "predicted": val_last_preds,
    })
    val_last_pred_df.to_csv(output_dir / "xgb_predictions_val_last.csv", index=False)

    # Feature importances
    fi_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": best_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    fi_df.to_csv(output_dir / "xgb_feature_importances.csv", index=False)

    # Stability CSV
    if stability is not None:
        pd.DataFrame(stability["per_seed"]).to_csv(
            output_dir / "xgb_stability.csv", index=False)

    # Registry
    registry_path = output_dir / "model_results.json"
    registry = {}
    if registry_path.exists():
        with open(registry_path) as f:
            registry = json.load(f)

    registry["xgb_fd001"] = {
        "model_type": "XGBRegressor",
        "subset": "FD001",
        "target": "rul_capped",
        "hyperparameters": {**best_cfg, **FIXED_PARAMS, "n_estimators": n_trees},
        "n_estimators_chosen_by": (f"early_stopping_rounds={EARLY_STOPPING_ROUNDS} "
                                   f"on validation set during search"),
        "search": meta["search"],
        "feature_names": feature_cols,
        "n_features": len(feature_cols),
        "seed": SEED,
        "n_jobs": N_JOBS,
        "train_time_sec": final_train_time,
        "infer_time_sec": val_infer_time,
        "val_all_metrics": val_all_metrics,
        "val_last_metrics": val_last_metrics,
        "val_last_note": "all val last-cycle RUL targets are 0 (capped target reaches 0)",
        "stability_run": stability,
        "ablation_with_cycle": {
            "label": "ablation - cycle is an identifier, not a sensor",
            "val_all_metrics": abl_val_metrics,
            "val_last_metrics": abl_val_last_metrics,
            "train_time_sec": abl_train_time,
        },
        "model_file": "ml/saved_models/xgb_fd001.json",
        "model_file_size_mb": model_size_mb,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)
    print(f"\nModel registry updated: {registry_path}")

    # Final summary
    print("\n" + "=" * 80)
    print("FINAL XGBOOST RESULTS")
    print("=" * 80)
    print(f"Search: {N_RANDOM_CONFIGS} random configs, lr={FIXED_PARAMS['learning_rate']}, "
          f"early stopping {EARLY_STOPPING_ROUNDS} rounds on val")
    print(f"Best config: {config_key(best_cfg)}, n_trees={n_trees}")
    print(f"Val all:  RMSE={val_all_metrics['rmse']:.4f} MAE={val_all_metrics['mae']:.4f} "
          f"NASA={val_all_metrics['nasa_score']:.4f}")
    print(f"Val last: RMSE={val_last_metrics['rmse']:.4f} MAE={val_last_metrics['mae']:.4f} "
          f"NASA={val_last_metrics['nasa_score']:.4f} (targets all 0)")
    if stability is not None:
        print(f"Stability (5 seeds): val_rmse={stability['val_rmse_mean']:.4f}"
              f"+-{stability['val_rmse_std']:.4f}")
    print(f"Ablation (+cycle): RMSE={abl_val_metrics['rmse']:.4f} (ablation only)")
    print(f"Model file: {model_size_mb:.2f} MB")
    print("=" * 80)

    return best_model, best_cfg, n_trees, tuning_df


def evaluate_model(model, X, y, name):
    start = time.perf_counter()
    preds = model.predict(X)
    infer_time = time.perf_counter() - start
    metrics = all_metrics(y, preds)
    return metrics, preds, infer_time


def timing_test(n: int = 3):
    """Time n single-config fits (first n sampled configs) and estimate 40-config total."""
    bundle = load_and_prepare("dataset/processed/FD001", "rul_capped")
    configs = sample_random_configs(n)
    print(f"Timing {n} configs (first {n} of the random sample):")
    times = []
    for i, cfg in enumerate(configs, 1):
        _, t, trees = train_with_early_stopping(bundle, cfg)
        times.append(t)
        print(f"  config {i}: {config_key(cfg)} -> {t:.2f}s, {trees} trees")
    avg = float(np.mean(times))
    est_total = avg * N_RANDOM_CONFIGS
    print(f"\nAverage per config: {avg:.2f}s")
    print(f"Estimated total for {N_RANDOM_CONFIGS} configs: {est_total/60:.1f} minutes")
    if est_total / 60 > TIME_BUDGET_MIN:
        print(f"WARNING: exceeds {TIME_BUDGET_MIN:.0f}-minute budget - DO NOT launch "
              f"without approval.")
    else:
        print(f"Within the {TIME_BUDGET_MIN:.0f}-minute budget.")


if __name__ == "__main__":
    import sys
    if "--time3" in sys.argv:
        timing_test(3)
    elif "--search-only" in sys.argv:
        bundle = load_and_prepare("dataset/processed/FD001", "rul_capped")
        run_random_search(bundle)
    else:
        run_xgboost_training()
