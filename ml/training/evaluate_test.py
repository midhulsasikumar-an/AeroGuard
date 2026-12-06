"""
AeroGuard Final Test Set Evaluation

Evaluates the chosen Random Forest AND XGBoost models (plus baselines) on the
official test set (100 engines, last-cycle rows). Includes a paired bootstrap
(1000 resamples, seed 42, 95% percentile interval) for the RF vs XGBoost
RMSE difference. The interval is interpreted as "no clear difference" when it
includes 0.
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any

import xgboost as xgb

from ml.training.data import load_and_prepare, DataBundle
from ml.evaluation.metrics import all_metrics, save_metrics
from ml.preprocessing.config import PreprocessingConfig

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42


def load_model_and_data():
    """Load the trained RF model and test data."""
    model = joblib.load("ml/saved_models/rf_fd001.joblib")
    with open("ml/saved_models/rf_fd001_meta.json") as f:
        meta = json.load(f)
    test_df = pd.read_parquet("dataset/processed/FD001/tabular_test.parquet")
    feature_names = meta["feature_names"]
    X_test = test_df[feature_names].values
    y_test_true = test_df["rul_true"].values
    y_test_capped = test_df["rul_capped"].values
    test_units = test_df["unit_number"].values
    test_cycles = test_df["cycle"].values
    return model, feature_names, X_test, y_test_true, y_test_capped, test_units, test_cycles, meta


def load_xgb_model():
    """Load the trained XGBoost model (JSON format)."""
    model = xgb.XGBRegressor()
    model.load_model("ml/saved_models/xgb_fd001.json")
    return model


def evaluate_on_test(model, X_test, y_true, y_capped, units, cycles):
    """Evaluate model on test set against both true and capped RUL."""
    preds = model.predict(X_test)
    metrics_true = all_metrics(y_true, preds)
    metrics_capped = all_metrics(y_capped, preds)
    return {
        "predictions": preds.tolist(),
        "true_rul": y_true.tolist(),
        "capped_rul": y_capped.tolist(),
        "units": units.tolist(),
        "cycles": cycles.tolist(),
        "metrics_vs_true": metrics_true,
        "metrics_vs_capped": metrics_capped
    }


def evaluate_baselines_on_test():
    """Evaluate mean and linear baselines on test set."""
    from sklearn.linear_model import LinearRegression

    train_df = pd.read_parquet("dataset/processed/FD001/tabular_train.parquet")
    test_df = pd.read_parquet("dataset/processed/FD001/tabular_test.parquet")

    with open("ml/saved_models/rf_fd001_meta.json") as f:
        meta = json.load(f)
    feature_names = meta["feature_names"]

    X_train = train_df[feature_names].values
    y_train = train_df["rul_capped"].values
    X_test = test_df[feature_names].values
    y_test_true = test_df["rul_true"].values
    y_test_capped = test_df["rul_capped"].values

    results = {}

    mean_pred = float(np.mean(y_train))
    mean_preds = np.full(len(y_test_true), mean_pred)
    results["mean"] = {
        "vs_true": all_metrics(y_test_true, mean_preds),
        "vs_capped": all_metrics(y_test_capped, mean_preds),
        "predictions": mean_preds.tolist()
    }

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    results["linear"] = {
        "vs_true": all_metrics(y_test_true, lr_preds),
        "vs_capped": all_metrics(y_test_capped, lr_preds),
        "predictions": lr_preds.tolist()
    }

    return results, test_df["unit_number"].values, test_df["cycle"].values


def paired_bootstrap_rmse_diff(err_a: np.ndarray, err_b: np.ndarray,
                               n_resamples: int = BOOTSTRAP_RESAMPLES,
                               seed: int = BOOTSTRAP_SEED,
                               alpha: float = 0.05) -> Dict[str, Any]:
    """
    Paired bootstrap for RMSE(a) - RMSE(b).

    Resamples indices jointly (paired) so per-engine error pairing is kept.
    Returns point estimate, 95% percentile interval, and whether 0 is inside.
    """
    rng = np.random.RandomState(seed)
    n = len(err_a)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        rmse_a = float(np.sqrt(np.mean(err_a[idx] ** 2)))
        rmse_b = float(np.sqrt(np.mean(err_b[idx] ** 2)))
        diffs[i] = rmse_a - rmse_b
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    point = float(np.sqrt(np.mean(err_a ** 2)) - np.sqrt(np.mean(err_b ** 2)))
    return {
        "comparison": "A_minus_B (RMSE_A - RMSE_B)",
        "point_estimate": point,
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "includes_zero": bool(lo <= 0.0 <= hi),
        "interpretation": ("no clear difference (95% interval includes 0)"
                           if lo <= 0.0 <= hi else
                           "clear difference (95% interval excludes 0)"),
        "n_resamples": n_resamples,
        "seed": seed,
    }


def main():
    print("=" * 80)
    print("FINAL TEST SET EVALUATION")
    print("=" * 80)

    model, feature_names, X_test, y_test_true, y_test_capped, test_units, test_cycles, meta = load_model_and_data()

    print(f"Test set: {len(y_test_true)} engines")
    print(f"True RUL range: {y_test_true.min()} - {y_test_true.max()}")
    print(f"Capped RUL range: {y_test_capped.min()} - {y_test_capped.max()}")
    print(f"Features: {len(feature_names)}")

    # Evaluate RF
    print("\n--- Random Forest ---")
    rf_results = evaluate_on_test(model, X_test, y_test_true, y_test_capped, test_units, test_cycles)
    print(f"  vs TRUE RUL:  RMSE={rf_results['metrics_vs_true']['rmse']:.4f}, "
          f"MAE={rf_results['metrics_vs_true']['mae']:.4f}, "
          f"NASA={rf_results['metrics_vs_true']['nasa_score']:.4f}")
    print(f"  vs CAPPED:    RMSE={rf_results['metrics_vs_capped']['rmse']:.4f}, "
          f"MAE={rf_results['metrics_vs_capped']['mae']:.4f}, "
          f"NASA={rf_results['metrics_vs_capped']['nasa_score']:.4f}")

    # Evaluate XGBoost (first time the test set is touched by XGBoost)
    print("\n--- XGBoost ---")
    xgb_model = load_xgb_model()
    xgb_results = evaluate_on_test(xgb_model, X_test, y_test_true, y_test_capped,
                                   test_units, test_cycles)
    print(f"  vs TRUE RUL:  RMSE={xgb_results['metrics_vs_true']['rmse']:.4f}, "
          f"MAE={xgb_results['metrics_vs_true']['mae']:.4f}, "
          f"NASA={xgb_results['metrics_vs_true']['nasa_score']:.4f}")
    print(f"  vs CAPPED:    RMSE={xgb_results['metrics_vs_capped']['rmse']:.4f}, "
          f"MAE={xgb_results['metrics_vs_capped']['mae']:.4f}, "
          f"NASA={xgb_results['metrics_vs_capped']['nasa_score']:.4f}")

    # Evaluate baselines
    print("\n--- Baselines ---")
    baseline_results, b_units, b_cycles = evaluate_baselines_on_test()
    for name, res in baseline_results.items():
        print(f"  {name} vs TRUE:   RMSE={res['vs_true']['rmse']:.4f}, "
              f"MAE={res['vs_true']['mae']:.4f}, NASA={res['vs_true']['nasa_score']:.4f}")
        print(f"  {name} vs CAPPED: RMSE={res['vs_capped']['rmse']:.4f}, "
              f"MAE={res['vs_capped']['mae']:.4f}, NASA={res['vs_capped']['nasa_score']:.4f}")

    # Paired bootstrap: RF vs XGBoost on test RMSE
    rf_err = np.array(rf_results["predictions"]) - y_test_true
    xgb_err = np.array(xgb_results["predictions"]) - y_test_true
    boot_rf_xgb = paired_bootstrap_rmse_diff(rf_err, xgb_err)
    print("\n--- Paired bootstrap: RF vs XGBoost (test RMSE, 1000 resamples, seed 42) ---")
    print(f"  RMSE_RF - RMSE_XGB = {boot_rf_xgb['point_estimate']:.4f}, "
          f"95% CI [{boot_rf_xgb['ci_lower']:.4f}, {boot_rf_xgb['ci_upper']:.4f}]")
    print(f"  -> {boot_rf_xgb['interpretation']}")

    # Save test predictions
    output_dir = Path("reports/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    rf_pred_df = pd.DataFrame({
        "unit_number": test_units,
        "cycle": test_cycles,
        "true_rul": y_test_true,
        "capped_rul": y_test_capped,
        "predicted": rf_results["predictions"]
    })
    rf_pred_df.to_csv(output_dir / "rf_predictions_test.csv", index=False)
    print(f"\nRF test predictions saved to {output_dir / 'rf_predictions_test.csv'}")

    xgb_pred_df = pd.DataFrame({
        "unit_number": test_units,
        "cycle": test_cycles,
        "true_rul": y_test_true,
        "capped_rul": y_test_capped,
        "predicted": xgb_results["predictions"]
    })
    xgb_pred_df.to_csv(output_dir / "xgb_predictions_test.csv", index=False)
    print(f"XGB test predictions saved to {output_dir / 'xgb_predictions_test.csv'}")

    for name, res in baseline_results.items():
        pred_df = pd.DataFrame({
            "unit_number": b_units,
            "cycle": b_cycles,
            "true_rul": y_test_true,
            "capped_rul": y_test_capped,
            "predicted": res["predictions"]
        })
        pred_df.to_csv(output_dir / f"{name}_predictions_test.csv", index=False)

    # Save combined metrics
    all_metrics_dict = {
        "rf_fd001": {
            "model_type": "RandomForestRegressor",
            "subset": "FD001",
            "target": "rul_capped",
            "test_vs_true_rul": rf_results["metrics_vs_true"],
            "test_vs_capped_rul": rf_results["metrics_vs_capped"],
            "note": "Evaluated on official test set (100 engines, last-cycle rows)"
        },
        "xgb_fd001": {
            "model_type": "XGBRegressor",
            "subset": "FD001",
            "target": "rul_capped",
            "test_vs_true_rul": xgb_results["metrics_vs_true"],
            "test_vs_capped_rul": xgb_results["metrics_vs_capped"],
            "note": ("First test-set contact for XGBoost; search used only train/val "
                     "(early stopping + selection on val).")
        },
        "mean_predictor": {
            "model_type": "MeanPredictor",
            "subset": "FD001",
            "target": "rul_capped",
            "test_vs_true_rul": baseline_results["mean"]["vs_true"],
            "test_vs_capped_rul": baseline_results["mean"]["vs_capped"]
        },
        "linear_regression": {
            "model_type": "LinearRegression",
            "subset": "FD001",
            "target": "rul_capped",
            "test_vs_true_rul": baseline_results["linear"]["vs_true"],
            "test_vs_capped_rul": baseline_results["linear"]["vs_capped"]
        },
        "paired_bootstrap_rf_vs_xgb": boot_rf_xgb
    }

    registry_path = output_dir / "model_results.json"
    with open(registry_path) as f:
        registry = json.load(f)

    registry["test_evaluation"] = all_metrics_dict

    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)

    print(f"\nTest evaluation saved to registry: {registry_path}")

    # Print summary table
    print("\n" + "=" * 100)
    print("TEST SET RESULTS SUMMARY (100 engines, last-cycle)")
    print("=" * 100)
    print(f"{'Model':<25} {'Target':<12} {'RMSE':>10} {'MAE':>10} {'NASA':>12}")
    print("-" * 100)
    print(f"{'RandomForest':<25} {'True RUL':<12} "
          f"{rf_results['metrics_vs_true']['rmse']:>10.4f} "
          f"{rf_results['metrics_vs_true']['mae']:>10.4f} "
          f"{rf_results['metrics_vs_true']['nasa_score']:>12.4f}")
    print(f"{'RandomForest':<25} {'Capped RUL':<12} "
          f"{rf_results['metrics_vs_capped']['rmse']:>10.4f} "
          f"{rf_results['metrics_vs_capped']['mae']:>10.4f} "
          f"{rf_results['metrics_vs_capped']['nasa_score']:>12.4f}")
    print(f"{'XGBoost':<25} {'True RUL':<12} "
          f"{xgb_results['metrics_vs_true']['rmse']:>10.4f} "
          f"{xgb_results['metrics_vs_true']['mae']:>10.4f} "
          f"{xgb_results['metrics_vs_true']['nasa_score']:>12.4f}")
    print(f"{'XGBoost':<25} {'Capped RUL':<12} "
          f"{xgb_results['metrics_vs_capped']['rmse']:>10.4f} "
          f"{xgb_results['metrics_vs_capped']['mae']:>10.4f} "
          f"{xgb_results['metrics_vs_capped']['nasa_score']:>12.4f}")
    for name, res in baseline_results.items():
        print(f"{name:<25} {'True RUL':<12} {res['vs_true']['rmse']:>10.4f} "
              f"{res['vs_true']['mae']:>10.4f} {res['vs_true']['nasa_score']:>12.4f}")
        print(f"{name:<25} {'Capped RUL':<12} {res['vs_capped']['rmse']:>10.4f} "
              f"{res['vs_capped']['mae']:>10.4f} {res['vs_capped']['nasa_score']:>12.4f}")
    print("-" * 100)
    print(f"Paired bootstrap RF - XGB (true RUL): diff={boot_rf_xgb['point_estimate']:.4f} "
          f"95% CI [{boot_rf_xgb['ci_lower']:.4f}, {boot_rf_xgb['ci_upper']:.4f}] "
          f"-> {boot_rf_xgb['interpretation']}")
    print("=" * 100)

    # Leakage sanity check
    val_rmse = meta.get("val_metrics", {}).get("rmse", 0)
    test_rmse = rf_results["metrics_vs_true"]["rmse"]
    print(f"\nLeakage check: Val RMSE={val_rmse:.4f}, Test RMSE={test_rmse:.4f}")
    if test_rmse > val_rmse * 2:
        print("WARNING: Test RMSE much higher than Val RMSE - possible overfitting or data shift")
    elif test_rmse < val_rmse * 0.5:
        print("WARNING: Test RMSE suspiciously low - possible leakage")
    else:
        print("OK: Test/Val RMSE ratio reasonable")


if __name__ == "__main__":
    main()
