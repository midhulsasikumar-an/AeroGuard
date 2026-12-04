"""
AeroGuard Final Test Set Evaluation

Evaluates the chosen Random Forest model (and baselines) on the 
official test set (100 engines, last-cycle rows).
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any

from ml.training.data import load_and_prepare, DataBundle
from ml.evaluation.metrics import all_metrics, save_metrics
from ml.preprocessing.config import PreprocessingConfig


def load_model_and_data():
    """Load the trained RF model and test data."""
    # Load model
    model = joblib.load("ml/saved_models/rf_fd001.joblib")
    
    # Load metadata for feature names
    with open("ml/saved_models/rf_fd001_meta.json") as f:
        meta = json.load(f)
    
    # Load test data
    test_df = pd.read_parquet("dataset/processed/FD001/tabular_test.parquet")
    
    feature_names = meta["feature_names"]
    
    X_test = test_df[feature_names].values
    y_test_true = test_df["rul_true"].values
    y_test_capped = test_df["rul_capped"].values
    test_units = test_df["unit_number"].values
    test_cycles = test_df["cycle"].values
    
    return model, feature_names, X_test, y_test_true, y_test_capped, test_units, test_cycles, meta


def evaluate_on_test(model, X_test, y_true, y_capped, units, cycles):
    """Evaluate model on test set against both true and capped RUL."""
    
    preds = model.predict(X_test)
    
    # Metrics against true RUL
    metrics_true = all_metrics(y_true, preds)
    
    # Metrics against capped RUL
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


def load_baseline_predictions():
    """Load baseline predictions for test set (if available)."""
    # We need to generate baseline predictions for test set
    # For now, we'll evaluate them fresh
    pass


def evaluate_baselines_on_test():
    """Evaluate mean and linear baselines on test set."""
    from sklearn.linear_model import LinearRegression
    
    # Load training data to fit baselines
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
    
    # Mean predictor
    mean_pred = float(np.mean(y_train))
    mean_preds = np.full(len(y_test_true), mean_pred)
    results["mean"] = {
        "vs_true": all_metrics(y_test_true, mean_preds),
        "vs_capped": all_metrics(y_test_capped, mean_preds),
        "predictions": mean_preds.tolist()
    }
    
    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    results["linear"] = {
        "vs_true": all_metrics(y_test_true, lr_preds),
        "vs_capped": all_metrics(y_test_capped, lr_preds),
        "predictions": lr_preds.tolist()
    }
    
    return results, test_df["unit_number"].values, test_df["cycle"].values


def main():
    print("="*80)
    print("FINAL TEST SET EVALUATION")
    print("="*80)
    
    # Load RF model
    model, feature_names, X_test, y_test_true, y_test_capped, test_units, test_cycles, meta = load_model_and_data()
    
    print(f"Test set: {len(y_test_true)} engines")
    print(f"True RUL range: {y_test_true.min()} - {y_test_true.max()}")
    print(f"Capped RUL range: {y_test_capped.min()} - {y_test_capped.max()}")
    print(f"Features: {len(feature_names)}")
    
    # Evaluate RF
    print("\n--- Random Forest ---")
    rf_results = evaluate_on_test(model, X_test, y_test_true, y_test_capped, test_units, test_cycles)
    
    print(f"  vs TRUE RUL:  RMSE={rf_results['metrics_vs_true']['rmse']:.4f}, MAE={rf_results['metrics_vs_true']['mae']:.4f}, NASA={rf_results['metrics_vs_true']['nasa_score']:.4f}")
    print(f"  vs CAPPED:    RMSE={rf_results['metrics_vs_capped']['rmse']:.4f}, MAE={rf_results['metrics_vs_capped']['mae']:.4f}, NASA={rf_results['metrics_vs_capped']['nasa_score']:.4f}")
    
    # Evaluate baselines
    print("\n--- Baselines ---")
    baseline_results, b_units, b_cycles = evaluate_baselines_on_test()
    
    for name, res in baseline_results.items():
        print(f"  {name} vs TRUE:  RMSE={res['vs_true']['rmse']:.4f}, MAE={res['vs_true']['mae']:.4f}, NASA={res['vs_true']['nasa_score']:.4f}")
        print(f"  {name} vs CAPPED: RMSE={res['vs_capped']['rmse']:.4f}, MAE={res['vs_capped']['mae']:.4f}, NASA={res['vs_capped']['nasa_score']:.4f}")
    
    # Save test predictions
    output_dir = Path("reports/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # RF predictions
    rf_pred_df = pd.DataFrame({
        "unit_number": test_units,
        "cycle": test_cycles,
        "true_rul": y_test_true,
        "capped_rul": y_test_capped,
        "predicted": rf_results["predictions"]
    })
    rf_pred_df.to_csv(output_dir / "rf_predictions_test.csv", index=False)
    print(f"\nRF test predictions saved to {output_dir / 'rf_predictions_test.csv'}")
    
    # Baseline predictions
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
        }
    }
    
    # Update model registry
    registry_path = output_dir / "model_results.json"
    with open(registry_path) as f:
        registry = json.load(f)
    
    registry["test_evaluation"] = all_metrics_dict
    
    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)
    
    print(f"\nTest evaluation saved to registry: {registry_path}")
    
    # Print summary table
    print("\n" + "="*100)
    print("TEST SET RESULTS SUMMARY (100 engines, last-cycle)")
    print("="*100)
    print(f"{'Model':<25} {'Target':<12} {'RMSE':>10} {'MAE':>10} {'NASA':>12}")
    print("-"*100)
    print(f"{'RandomForest':<25} {'True RUL':<12} {rf_results['metrics_vs_true']['rmse']:>10.4f} {rf_results['metrics_vs_true']['mae']:>10.4f} {rf_results['metrics_vs_true']['nasa_score']:>12.4f}")
    print(f"{'RandomForest':<25} {'Capped RUL':<12} {rf_results['metrics_vs_capped']['rmse']:>10.4f} {rf_results['metrics_vs_capped']['mae']:>10.4f} {rf_results['metrics_vs_capped']['nasa_score']:>12.4f}")
    for name, res in baseline_results.items():
        print(f"{name:<25} {'True RUL':<12} {res['vs_true']['rmse']:>10.4f} {res['vs_true']['mae']:>10.4f} {res['vs_true']['nasa_score']:>12.4f}")
        print(f"{name:<25} {'Capped RUL':<12} {res['vs_capped']['rmse']:>10.4f} {res['vs_capped']['mae']:>10.4f} {res['vs_capped']['nasa_score']:>12.4f}")
    print("="*100)
    
    # Leakage sanity check
    # Check if val RMSE was suspiciously low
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