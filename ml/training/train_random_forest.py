"""
AeroGuard Random Forest Training

Random Forest Regressor with hyperparameter tuning on validation set.
Uses the same train/val split from Stage 2.
"""

import time
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple, Union
from dataclasses import dataclass, asdict
from itertools import product

from sklearn.ensemble import RandomForestRegressor
from sklearn.base import BaseEstimator

from ml.training.data import load_and_prepare, DataBundle
from ml.evaluation.metrics import all_metrics, save_metrics
from ml.preprocessing.config import PreprocessingConfig


@dataclass
class RFResult:
    """Result container for Random Forest evaluation."""
    model_name: str
    config: Dict[str, Any]
    train_time_sec: float
    infer_time_sec: float
    val_all_metrics: Dict[str, float]
    val_last_metrics: Dict[str, float]
    val_predictions: np.ndarray
    val_last_predictions: np.ndarray
    feature_importances: np.ndarray


def evaluate_model(model: BaseEstimator,
                   X: np.ndarray,
                   y: np.ndarray,
                   model_name: str) -> Tuple[Dict[str, float], np.ndarray, float]:
    """
    Evaluate model and return metrics, predictions, and inference time.
    """
    start = time.perf_counter()
    preds = model.predict(X)
    infer_time = time.perf_counter() - start
    metrics = all_metrics(y, preds)
    return metrics, preds, infer_time


def run_rf_hyperparameter_search(bundle: DataBundle,
                                 param_grid: Dict[str, List],
                                 n_jobs: int = 4,
                                 seed: int = 42) -> Tuple[List[Dict], RFResult]:
    """
    Run hyperparameter search on validation set.
    
    Returns:
        (all_results_list, best_result)
    """
    print(f"Hyperparameter search with {len(list(product(*param_grid.values())))} configs...")
    print("="*100)
    print(f"{'Config':<60} {'Val RMSE':>10} {'Val MAE':>10} {'Val NASA':>12} {'Train(s)':>8}")
    print("-"*100)
    
    all_results = []
    best_rmse = float('inf')
    best_result = None
    
    for i, params in enumerate(product(*param_grid.values())):
        param_dict = dict(zip(param_grid.keys(), params))
        
        # Create model
        model = RandomForestRegressor(
            n_estimators=param_dict["n_estimators"],
            max_depth=param_dict["max_depth"],
            min_samples_leaf=param_dict["min_samples_leaf"],
            max_features=param_dict["max_features"],
            random_state=seed,
            n_jobs=n_jobs
        )
        
        # Train
        start = time.perf_counter()
        model.fit(bundle.X_train, bundle.y_train)
        train_time = time.perf_counter() - start
        
        # Evaluate on val all rows
        val_all_metrics, val_preds, infer_time = evaluate_model(
            model, bundle.X_val, bundle.y_val, "RF"
        )
        
        # Evaluate on val last-cycle
        val_last_metrics, val_last_preds, _ = evaluate_model(
            model, bundle.X_val_last, bundle.y_val_last, "RF (last)"
        )
        
        result = {
            "config": param_dict,
            "train_time_sec": train_time,
            "infer_time_sec": infer_time,
            "val_all_metrics": val_all_metrics,
            "val_last_metrics": val_last_metrics,
            "val_predictions": val_preds.tolist(),
            "val_last_predictions": val_last_preds.tolist(),
            "feature_importances": model.feature_importances_.tolist()
        }
        all_results.append(result)
        
        # Print progress
        rmse = val_all_metrics['rmse']
        mae = val_all_metrics['mae']
        nasa = val_all_metrics['nasa_score']
        marker = " <- BEST" if rmse < best_rmse else ""
        print(f"{i+1:3d} {str(param_dict):<55} {rmse:>10.4f} {mae:>10.4f} {nasa:>12.4f} {train_time:>8.2f}{marker}")
        
        if rmse < best_rmse:
            best_rmse = rmse
            best_result = RFResult(
                model_name="RandomForestRegressor",
                config=param_dict,
                train_time_sec=train_time,
                infer_time_sec=infer_time,
                val_all_metrics=val_all_metrics,
                val_last_metrics=val_last_metrics,
                val_predictions=val_preds,
                val_last_predictions=val_last_preds,
                feature_importances=model.feature_importances_
            )
    
    print("-"*100)
    print(f"Best config: {best_result.config}")
    print(f"Best val RMSE: {best_rmse:.4f}")
    
    return all_results, best_result


def run_rf_training():
    """Main entry point for Random Forest training."""
    config = PreprocessingConfig()
    processed_dir = Path("dataset/processed/FD001")
    output_dir = Path("reports/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading data...")
    bundle = load_and_prepare(processed_dir, "rul_capped")
    print(f"Train: {bundle.X_train.shape}, Val: {bundle.X_val.shape}, Test: {bundle.X_test.shape}")
    
    # Define hyperparameter grid (modest for 8GB RAM)
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [10, 15, 20, None],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", 0.3]
    }
    
    # Run hyperparameter search
    all_results, best_result = run_rf_hyperparameter_search(
        bundle, param_grid, n_jobs=4, seed=42
    )
    
    # Save all tuning results
    tuning_df = pd.DataFrame([
        {
            **r["config"],
            "val_rmse": r["val_all_metrics"]["rmse"],
            "val_mae": r["val_all_metrics"]["mae"],
            "val_nasa": r["val_all_metrics"]["nasa_score"],
            "val_last_rmse": r["val_last_metrics"]["rmse"],
            "val_last_mae": r["val_last_metrics"]["mae"],
            "val_last_nasa": r["val_last_metrics"]["nasa_score"],
            "train_time_sec": r["train_time_sec"],
            "infer_time_sec": r["infer_time_sec"]
        }
        for r in all_results
    ])
    tuning_df.to_csv(output_dir / "rf_tuning.csv", index=False)
    print(f"\nTuning results saved to {output_dir / 'rf_tuning.csv'}")
    
    # Save best model
    print(f"\nTraining final model with best config: {best_result.config}")
    best_model = RandomForestRegressor(
        n_estimators=best_result.config["n_estimators"],
        max_depth=best_result.config["max_depth"],
        min_samples_leaf=best_result.config["min_samples_leaf"],
        max_features=best_result.config["max_features"],
        random_state=42,
        n_jobs=4
    )
    
    start = time.perf_counter()
    best_model.fit(bundle.X_train, bundle.y_train)
    final_train_time = time.perf_counter() - start
    
    # Evaluate on val (again, for final confirmation)
    val_all_metrics, val_preds, val_infer_time = evaluate_model(
        best_model, bundle.X_val, bundle.y_val, "RF"
    )
    val_last_metrics, val_last_preds, _ = evaluate_model(
        best_model, bundle.X_val_last, bundle.y_val_last, "RF (last)"
    )
    
    print(f"\nFinal model evaluation:")
    print(f"  Val all: RMSE={val_all_metrics['rmse']:.4f}, MAE={val_all_metrics['mae']:.4f}, NASA={val_all_metrics['nasa_score']:.4f}")
    print(f"  Val last: RMSE={val_last_metrics['rmse']:.4f}, MAE={val_last_metrics['mae']:.4f}, NASA={val_last_metrics['nasa_score']:.4f}")
    print(f"  Train time: {final_train_time:.2f}s, Infer time: {val_infer_time:.4f}s")
    
    # Ablation: with cycle as feature
    print("\n--- Ablation: Adding cycle as feature ---")
    # For ablation, we need to add cycle to the features
    # The original data has cycle column in the tabular data
    # Let's load the raw tabular data with cycle
    train_df = pd.read_parquet("dataset/processed/FD001/tabular_train.parquet")
    val_df = pd.read_parquet("dataset/processed/FD001/tabular_val.parquet")
    
    feature_cols = best_result.config.get("feature_names", None)
    if feature_cols is None:
        # Get feature names from data helper
        from ml.training.data import get_feature_columns
        feature_cols = get_feature_columns(train_df)
    
    # Add cycle
    ablation_features = feature_cols + ["cycle"]
    
    X_train_abl = train_df[ablation_features].values
    y_train = train_df["rul_capped"].values
    X_val_abl = val_df[ablation_features].values
    y_val = val_df["rul_capped"].values
    
    # Val last-cycle with cycle
    val_last_df = val_df.sort_values("cycle").groupby("unit_number").last().reset_index()
    X_val_last_abl = val_last_df[ablation_features].values
    y_val_last = val_last_df["rul_capped"].values
    
    abl_model = RandomForestRegressor(
        n_estimators=best_result.config["n_estimators"],
        max_depth=best_result.config["max_depth"],
        min_samples_leaf=best_result.config["min_samples_leaf"],
        max_features=best_result.config["max_features"],
        random_state=42,
        n_jobs=4
    )
    
    start = time.perf_counter()
    abl_model.fit(X_train_abl, y_train)
    abl_train_time = time.perf_counter() - start
    
    abl_val_metrics, abl_val_preds, abl_infer_time = evaluate_model(
        abl_model, X_val_abl, y_val, "RF+cycle"
    )
    abl_val_last_metrics, abl_val_last_preds, _ = evaluate_model(
        abl_model, X_val_last_abl, y_val_last, "RF+cycle (last)"
    )
    
    print(f"  With cycle - Val all: RMSE={abl_val_metrics['rmse']:.4f}, MAE={abl_val_metrics['mae']:.4f}, NASA={abl_val_metrics['nasa_score']:.4f}")
    print(f"  With cycle - Val last: RMSE={abl_val_last_metrics['rmse']:.4f}, MAE={abl_val_last_metrics['mae']:.4f}, NASA={abl_val_last_metrics['nasa_score']:.4f}")
    print(f"  Train time: {abl_train_time:.2f}s")
    
    # Save final model
    model_dir = Path("ml/saved_models")
    model_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = model_dir / "rf_fd001.joblib"
    joblib.dump(best_model, model_path)
    print(f"\nModel saved to {model_path}")
    
    # Save metadata
    meta = {
        "model_type": "RandomForestRegressor",
        "subset": "FD001",
        "target": "rul_capped",
        "hyperparameters": best_result.config,
        "feature_names": feature_cols,
        "n_features": len(feature_cols),
        "seed": 42,
        "train_time_sec": final_train_time,
        "infer_time_sec": val_infer_time,
        "val_metrics": val_all_metrics,
        "val_last_metrics": val_last_metrics,
        "ablation_with_cycle": {
            "val_metrics": abl_val_metrics,
            "val_last_metrics": abl_val_last_metrics,
            "train_time_sec": abl_train_time
        },
        "library_versions": {
            "sklearn": __import__("sklearn").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__
        },
        "date": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    meta_path = model_dir / "rf_fd001_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata saved to {meta_path}")
    
    # Save predictions
    output_dir = Path("reports/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Val predictions
    val_pred_df = pd.DataFrame({
        "unit_number": bundle.val_units,
        "true": bundle.y_val,
        "predicted": best_result.val_predictions
    })
    # We don't have cycles in the bundle easily, but we can load from parquet
    val_df = pd.read_parquet("dataset/processed/FD001/tabular_val.parquet")
    val_pred_df["cycle"] = val_df["cycle"].values
    val_pred_df.to_csv(output_dir / "rf_predictions_val.csv", index=False)
    
    val_last_pred_df = pd.DataFrame({
        "unit_number": bundle.val_last_units,
        "cycle": bundle.val_last_cycles,
        "true": bundle.y_val_last,
        "predicted": best_result.val_last_predictions
    })
    val_last_pred_df.to_csv(output_dir / "rf_predictions_val_last.csv", index=False)
    
    # Feature importances
    fi_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": best_result.feature_importances
    }).sort_values("importance", ascending=False)
    fi_df.to_csv(output_dir / "rf_feature_importances.csv", index=False)
    
    # Save model results to registry
    registry_path = output_dir / "model_results.json"
    registry = {}
    if registry_path.exists():
        with open(registry_path) as f:
            registry = json.load(f)
    
    registry["rf_fd001"] = {
        "model_type": "RandomForestRegressor",
        "subset": "FD001",
        "target": "rul_capped",
        "hyperparameters": best_result.config,
        "feature_names": feature_cols,
        "n_features": len(feature_cols),
        "seed": 42,
        "train_time_sec": final_train_time,
        "infer_time_sec": val_infer_time,
        "val_all_metrics": val_all_metrics,
        "val_last_metrics": val_last_metrics,
        "ablation_with_cycle": {
            "val_all_metrics": abl_val_metrics,
            "val_last_metrics": abl_val_last_metrics,
            "train_time_sec": abl_train_time
        },
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "library_versions": {
            "sklearn": __import__("sklearn").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__
        }
    }
    
    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)
    
    print(f"\nModel registry updated: {registry_path}")
    
    # Print final summary
    print("\n" + "="*80)
    print("FINAL RANDOM FOREST RESULTS")
    print("="*80)
    print(f"Best config: {best_result.config}")
    print(f"Val all:    RMSE={val_all_metrics['rmse']:.4f} MAE={val_all_metrics['mae']:.4f} NASA={val_all_metrics['nasa_score']:.4f}")
    print(f"Val last:   RMSE={val_last_metrics['rmse']:.4f} MAE={val_last_metrics['mae']:.4f} NASA={val_last_metrics['nasa_score']:.4f}")
    print(f"With cycle: RMSE={abl_val_metrics['rmse']:.4f} MAE={abl_val_metrics['mae']:.4f} NASA={abl_val_metrics['nasa_score']:.4f}")
    print(f"Train time: {final_train_time:.2f}s")
    print("="*80)
    
    return best_model, best_result, all_results


def evaluate_model(model, X, y, name):
    start = time.perf_counter()
    preds = model.predict(X)
    infer_time = time.perf_counter() - start
    metrics = all_metrics(y, preds)
    return metrics, preds, infer_time


def all_metrics(y_true, y_pred):
    from ml.evaluation.metrics import all_metrics
    return all_metrics(y_true, y_pred)


if __name__ == "__main__":
    run_rf_training()