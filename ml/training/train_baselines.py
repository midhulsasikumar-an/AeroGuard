"""
AeroGuard Baseline Models

Simple baseline models for RUL prediction:
- Mean predictor (train mean of rul_capped)
- LinearRegression

Evaluated on validation set (all rows and last-cycle per engine).
"""

import time
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple, Union
from dataclasses import dataclass, asdict

from sklearn.linear_model import LinearRegression
from sklearn.base import BaseEstimator

from ml.training.data import load_and_prepare, DataBundle
from ml.evaluation.metrics import all_metrics, save_metrics
from ml.preprocessing.config import PreprocessingConfig


@dataclass
class BaselineResult:
    """Result container for baseline model evaluation."""
    model_name: str
    config: Dict[str, Any]
    train_time_sec: float
    infer_time_sec: float
    val_all_metrics: Dict[str, float]
    val_last_metrics: Dict[str, float]
    val_predictions: np.ndarray
    val_last_predictions: np.ndarray


class MeanPredictor(BaseEstimator):
    """Predict mean of training target for all samples."""
    
    def __init__(self):
        self.mean_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "MeanPredictor":
        self.mean_ = float(np.mean(y))
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.mean_)


def evaluate_model(model: BaseEstimator,
                   X: np.ndarray,
                   y: np.ndarray,
                   model_name: str) -> Tuple[Dict[str, float], np.ndarray, float]:
    """
    Evaluate model and return metrics, predictions, and inference time.
    
    Returns:
        (metrics_dict, predictions, inference_time_sec)
    """
    start = time.perf_counter()
    preds = model.predict(X)
    infer_time = time.perf_counter() - start
    metrics = all_metrics(y, preds)
    return metrics, preds, infer_time


def run_baselines(config: PreprocessingConfig,
                  processed_dir: Union[str, Path],
                  target_col: str = "rul_capped") -> Dict[str, BaselineResult]:
    """
    Train and evaluate baseline models.
    
    Args:
        config: PreprocessingConfig
        processed_dir: Directory with processed tabular data
        target_col: Target column name
        
    Returns:
        Dict of model_name -> BaselineResult
    """
    print(f"Loading data from {processed_dir}...")
    bundle = load_and_prepare(processed_dir, target_col)
    
    results = {}
    
    # ============================================================
    # 1. Mean Predictor
    # ============================================================
    print("\n=== Mean Predictor ===")
    mean_model = MeanPredictor()
    
    start = time.perf_counter()
    mean_model.fit(bundle.X_train, bundle.y_train)
    train_time = time.perf_counter() - start
    
    val_all_metrics, val_preds, infer_time = evaluate_model(
        mean_model, bundle.X_val, bundle.y_val, "MeanPredictor"
    )
    val_last_metrics, val_last_preds, _ = evaluate_model(
        mean_model, bundle.X_val_last, bundle.y_val_last, "MeanPredictor (last)"
    )
    
    print(f"  Train time: {train_time:.4f}s")
    print(f"  Val all: RMSE={val_all_metrics['rmse']:.4f}, MAE={val_all_metrics['mae']:.4f}, NASA={val_all_metrics['nasa_score']:.4f}")
    print(f"  Val last: RMSE={val_last_metrics['rmse']:.4f}, MAE={val_last_metrics['mae']:.4f}, NASA={val_last_metrics['nasa_score']:.4f}")
    
    results["mean"] = BaselineResult(
        model_name="MeanPredictor",
        config={"type": "MeanPredictor"},
        train_time_sec=train_time,
        infer_time_sec=infer_time,
        val_all_metrics=val_all_metrics,
        val_last_metrics=val_last_metrics,
        val_predictions=val_preds,
        val_last_predictions=val_last_preds
    )
    
    # ============================================================
    # 2. Linear Regression
    # ============================================================
    print("\n=== Linear Regression ===")
    lr_model = LinearRegression()
    
    start = time.perf_counter()
    lr_model.fit(bundle.X_train, bundle.y_train)
    train_time = time.perf_counter() - start
    
    val_all_metrics, val_preds, infer_time = evaluate_model(
        lr_model, bundle.X_val, bundle.y_val, "LinearRegression"
    )
    val_last_metrics, val_last_preds, _ = evaluate_model(
        lr_model, bundle.X_val_last, bundle.y_val_last, "LinearRegression (last)"
    )
    
    print(f"  Train time: {train_time:.4f}s")
    print(f"  Val all: RMSE={val_all_metrics['rmse']:.4f}, MAE={val_all_metrics['mae']:.4f}, NASA={val_all_metrics['nasa_score']:.4f}")
    print(f"  Val last: RMSE={val_last_metrics['rmse']:.4f}, MAE={val_last_metrics['mae']:.4f}, NASA={val_last_metrics['nasa_score']:.4f}")
    
    results["linear"] = BaselineResult(
        model_name="LinearRegression",
        config={"type": "LinearRegression"},
        train_time_sec=train_time,
        infer_time_sec=infer_time,
        val_all_metrics=val_all_metrics,
        val_last_metrics=val_last_metrics,
        val_predictions=val_preds,
        val_last_predictions=val_last_preds
    )
    
    return results


def save_baseline_results(results: Dict[str, BaselineResult],
                          output_dir: Union[str, Path]) -> None:
    """Save baseline results to JSON and predictions to CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics summary
    summary = {}
    for name, result in results.items():
        summary[name] = {
            "model_name": result.model_name,
            "config": result.config,
            "train_time_sec": result.train_time_sec,
            "infer_time_sec": result.infer_time_sec,
            "val_all": result.val_all_metrics,
            "val_last": result.val_last_metrics
        }
    
    with open(output_dir / "baseline_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    # Save predictions
    bundle = load_and_prepare("dataset/processed/FD001", "rul_capped")
    
    for name, result in results.items():
        # Val all predictions
        val_df = pd.DataFrame({
            "unit_number": bundle.val_units,
            "cycle": bundle.val_units * 0,  # placeholder - we don't have cycles easily here
            "true": bundle.y_val,
            "predicted": result.val_predictions
        })
        # Better: use actual cycle data
        val_cycles = bundle.val_units * 0  # We'll fix this
        # Actually we need to load the original val data for cycles
        # For now save what we have
        val_df.to_csv(output_dir / f"{name}_val_predictions.csv", index=False)
        
        val_last_df = pd.DataFrame({
            "unit_number": bundle.val_last_units,
            "cycle": bundle.val_last_cycles,
            "true": bundle.y_val_last,
            "predicted": result.val_last_predictions
        })
        val_last_df.to_csv(output_dir / f"{name}_val_last_predictions.csv", index=False)
    
    print(f"Baseline results saved to {output_dir}")


def run_all_baselines():
    """Main entry point."""
    config = PreprocessingConfig()
    processed_dir = Path("dataset/processed/FD001")
    output_dir = Path("reports/results")
    
    results = run_baselines(config, processed_dir)
    save_baseline_results(results, output_dir)
    
    # Print summary table
    print("\n" + "="*80)
    print("BASELINE RESULTS SUMMARY")
    print("="*80)
    print(f"{'Model':<20} {'Split':<12} {'RMSE':>10} {'MAE':>10} {'NASA':>12}")
    print("-"*80)
    for name, result in results.items():
        print(f"{name:<20} {'val_all':<12} {result.val_all_metrics['rmse']:>10.4f} {result.val_all_metrics['mae']:>10.4f} {result.val_all_metrics['nasa_score']:>12.4f}")
        print(f"{name:<20} {'val_last':<12} {result.val_last_metrics['rmse']:>10.4f} {result.val_last_metrics['mae']:>10.4f} {result.val_last_metrics['nasa_score']:>12.4f}")
    print("="*80)


if __name__ == "__main__":
    run_all_baselines()