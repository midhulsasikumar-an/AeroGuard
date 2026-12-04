"""
AeroGuard Evaluation Metrics

Implements RMSE, MAE, NASA score for RUL prediction evaluation.
"""

import numpy as np
from typing import Dict, Union, Tuple
from pathlib import Path
import json


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Squared Error.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        
    Returns:
        RMSE value
    """
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Error.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        
    Returns:
        MAE value
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    NASA asymmetric scoring function for RUL prediction.
    
    For early predictions (pred < true, d < 0): exp(-d/13) - 1
    For late predictions (pred >= true, d >= 0): exp(d/10) - 1
    Late predictions are penalized more heavily.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        
    Returns:
        Total NASA score (sum over all samples)
    """
    d = y_pred - y_true
    score = np.where(
        d < 0,
        np.exp(-d / 13.0) - 1,
        np.exp(d / 10.0) - 1
    )
    return float(np.sum(score))


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute all metrics at once.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        
    Returns:
        Dictionary with 'rmse', 'mae', 'nasa_score'
    """
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "nasa_score": nasa_score(y_true, y_pred)
    }


def save_metrics(metrics: Dict[str, float], output_path: Union[str, Path]) -> None:
    """Save metrics dict to JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)


def load_metrics(input_path: Union[str, Path]) -> Dict[str, float]:
    """Load metrics dict from JSON file."""
    with open(input_path, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    # Quick hand-calculated tests
    y_true = np.array([100, 50, 20, 10, 5])
    y_pred = np.array([100, 50, 20, 10, 5])  # Perfect
    print("Perfect:", all_metrics(y_true, y_pred))
    
    y_pred = np.array([90, 40, 10, 0, 0])  # Early by 10, 10, 10, 10, 5
    print("Early:", all_metrics(y_true, y_pred))
    
    y_pred = np.array([110, 60, 30, 20, 10])  # Late by 10, 10, 10, 10, 5
    print("Late:", all_metrics(y_true, y_pred))
    
    # Test that late is penalized more than early
    # Single sample: true=50, pred=40 (early by 10) vs pred=60 (late by 10)
    early_score = nasa_score(np.array([50]), np.array([40]))
    late_score = nasa_score(np.array([50]), np.array([60]))
    print(f"Early by 10 score: {early_score:.4f}")
    print(f"Late by 10 score: {late_score:.4f}")
    print(f"Late > Early: {late_score > early_score}")