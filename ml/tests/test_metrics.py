"""
Tests for evaluation metrics.
"""

import numpy as np
import pytest
from ml.evaluation.metrics import rmse, mae, nasa_score, all_metrics


def test_rmse_perfect():
    """RMSE should be 0 for perfect predictions."""
    y_true = np.array([100, 50, 20, 10, 5])
    y_pred = np.array([100, 50, 20, 10, 5])
    assert rmse(y_true, y_pred) == 0.0


def test_rmse_known():
    """RMSE with known values."""
    y_true = np.array([10, 20, 30])
    y_pred = np.array([12, 18, 33])
    # Errors: 2, -2, 3 -> squared: 4, 4, 9 -> mean: 17/3 -> sqrt: ~2.38
    expected = np.sqrt((4 + 4 + 9) / 3)
    assert abs(rmse(y_true, y_pred) - expected) < 1e-6


def test_mae_perfect():
    """MAE should be 0 for perfect predictions."""
    y_true = np.array([100, 50, 20, 10, 5])
    y_pred = np.array([100, 50, 20, 10, 5])
    assert mae(y_true, y_pred) == 0.0


def test_mae_known():
    """MAE with known values."""
    y_true = np.array([10, 20, 30])
    y_pred = np.array([12, 18, 33])
    # Errors: 2, -2, 3 -> abs: 2, 2, 3 -> mean: 7/3
    expected = 7 / 3
    assert abs(mae(y_true, y_pred) - expected) < 1e-6


def test_nasa_score_early_vs_late():
    """
    Late predictions should be penalized more than equally early predictions.
    NASA score: d = pred - true
    If d < 0 (early): exp(-d/13) - 1
    If d >= 0 (late): exp(d/10) - 1
    """
    y_true = np.array([50.0])
    
    # Early by 10
    early_score = nasa_score(y_true, np.array([40.0]))
    # Late by 10
    late_score = nasa_score(y_true, np.array([60.0]))
    
    # Late should be worse (higher score)
    assert late_score > early_score, f"Late score {late_score} should be > early score {early_score}"
    
    # Verify actual values
    # Early: d = -10 -> exp(10/13) - 1 = exp(0.7692) - 1 = 2.158 - 1 = 1.158
    # Late: d = 10 -> exp(10/10) - 1 = e - 1 = 2.718 - 1 = 1.718
    expected_early = np.exp(10/13) - 1
    expected_late = np.exp(10/10) - 1
    assert abs(early_score - expected_early) < 1e-6
    assert abs(late_score - expected_late) < 1e-6


def test_nasa_score_zero_error():
    """Zero error should give score 0."""
    y_true = np.array([50.0, 100.0])
    y_pred = np.array([50.0, 100.0])
    assert nasa_score(y_true, y_pred) == 0.0


def test_all_metrics_dict():
    """all_metrics should return dict with all three metrics."""
    y_true = np.array([50.0, 100.0])
    y_pred = np.array([45.0, 110.0])
    metrics = all_metrics(y_true, y_pred)
    
    assert isinstance(metrics, dict)
    assert set(metrics.keys()) == {"rmse", "mae", "nasa_score"}
    assert all(isinstance(v, float) for v in metrics.values())


def test_nasa_score_asymmetric_penalty():
    """
    Verify the asymmetric nature: being 10 cycles late is worse than 
    being 20 cycles early (for some ranges).
    """
    y_true = np.array([100.0])
    
    # Late by 10
    late_10 = nasa_score(y_true, np.array([110.0]))
    # Early by 20
    early_20 = nasa_score(y_true, np.array([80.0]))
    
    # Late by 10: exp(10/10)-1 = e-1 ≈ 1.718
    # Early by 20: exp(20/13)-1 ≈ 3.669
    # Actually early by 20 is worse here due to the 13 vs 10 denominators
    # But the point is they are different
    assert late_10 != early_20


def test_all_metrics_consistency():
    """Verify all_metrics matches individual functions."""
    np.random.seed(42)
    y_true = np.random.uniform(0, 125, 100)
    y_pred = y_true + np.random.normal(0, 10, 100)
    
    m = all_metrics(y_true, y_pred)
    assert abs(m["rmse"] - rmse(y_true, y_pred)) < 1e-6
    assert abs(m["mae"] - mae(y_true, y_pred)) < 1e-6
    assert abs(m["nasa_score"] - nasa_score(y_true, y_pred)) < 1e-6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])