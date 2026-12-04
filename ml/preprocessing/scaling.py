"""
AeroGuard Scaling Module

MinMaxScaler fitted on training-split data only, applied to
validation and test sets. Scaler saved with joblib.
"""

import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import logging

from sklearn.preprocessing import MinMaxScaler

from .config import PreprocessingConfig

logger = logging.getLogger(__name__)


def fit_scaler(train_df: pd.DataFrame,
               feature_cols: List[str],
               feature_range: Tuple[float, float] = (0.0, 1.0)) -> MinMaxScaler:
    """
    Fit MinMaxScaler on training-split features only.
    
    Args:
        train_df: Training-split DataFrame
        feature_cols: List of feature column names to scale
        feature_range: Output range for scaling
        
    Returns:
        Fitted MinMaxScaler
    """
    # Ensure all feature columns exist
    missing = set(feature_cols) - set(train_df.columns)
    if missing:
        raise ValueError(f"Missing feature columns in training data: {missing}")
    
    # Fit scaler on training data only
    scaler = MinMaxScaler(feature_range=feature_range)
    scaler.fit(train_df[feature_cols])
    
    logger.info(f"Scaler fitted on {len(train_df)} samples, {len(feature_cols)} features")
    logger.info(f"Feature ranges: min={scaler.data_min_}, max={scaler.data_max_}")
    
    return scaler


def apply_scaler(df: pd.DataFrame,
                 scaler: MinMaxScaler,
                 feature_cols: List[str],
                 suffix: str = "_scaled") -> pd.DataFrame:
    """
    Apply fitted scaler to DataFrame features.
    
    Creates new columns with suffix to preserve original values.
    
    Args:
        df: DataFrame to transform
        scaler: Fitted MinMaxScaler
        feature_cols: Feature column names
        suffix: Suffix for scaled column names
        
    Returns:
        DataFrame with added scaled columns
    """
    result = df.copy()
    
    # Check all feature columns exist
    missing = set(feature_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing feature columns in data: {missing}")
    
    # Transform
    scaled_values = scaler.transform(df[feature_cols])
    scaled_col_names = [f"{col}{suffix}" for col in feature_cols]
    result[scaled_col_names] = scaled_values
    
    logger.info(f"Applied scaler: added {len(scaled_col_names)} scaled columns")
    
    return result


def inverse_transform(scaler: MinMaxScaler,
                      scaled_values: np.ndarray,
                      feature_cols: List[str]) -> pd.DataFrame:
    """
    Inverse transform scaled values back to original space.
    
    Args:
        scaler: Fitted MinMaxScaler
        scaled_values: Array of scaled values
        feature_cols: Feature column names
        
    Returns:
        DataFrame with original-scale values
    """
    original = scaler.inverse_transform(scaled_values)
    return pd.DataFrame(original, columns=feature_cols)


def save_scaler(scaler: MinMaxScaler, output_path: Path) -> None:
    """Save scaler to disk using joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, output_path)
    logger.info(f"Scaler saved to {output_path}")


def load_scaler(input_path: Path) -> MinMaxScaler:
    """Load scaler from disk."""
    scaler = joblib.load(input_path)
    logger.info(f"Scaler loaded from {input_path}")
    return scaler


def get_scaler_params(scaler: MinMaxScaler, feature_cols: List[str]) -> Dict:
    """
    Extract scaler parameters for metadata.
    
    Returns:
        Dictionary with min, max, scale, and feature_range per feature
    """
    return {
        "feature_names": feature_cols,
        "feature_range": scaler.feature_range,
        "min_per_feature": dict(zip(feature_cols, scaler.data_min_.tolist())),
        "max_per_feature": dict(zip(feature_cols, scaler.data_max_.tolist())),
        "scale_per_feature": dict(zip(feature_cols, scaler.scale_.tolist())),
        "n_samples_seen": int(scaler.n_samples_seen_)
    }


def verify_scaler_fit(scaler: MinMaxScaler,
                      train_df: pd.DataFrame,
                      feature_cols: List[str],
                      tolerance: float = 1e-10) -> bool:
    """
    Verify scaler min/max match training data min/max.
    
    Args:
        scaler: Fitted scaler
        train_df: Training data used for fitting
        feature_cols: Feature columns
        tolerance: Numerical tolerance
        
    Returns:
        True if verification passes
    """
    train_min = train_df[feature_cols].min().values
    train_max = train_df[feature_cols].max().values
    
    scaler_min = scaler.data_min_
    scaler_max = scaler.data_max_
    
    min_match = np.allclose(train_min, scaler_min, atol=tolerance)
    max_match = np.allclose(train_max, scaler_max, atol=tolerance)
    
    if not min_match:
        logger.warning("Scaler min does not match training data min")
        for i, col in enumerate(feature_cols):
            if abs(train_min[i] - scaler_min[i]) > tolerance:
                logger.warning(f"  {col}: train_min={train_min[i]:.6e}, scaler_min={scaler_min[i]:.6e}")
    
    if not max_match:
        logger.warning("Scaler max does not match training data max")
        for i, col in enumerate(feature_cols):
            if abs(train_max[i] - scaler_max[i]) > tolerance:
                logger.warning(f"  {col}: train_max={train_max[i]:.6e}, scaler_max={scaler_max[i]:.6e}")
    
    return min_match and max_match


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Quick test
    from sklearn.preprocessing import MinMaxScaler
    test_data = pd.DataFrame({
        "sensor_1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "sensor_2": [10.0, 20.0, 30.0, 40.0, 50.0],
        "sensor_3": [100.0, 200.0, 300.0, 400.0, 500.0]
    })
    
    scaler = fit_scaler(test_data, ["sensor_1", "sensor_2", "sensor_3"])
    scaled = apply_scaler(test_data, scaler, ["sensor_1", "sensor_2", "sensor_3"])
    print(scaled)
    print(f"Scaler params: {get_scaler_params(scaler, ['sensor_1', 'sensor_2', 'sensor_3'])}")