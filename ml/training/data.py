"""
AeroGuard Training Data Helper

Loads and prepares X/y/unit/cycle from tabular parquet files for 
Random Forest / XGBoost training.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union
from dataclasses import dataclass

from ml.preprocessing.config import PreprocessingConfig


# Columns to EXCLUDE from features (these are identifiers/targets)
EXCLUDED_COLS = {
    "unit_number", "cycle", "split", "rul", "rul_capped", "rul_true"
}


@dataclass
class DataBundle:
    """Container for train/val/test data splits."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test_true: np.ndarray
    y_test_capped: np.ndarray
    feature_names: List[str]
    train_units: np.ndarray
    val_units: np.ndarray
    test_units: np.ndarray
    # For val last-cycle analysis
    X_val_last: np.ndarray
    y_val_last: np.ndarray
    val_last_units: np.ndarray
    val_last_cycles: np.ndarray


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Get feature column names (excludes identifiers and targets).
    
    Args:
        df: DataFrame with all columns
        
    Returns:
        List of feature column names
    """
    return [c for c in df.columns if c not in EXCLUDED_COLS]


def load_tabular_data(processed_dir: Union[str, Path]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train, val, test tabular parquet files.
    
    Args:
        processed_dir: Directory containing tabular_*.parquet files
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    processed_dir = Path(processed_dir)
    train_df = pd.read_parquet(processed_dir / "tabular_train.parquet")
    val_df = pd.read_parquet(processed_dir / "tabular_val.parquet")
    test_df = pd.read_parquet(processed_dir / "tabular_test.parquet")
    return train_df, val_df, test_df


def prepare_data_bundle(train_df: pd.DataFrame,
                        val_df: pd.DataFrame,
                        test_df: pd.DataFrame,
                        target_col: str = "rul_capped") -> DataBundle:
    """
    Prepare DataBundle from loaded DataFrames.
    
    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        test_df: Test DataFrame
        target_col: Target column name ("rul_capped" or "rul")
        
    Returns:
        DataBundle with all arrays
    """
    feature_names = get_feature_columns(train_df)
    
    # Verify no excluded columns in features
    for col in EXCLUDED_COLS:
        assert col not in feature_names, f"Excluded column {col} found in features"
    
    # Training data
    X_train = train_df[feature_names].values
    y_train = train_df[target_col].values
    train_units = train_df["unit_number"].values
    
    # Validation data (all rows)
    X_val = val_df[feature_names].values
    y_val = val_df[target_col].values
    val_units = val_df["unit_number"].values
    
    # Test data
    X_test = test_df[feature_names].values
    y_test_true = test_df["rul_true"].values
    y_test_capped = test_df["rul_capped"].values
    test_units = test_df["unit_number"].values
    
    # Val last-cycle: final row per validation engine
    val_last = val_df.sort_values("cycle").groupby("unit_number").last().reset_index()
    X_val_last = val_last[feature_names].values
    y_val_last = val_last[target_col].values
    val_last_units = val_last["unit_number"].values
    val_last_cycles = val_last["cycle"].values
    
    return DataBundle(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test_true=y_test_true,
        y_test_capped=y_test_capped,
        feature_names=feature_names,
        train_units=train_units,
        val_units=val_units,
        test_units=test_units,
        X_val_last=X_val_last,
        y_val_last=y_val_last,
        val_last_units=val_last_units,
        val_last_cycles=val_last_cycles
    )


def load_and_prepare(processed_dir: Union[str, Path],
                     target_col: str = "rul_capped") -> DataBundle:
    """
    Convenience function: load and prepare in one call.
    
    Args:
        processed_dir: Directory with tabular_*.parquet files
        target_col: Target column for train/val
        
    Returns:
        DataBundle
    """
    train_df, val_df, test_df = load_tabular_data(processed_dir)
    return prepare_data_bundle(train_df, val_df, test_df, target_col)


if __name__ == "__main__":
    # Quick test
    bundle = load_and_prepare("dataset/processed/FD001")
    print("Feature names:", bundle.feature_names)
    print(f"X_train: {bundle.X_train.shape}")
    print(f"y_train: {bundle.y_train.shape}")
    print(f"X_val: {bundle.X_val.shape}")
    print(f"y_val: {bundle.y_val.shape}")
    print(f"X_test: {bundle.X_test.shape}")
    print(f"y_test_true: {bundle.y_test_true.shape}")
    print(f"y_test_capped: {bundle.y_test_capped.shape}")
    print(f"Feature count: {len(bundle.feature_names)}")
    print(f"X_val_last: {bundle.X_val_last.shape}")
    print(f"y_val_last: {bundle.y_val_last.shape}")
    print(f"Val last units: {len(bundle.val_last_units)} (should be 20)")
    
    # Verify no excluded columns
    for col in EXCLUDED_COLS:
        assert col not in bundle.feature_names
    print("OK: No excluded columns in features")