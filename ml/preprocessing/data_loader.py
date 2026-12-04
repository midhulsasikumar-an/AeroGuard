"""
AeroGuard Data Loader Module

Functions to load NASA C-MAPSS train/test/RUL files with proper
column names and validation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List
import logging

from .config import get_column_names, SETTING_COLS, SENSOR_COLS, ALL_FEATURE_COLS

logger = logging.getLogger(__name__)

# Expected column names for C-MAPSS data files
COLUMN_NAMES = get_column_names()
EXPECTED_NUM_COLS = len(COLUMN_NAMES)  # 26


def load_train_file(filepath: Path) -> pd.DataFrame:
    """
    Load a C-MAPSS training data file.
    
    Args:
        filepath: Path to train_FDxxx.txt file
        
    Returns:
        DataFrame with columns: unit_number, cycle, setting_1..3, sensor_1..21
    """
    df = pd.read_csv(
        filepath,
        sep=r'\s+',
        header=None,
        names=COLUMN_NAMES,
        dtype=float  # All columns are numeric
    )
    # Convert unit_number and cycle to int
    df["unit_number"] = df["unit_number"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def load_test_file(filepath: Path) -> pd.DataFrame:
    """
    Load a C-MAPSS test data file.
    
    Args:
        filepath: Path to test_FDxxx.txt file
        
    Returns:
        DataFrame with columns: unit_number, cycle, setting_1..3, sensor_1..21
    """
    df = pd.read_csv(
        filepath,
        sep=r'\s+',
        header=None,
        names=COLUMN_NAMES,
        dtype=float
    )
    df["unit_number"] = df["unit_number"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def load_rul_file(filepath: Path) -> pd.DataFrame:
    """
    Load a C-MAPSS RUL file.
    
    Args:
        filepath: Path to RUL_FDxxx.txt file
        
    Returns:
        DataFrame with index=unit_number (1-based) and column 'RUL'
    """
    df = pd.read_csv(
        filepath,
        sep=r'\s+',
        header=None,
        names=["RUL"],
        dtype=int
    )
    # Unit numbers start from 1
    df.index = df.index + 1
    df.index.name = "unit_number"
    return df


def validate_dataframe(df: pd.DataFrame, name: str, expected_cols: int = EXPECTED_NUM_COLS) -> None:
    """
    Validate a loaded DataFrame.
    
    Args:
        df: DataFrame to validate
        name: Name for error messages
        expected_cols: Expected number of columns
        
    Raises:
        ValueError: If validation fails
    """
    # Check number of columns
    if df.shape[1] != expected_cols:
        raise ValueError(f"{name}: Expected {expected_cols} columns, got {df.shape[1]}")
    
    # Check for NaN values
    nan_count = df.isnull().sum().sum()
    if nan_count > 0:
        raise ValueError(f"{name}: Contains {nan_count} NaN values")
    
    # Check all columns are numeric
    non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise ValueError(f"{name}: Non-numeric columns found: {non_numeric}")
    
    # Check unit_number and cycle are integers
    if "unit_number" in df.columns:
        if not pd.api.types.is_integer_dtype(df["unit_number"]):
            raise ValueError(f"{name}: unit_number must be integer")
    if "cycle" in df.columns:
        if not pd.api.types.is_integer_dtype(df["cycle"]):
            raise ValueError(f"{name}: cycle must be integer")
    
    logger.info(f"{name}: Validation passed - {df.shape[0]} rows, {df.shape[1]} cols")


def validate_rul_dataframe(rul_df: pd.DataFrame, test_df: pd.DataFrame, name: str) -> None:
    """
    Validate RUL DataFrame matches test engines.
    
    Args:
        rul_df: RUL DataFrame (index=unit_number, column=RUL)
        test_df: Test DataFrame
        name: Name for error messages
        
    Raises:
        ValueError: If validation fails
    """
    test_units = sorted(test_df["unit_number"].unique())
    rul_units = sorted(rul_df.index.tolist())
    
    if test_units != rul_units:
        missing_in_rul = set(test_units) - set(rul_units)
        extra_in_rul = set(rul_units) - set(test_units)
        msg = f"{name}: Unit mismatch - "
        if missing_in_rul:
            msg += f"missing in RUL: {sorted(missing_in_rul)}; "
        if extra_in_rul:
            msg += f"extra in RUL: {sorted(extra_in_rul)}"
        raise ValueError(msg)
    
    # Check RUL values are non-negative
    if (rul_df["RUL"] < 0).any():
        raise ValueError(f"{name}: RUL contains negative values")
    
    logger.info(f"{name}: RUL validation passed - {len(rul_df)} engines")


def load_subset(subset: str, raw_data_dir: str = "dataset/raw") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train, test, and RUL data for a subset.
    
    Args:
        subset: Subset name (e.g., "FD001")
        raw_data_dir: Directory containing raw data files
        
    Returns:
        Tuple of (train_df, test_df, rul_df)
    """
    base = Path(raw_data_dir)
    train_path = base / f"train_{subset}.txt"
    test_path = base / f"test_{subset}.txt"
    rul_path = base / f"RUL_{subset}.txt"
    
    for p in [train_path, test_path, rul_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")
    
    logger.info(f"Loading {subset} data...")
    train_df = load_train_file(train_path)
    test_df = load_test_file(test_path)
    rul_df = load_rul_file(rul_path)
    
    # Validate
    validate_dataframe(train_df, f"{subset} train")
    validate_dataframe(test_df, f"{subset} test")
    validate_rul_dataframe(rul_df, test_df, f"{subset} RUL")
    
    logger.info(f"{subset} loaded: train={train_df.shape}, test={test_df.shape}, rul={rul_df.shape}")
    
    return train_df, test_df, rul_df


if __name__ == "__main__":
    # Quick test
    logging.basicConfig(level=logging.INFO)
    train, test, rul = load_subset("FD001")
    print(f"Train: {train.shape}")
    print(f"Test: {test.shape}")
    print(f"RUL: {rul.shape}")
    print(f"Train units: {train['unit_number'].nunique()}")
    print(f"Test units: {test['unit_number'].nunique()}")
    print(f"RUL units: {len(rul)}")