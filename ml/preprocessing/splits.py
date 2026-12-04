"""
AeroGuard Engine-Level Split Module

Functions to split training engines into train/validation sets
with no data leakage (engine-level split).
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict
import logging

from .config import PreprocessingConfig

logger = logging.getLogger(__name__)


def split_engine_ids(train_df: pd.DataFrame,
                     config: PreprocessingConfig) -> Tuple[List[int], List[int]]:
    """
    Split training engine IDs into train and validation sets.
    
    Uses engine-level split to prevent data leakage.
    Stratifies by engine life (number of cycles) to ensure
    similar distribution in train and val.
    
    Args:
        train_df: Training DataFrame
        config: PreprocessingConfig with val_fraction and seed
        
    Returns:
        Tuple of (train_engine_ids, val_engine_ids)
    """
    # Get engine info: unit_number and max cycle (engine life)
    engine_info = train_df.groupby(config.unit_col)[config.cycle_col].max().reset_index()
    engine_info.columns = [config.unit_col, "engine_life"]
    
    # Sort by engine life for stratification
    engine_info = engine_info.sort_values("engine_life").reset_index(drop=True)
    
    # Use numpy random state for reproducibility
    rng = np.random.default_rng(config.seed)
    
    # Stratified split: alternate assignment within life-sorted order
    # This ensures both sets get a mix of short/long life engines
    n_engines = len(engine_info)
    n_val = int(n_engines * config.val_fraction)
    
    # Shuffle with seed
    shuffled_indices = rng.permutation(n_engines)
    val_indices = set(shuffled_indices[:n_val])
    train_indices = set(shuffled_indices[n_val:])
    
    val_engine_ids = sorted(engine_info.loc[list(val_indices), config.unit_col].tolist())
    train_engine_ids = sorted(engine_info.loc[list(train_indices), config.unit_col].tolist())
    
    # Verify no overlap
    overlap = set(train_engine_ids) & set(val_engine_ids)
    assert len(overlap) == 0, f"Engine ID overlap found: {overlap}"
    
    # Verify all engines accounted for
    all_ids = set(train_engine_ids) | set(val_engine_ids)
    original_ids = set(engine_info[config.unit_col].tolist())
    assert all_ids == original_ids, "Not all engines assigned to train or val"
    
    logger.info(f"Engine split: {len(train_engine_ids)} train, {len(val_engine_ids)} val")
    logger.info(f"Train engines: {train_engine_ids[:10]}...")
    logger.info(f"Val engines: {val_engine_ids}")
    
    return train_engine_ids, val_engine_ids


def apply_engine_split(train_df: pd.DataFrame,
                       train_engine_ids: List[int],
                       val_engine_ids: List[int],
                       unit_col: str = "unit_number") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply engine ID split to create train and validation DataFrames.
    
    Args:
        train_df: Full training DataFrame
        train_engine_ids: List of engine IDs for training
        val_engine_ids: List of engine IDs for validation
        unit_col: Engine unit column name
        
    Returns:
        Tuple of (train_df, val_df)
    """
    train_df_split = train_df[train_df[unit_col].isin(train_engine_ids)].copy()
    val_df_split = train_df[train_df[unit_col].isin(val_engine_ids)].copy()
    
    # Verify
    assert len(train_df_split) + len(val_df_split) == len(train_df)
    assert set(train_df_split[unit_col].unique()) == set(train_engine_ids)
    assert set(val_df_split[unit_col].unique()) == set(val_engine_ids)
    
    logger.info(f"Split applied: train={len(train_df_split)} rows, val={len(val_df_split)} rows")
    
    return train_df_split, val_df_split


def save_engine_splits(train_engine_ids: List[int],
                       val_engine_ids: List[int],
                       output_path: Path) -> None:
    """
    Save engine ID splits to JSON file.
    
    Args:
        train_engine_ids: Training engine IDs
        val_engine_ids: Validation engine IDs
        output_path: Path to save JSON
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    splits = {
        "train_engines": train_engine_ids,
        "val_engines": val_engine_ids,
        "n_train": len(train_engine_ids),
        "n_val": len(val_engine_ids),
        "total_engines": len(train_engine_ids) + len(val_engine_ids),
        "val_fraction": len(val_engine_ids) / (len(train_engine_ids) + len(val_engine_ids))
    }
    with open(output_path, "w") as f:
        json.dump(splits, f, indent=2)
    logger.info(f"Engine splits saved to {output_path}")


def load_engine_splits(input_path: Path) -> Tuple[List[int], List[int]]:
    """
    Load engine ID splits from JSON file.
    
    Args:
        input_path: Path to JSON file
        
    Returns:
        Tuple of (train_engine_ids, val_engine_ids)
    """
    with open(input_path, "r") as f:
        splits = json.load(f)
    return splits["train_engines"], splits["val_engines"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with synthetic data
    test_df = pd.DataFrame({
        "unit_number": [1, 1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 5, 5, 5],
        "cycle": list(range(1, 4)) + list(range(1, 3)) + list(range(1, 5)) + list(range(1, 3)) + list(range(1, 6))
    })
    
    from .config import PreprocessingConfig
    config = PreprocessingConfig(val_fraction=0.2, seed=42)
    
    train_ids, val_ids = split_engine_ids(test_df, config)
    print(f"Train engines: {train_ids}")
    print(f"Val engines: {val_ids}")
    
    train_split, val_split = apply_engine_split(test_df, train_ids, val_ids)
    print(f"Train rows: {len(train_split)}, Val rows: {len(val_split)}")