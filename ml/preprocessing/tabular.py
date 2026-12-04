"""
AeroGuard Tabular Dataset Module

Creates tabular (per-cycle) datasets for Random Forest / XGBoost:
- Training: per-cycle scaled features + RUL labels + rolling means
- Validation: same as training
- Test: last observed row per test engine with true RUL

Rolling mean features use only current and past rows (min_periods=1)
to prevent lookahead leakage.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import logging

from .config import PreprocessingConfig

logger = logging.getLogger(__name__)


def add_rolling_features(df: pd.DataFrame,
                         feature_cols: List[str],
                         window: int = 5,
                         unit_col: str = "unit_number",
                         cycle_col: str = "cycle",
                         suffix: str = "_roll5") -> pd.DataFrame:
    """
    Add rolling mean features per engine.
    
    Uses min_periods=1 so first rows get their own value.
    Only uses current and past rows (no lookahead).
    
    Args:
        df: DataFrame with features
        feature_cols: Feature columns to compute rolling means for
        window: Rolling window size
        unit_col: Engine unit column
        cycle_col: Cycle column
        suffix: Suffix for new column names
        
    Returns:
        DataFrame with added rolling mean columns
    """
    result = df.copy()
    result = result.sort_values([unit_col, cycle_col]).reset_index(drop=True)
    
    # Ensure only existing feature columns are used
    existing_features = [c for c in feature_cols if c in df.columns]
    
    for feat in existing_features:
        roll_col = f"{feat}{suffix}"
        # Group by engine, compute rolling mean with min_periods=1
        result[roll_col] = (
            result.groupby(unit_col)[feat]
            .transform(lambda x: x.rolling(window=window, min_periods=1).mean())
        )
    
    new_cols = [f"{c}{suffix}" for c in existing_features]
    logger.info(f"Added {len(new_cols)} rolling mean features (window={window})")
    
    return result


def create_tabular_train(train_df: pd.DataFrame,
                         feature_cols: List[str],
                         config: PreprocessingConfig) -> pd.DataFrame:
    """
    Create tabular training dataset.
    
    Args:
        train_df: Training-split DataFrame with scaled features and RUL labels
        feature_cols: Scaled feature column names (with _scaled suffix)
        config: PreprocessingConfig
        
    Returns:
        Tabular DataFrame with: unit, cycle, split, features, rolling features, rul, rul_capped
    """
    df = train_df.copy()
    
    # Add rolling features
    df = add_rolling_features(df, feature_cols, window=5, 
                              unit_col=config.unit_col, cycle_col=config.cycle_col)
    
    # Add split column
    df["split"] = "train"
    
    # Select columns for tabular output
    # Keep: unit, cycle, split, scaled features, rolling features, rul, rul_capped
    roll_cols = [f"{c}_roll5" for c in feature_cols if f"{c}_roll5" in df.columns]
    output_cols = (
        [config.unit_col, config.cycle_col, "split"] +
        feature_cols +
        roll_cols +
        ["rul", "rul_capped"]
    )
    
    # Ensure all columns exist
    missing = [c for c in output_cols if c not in df.columns]
    if missing:
        logger.warning(f"Missing columns in tabular train: {missing}")
        output_cols = [c for c in output_cols if c in df.columns]
    
    tabular = df[output_cols].copy()
    logger.info(f"Tabular train: {tabular.shape}")
    
    return tabular


def create_tabular_val(val_df: pd.DataFrame,
                       feature_cols: List[str],
                       config: PreprocessingConfig) -> pd.DataFrame:
    """
    Create tabular validation dataset.
    
    Same as training but with split='val'.
    """
    df = val_df.copy()
    df = add_rolling_features(df, feature_cols, window=5,
                              unit_col=config.unit_col, cycle_col=config.cycle_col)
    df["split"] = "val"
    
    roll_cols = [f"{c}_roll5" for c in feature_cols if f"{c}_roll5" in df.columns]
    output_cols = (
        [config.unit_col, config.cycle_col, "split"] +
        feature_cols +
        roll_cols +
        ["rul", "rul_capped"]
    )
    
    missing = [c for c in output_cols if c not in df.columns]
    if missing:
        output_cols = [c for c in output_cols if c in df.columns]
    
    tabular = df[output_cols].copy()
    logger.info(f"Tabular val: {tabular.shape}")
    
    return tabular


def create_tabular_test(test_df: pd.DataFrame,
                        feature_cols: List[str],
                        rul_df: pd.DataFrame,
                        config: PreprocessingConfig) -> pd.DataFrame:
    """
    Create tabular test dataset: last observed row per test engine.
    
    Args:
        test_df: Test DataFrame with scaled features (may already have rul_true/rul_capped)
        feature_cols: Scaled feature column names
        rul_df: RUL DataFrame (index=unit_number, column=RUL)
        config: PreprocessingConfig
        
    Returns:
        Tabular test DataFrame with true RUL
    """
    # Add rolling features (computed on full test data per engine)
    test_with_roll = add_rolling_features(test_df, feature_cols, window=5,
                                          unit_col=config.unit_col, cycle_col=config.cycle_col)
    last_with_roll = test_with_roll.sort_values(config.cycle_col).groupby(config.unit_col).last().reset_index()
    
    # Drop existing rul_true/rul_capped if present (from earlier label step)
    # We'll use the authoritative values from the RUL file
    cols_to_drop = [c for c in ["rul_true", "rul_capped"] if c in last_with_roll.columns]
    if cols_to_drop:
        last_with_roll = last_with_roll.drop(columns=cols_to_drop)
    
    # Add true RUL from RUL file - ensure rul_df has unit_number as column for merge
    rul_info = rul_df.reset_index()  # index -> column 'unit_number'
    rul_info = rul_info.rename(columns={"RUL": "rul_true"})
    
    last_with_roll = last_with_roll.merge(rul_info, on=config.unit_col, how="left")
    
    # Verify merge worked
    if last_with_roll["rul_true"].isna().any():
        missing = last_with_roll[last_with_roll["rul_true"].isna()][config.unit_col].tolist()
        raise ValueError(f"RUL merge failed for engines: {missing}")
    
    # Add capped RUL
    last_with_roll["rul_capped"] = last_with_roll["rul_true"].clip(upper=config.rul_cap)
    
    # Add split column
    last_with_roll["split"] = "test"
    
    # Select output columns
    roll_cols = [f"{c}_roll5" for c in feature_cols if f"{c}_roll5" in last_with_roll.columns]
    output_cols = (
        [config.unit_col, config.cycle_col, "split"] +
        feature_cols +
        roll_cols +
        ["rul_true", "rul_capped"]
    )
    
    missing = [c for c in output_cols if c not in last_with_roll.columns]
    if missing:
        output_cols = [c for c in output_cols if c in last_with_roll.columns]
    
    tabular = last_with_roll[output_cols].copy()
    
    # Ensure engine order matches RUL file
    tabular = tabular.set_index(config.unit_col).loc[rul_df.index].reset_index()
    
    logger.info(f"Tabular test: {tabular.shape}")
    
    return tabular


def save_tabular(df: pd.DataFrame, output_path: Path) -> None:
    """Save tabular DataFrame as Parquet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info(f"Tabular saved to {output_path} ({df.shape})")


def load_tabular(input_path: Path) -> pd.DataFrame:
    """Load tabular DataFrame from Parquet."""
    return pd.read_parquet(input_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with synthetic data
    from .config import PreprocessingConfig
    
    config = PreprocessingConfig(window_size=5, rul_cap=125)
    
    # Synthetic train data: 2 engines
    data = []
    for eng in [1, 2]:
        n_cycles = 10 if eng == 1 else 8
        for cycle in range(1, n_cycles + 1):
            row = {"unit_number": eng, "cycle": cycle}
            row["sensor_2_scaled"] = cycle * 0.1
            row["sensor_3_scaled"] = cycle * 0.2
            row["rul"] = n_cycles - cycle
            row["rul_capped"] = min(125, n_cycles - cycle)
            data.append(row)
    
    train_df = pd.DataFrame(data)
    feat_cols = ["sensor_2_scaled", "sensor_3_scaled"]
    
    tabular = create_tabular_train(train_df, feat_cols, config)
    print("Tabular train:")
    print(tabular.head(10))
    print(f"\nColumns: {tabular.columns.tolist()}")
    print(f"Shape: {tabular.shape}")