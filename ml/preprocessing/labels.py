"""
AeroGuard RUL Label Generation Module

Functions to compute RUL labels for training data, including
both uncapped and capped versions.
"""

import pandas as pd
import numpy as np
from typing import Tuple

from .config import PreprocessingConfig


def compute_training_rul(train_df: pd.DataFrame, 
                         unit_col: str = "unit_number",
                         cycle_col: str = "cycle") -> pd.DataFrame:
    """
    Compute uncapped RUL for training data.
    
    For each engine, RUL = max_cycle_of_engine - current_cycle.
    At the last cycle (failure), RUL = 0.
    
    Args:
        train_df: Training DataFrame with unit_number and cycle columns
        unit_col: Column name for engine unit
        cycle_col: Column name for cycle number
        
    Returns:
        DataFrame with added 'rul' column (uncapped)
    """
    df = train_df.copy()
    
    # Get max cycle per engine
    max_cycles = df.groupby(unit_col)[cycle_col].max().rename("max_cycle")
    
    # Merge max_cycle back to dataframe
    df = df.merge(max_cycles, left_on=unit_col, right_index=True)
    
    # Compute RUL
    df["rul"] = df["max_cycle"] - df[cycle_col]
    
    # Verify: last cycle should have RUL = 0
    last_cycles = df.groupby(unit_col)[cycle_col].max()
    for unit, max_cycle in last_cycles.items():
        rul_at_last = df.loc[(df[unit_col] == unit) & (df[cycle_col] == max_cycle), "rul"]
        assert (rul_at_last == 0).all(), f"Engine {unit}: RUL at last cycle should be 0"
    
    # Drop the helper column
    df = df.drop(columns=["max_cycle"])
    
    return df


def apply_rul_cap(df: pd.DataFrame, 
                  rul_cap: int,
                  rul_col: str = "rul",
                  capped_col: str = "rul_capped") -> pd.DataFrame:
    """
    Apply RUL cap to create capped RUL column.
    
    Args:
        df: DataFrame with RUL column
        rul_cap: Maximum RUL value (cap)
        rul_col: Name of uncapped RUL column
        capped_col: Name for capped RUL column
        
    Returns:
        DataFrame with added capped RUL column
    """
    df = df.copy()
    df[capped_col] = df[rul_col].clip(upper=rul_cap)
    return df


def compute_test_rul(test_df: pd.DataFrame,
                     rul_df: pd.DataFrame,
                     unit_col: str = "unit_number",
                     cycle_col: str = "cycle",
                     rul_col: str = "RUL") -> pd.DataFrame:
    """
    Compute true RUL for all cycles in test data.
    
    For test data, we only have RUL at the last observed cycle.
    True RUL at earlier cycles = RUL_at_last + (last_cycle - current_cycle).
    
    Args:
        test_df: Test DataFrame
        rul_df: RUL DataFrame (index=unit_number, column=RUL)
        unit_col: Engine unit column name
        cycle_col: Cycle column name
        rul_col: RUL column name in rul_df
        
    Returns:
        Test DataFrame with added 'rul_true' column
    """
    df = test_df.copy()
    
    # Get last cycle per test engine
    last_cycles = df.groupby(unit_col)[cycle_col].max().rename("last_cycle")
    
    # Merge last_cycle and RUL from rul_df
    rul_info = rul_df[[rul_col]].copy()
    rul_info = rul_info.rename(columns={rul_col: "rul_at_last"})
    rul_info = rul_info.merge(last_cycles, left_index=True, right_index=True)
    
    # Merge into test dataframe
    df = df.merge(rul_info, left_on=unit_col, right_index=True)
    
    # Compute true RUL for each cycle
    df["rul_true"] = df["rul_at_last"] + (df["last_cycle"] - df[cycle_col])
    
    # Verify: at last cycle, rul_true should equal rul_at_last
    for unit in df[unit_col].unique():
        unit_data = df[df[unit_col] == unit]
        last_cycle = unit_data[cycle_col].max()
        last_row = unit_data[unit_data[cycle_col] == last_cycle]
        assert (last_row["rul_true"] == last_row["rul_at_last"]).all()
    
    # Drop helper columns
    df = df.drop(columns=["rul_at_last", "last_cycle"])
    
    return df


def add_rul_labels(train_df: pd.DataFrame,
                   config: PreprocessingConfig) -> pd.DataFrame:
    """
    Add both uncapped and capped RUL labels to training data.
    
    Args:
        train_df: Training DataFrame
        config: PreprocessingConfig with rul_cap
        
    Returns:
        DataFrame with 'rul' and 'rul_capped' columns
    """
    df = compute_training_rul(train_df, config.unit_col, config.cycle_col)
    df = apply_rul_cap(df, config.rul_cap, "rul", "rul_capped")
    return df


def add_test_rul_labels(test_df: pd.DataFrame,
                        rul_df: pd.DataFrame,
                        config: PreprocessingConfig) -> pd.DataFrame:
    """
    Add true RUL and capped RUL labels to test data.
    
    Args:
        test_df: Test DataFrame
        rul_df: RUL DataFrame
        config: PreprocessingConfig with rul_cap
        
    Returns:
        DataFrame with 'rul_true' and 'rul_capped' columns
    """
    df = compute_test_rul(test_df, rul_df, config.unit_col, config.cycle_col)
    df = apply_rul_cap(df, config.rul_cap, "rul_true", "rul_capped")
    return df


if __name__ == "__main__":
    # Quick test with synthetic data
    test_data = pd.DataFrame({
        "unit_number": [1, 1, 1, 2, 2, 2, 2],
        "cycle": [1, 2, 3, 1, 2, 3, 4]
    })
    
    # Compute RUL
    result = compute_training_rul(test_data)
    print("Training RUL:")
    print(result)
    
    # Apply cap
    result = apply_rul_cap(result, rul_cap=2)
    print("\nWith cap=2:")
    print(result)