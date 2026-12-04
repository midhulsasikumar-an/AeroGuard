"""
AeroGuard Feature Selection Module

Functions to identify and drop near-constant features based on
training-split data only (no data leakage).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import logging
import json

from .config import PreprocessingConfig, SETTING_COLS, SENSOR_COLS, ALL_FEATURE_COLS

logger = logging.getLogger(__name__)


def compute_feature_stds(df: pd.DataFrame,
                         feature_cols: List[str],
                         unit_col: str = "unit_number") -> pd.Series:
    """
    Compute standard deviation for each feature column.
    
    Args:
        df: DataFrame with feature columns
        feature_cols: List of feature column names
        unit_col: Engine unit column (not used in std computation)
        
    Returns:
        Series with feature names as index and std values
    """
    # Only compute on feature columns that exist
    existing_cols = [c for c in feature_cols if c in df.columns]
    missing = set(feature_cols) - set(existing_cols)
    if missing:
        logger.warning(f"Missing feature columns: {missing}")
    
    stds = df[existing_cols].std()
    return stds


def identify_near_constant_features(stds: pd.Series,
                                    threshold: float = 1e-6) -> Tuple[List[str], List[str]]:
    """
    Identify constant and near-constant features based on std threshold.
    
    Args:
        stds: Series of standard deviations per feature
        threshold: Std threshold below which feature is considered near-constant
        
    Returns:
        Tuple of (constant_features, near_constant_features)
        Note: constant_features is a subset of near_constant_features (std == 0)
    """
    constant = stds[stds == 0].index.tolist()
    near_constant = stds[stds <= threshold].index.tolist()
    
    logger.info(f"Constant features (std == 0): {constant}")
    logger.info(f"Near-constant features (std <= {threshold}): {near_constant}")
    
    return constant, near_constant


def drop_features(df: pd.DataFrame,
                  features_to_drop: List[str]) -> pd.DataFrame:
    """
    Drop specified feature columns from DataFrame.
    
    Args:
        df: Input DataFrame
        features_to_drop: List of column names to drop
        
    Returns:
        DataFrame with specified columns removed
    """
    existing_to_drop = [c for c in features_to_drop if c in df.columns]
    if len(existing_to_drop) != len(features_to_drop):
        missing = set(features_to_drop) - set(existing_to_drop)
        logger.warning(f"Features to drop not found in DataFrame: {missing}")
    
    result = df.drop(columns=existing_to_drop, errors="ignore")
    logger.info(f"Dropped {len(existing_to_drop)} features: {existing_to_drop}")
    return result


def select_features(train_df: pd.DataFrame,
                    config: PreprocessingConfig) -> Tuple[pd.DataFrame, Dict]:
    """
    Perform feature selection on training-split data.
    
    Computes std on training split only, identifies near-constant features,
    and drops them. Returns filtered DataFrame and selection metadata.
    
    Args:
        train_df: Training-split DataFrame (not full training data)
        config: PreprocessingConfig with threshold and feature columns
        
    Returns:
        Tuple of (filtered_train_df, selection_metadata)
    """
    feature_cols = config.feature_cols
    
    # Compute stds on training split only
    stds = compute_feature_stds(train_df, feature_cols, config.unit_col)
    
    # Identify near-constant features
    constant, near_constant = identify_near_constant_features(
        stds, config.near_constant_std_threshold
    )
    
    # Features to drop = near_constant
    features_to_drop = near_constant
    kept_features = [c for c in feature_cols if c not in features_to_drop]
    
    # Drop features
    filtered_df = drop_features(train_df, features_to_drop)
    
    # Metadata
    metadata = {
        "feature_stds": stds.to_dict(),
        "constant_features": constant,
        "near_constant_features": near_constant,
        "features_dropped": features_to_drop,
        "features_kept": kept_features,
        "n_original_features": len(feature_cols),
        "n_kept_features": len(kept_features),
        "n_dropped_features": len(features_to_drop),
        "std_threshold": config.near_constant_std_threshold
    }
    
    logger.info(f"Feature selection: {len(feature_cols)} -> {len(kept_features)} features")
    logger.info(f"Dropped: {features_to_drop}")
    logger.info(f"Kept: {kept_features}")
    
    return filtered_df, metadata


def apply_feature_selection(df: pd.DataFrame,
                            features_to_drop: List[str],
                            feature_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """
    Apply previously determined feature selection to a DataFrame.
    
    Used for validation and test sets to ensure consistent features.
    
    Args:
        df: DataFrame to filter
        features_to_drop: List of features to drop (from training selection)
        feature_cols: Original feature column list
        
    Returns:
        Tuple of (filtered_df, kept_features)
    """
    filtered_df = drop_features(df, features_to_drop)
    kept_features = [c for c in feature_cols if c not in features_to_drop]
    return filtered_df, kept_features


def save_feature_metadata(metadata: Dict, output_path: Path) -> None:
    """Save feature selection metadata to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Feature metadata saved to {output_path}")


def load_feature_metadata(input_path: Path) -> Dict:
    """Load feature selection metadata from JSON."""
    with open(input_path, "r") as f:
        return json.load(f)


def print_std_table(stds: pd.Series, title: str = "Feature Standard Deviations") -> None:
    """Print formatted std table for comparison."""
    print(f"\n{title}")
    print("=" * 60)
    print(f"{'Feature':<20} {'Std':>15} {'Status'}")
    print("-" * 60)
    for feat, std in stds.items():
        if std == 0:
            status = "CONSTANT"
        elif std <= 1e-6:
            status = "NEAR-CONSTANT"
        else:
            status = "OK"
        print(f"{feat:<20} {std:>15.6e} {status}")
    print("-" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with FD001 data
    from .data_loader import load_subset
    from .labels import add_rul_labels
    from .splits import split_engine_ids, apply_engine_split
    from .config import PreprocessingConfig
    
    config = PreprocessingConfig(subset="FD001", near_constant_std_threshold=1e-6)
    
    train_df, test_df, rul_df = load_subset("FD001")
    train_df = add_rul_labels(train_df, config)
    
    train_ids, val_ids = split_engine_ids(train_df, config)
    train_split, val_split = apply_engine_split(train_df, train_ids, val_ids)
    
    # Feature selection on training split only
    filtered_train, metadata = select_features(train_split, config)
    
    # Print std table
    stds = pd.Series(metadata["feature_stds"])
    print_std_table(stds, "FD001 Training Split Feature Std")
    
    # Compare with Stage 1 findings
    stage1_constant = {"sensor_1", "sensor_5", "sensor_10", "sensor_16", "sensor_18", "sensor_19"}
    found_constant = set(metadata["constant_features"])
    print(f"\nStage 1 constant sensors: {sorted(stage1_constant)}")
    print(f"Found constant sensors: {sorted(found_constant)}")
    print(f"Match: {stage1_constant == found_constant}")
    print(f"Any settings dropped: {any(c.startswith('setting') for c in metadata['features_dropped'])}")