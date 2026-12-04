"""
AeroGuard Sequence Generation Module

Creates sliding window sequences for LSTM models:
- Train/val: every window of window_size consecutive cycles per engine
- Test: exactly one window per test engine (last window_size cycles)
  with left-padding if needed
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import logging

from .config import PreprocessingConfig

logger = logging.getLogger(__name__)


def create_sequences_per_engine(df: pd.DataFrame,
                                feature_cols: List[str],
                                label_col: str,
                                window_size: int,
                                unit_col: str = "unit_number",
                                cycle_col: str = "cycle",
                                stride: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create sliding window sequences for a single split (train or val).
    
    For each engine, creates windows of window_size consecutive cycles.
    Label is the label_col value at the last cycle of the window.
    
    Args:
        df: DataFrame with features and labels
        feature_cols: List of feature column names (scaled)
        label_col: Target column name (e.g., 'rul_capped')
        window_size: Number of cycles per window
        unit_col: Engine unit column
        cycle_col: Cycle column
        stride: Step between windows (default 1 = all windows)
        
    Returns:
        Tuple of (X, y, engine_ids)
        X: (n_windows, window_size, n_features)
        y: (n_windows,)
        engine_ids: (n_windows,) engine ID for each window
    """
    # Ensure sorted by engine and cycle
    df = df.sort_values([unit_col, cycle_col]).reset_index(drop=True)
    
    X_list = []
    y_list = []
    engine_id_list = []
    
    for engine_id, group in df.groupby(unit_col):
        group = group.sort_values(cycle_col).reset_index(drop=True)
        n_cycles = len(group)
        
        if n_cycles < window_size:
            logger.warning(f"Engine {engine_id}: only {n_cycles} cycles (< window_size={window_size}), skipping")
            continue
        
        # Create sliding windows
        features = group[feature_cols].values  # (n_cycles, n_features)
        labels = group[label_col].values       # (n_cycles,)
        
        for start in range(0, n_cycles - window_size + 1, stride):
            end = start + window_size
            X_list.append(features[start:end])
            y_list.append(labels[end - 1])  # Label at last cycle of window
            engine_id_list.append(engine_id)
    
    if not X_list:
        return np.array([]), np.array([]), np.array([])
    
    X = np.stack(X_list)  # (n_windows, window_size, n_features)
    y = np.array(y_list)
    engine_ids = np.array(engine_id_list)
    
    logger.info(f"Created {len(X)} windows from {df[unit_col].nunique()} engines")
    
    return X, y, engine_ids


def create_test_sequences(test_df: pd.DataFrame,
                          feature_cols: List[str],
                          rul_df: pd.DataFrame,
                          window_size: int,
                          unit_col: str = "unit_number",
                          cycle_col: str = "cycle",
                          rul_col: str = "RUL") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Create test sequences: exactly one window per test engine.
    
    Takes the last window_size cycles of each test engine.
    If engine has fewer cycles, left-pads by repeating first row.
    
    Args:
        test_df: Test DataFrame with scaled features
        feature_cols: Scaled feature column names
        rul_df: RUL DataFrame (index=unit_number, column=RUL)
        window_size: Number of cycles per window
        unit_col: Engine unit column
        cycle_col: Cycle column
        rul_col: RUL column in rul_df
        
    Returns:
        Tuple of (X_test, y_test_true, y_test_capped, engine_ids, n_padded)
        X_test: (n_test_engines, window_size, n_features)
        y_test_true: (n_test_engines,) true RUL from RUL file
        y_test_capped: (n_test_engines,) capped RUL
        engine_ids: (n_test_engines,) engine IDs in RUL file order
        n_padded: Number of engines that needed padding
    """
    # Ensure test_df is sorted
    test_df = test_df.sort_values([unit_col, cycle_col]).reset_index(drop=True)
    
    # Get engine IDs in RUL file order (1-indexed)
    rul_engine_ids = rul_df.index.tolist()
    
    X_list = []
    y_true_list = []
    y_capped_list = []
    engine_id_list = []
    n_padded = 0
    
    for engine_id in rul_engine_ids:
        # Get this engine's test data
        engine_data = test_df[test_df[unit_col] == engine_id].sort_values(cycle_col)
        
        if len(engine_data) == 0:
            raise ValueError(f"Test engine {engine_id} not found in test data")
        
        n_cycles = len(engine_data)
        features = engine_data[feature_cols].values  # (n_cycles, n_features)
        
        if n_cycles >= window_size:
            # Take last window_size cycles
            window = features[-window_size:]
        else:
            # Left-pad by repeating first row
            n_padded += 1
            pad_length = window_size - n_cycles
            first_row = features[0:1]  # (1, n_features)
            padding = np.repeat(first_row, pad_length, axis=0)
            window = np.vstack([padding, features])
        
        X_list.append(window)
        
        # Get true RUL from RUL file
        rul_true = rul_df.loc[engine_id, rul_col]
        y_true_list.append(rul_true)
        
        # Capped RUL (will be capped later by config)
        engine_id_list.append(engine_id)
    
    X_test = np.stack(X_list)  # (n_engines, window_size, n_features)
    y_test_true = np.array(y_true_list)
    y_test_capped = y_test_true.copy()  # Will be capped by caller
    engine_ids = np.array(engine_id_list)
    
    logger.info(f"Test sequences: {len(X_test)} engines, {n_padded} padded")
    
    return X_test, y_test_true, y_test_capped, engine_ids, n_padded


def apply_rul_cap_to_array(y: np.ndarray, rul_cap: int) -> np.ndarray:
    """Apply RUL cap to array."""
    return np.clip(y, a_min=None, a_max=rul_cap)


def save_sequences(X: np.ndarray, y: np.ndarray, engine_ids: np.ndarray,
                   output_dir: Path, prefix: str) -> Dict[str, str]:
    """
    Save sequences to .npz file.
    
    Args:
        X: Features array (n_samples, window_size, n_features)
        y: Labels array (n_samples,)
        engine_ids: Engine IDs array (n_samples,)
        output_dir: Output directory
        prefix: File prefix (e.g., 'train', 'val', 'test')
        
    Returns:
        Dictionary with file paths
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as compressed npz
    npz_path = output_dir / f"{prefix}_sequences.npz"
    np.savez_compressed(npz_path, X=X, y=y, engine_ids=engine_ids)
    
    # Also save shapes for quick reference
    info = {
        "X_shape": list(X.shape),
        "y_shape": list(y.shape),
        "engine_ids_shape": list(engine_ids.shape),
        "n_samples": int(X.shape[0]),
        "window_size": int(X.shape[1]),
        "n_features": int(X.shape[2])
    }
    
    info_path = output_dir / f"{prefix}_sequences_info.json"
    import json
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    
    logger.info(f"Saved {prefix} sequences: X={X.shape}, y={y.shape}")
    
    return {
        "npz": str(npz_path),
        "info": str(info_path)
    }


def load_sequences(input_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load sequences from .npz file."""
    data = np.load(input_path)
    return data["X"], data["y"], data["engine_ids"]


def verify_sequence_shapes(X: np.ndarray, y: np.ndarray, engine_ids: np.ndarray,
                           expected_window_size: int, expected_n_features: int) -> bool:
    """Verify sequence array shapes."""
    assert X.ndim == 3, f"X must be 3D, got {X.ndim}D"
    assert y.ndim == 1, f"y must be 1D, got {y.ndim}D"
    assert engine_ids.ndim == 1, f"engine_ids must be 1D, got {engine_ids.ndim}D"
    assert X.shape[0] == y.shape[0] == engine_ids.shape[0], "Sample count mismatch"
    assert X.shape[1] == expected_window_size, f"Window size mismatch: {X.shape[1]} != {expected_window_size}"
    assert X.shape[2] == expected_n_features, f"Feature count mismatch: {X.shape[2]} != {expected_n_features}"
    return True


def check_chronological_order(X: np.ndarray, engine_ids: np.ndarray,
                              feature_cols: List[str],
                              cycle_col_idx: int = 1) -> bool:
    """
    Verify windows are from single engine and chronological.
    
    For a small synthetic check - verifies that within each window,
    the cycle column (if present) is strictly increasing.
    """
    # This is a basic check - in practice we verify during creation
    unique_engines = np.unique(engine_ids)
    for eng in unique_engines:
        eng_mask = engine_ids == eng
        eng_windows = X[eng_mask]
        # Check all windows for this engine have increasing cycles
        # (cycle_col_idx should be the index of 'cycle' in feature_cols)
        if cycle_col_idx < len(feature_cols):
            for w in eng_windows:
                cycles = w[:, cycle_col_idx]
                if not np.all(np.diff(cycles) > 0):
                    logger.warning(f"Engine {eng}: cycles not strictly increasing in a window")
                    return False
    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with synthetic data
    from .config import PreprocessingConfig
    
    config = PreprocessingConfig(window_size=5, rul_cap=125)
    
    # Create synthetic data: 2 engines, 10 and 8 cycles
    n_feat = 3
    feat_cols = [f"feat_{i}" for i in range(n_feat)]
    
    data = []
    for eng in [1, 2]:
        n_cycles = 10 if eng == 1 else 8
        for cycle in range(1, n_cycles + 1):
            row = {"unit_number": eng, "cycle": cycle}
            for i, fc in enumerate(feat_cols):
                row[fc] = cycle * (i + 1) * 0.1
            row["rul_capped"] = max(0, n_cycles - cycle)
            data.append(row)
    
    df = pd.DataFrame(data)
    
    # Train sequences
    X, y, eng_ids = create_sequences_per_engine(
        df, feat_cols, "rul_capped", config.window_size
    )
    print(f"Train: X={X.shape}, y={y.shape}, engines={eng_ids}")
    print(f"Engine 1 windows: {np.sum(eng_ids == 1)}")
    print(f"Engine 2 windows: {np.sum(eng_ids == 2)}")
    
    # Test sequences (simulate)
    test_df = df[df["unit_number"].isin([1, 2])].copy()
    rul_df = pd.DataFrame({"RUL": [3, 1]}, index=[1, 2])
    rul_df.index.name = "unit_number"
    
    X_test, y_true, y_capped, test_eng_ids, n_padded = create_test_sequences(
        test_df, feat_cols, rul_df, config.window_size
    )
    print(f"Test: X={X_test.shape}, y_true={y_true.shape}, padded={n_padded}")
    print(f"Test engines: {test_eng_ids}")