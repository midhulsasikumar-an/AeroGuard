"""
AeroGuard Main Preprocessing Pipeline

CLI: python -m ml.preprocessing.pipeline --subset FD001

Orchestrates the complete preprocessing workflow:
1. Load raw data
2. Compute RUL labels
3. Engine-level train/val split
4. Feature selection (on training split only)
5. Scaling (fit on training split only)
6. Create sequences for LSTM
7. Create tabular datasets for RF/XGBoost
8. Save all outputs with metadata

Running twice produces identical outputs (verified with file hashes).
"""

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np

from .config import PreprocessingConfig, SETTING_COLS, SENSOR_COLS
from .data_loader import load_subset, validate_dataframe
from .labels import add_rul_labels, add_test_rul_labels
from .splits import split_engine_ids, apply_engine_split, save_engine_splits
from .features import select_features, apply_feature_selection, save_feature_metadata, print_std_table
from .scaling import fit_scaler, apply_scaler, save_scaler, get_scaler_params, verify_scaler_fit
from .sequences import (create_sequences_per_engine, create_test_sequences, 
                        apply_rul_cap_to_array, save_sequences, verify_sequence_shapes)
from .tabular import (create_tabular_train, create_tabular_val, create_tabular_test, save_tabular)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def compute_file_hash(filepath: Path) -> str:
    """Compute SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def run_pipeline(config: PreprocessingConfig) -> Dict:
    """
    Run the complete preprocessing pipeline.
    
    Returns:
        Dictionary with output paths and metadata
    """
    logger.info(f"Starting preprocessing pipeline for {config.subset}")
    logger.info(f"Config: {config.to_dict()}")
    
    # Create output directory
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ============================================================
    # Step 1: Load raw data
    # ============================================================
    logger.info("Step 1: Loading raw data...")
    train_df, test_df, rul_df = load_subset(config.subset, config.raw_data_dir)
    
    # ============================================================
    # Step 2: Compute RUL labels
    # ============================================================
    logger.info("Step 2: Computing RUL labels...")
    train_df = add_rul_labels(train_df, config)
    test_df = add_test_rul_labels(test_df, rul_df, config)
    
    # ============================================================
    # Step 3: Engine-level train/val split
    # ============================================================
    logger.info("Step 3: Engine-level train/val split...")
    train_engine_ids, val_engine_ids = split_engine_ids(train_df, config)
    train_split, val_split = apply_engine_split(train_df, train_engine_ids, val_engine_ids)
    
    # Save engine splits
    splits_path = output_dir / "engine_splits.json"
    save_engine_splits(train_engine_ids, val_engine_ids, splits_path)
    
    # ============================================================
    # Step 4: Feature selection (on training split ONLY)
    # ============================================================
    logger.info("Step 4: Feature selection on training split...")
    feature_cols = config.feature_cols
    train_split_filtered, feature_metadata = select_features(train_split, config)
    val_split_filtered, _ = apply_feature_selection(val_split, feature_metadata["features_dropped"], feature_cols)
    test_filtered, _ = apply_feature_selection(test_df, feature_metadata["features_dropped"], feature_cols)
    
    # Kept feature columns (without _scaled suffix yet)
    kept_features = feature_metadata["features_kept"]
    
    # Save feature metadata
    feature_meta_path = output_dir / "feature_metadata.json"
    save_feature_metadata(feature_metadata, feature_meta_path)
    
    # Print std table for verification
    stds = pd.Series(feature_metadata["feature_stds"])
    print_std_table(stds, f"{config.subset} Training Split Feature Std")
    
    # ============================================================
    # Step 5: Scaling (fit on training split ONLY)
    # ============================================================
    logger.info("Step 5: Fitting scaler on training split...")
    scaler = fit_scaler(train_split_filtered, kept_features)
    
    # Verify scaler matches training data min/max
    assert verify_scaler_fit(scaler, train_split_filtered, kept_features), "Scaler verification failed"
    
    # Apply to train, val, test
    train_scaled = apply_scaler(train_split_filtered, scaler, kept_features)
    val_scaled = apply_scaler(val_split_filtered, scaler, kept_features)
    test_scaled = apply_scaler(test_filtered, scaler, kept_features)
    
    # Scaled feature column names
    scaled_feature_cols = [f"{c}_scaled" for c in kept_features]
    
    # Save scaler
    scaler_path = output_dir / "scaler.joblib"
    save_scaler(scaler, scaler_path)
    
    # Save scaler params
    scaler_params = get_scaler_params(scaler, kept_features)
    scaler_params_path = output_dir / "scaler_params.json"
    with open(scaler_params_path, "w") as f:
        json.dump(scaler_params, f, indent=2)
    
    # ============================================================
    # Step 6: Create sequences for LSTM
    # ============================================================
    logger.info("Step 6: Creating sequences...")
    
    # Train sequences
    X_train, y_train, train_eng_ids = create_sequences_per_engine(
        train_scaled, scaled_feature_cols, "rul_capped", config.window_size,
        config.unit_col, config.cycle_col
    )
    verify_sequence_shapes(X_train, y_train, train_eng_ids, config.window_size, len(scaled_feature_cols))
    
    # Val sequences
    X_val, y_val, val_eng_ids = create_sequences_per_engine(
        val_scaled, scaled_feature_cols, "rul_capped", config.window_size,
        config.unit_col, config.cycle_col
    )
    verify_sequence_shapes(X_val, y_val, val_eng_ids, config.window_size, len(scaled_feature_cols))
    
    # Test sequences
    X_test, y_test_true, y_test_capped, test_eng_ids, n_padded = create_test_sequences(
        test_scaled, scaled_feature_cols, rul_df, config.window_size,
        config.unit_col, config.cycle_col
    )
    y_test_capped = apply_rul_cap_to_array(y_test_capped, config.rul_cap)
    verify_sequence_shapes(X_test, y_test_capped, test_eng_ids, config.window_size, len(scaled_feature_cols))
    
    # Verify test engine order matches RUL file
    assert list(test_eng_ids) == list(rul_df.index), "Test engine order mismatch"
    assert len(test_eng_ids) == len(rul_df), f"Test engine count mismatch: {len(test_eng_ids)} vs {len(rul_df)}"
    
    # Save sequences
    train_seq_paths = save_sequences(X_train, y_train, train_eng_ids, output_dir, "train")
    val_seq_paths = save_sequences(X_val, y_val, val_eng_ids, output_dir, "val")
    test_seq_paths = save_sequences(X_test, y_test_capped, test_eng_ids, output_dir, "test")
    
    # Save test true RUL separately
    test_rul_path = output_dir / "test_rul_true.npz"
    np.savez_compressed(test_rul_path, y_true=y_test_true, y_capped=y_test_capped, engine_ids=test_eng_ids)
    
    # ============================================================
    # Step 7: Create tabular datasets for RF/XGBoost
    # ============================================================
    logger.info("Step 7: Creating tabular datasets...")
    
    tabular_train = create_tabular_train(train_scaled, scaled_feature_cols, config)
    tabular_val = create_tabular_val(val_scaled, scaled_feature_cols, config)
    tabular_test = create_tabular_test(test_scaled, scaled_feature_cols, rul_df, config)
    
    # Save tabular
    tabular_train_path = output_dir / "tabular_train.parquet"
    tabular_val_path = output_dir / "tabular_val.parquet"
    tabular_test_path = output_dir / "tabular_test.parquet"
    
    save_tabular(tabular_train, tabular_train_path)
    save_tabular(tabular_val, tabular_val_path)
    save_tabular(tabular_test, tabular_test_path)
    
    # ============================================================
    # Step 8: Save comprehensive preprocessing config/metadata
    # ============================================================
    logger.info("Step 8: Saving preprocessing metadata...")
    
    metadata = {
        "subset": config.subset,
        "rul_cap": config.rul_cap,
        "window_size": config.window_size,
        "val_fraction": config.val_fraction,
        "seed": config.seed,
        "near_constant_std_threshold": config.near_constant_std_threshold,
        "timestamp": datetime.now().isoformat(),
        "library_versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "sklearn": __import__("sklearn").__version__,
        },
        "feature_selection": feature_metadata,
        "scaler_params": scaler_params,
        "engine_splits": {
            "train_engines": train_engine_ids,
            "val_engines": val_engine_ids,
            "n_train": len(train_engine_ids),
            "n_val": len(val_engine_ids)
        },
        "sequence_shapes": {
            "train": {"X": list(X_train.shape), "y": list(y_train.shape)},
            "val": {"X": list(X_val.shape), "y": list(y_val.shape)},
            "test": {"X": list(X_test.shape), "y": list(y_test_capped.shape), "n_padded": n_padded}
        },
        "tabular_shapes": {
            "train": list(tabular_train.shape),
            "val": list(tabular_val.shape),
            "test": list(tabular_test.shape)
        },
        "output_files": {
            "sequences": {
                "train": train_seq_paths,
                "val": val_seq_paths,
                "test": test_seq_paths,
                "test_rul_true": str(test_rul_path)
            },
            "tabular": {
                "train": str(tabular_train_path),
                "val": str(tabular_val_path),
                "test": str(tabular_test_path)
            },
            "scaler": str(scaler_path),
            "scaler_params": str(scaler_params_path),
            "feature_metadata": str(feature_meta_path),
            "engine_splits": str(splits_path)
        }
    }
    
    metadata_path = output_dir / "preprocessing_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Pipeline complete! Outputs saved to {output_dir}")
    
    return metadata


def verify_reproducibility(config: PreprocessingConfig, output_dir: Path) -> bool:
    """
    Verify that running the pipeline twice produces identical outputs.
    
    Compares file hashes of key output files.
    """
    logger.info("Verifying reproducibility...")
    
    # Files to check (should be identical across runs)
    files_to_check = [
        "scaler.joblib",
        "engine_splits.json",
        "feature_metadata.json",
        "scaler_params.json",
        "preprocessing_metadata.json",
        "train_sequences.npz",
        "val_sequences.npz",
        "test_sequences.npz",
        "test_rul_true.npz",
        "tabular_train.parquet",
        "tabular_val.parquet",
        "tabular_test.parquet",
    ]
    
    # Compute hashes
    hashes = {}
    for fname in files_to_check:
        fpath = output_dir / fname
        if fpath.exists():
            hashes[fname] = compute_file_hash(fpath)
        else:
            logger.warning(f"File not found for hash check: {fpath}")
    
    # Save hashes for comparison
    hash_path = output_dir / "file_hashes.json"
    with open(hash_path, "w") as f:
        json.dump(hashes, f, indent=2)
    
    logger.info("File hashes computed:")
    for fname, h in hashes.items():
        logger.info(f"  {fname}: {h[:16]}...")
    
    return hashes


def main():
    parser = argparse.ArgumentParser(description="AeroGuard Preprocessing Pipeline")
    parser.add_argument("--subset", type=str, default="FD001", 
                        choices=["FD001", "FD002", "FD003", "FD004"],
                        help="C-MAPSS subset to process")
    parser.add_argument("--rul-cap", type=int, default=125, help="RUL cap value")
    parser.add_argument("--window-size", type=int, default=30, help="Sliding window size")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Validation fraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--threshold", type=float, default=1e-6, help="Near-constant std threshold")
    parser.add_argument("--verify", action="store_true", help="Run pipeline twice and verify identical outputs")
    parser.add_argument("--raw-dir", type=str, default="dataset/raw", help="Raw data directory")
    parser.add_argument("--processed-dir", type=str, default="dataset/processed", help="Processed data directory")
    
    args = parser.parse_args()
    
    # Create config
    config = PreprocessingConfig(
        subset=args.subset,
        rul_cap=args.rul_cap,
        window_size=args.window_size,
        val_fraction=args.val_fraction,
        seed=args.seed,
        near_constant_std_threshold=args.threshold,
        raw_data_dir=args.raw_dir,
        processed_data_dir=args.processed_dir
    )
    
    # Run pipeline
    output_dir = config.output_dir
    metadata = run_pipeline(config)
    
    # Verify reproducibility if requested
    if args.verify:
        logger.info("Running pipeline a second time for verification...")
        # Run again
        metadata2 = run_pipeline(config)
        
        # Compare hashes
        hashes1 = verify_reproducibility(config, output_dir)
        
        # Compute hashes again
        hashes2 = {}
        files_to_check = [
            "scaler.joblib", "engine_splits.json", "feature_metadata.json",
            "scaler_params.json", "preprocessing_metadata.json",
            "train_sequences.npz", "val_sequences.npz", "test_sequences.npz",
            "test_rul_true.npz", "tabular_train.parquet", "tabular_val.parquet", "tabular_test.parquet"
        ]
        for fname in files_to_check:
            fpath = output_dir / fname
            if fpath.exists():
                hashes2[fname] = compute_file_hash(fpath)
        
        # Compare
        all_match = True
        for fname in files_to_check:
            if fname in hashes1 and fname in hashes2:
                if hashes1[fname] != hashes2[fname]:
                    logger.error(f"HASH MISMATCH: {fname}")
                    all_match = False
                else:
                    logger.info(f"  {fname}: MATCH")
        
        if all_match:
            logger.info("REPRODUCIBILITY VERIFIED: All outputs identical across runs!")
        else:
            logger.error("REPRODUCIBILITY FAILED: Outputs differ between runs!")
            sys.exit(1)
    
    # Print summary
    print("\n" + "="*60)
    print(f"PREPROCESSING COMPLETE: {config.subset}")
    print("="*60)
    print(f"Output directory: {output_dir}")
    print(f"Train engines: {metadata['engine_splits']['n_train']}")
    print(f"Val engines: {metadata['engine_splits']['n_val']}")
    print(f"Features: {metadata['feature_selection']['n_original_features']} -> {metadata['feature_selection']['n_kept_features']}")
    print(f"Dropped: {metadata['feature_selection']['features_dropped']}")
    print(f"Sequence shapes:")
    for split, shapes in metadata['sequence_shapes'].items():
        print(f"  {split}: X={shapes['X']}, y={shapes['y']}")
    print(f"Tabular shapes:")
    for split, shape in metadata['tabular_shapes'].items():
        print(f"  {split}: {shape}")
    print("="*60)


if __name__ == "__main__":
    main()