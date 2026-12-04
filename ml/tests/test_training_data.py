"""
Tests for training data helper.
"""

import pytest
import numpy as np
import pandas as pd
from ml.training.data import (
    get_feature_columns, load_tabular_data, prepare_data_bundle, DataBundle, EXCLUDED_COLS
)


@pytest.fixture
def sample_data():
    """Create sample tabular data for testing."""
    np.random.seed(42)
    
    # Create sample training data (2 engines, 5 cycles each)
    train_rows = []
    for eng in [1, 2]:
        for cycle in range(1, 6):
            row = {
                "unit_number": eng,
                "cycle": cycle,
                "split": "train",
                "setting_1_scaled": np.random.rand(),
                "setting_2_scaled": np.random.rand(),
                "sensor_2_scaled": np.random.rand(),
                "sensor_3_scaled": np.random.rand(),
                "setting_1_scaled_roll5": np.random.rand(),
                "setting_2_scaled_roll5": np.random.rand(),
                "sensor_2_scaled_roll5": np.random.rand(),
                "sensor_3_scaled_roll5": np.random.rand(),
                "rul": 5 - cycle,
                "rul_capped": 5 - cycle,
            }
            train_rows.append(row)
    train_df = pd.DataFrame(train_rows)
    
    # Validation data (2 engines, 5 cycles each)
    val_rows = []
    for eng in [3, 4]:
        for cycle in range(1, 6):
            row = {
                "unit_number": eng,
                "cycle": cycle,
                "split": "val",
                "setting_1_scaled": np.random.rand(),
                "setting_2_scaled": np.random.rand(),
                "sensor_2_scaled": np.random.rand(),
                "sensor_3_scaled": np.random.rand(),
                "setting_1_scaled_roll5": np.random.rand(),
                "setting_2_scaled_roll5": np.random.rand(),
                "sensor_2_scaled_roll5": np.random.rand(),
                "sensor_3_scaled_roll5": np.random.rand(),
                "rul": 5 - cycle,
                "rul_capped": 5 - cycle,
            }
            val_rows.append(row)
    val_df = pd.DataFrame(val_rows)
    
    # Test data (2 engines, 1 row each - last cycle)
    test_rows = []
    for eng in [5, 6]:
        row = {
            "unit_number": eng,
            "cycle": 5,
            "split": "test",
            "setting_1_scaled": np.random.rand(),
            "setting_2_scaled": np.random.rand(),
            "sensor_2_scaled": np.random.rand(),
            "sensor_3_scaled": np.random.rand(),
            "setting_1_scaled_roll5": np.random.rand(),
            "setting_2_scaled_roll5": np.random.rand(),
            "sensor_2_scaled_roll5": np.random.rand(),
            "sensor_3_scaled_roll5": np.random.rand(),
            "rul_true": np.random.randint(0, 10),
            "rul_capped": np.random.randint(0, 10),
        }
        test_rows.append(row)
    test_df = pd.DataFrame(test_rows)
    
    return train_df, val_df, test_df


def test_get_feature_columns(sample_data):
    """Test feature column extraction excludes correct columns."""
    train_df, _, _ = sample_data
    features = get_feature_columns(train_df)
    
    # Should not contain excluded columns
    for col in EXCLUDED_COLS:
        assert col not in features
    
    # Should contain feature columns
    assert "setting_1_scaled" in features
    assert "sensor_2_scaled" in features
    assert "setting_1_scaled_roll5" in features


def test_prepare_data_bundle_shapes(sample_data):
    """Test DataBundle has correct shapes."""
    train_df, val_df, test_df = sample_data
    bundle = prepare_data_bundle(train_df, val_df, test_df)
    
    assert isinstance(bundle, DataBundle)
    assert bundle.X_train.shape == (10, 8)  # 2 engines * 5 cycles, 8 features
    assert bundle.y_train.shape == (10,)
    assert bundle.X_val.shape == (10, 8)
    assert bundle.y_val.shape == (10,)
    assert bundle.X_test.shape == (2, 8)
    assert bundle.y_test_true.shape == (2,)
    assert bundle.y_test_capped.shape == (2,)
    assert len(bundle.feature_names) == 8
    assert len(bundle.train_units) == 10
    assert len(bundle.val_units) == 10
    assert len(bundle.test_units) == 2


def test_val_last_cycle(sample_data):
    """Test val last-cycle extraction."""
    train_df, val_df, test_df = sample_data
    bundle = prepare_data_bundle(train_df, val_df, test_df)
    
    # Should have 2 validation engines
    assert bundle.X_val_last.shape == (2, 8)
    assert bundle.y_val_last.shape == (2,)
    assert len(bundle.val_last_units) == 2
    assert len(bundle.val_last_cycles) == 2
    
    # Last cycle should be 5 for both engines
    assert np.all(bundle.val_last_cycles == 5)


def test_no_excluded_in_features(sample_data):
    """Verify no excluded columns in feature names."""
    train_df, val_df, test_df = sample_data
    bundle = prepare_data_bundle(train_df, val_df, test_df)
    
    for col in EXCLUDED_COLS:
        assert col not in bundle.feature_names


def test_load_real_data():
    """Integration test with real processed data (if available)."""
    import os
    if not os.path.exists("dataset/processed/FD001/tabular_train.parquet"):
        pytest.skip("Processed data not available")
    
    from ml.training.data import load_and_prepare
    bundle = load_and_prepare("dataset/processed/FD001")
    
    assert bundle.X_train.shape == (16445, 34)
    assert bundle.X_val.shape == (4186, 34)
    assert bundle.X_test.shape == (100, 34)
    assert bundle.y_train.shape == (16445,)
    assert bundle.y_val.shape == (4186,)
    assert bundle.y_test_true.shape == (100,)
    assert bundle.y_test_capped.shape == (100,)
    assert len(bundle.feature_names) == 34
    assert bundle.X_val_last.shape == (20, 34)
    assert len(bundle.val_last_units) == 20
    
    # Verify no excluded columns
    for col in EXCLUDED_COLS:
        assert col not in bundle.feature_names


if __name__ == "__main__":
    pytest.main([__file__, "-v"])