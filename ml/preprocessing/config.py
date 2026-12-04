"""
AeroGuard Preprocessing Configuration

Centralized configuration for the data preprocessing pipeline.
All parameters are defined here for reproducibility.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
import json
from datetime import datetime
from typing import List, Optional


@dataclass
class PreprocessingConfig:
    """Configuration for the preprocessing pipeline."""
    # Dataset subset to process
    subset: str = "FD001"
    
    # RUL capping
    rul_cap: int = 125
    
    # Sliding window size for LSTM sequences
    window_size: int = 30
    
    # Train/validation split fraction (by engine)
    val_fraction: float = 0.2
    
    # Random seed for reproducibility
    seed: int = 42
    
    # Threshold for near-constant feature detection (std)
    near_constant_std_threshold: float = 1e-6
    
    # Paths (relative to project root)
    raw_data_dir: str = "dataset/raw"
    processed_data_dir: str = "dataset/processed"
    
    # Column names
    unit_col: str = "unit_number"
    cycle_col: str = "cycle"
    setting_cols: List[str] = None
    sensor_cols: List[str] = None
    feature_cols: List[str] = None
    
    def __post_init__(self):
        if self.setting_cols is None:
            self.setting_cols = [f"setting_{i}" for i in range(1, 4)]
        if self.sensor_cols is None:
            self.sensor_cols = [f"sensor_{i}" for i in range(1, 22)]
        if self.feature_cols is None:
            self.feature_cols = self.setting_cols + self.sensor_cols
    
    @property
    def train_file(self) -> Path:
        return Path(self.raw_data_dir) / f"train_{self.subset}.txt"
    
    @property
    def test_file(self) -> Path:
        return Path(self.raw_data_dir) / f"test_{self.subset}.txt"
    
    @property
    def rul_file(self) -> Path:
        return Path(self.raw_data_dir) / f"RUL_{self.subset}.txt"
    
    @property
    def output_dir(self) -> Path:
        return Path(self.processed_data_dir) / self.subset
    
    def to_dict(self) -> dict:
        """Convert config to dictionary for JSON serialization."""
        d = asdict(self)
        # Convert Path objects to strings
        for key, value in d.items():
            if isinstance(value, Path):
                d[key] = str(value)
        return d
    
    def save(self, path: Path):
        """Save config to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        config_dict = self.to_dict()
        config_dict["_saved_at"] = datetime.now().isoformat()
        config_dict["_version"] = "1.0"
        with open(path, "w") as f:
            json.dump(config_dict, f, indent=2)
    
    @classmethod
    def load(cls, path: Path) -> "PreprocessingConfig":
        """Load config from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        # Remove metadata fields
        data.pop("_saved_at", None)
        data.pop("_version", None)
        return cls(**data)


# Default configuration instance
DEFAULT_CONFIG = PreprocessingConfig()


def get_column_names() -> List[str]:
    """Get the standard C-MAPSS column names in order."""
    return (
        ["unit_number", "cycle"] +
        [f"setting_{i}" for i in range(1, 4)] +
        [f"sensor_{i}" for i in range(1, 22)]
    )


# Feature column groups for reference
SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_FEATURE_COLS = SETTING_COLS + SENSOR_COLS