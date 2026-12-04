#!/usr/bin/env python
"""
AeroGuard Dataset Inspection Script

This script inspects the NASA C-MAPSS dataset files and generates
essential statistics and visualizations for exploratory data analysis.

Usage:
    python inspect_dataset.py
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Column names for C-MAPSS dataset
COLUMN_NAMES = [
    'unit_number',
    'cycle',
    'setting_1',
    'setting_2',
    'setting_3',
    'sensor_1', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5',
    'sensor_6', 'sensor_7', 'sensor_8', 'sensor_9', 'sensor_10',
    'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14', 'sensor_15',
    'sensor_16', 'sensor_17', 'sensor_18', 'sensor_19', 'sensor_20',
    'sensor_21'
]

SETTING_COLS = ['setting_1', 'setting_2', 'setting_3']
SENSOR_COLS = [f'sensor_{i}' for i in range(1, 22)]


def load_cmapss_file(filepath: str) -> pd.DataFrame:
    """Load a C-MAPSS data file with correct column names."""
    df = pd.read_csv(filepath, sep=r'\s+', header=None, names=COLUMN_NAMES)
    return df


def load_rul_file(filepath: str) -> pd.DataFrame:
    """Load RUL file - single column with RUL values per engine unit."""
    df = pd.read_csv(filepath, sep=r'\s+', header=None, names=['RUL'])
    df.index = df.index + 1  # Unit numbers start from 1
    df.index.name = 'unit_number'
    return df


def inspect_dataset(df: pd.DataFrame, name: str) -> dict:
    """Compute comprehensive statistics for a dataset."""
    stats = {
        'name': name,
        'shape': df.shape,
        'n_units': df['unit_number'].nunique(),
        'n_cycles': df['cycle'].max(),
        'n_settings': len(SETTING_COLS),
        'n_sensors': len(SENSOR_COLS),
        'min_cycle': df['cycle'].min(),
        'max_cycle': df['cycle'].max(),
        'missing_values': df.isnull().sum().sum(),
        'duplicate_rows': df.duplicated().sum(),
    }
    
    # Per-unit cycle statistics
    cycles_per_unit = df.groupby('unit_number')['cycle'].max()
    stats['cycles_per_unit'] = {
        'mean': cycles_per_unit.mean(),
        'std': cycles_per_unit.std(),
        'min': cycles_per_unit.min(),
        'max': cycles_per_unit.max(),
        'median': cycles_per_unit.median()
    }
    
    # Sensor statistics
    sensor_stats = df[SENSOR_COLS].describe().T
    stats['sensor_stats'] = sensor_stats
    
    # Setting statistics
    setting_stats = df[SETTING_COLS].describe().T
    stats['setting_stats'] = setting_stats
    
    # Constant/near-constant sensors (std == 0 or very small)
    sensor_stds = df[SENSOR_COLS].std()
    constant_sensors = sensor_stds[sensor_stds < 1e-10].index.tolist()
    near_constant_sensors = sensor_stds[(sensor_stds >= 1e-10) & (sensor_stds < 1e-5)].index.tolist()
    stats['constant_sensors'] = constant_sensors
    stats['near_constant_sensors'] = near_constant_sensors
    
    return stats


def print_dataset_stats(stats: dict):
    """Print formatted dataset statistics."""
    print(f"\n{'='*60}")
    print(f"Dataset: {stats['name']}")
    print(f"{'='*60}")
    print(f"Shape: {stats['shape']} (rows, columns)")
    print(f"Number of engine units: {stats['n_units']}")
    print(f"Max cycles: {stats['n_cycles']}")
    print(f"Operating settings: {stats['n_settings']}")
    print(f"Sensor measurements: {stats['n_sensors']}")
    print(f"Cycle range: {stats['min_cycle']} - {stats['max_cycle']}")
    print(f"Missing values: {stats['missing_values']}")
    print(f"Duplicate rows: {stats['duplicate_rows']}")
    
    print(f"\nCycles per engine unit:")
    for k, v in stats['cycles_per_unit'].items():
        print(f"  {k}: {v:.2f}")
    
    print(f"\nConstant sensors (std ~ 0): {stats['constant_sensors']}")
    print(f"Near-constant sensors (std < 1e-5): {stats['near_constant_sensors']}")
    
    print(f"\nSensor Statistics (first 5):")
    print(stats['sensor_stats'].head())
    
    print(f"\nSetting Statistics:")
    print(stats['setting_stats'])


def analyze_rul(rul_df: pd.DataFrame, test_df: pd.DataFrame, name: str) -> dict:
    """Analyze RUL values and their relationship to test data."""
    # Get max cycle per unit in test data
    test_max_cycles = test_df.groupby('unit_number')['cycle'].max()
    
    rul_stats = {
        'name': name,
        'n_test_units': len(rul_df),
        'rul_mean': rul_df['RUL'].mean(),
        'rul_std': rul_df['RUL'].std(),
        'rul_min': rul_df['RUL'].min(),
        'rul_max': rul_df['RUL'].max(),
        'rul_median': rul_df['RUL'].median(),
    }
    
    # Check alignment
    common_units = set(rul_df.index) & set(test_max_cycles.index)
    rul_stats['aligned_units'] = len(common_units)
    rul_stats['test_units_not_in_rul'] = len(set(test_max_cycles.index) - common_units)
    rul_stats['rul_units_not_in_test'] = len(set(rul_df.index) - common_units)
    
    return rul_stats


def print_rul_stats(rul_stats: dict):
    """Print RUL statistics."""
    print(f"\n{'='*60}")
    print(f"RUL Analysis: {rul_stats['name']}")
    print(f"{'='*60}")
    print(f"Number of test units: {rul_stats['n_test_units']}")
    print(f"RUL Mean: {rul_stats['rul_mean']:.2f}")
    print(f"RUL Std: {rul_stats['rul_std']:.2f}")
    print(f"RUL Range: {rul_stats['rul_min']} - {rul_stats['rul_max']}")
    print(f"RUL Median: {rul_stats['rul_median']:.2f}")
    print(f"Aligned units: {rul_stats['aligned_units']}")
    print(f"Test units not in RUL: {rul_stats['test_units_not_in_rul']}")
    print(f"RUL units not in test: {rul_stats['rul_units_not_in_test']}")


def create_visualizations(train_dfs: dict, test_dfs: dict, rul_dfs: dict, output_dir: Path):
    """Create and save visualization plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 10
    
    # 1. Engine cycle distributions for each subset
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, (subset, df) in enumerate(train_dfs.items()):
        cycles_per_unit = df.groupby('unit_number')['cycle'].max()
        axes[idx].hist(cycles_per_unit, bins=20, edgecolor='black', alpha=0.7)
        axes[idx].set_title(f'{subset} - Engine Life Distribution (Training)')
        axes[idx].set_xlabel('Number of Cycles')
        axes[idx].set_ylabel('Number of Engines')
        axes[idx].axvline(cycles_per_unit.mean(), color='red', linestyle='--', label=f'Mean: {cycles_per_unit.mean():.1f}')
        axes[idx].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'engine_life_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Sensor distributions (sample: first 6 sensors)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    sample_sensors = SENSOR_COLS[:6]
    
    for idx, sensor in enumerate(sample_sensors):
        for subset, df in train_dfs.items():
            axes[idx].hist(df[sensor], bins=50, alpha=0.4, label=subset, density=True, edgecolor='black', linewidth=0.5)
        axes[idx].set_title(f'{sensor} Distribution')
        axes[idx].set_xlabel('Value')
        axes[idx].set_ylabel('Density')
        axes[idx].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'sensor_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Sensor trends for a few sample engines (FD001)
    if 'FD001' in train_dfs:
        fig, axes = plt.subplots(3, 4, figsize=(18, 12))
        axes = axes.flatten()
        df = train_dfs['FD001']
        sample_engines = df['unit_number'].unique()[:3]  # First 3 engines
        sample_sensors_trend = ['sensor_2', 'sensor_3', 'sensor_4', 'sensor_7', 'sensor_11', 'sensor_12', 'sensor_15']
        
        for eng_idx, engine in enumerate(sample_engines):
            eng_data = df[df['unit_number'] == engine].sort_values('cycle')
            for sen_idx, sensor in enumerate(sample_sensors_trend):
                ax_idx = eng_idx * 7 + sen_idx
                if ax_idx < len(axes):
                    axes[ax_idx].plot(eng_data['cycle'], eng_data[sensor], 'b-', alpha=0.7, linewidth=1)
                    axes[ax_idx].set_title(f'Engine {engine} - {sensor}')
                    axes[ax_idx].set_xlabel('Cycle')
                    axes[ax_idx].set_ylabel('Value')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'sensor_trends_sample_engines.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # 4. Correlation heatmap for FD001 sensors (subset for readability)
    if 'FD001' in train_dfs:
        df = train_dfs['FD001']
        # Use a subset of sensors for clearer visualization
        important_sensors = ['sensor_2', 'sensor_3', 'sensor_4', 'sensor_7', 'sensor_8', 
                            'sensor_11', 'sensor_12', 'sensor_13', 'sensor_15', 'sensor_17',
                            'sensor_20', 'sensor_21']
        corr_matrix = df[important_sensors].corr()
        
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', 
                    center=0, square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
        plt.title('Sensor Correlation Heatmap (FD001 Training - Selected Sensors)')
        plt.tight_layout()
        plt.savefig(output_dir / 'sensor_correlation_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # 5. RUL distribution for each subset
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, (subset, rul_df) in enumerate(rul_dfs.items()):
        axes[idx].hist(rul_df['RUL'], bins=20, edgecolor='black', alpha=0.7)
        axes[idx].set_title(f'{subset} - RUL Distribution (Test)')
        axes[idx].set_xlabel('Remaining Useful Life (cycles)')
        axes[idx].set_ylabel('Number of Engines')
        axes[idx].axvline(rul_df['RUL'].mean(), color='red', linestyle='--', label=f'Mean: {rul_df["RUL"].mean():.1f}')
        axes[idx].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'rul_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 6. Operating settings distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for idx, setting in enumerate(SETTING_COLS):
        for subset, df in train_dfs.items():
            axes[idx].hist(df[setting], bins=50, alpha=0.4, label=subset, density=True, edgecolor='black', linewidth=0.5)
        axes[idx].set_title(f'{setting} Distribution')
        axes[idx].set_xlabel('Value')
        axes[idx].set_ylabel('Density')
        axes[idx].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'settings_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nVisualizations saved to {output_dir}")


def generate_report(train_stats: dict, test_stats: dict, rul_stats: dict, output_path: Path):
    """Generate a comprehensive markdown report."""
    with open(output_path, 'w') as f:
        f.write("# AeroGuard - NASA C-MAPSS Dataset Analysis Report\n\n")
        f.write(f"**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # 1. Dataset Overview
        f.write("## 1. Dataset Overview\n\n")
        f.write("The NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset ")
        f.write("contains run-to-failure data from simulated turbofan engines. ")
        f.write("It is widely used for remaining useful life (RUL) prediction and predictive maintenance research.\n\n")
        
        f.write("### Available Subsets\n\n")
        f.write("| Subset | Training Engines | Test Engines | Operating Conditions | Fault Modes |\n")
        f.write("|--------|------------------|--------------|---------------------|-------------|\n")
        f.write("| FD001 | 100 | 100 | ONE (Sea Level) | ONE (HPC Degradation) |\n")
        f.write("| FD002 | 260 | 259 | SIX | ONE (HPC Degradation) |\n")
        f.write("| FD003 | 100 | 100 | ONE (Sea Level) | TWO (HPC + Fan Degradation) |\n")
        f.write("| FD004 | 248 | 249 | SIX | TWO (HPC + Fan Degradation) |\n\n")
        
        # 2. Dataset Structure
        f.write("## 2. Dataset Structure and Column Descriptions\n\n")
        f.write("Each data file contains 26 columns:\n\n")
        f.write("| Column Index | Column Name | Description |\n")
        f.write("|--------------|-------------|-------------|\n")
        f.write("| 1 | unit_number | Engine unit identifier |\n")
        f.write("| 2 | cycle | Operational cycle number |\n")
        f.write("| 3 | setting_1 | Operational setting 1 (altitude-related) |\n")
        f.write("| 4 | setting_2 | Operational setting 2 (Mach number-related) |\n")
        f.write("| 5 | setting_3 | Operational setting 3 (power setting-related) |\n")
        for i in range(1, 22):
            f.write(f"| {i+5} | sensor_{i} | Sensor measurement {i} |\n")
        f.write("\n")
        
        # 3. Number of engines and records
        f.write("## 3. Number of Engines and Records in Each Subset\n\n")
        f.write("### Training Data\n\n")
        f.write("| Subset | Engines | Total Records | Avg Cycles/Engine | Min Cycles | Max Cycles |\n")
        f.write("|--------|---------|---------------|-------------------|------------|------------|\n")
        for subset, stats in train_stats.items():
            c = stats['cycles_per_unit']
            f.write(f"| {subset} | {stats['n_units']} | {stats['shape'][0]} | {c['mean']:.1f} | {c['min']:.0f} | {c['max']:.0f} |\n")
        f.write("\n")
        
        f.write("### Test Data\n\n")
        f.write("| Subset | Engines | Total Records | Avg Cycles/Engine | Min Cycles | Max Cycles |\n")
        f.write("|--------|---------|---------------|-------------------|------------|------------|\n")
        for subset, stats in test_stats.items():
            c = stats['cycles_per_unit']
            f.write(f"| {subset} | {stats['n_units']} | {stats['shape'][0]} | {c['mean']:.1f} | {c['min']:.0f} | {c['max']:.0f} |\n")
        f.write("\n")
        
        # 4. Sensor Statistics
        f.write("## 4. Sensor Statistics Summary (FD001 Training)\n\n")
        if 'FD001' in train_stats:
            sensor_stats = train_stats['FD001']['sensor_stats']
            f.write("| Sensor | Mean | Std | Min | Max |\n")
            f.write("|--------|------|-----|-----|-----|\n")
            for sensor in SENSOR_COLS:
                if sensor in sensor_stats.index:
                    row = sensor_stats.loc[sensor]
                    f.write(f"| {sensor} | {row['mean']:.4f} | {row['std']:.4f} | {row['min']:.4f} | {row['max']:.4f} |\n")
            f.write("\n")
        
        # 5. Missing Values and Duplicates
        f.write("## 5. Missing Values and Duplicate Analysis\n\n")
        f.write("| Subset | Type | Missing Values | Duplicate Rows |\n")
        f.write("|--------|------|----------------|----------------|\n")
        for subset, stats in train_stats.items():
            f.write(f"| {subset} | Training | {stats['missing_values']} | {stats['duplicate_rows']} |\n")
        for subset, stats in test_stats.items():
            f.write(f"| {subset} | Test | {stats['missing_values']} | {stats['duplicate_rows']} |\n")
        f.write("\n")
        
        # 6. Constant and Non-Informative Sensors
        f.write("## 6. Constant and Potentially Non-Informative Sensors\n\n")
        f.write("Sensors with near-zero variance across the dataset may not carry useful information for modeling.\n\n")
        for subset, stats in train_stats.items():
            f.write(f"### {subset}\n\n")
            if stats['constant_sensors']:
                f.write(f"**Constant sensors (std ~ 0):** {', '.join(stats['constant_sensors'])}\n\n")
            else:
                f.write("**Constant sensors (std ~ 0):** None\n\n")
            if stats['near_constant_sensors']:
                f.write(f"**Near-constant sensors (std < 1e-5):** {', '.join(stats['near_constant_sensors'])}\n\n")
            else:
                f.write("**Near-constant sensors (std < 1e-5):** None\n\n")
        
        # 7. RUL Calculation Explanation
        f.write("## 7. RUL Calculation Explanation\n\n")
        f.write("### Training Data RUL\n\n")
        f.write("For training data, the Remaining Useful Life (RUL) at each cycle is computed as:\n\n")
        f.write("```\nRUL = Max_Cycle_of_Engine - Current_Cycle\n```\n\n")
        f.write("This means:\n")
        f.write("- At the first cycle, RUL equals the total engine life\n")
        f.write("- At the last cycle (failure), RUL = 0\n")
        f.write("- RUL decreases linearly with each cycle\n\n")
        
        f.write("### Test Data RUL\n\n")
        f.write("For test data, the engine trajectories are truncated before failure. ")
        f.write("The provided RUL files contain the true remaining cycles from the last recorded cycle to failure.\n\n")
        f.write("The relationship is:\n\n")
        f.write("```\nTrue_Failure_Cycle = Last_Recorded_Cycle + RUL_from_file\n```\n\n")
        f.write("This allows validation of predictions against ground truth.\n\n")
        
        # 8. RUL Statistics
        f.write("## 8. RUL Statistics (Test Data)\n\n")
        f.write("| Subset | Test Engines | RUL Mean | RUL Std | RUL Min | RUL Max | RUL Median |\n")
        f.write("|--------|--------------|----------|---------|---------|---------|------------|\n")
        for subset, stats in rul_stats.items():
            f.write(f"| {subset} | {stats['n_test_units']} | {stats['rul_mean']:.1f} | {stats['rul_std']:.1f} | {stats['rul_min']} | {stats['rul_max']} | {stats['rul_median']:.1f} |\n")
        f.write("\n")
        
        # 9. Differences Between Subsets
        f.write("## 9. Differences Between FD001, FD002, FD003, and FD004\n\n")
        f.write("| Aspect | FD001 | FD002 | FD003 | FD004 |\n")
        f.write("|--------|-------|-------|-------|-------|\n")
        f.write("| Operating Conditions | 1 (Sea Level) | 6 (Varied) | 1 (Sea Level) | 6 (Varied) |\n")
        f.write("| Fault Modes | 1 (HPC Degradation) | 1 (HPC Degradation) | 2 (HPC + Fan) | 2 (HPC + Fan) |\n")
        f.write("| Training Engines | 100 | 260 | 100 | 248 |\n")
        f.write("| Test Engines | 100 | 259 | 100 | 249 |\n")
        f.write("| Complexity | Lowest | Medium | Medium | Highest |\n\n")
        
        f.write("**Key Implications:**\n\n")
        f.write("- **FD001**: Simplest case - single condition, single fault mode. Best for initial model development.\n")
        f.write("- **FD002**: Multiple operating conditions, single fault mode. Tests model robustness to operating condition variations.\n")
        f.write("- **FD003**: Single condition, multiple fault modes. Tests model ability to handle different degradation patterns.\n")
        f.write("- **FD004**: Most complex - multiple conditions and multiple fault modes. Realistic but challenging.\n\n")
        
        # 10. Recommendations
        f.write("## 10. Recommendations for AeroGuard Development\n\n")
        f.write("### Starting Point\n")
        f.write("1. **Begin with FD001** - Simplest subset, single operating condition and fault mode.\n")
        f.write("2. **Remove constant/near-constant sensors** - Sensors with near-zero variance add noise.\n")
        f.write("3. **Normalize sensor data** - Different sensors have vastly different scales.\n")
        f.write("4. **Create RUL labels for training** - Use piecewise linear or capped RUL (e.g., max RUL = 125).\n\n")
        
        f.write("### Preprocessing Pipeline\n")
        f.write("1. Load raw data with correct column names\n")
        f.write("2. Compute RUL for training data\n")
        f.write("3. Remove non-informative sensors\n")
        f.write("4. Normalize/standardize features (per-sensor or global)\n")
        f.write("5. Create sliding window sequences for time-series models\n")
        f.write("6. Split data properly (engine-level split to avoid leakage)\n\n")
        
        f.write("### Modeling Approach\n")
        f.write("1. **Baseline**: Linear regression, Random Forest on aggregated features\n")
        f.write("2. **Time-series**: LSTM, GRU, TCN on sliding windows\n")
        f.write("3. **Advanced**: Transformer-based, attention mechanisms\n")
        f.write("4. **Uncertainty**: Quantile regression, Monte Carlo dropout, conformal prediction\n")
        f.write("5. **Explainability**: SHAP, LIME, attention visualization\n\n")
        
        f.write("### Evaluation\n")
        f.write("- Use RMSE and Score metric (asymmetric penalty for early vs late prediction)\n")
        f.write("- Evaluate on all four subsets for comprehensive assessment\n")
        f.write("- Test generalization: train on FD001, test on FD002/FD003/FD004\n")
    
    print(f"Report saved to {output_path}")


def main():
    """Main function to run the complete dataset inspection."""
    print("="*60)
    print("AeroGuard - NASA C-MAPSS Dataset Inspection")
    print("="*60)
    
    # Paths
    raw_dir = Path("C:/Aeroguard/dataset/raw")
    reports_dir = Path("C:/Aeroguard/reports")
    figures_dir = reports_dir / "figures"
    
    # Verify files exist
    subsets = ['FD001', 'FD002', 'FD003', 'FD004']
    train_files = {s: raw_dir / f"train_{s}.txt" for s in subsets}
    test_files = {s: raw_dir / f"test_{s}.txt" for s in subsets}
    rul_files = {s: raw_dir / f"RUL_{s}.txt" for s in subsets}
    
    print("\nVerifying dataset files...")
    for s in subsets:
        for f in [train_files[s], test_files[s], rul_files[s]]:
            if not f.exists():
                print(f"WARNING: {f} not found!")
            else:
                print(f"  Found: {f.name}")
    
    # Load all datasets
    print("\nLoading datasets...")
    train_dfs = {}
    test_dfs = {}
    rul_dfs = {}
    
    for subset in subsets:
        print(f"  Loading {subset}...")
        train_dfs[subset] = load_cmapss_file(train_files[subset])
        test_dfs[subset] = load_cmapss_file(test_files[subset])
        rul_dfs[subset] = load_rul_file(rul_files[subset])
    
    # Analyze training data
    print("\nAnalyzing training data...")
    train_stats = {}
    for subset, df in train_dfs.items():
        train_stats[subset] = inspect_dataset(df, f"{subset} Training")
        print_dataset_stats(train_stats[subset])
    
    # Analyze test data
    print("\nAnalyzing test data...")
    test_stats = {}
    for subset, df in test_dfs.items():
        test_stats[subset] = inspect_dataset(df, f"{subset} Test")
        print_dataset_stats(test_stats[subset])
    
    # Analyze RUL
    print("\nAnalyzing RUL data...")
    rul_stats = {}
    for subset in subsets:
        rul_stats[subset] = analyze_rul(rul_dfs[subset], test_dfs[subset], subset)
        print_rul_stats(rul_stats[subset])
    
    # Create visualizations
    print("\nCreating visualizations...")
    create_visualizations(train_dfs, test_dfs, rul_dfs, figures_dir)
    
    # Generate report
    print("\nGenerating report...")
    generate_report(train_stats, test_stats, rul_stats, reports_dir / "dataset_analysis.md")
    
    print("\n" + "="*60)
    print("Inspection complete!")
    print("="*60)
    print(f"Report: {reports_dir / 'dataset_analysis.md'}")
    print(f"Figures: {figures_dir}")
    print("="*60)


if __name__ == "__main__":
    main()