"""
AeroGuard Evaluation Figures

Creates evaluation figures for Random Forest results.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from ml.evaluation.metrics import all_metrics


def create_figures():
    """Create all evaluation figures."""
    output_dir = Path("reports/figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    rf_pred = pd.read_csv("reports/results/rf_predictions_test.csv")
    xgb_pred = pd.read_csv("reports/results/xgb_predictions_test.csv")
    linear_pred = pd.read_csv("reports/results/linear_predictions_test.csv")
    mean_pred = pd.read_csv("reports/results/mean_predictions_test.csv")
    
    y_true = rf_pred["true_rul"].values
    y_capped = rf_pred["capped_rul"].values
    rf_pred_vals = rf_pred["predicted"].values
    xgb_pred_vals = xgb_pred["predicted"].values
    linear_pred_vals = linear_pred["predicted"].values
    mean_pred_vals = mean_pred["predicted"].values
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (10, 8)
    plt.rcParams['font.size'] = 11
    
    # ============================================================
    # Figure 1: Predicted vs True RUL scatter (Test set)
    # ============================================================
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    
    # RF
    axes[0].scatter(y_true, rf_pred_vals, alpha=0.6, s=50, edgecolors='k', linewidth=0.5)
    axes[0].plot([0, 150], [0, 150], 'r--', label='Perfect prediction')
    axes[0].set_xlabel('True RUL (cycles)')
    axes[0].set_ylabel('Predicted RUL (cycles)')
    axes[0].set_title('Random Forest: Predicted vs True RUL (Test)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(0, 150)
    axes[0].set_ylim(0, 150)
    
    # XGBoost
    axes[1].scatter(y_true, xgb_pred_vals, alpha=0.6, s=50, edgecolors='k', linewidth=0.5, color='purple')
    axes[1].plot([0, 150], [0, 150], 'r--', label='Perfect prediction')
    axes[1].set_xlabel('True RUL (cycles)')
    axes[1].set_ylabel('Predicted RUL (cycles)')
    axes[1].set_title('XGBoost: Predicted vs True RUL (Test)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(0, 150)
    axes[1].set_ylim(0, 150)
    
    # Linear
    axes[2].scatter(y_true, linear_pred_vals, alpha=0.6, s=50, edgecolors='k', linewidth=0.5, color='orange')
    axes[2].plot([0, 150], [0, 150], 'r--', label='Perfect prediction')
    axes[2].set_xlabel('True RUL (cycles)')
    axes[2].set_ylabel('Predicted RUL (cycles)')
    axes[2].set_title('Linear Regression: Predicted vs True RUL (Test)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    axes[2].set_xlim(0, 150)
    axes[2].set_ylim(0, 150)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'pred_vs_true_scatter.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # ============================================================
    # Figure 2: Residual (error) histogram for test set
    # ============================================================
    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    
    rf_errors = rf_pred_vals - y_true
    xgb_errors = xgb_pred_vals - y_true
    linear_errors = linear_pred_vals - y_true
    mean_errors = mean_pred_vals - y_true
    
    for ax, errors, name, color in [
        (axes[0], rf_errors, 'Random Forest', 'blue'),
        (axes[1], xgb_errors, 'XGBoost', 'purple'),
        (axes[2], linear_errors, 'Linear Regression', 'orange'),
        (axes[3], mean_errors, 'Mean Predictor', 'green')
    ]:
        ax.hist(errors, bins=20, alpha=0.7, color=color, edgecolor='black', linewidth=0.5)
        ax.axvline(x=0, color='red', linestyle='--', label='Zero error')
        ax.axvline(x=np.mean(errors), color='darkred', linestyle='--', label=f'Mean: {np.mean(errors):.1f}')
        ax.set_xlabel('Prediction Error (Predicted - True)')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{name} - Error Distribution (Test)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'error_histograms.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # ============================================================
    # Figure 3: Top-15 Feature Importances
    # ============================================================
    with open("ml/saved_models/rf_fd001_meta.json") as f:
        meta = json.load(f)
    
    feature_names = meta["feature_names"]
    importances = meta.get("val_metrics", {}).get("feature_importances", None)
    
    if importances is None:
        # Reload from model
        import joblib
        model = joblib.load("ml/saved_models/rf_fd001.joblib")
        importances = model.feature_importances_
    
    fi_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    fi_df = fi_df.sort_values("importance", ascending=True).tail(15)
    
    plt.figure(figsize=(10, 8))
    bars = plt.barh(fi_df["feature"], fi_df["importance"], color='steelblue', edgecolor='black', linewidth=0.5)
    plt.xlabel('Feature Importance')
    plt.title('Top 15 Feature Importances (Random Forest)')
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_importances_top15.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # ============================================================
    # Figure 4: Per-engine test error sorted by true RUL
    # ============================================================
    rf_errors_abs = np.abs(rf_errors)
    xgb_errors_abs = np.abs(xgb_errors)
    linear_errors_abs = np.abs(linear_errors)
    mean_errors_abs = np.abs(mean_errors)
    
    # Sort by true RUL
    sort_idx = np.argsort(y_true)
    y_true_sorted = y_true[sort_idx]
    rf_errors_sorted = rf_errors_abs[sort_idx]
    xgb_errors_sorted = xgb_errors_abs[sort_idx]
    linear_errors_sorted = linear_errors_abs[sort_idx]
    mean_errors_sorted = mean_errors_abs[sort_idx]
    units_sorted = rf_pred["unit_number"].values[sort_idx]
    
    fig, axes = plt.subplots(4, 1, figsize=(12, 18), sharex=True)
    
    for ax, errors, name, color in [
        (axes[0], rf_errors_sorted, 'Random Forest', 'blue'),
        (axes[1], xgb_errors_sorted, 'XGBoost', 'purple'),
        (axes[2], linear_errors_sorted, 'Linear Regression', 'orange'),
        (axes[3], mean_errors_sorted, 'Mean Predictor', 'green')
    ]:
        bars = ax.bar(range(len(errors)), errors, color=color, alpha=0.7, edgecolor='black', linewidth=0.3)
        ax.set_ylabel('Absolute Error (cycles)')
        ax.set_title(f'{name} - Per-Engine Absolute Error (Sorted by True RUL)')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Color code by RUL range
        for i, (err, rul) in enumerate(zip(errors, y_true_sorted)):
            if rul <= 20:
                bars[i].set_color('red')
            elif rul <= 50:
                bars[i].set_color('orange')
            elif rul <= 80:
                bars[i].set_color('yellow')
            else:
                bars[i].set_color('green')
    
    axes[3].set_xlabel('Engine Index (sorted by True RUL)')
    plt.tight_layout()
    plt.savefig(output_dir / 'per_engine_error_by_rul.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # ============================================================
    # Figure 5: Validation metrics comparison (bar chart)
    # ============================================================
    with open("reports/results/model_results.json") as f:
        registry = json.load(f)
    
    rf_val = registry.get("rf_fd001", {}).get("val_all_metrics", {})
    xgb_val = registry.get("xgb_fd001", {}).get("val_all_metrics", {})
    lr_val = registry.get("linear", {}).get("val_all_metrics", {})
    mean_val = registry.get("mean", {}).get("val_all_metrics", {})
    
    models = ['Mean', 'Linear', 'Random Forest', 'XGBoost']
    rmse_vals = [mean_val.get('rmse', 0), lr_val.get('rmse', 0),
                 rf_val.get('rmse', 0), xgb_val.get('rmse', 0)]
    mae_vals = [mean_val.get('mae', 0), lr_val.get('mae', 0),
                rf_val.get('mae', 0), xgb_val.get('mae', 0)]
    nasa_vals = [mean_val.get('nasa_score', 0), lr_val.get('nasa_score', 0),
                 rf_val.get('nasa_score', 0), xgb_val.get('nasa_score', 0)]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for ax, vals, name, color in [
        (axes[0], rmse_vals, 'RMSE (lower is better)', 'skyblue'),
        (axes[1], mae_vals, 'MAE (lower is better)', 'lightcoral'),
        (axes[2], nasa_vals, 'NASA Score (lower is better)', 'lightgreen')
    ]:
        bars = ax.bar(models, vals, color=color, edgecolor='black', linewidth=0.5, alpha=0.8)
        ax.set_ylabel(name)
        ax.set_title(f'Validation {name}')
        ax.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), 
                   f'{val:.2f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'val_metrics_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"All figures saved to {output_dir}")


if __name__ == "__main__":
    create_figures()