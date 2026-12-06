"""
Error by true capped-RUL band (comparison only; uses existing prediction CSVs).

Bands on TRUE CAPPED RUL: 0-30, 31-60, 61-90, 91-125.
Models: RandomForest and XGBoost. Sets: validation (all rows) and test
(last-cycle). For each band: n, RMSE, mean signed error (predicted - true).

No model, metric or prediction is recomputed or changed - predictions are
read from the CSVs already produced by Stage 3/4.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.evaluation.metrics import rmse as rmse_fn

BANDS = [(0, 30), (31, 60), (61, 90), (91, 125)]
OUT_DIR = Path("reports/results")
FIG_DIR = Path("reports/figures")


def band_of(y: float) -> str:
    for lo, hi in BANDS:
        if lo <= y <= hi:
            return f"{lo}-{hi}"
    return "outside"


def band_table(y_true: np.ndarray, y_pred: np.ndarray) -> list:
    rows = []
    labels = pd.Series([band_of(v) for v in y_true])
    for lo, hi in BANDS:
        label = f"{lo}-{hi}"
        mask = labels == label
        n = int(mask.sum())
        if n == 0:
            rows.append({"band": label, "n": 0,
                         "rmse": None, "mean_signed_error": None})
            continue
        err = y_pred[mask.values] - y_true[mask.values]
        rows.append({
            "band": label,
            "n": n,
            "rmse": round(float(rmse_fn(y_true[mask.values], y_pred[mask.values])), 4),
            "mean_signed_error": round(float(err.mean()), 4),
        })
    outside = int((labels == "outside").sum())
    if outside:
        rows.append({"band": "outside 0-125", "n": outside,
                     "rmse": None, "mean_signed_error": None})
    return rows


def main():
    # --- Load existing predictions (no retraining) -----------------------------
    rf_val = pd.read_csv(OUT_DIR / "rf_predictions_val.csv")
    xgb_val = pd.read_csv(OUT_DIR / "xgb_predictions_val.csv")
    rf_test = pd.read_csv(OUT_DIR / "rf_predictions_test.csv")
    xgb_test = pd.read_csv(OUT_DIR / "xgb_predictions_test.csv")

    results = {}

    # Validation all rows: 'true' column is the rul_capped target
    for name, df in [("rf", rf_val), ("xgboost", xgb_val)]:
        results[f"{name}_val_all_rows"] = {
            "evaluation_set": "validation all rows",
            "band_column": "true (rul_capped)",
            "bands": band_table(df["true"].values, df["predicted"].values),
        }

    # Test last-cycle: band on capped_rul (true capped RUL), signed error vs capped
    for name, df in [("rf", rf_test), ("xgboost", xgb_test)]:
        results[f"{name}_test_last_cycle"] = {
            "evaluation_set": "test last-cycle (100 engines)",
            "band_column": "capped_rul",
            "bands": band_table(df["capped_rul"].values, df["predicted"].values),
        }

    # --- Save JSON and APPEND to registry --------------------------------------
    with open(OUT_DIR / "error_by_rul_band.json", "w") as f:
        json.dump(results, f, indent=2)

    reg_path = OUT_DIR / "model_results.json"
    with open(reg_path) as f:
        registry = json.load(f)
    registry["error_by_rul_band"] = {
        "description": ("Per-band (true capped RUL 0-30/31-60/61-90/91-125) n, RMSE, "
                        "mean signed error (predicted - true) for RF and XGBoost on "
                        "validation all-rows and test last-cycle. Comparison only - "
                        "uses existing prediction CSVs; no model retrained."),
        "source_files": [
            "reports/results/rf_predictions_val.csv",
            "reports/results/xgb_predictions_val.csv",
            "reports/results/rf_predictions_test.csv",
            "reports/results/xgb_predictions_test.csv",
        ],
        **results,
    }
    with open(reg_path, "w") as f:
        json.dump(registry, f, indent=2)

    # --- Figure: one figure, 2x2 grouped bars ----------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    band_labels = [f"{lo}-{hi}" for lo, hi in BANDS]
    x = np.arange(len(band_labels))
    width = 0.35

    for col, (set_key, set_title) in enumerate([
        ("val_all_rows", "Validation (all rows)"),
        ("test_last_cycle", "Test (last-cycle, 100 engines)"),
    ]):
        for row, metric, mtitle, fmt in [
            (0, "rmse", "RMSE by band", "{:.1f}"),
            (1, "mean_signed_error", "Mean signed error by band (pred - true)", "{:+.1f}"),
        ]:
            ax = axes[row][col]
            for i, (model, color) in enumerate([("rf", "steelblue"),
                                                ("xgboost", "purple")]):
                bands = results[f"{model}_{set_key}"]["bands"][:4]
                vals = [b[metric] if b[metric] is not None else np.nan for b in bands]
                ns = [b["n"] for b in bands]
                bars = ax.bar(x + (i - 0.5) * width, vals, width,
                              label=model.upper(), color=color,
                              edgecolor="black", linewidth=0.4)
                for bar, v, n in zip(bars, vals, ns):
                    if np.isnan(v):
                        continue
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                            fmt.format(v) + f"\n(n={n})",
                            ha="center", va="bottom" if v >= 0 else "top",
                            fontsize=7)
            ax.set_xticks(x)
            ax.set_xticklabels(band_labels)
            ax.axhline(0, color="red", linestyle="--", linewidth=0.8)
            ax.set_xlabel("True capped RUL band")
            ax.set_ylabel(mtitle.split(" by ")[0])
            ax.set_title(f"{set_title}: {mtitle}")
            ax.legend()
            ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    fig_path = FIG_DIR / "error_by_rul_band.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()

    # --- Console table ----------------------------------------------------------
    for set_key in ["val_all_rows", "test_last_cycle"]:
        for model in ["rf", "xgboost"]:
            print(f"\n{model.upper()} - {results[f'{model}_{set_key}']['evaluation_set']}")
            print(f"  {'band':<10} {'n':>6} {'RMSE':>9} {'mean signed':>12}")
            for b in results[f"{model}_{set_key}"]["bands"]:
                rm = "-" if b["rmse"] is None else f"{b['rmse']:.4f}"
                ms = "-" if b["mean_signed_error"] is None else f"{b['mean_signed_error']:+.4f}"
                print(f"  {b['band']:<10} {b['n']:>6} {rm:>9} {ms:>12}")

    print(f"\nSaved: {OUT_DIR / 'error_by_rul_band.json'}")
    print(f"Saved: {fig_path}")
    print(f"Appended 'error_by_rul_band' to {reg_path}")


if __name__ == "__main__":
    main()
