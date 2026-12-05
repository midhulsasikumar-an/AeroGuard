#!/usr/bin/env python3
"""
Export real ML artifacts as JSON for the frontend.
Reads existing real artifacts and writes JSON into frontend/public/data/.
Every export includes a "provenance" block: source file path, sha256,
evaluation set, engine/row counts, model name/meta path, and engine ids.
"""
import json
import pandas as pd
import numpy as np
import joblib
import hashlib
from pathlib import Path
from datetime import datetime


def round_floats(obj, decimals=3):
    """Recursively round floats in a JSON-serializable object."""
    if isinstance(obj, float):
        return round(obj, decimals)
    elif isinstance(obj, dict):
        return {k: round_floats(v, decimals) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [round_floats(v, decimals) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(round_floats(v, decimals) for v in obj)
    elif isinstance(obj, (np.integer, np.floating)):
        return round(float(obj), decimals)
    elif isinstance(obj, np.ndarray):
        return round_floats(obj.tolist(), decimals)
    return obj


def get_file_size_mb(path):
    """Get file size in MB."""
    return round(Path(path).stat().st_size / (1024 * 1024), 2)


def sha256_file(path):
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(source_path, evaluation_set, engine_count=None, row_count=None,
               model_name=None, model_meta_path=None, engine_ids=None):
    """Build a provenance block for a data export."""
    p = {
        "source_file": str(source_path),
        "sha256": sha256_file(source_path),
        "evaluation_set": evaluation_set,
    }
    if engine_count is not None:
        p["engine_count"] = engine_count
    if row_count is not None:
        p["row_count"] = row_count
    if model_name is not None:
        p["model_name"] = model_name
    if model_meta_path is not None:
        p["model_meta_path"] = str(model_meta_path)
    if engine_ids is not None:
        p["engine_ids"] = engine_ids
    return p


# ---- model_metrics.json ----

def export_model_metrics():
    """Export model metrics from model_results.json and baseline_results.json."""
    model_results_path = Path("reports/results/model_results.json")
    baseline_path = Path("reports/results/baseline_results.json")
    rf_meta_path = Path("ml/saved_models/rf_fd001_meta.json")

    with open(model_results_path) as f:
        model_results = json.load(f)

    with open(baseline_path) as f:
        baseline = json.load(f)

    rf = model_results["rf_fd001"]
    test_eval = model_results["test_evaluation"]

    metrics = {
        "dataset": "FD001",
        "target": "rul_capped",
        "cap": 125,
        "provenance": {
            "source_file": str(model_results_path),
            "sha256": sha256_file(model_results_path),
            "secondary_source": str(baseline_path),
            "evaluation_set": "val_all_rows + test",
            "engine_count": {"train": 80, "val": 20, "test": 100},
            "row_count": {"train_tabular": 16445, "val_tabular": 4186, "test_tabular": 100},
            "model_name": "rf_fd001",
            "model_meta_path": str(rf_meta_path),
        },
        "models": {
            "random_forest": {
                "type": "RandomForestRegressor",
                "hyperparameters": rf["hyperparameters"],
                "n_features": rf["n_features"],
                "train_time_sec": rf["train_time_sec"],
                "infer_time_sec": rf["infer_time_sec"],
                "validation": {
                    "all_rows": {
                        "label": "val_all_rows",
                        "description": "Validation set (all rows from 20 validation engines)",
                        "rmse": rf["val_all_metrics"]["rmse"],
                        "mae": rf["val_all_metrics"]["mae"],
                        "nasa_score": rf["val_all_metrics"]["nasa_score"],
                        "provenance": provenance(
                            model_results_path, "val_all_rows",
                            engine_count=20, row_count=4186,
                            model_name="rf_fd001", model_meta_path=rf_meta_path,
                            engine_ids=[11, 12, 14, 16, 22, 24, 28, 30, 33, 41,
                                        43, 63, 68, 69, 70, 79, 85, 87, 95, 96]
                        ),
                    },
                    "last_cycle": {
                        "label": "val_last_cycle",
                        "description": "Validation set (last cycle only per engine)",
                        "rmse": rf["val_last_metrics"]["rmse"],
                        "mae": rf["val_last_metrics"]["mae"],
                        "nasa_score": rf["val_last_metrics"]["nasa_score"],
                        "provenance": provenance(
                            model_results_path, "val_last_cycle",
                            engine_count=20, row_count=20,
                            model_name="rf_fd001", model_meta_path=rf_meta_path,
                            engine_ids=[11, 12, 14, 16, 22, 24, 28, 30, 33, 41,
                                        43, 63, 68, 69, 70, 79, 85, 87, 95, 96]
                        ),
                    }
                },
                "test": {
                    "true_rul": {
                        "label": "test_true_rul",
                        "description": "Official test set (100 engines, last cycle) vs TRUE uncapped RUL",
                        "rmse": test_eval["rf_fd001"]["test_vs_true_rul"]["rmse"],
                        "mae": test_eval["rf_fd001"]["test_vs_true_rul"]["mae"],
                        "nasa_score": test_eval["rf_fd001"]["test_vs_true_rul"]["nasa_score"],
                        "provenance": provenance(
                            model_results_path, "test_true_rul",
                            engine_count=100, row_count=100,
                            model_name="rf_fd001", model_meta_path=rf_meta_path,
                            engine_ids=list(range(1, 101))
                        ),
                    },
                    "capped_rul": {
                        "label": "test_capped_rul",
                        "description": "Official test set (100 engines, last cycle) vs CAPPED RUL (max 125)",
                        "rmse": test_eval["rf_fd001"]["test_vs_capped_rul"]["rmse"],
                        "mae": test_eval["rf_fd001"]["test_vs_capped_rul"]["mae"],
                        "nasa_score": test_eval["rf_fd001"]["test_vs_capped_rul"]["nasa_score"],
                        "provenance": provenance(
                            model_results_path, "test_capped_rul",
                            engine_count=100, row_count=100,
                            model_name="rf_fd001", model_meta_path=rf_meta_path,
                            engine_ids=list(range(1, 101))
                        ),
                    }
                }
            },
            "linear_regression": {
                "type": "LinearRegression",
                "validation": {
                    "all_rows": {
                        "label": "val_all_rows",
                        "description": "Validation set (all rows from 20 validation engines)",
                        "rmse": baseline["linear"]["val_all"]["rmse"],
                        "mae": baseline["linear"]["val_all"]["mae"],
                        "nasa_score": baseline["linear"]["val_all"]["nasa_score"],
                        "provenance": provenance(
                            baseline_path, "val_all_rows",
                            engine_count=20, row_count=4186,
                            model_name="linear_regression"
                        ),
                    },
                    "last_cycle": {
                        "label": "val_last_cycle",
                        "description": "Validation set (last cycle only per engine)",
                        "rmse": baseline["linear"]["val_last"]["rmse"],
                        "mae": baseline["linear"]["val_last"]["mae"],
                        "nasa_score": baseline["linear"]["val_last"]["nasa_score"],
                        "provenance": provenance(
                            baseline_path, "val_last_cycle",
                            engine_count=20, row_count=20,
                            model_name="linear_regression"
                        ),
                    }
                },
                "test": {
                    "true_rul": {
                        "label": "test_true_rul",
                        "description": "Official test set (100 engines, last cycle) vs TRUE uncapped RUL",
                        "rmse": test_eval["linear_regression"]["test_vs_true_rul"]["rmse"],
                        "mae": test_eval["linear_regression"]["test_vs_true_rul"]["mae"],
                        "nasa_score": test_eval["linear_regression"]["test_vs_true_rul"]["nasa_score"],
                        "provenance": provenance(
                            model_results_path, "test_true_rul",
                            engine_count=100, row_count=100,
                            model_name="linear_regression"
                        ),
                    },
                    "capped_rul": {
                        "label": "test_capped_rul",
                        "description": "Official test set (100 engines, last cycle) vs CAPPED RUL (max 125)",
                        "rmse": test_eval["linear_regression"]["test_vs_capped_rul"]["rmse"],
                        "mae": test_eval["linear_regression"]["test_vs_capped_rul"]["mae"],
                        "nasa_score": test_eval["linear_regression"]["test_vs_capped_rul"]["nasa_score"],
                        "provenance": provenance(
                            model_results_path, "test_capped_rul",
                            engine_count=100, row_count=100,
                            model_name="linear_regression"
                        ),
                    }
                }
            },
            "mean_predictor": {
                "type": "MeanPredictor",
                "validation": {
                    "all_rows": {
                        "label": "val_all_rows",
                        "description": "Validation set (all rows from 20 validation engines)",
                        "rmse": baseline["mean"]["val_all"]["rmse"],
                        "mae": baseline["mean"]["val_all"]["mae"],
                        "nasa_score": baseline["mean"]["val_all"]["nasa_score"],
                        "provenance": provenance(
                            baseline_path, "val_all_rows",
                            engine_count=20, row_count=4186,
                            model_name="mean_predictor"
                        ),
                    },
                    "last_cycle": {
                        "label": "val_last_cycle",
                        "description": "Validation set (last cycle only per engine)",
                        "rmse": baseline["mean"]["val_last"]["rmse"],
                        "mae": baseline["mean"]["val_last"]["mae"],
                        "nasa_score": baseline["mean"]["val_last"]["nasa_score"],
                        "provenance": provenance(
                            baseline_path, "val_last_cycle",
                            engine_count=20, row_count=20,
                            model_name="mean_predictor"
                        ),
                    }
                },
                "test": {
                    "true_rul": {
                        "label": "test_true_rul",
                        "description": "Official test set (100 engines, last cycle) vs TRUE uncapped RUL",
                        "rmse": test_eval["mean_predictor"]["test_vs_true_rul"]["rmse"],
                        "mae": test_eval["mean_predictor"]["test_vs_true_rul"]["mae"],
                        "nasa_score": test_eval["mean_predictor"]["test_vs_true_rul"]["nasa_score"],
                        "provenance": provenance(
                            model_results_path, "test_true_rul",
                            engine_count=100, row_count=100,
                            model_name="mean_predictor"
                        ),
                    },
                    "capped_rul": {
                        "label": "test_capped_rul",
                        "description": "Official test set (100 engines, last cycle) vs CAPPED RUL (max 125)",
                        "rmse": test_eval["mean_predictor"]["test_vs_capped_rul"]["rmse"],
                        "mae": test_eval["mean_predictor"]["test_vs_capped_rul"]["mae"],
                        "nasa_score": test_eval["mean_predictor"]["test_vs_capped_rul"]["nasa_score"],
                        "provenance": provenance(
                            model_results_path, "test_capped_rul",
                            engine_count=100, row_count=100,
                            model_name="mean_predictor"
                        ),
                    }
                }
            }
        },
        "note": "All metrics computed on identical splits (seed=42). RF selected on val_all_rows RMSE. Test set evaluated only once.",
        "exported_at": datetime.now().isoformat()
    }

    return round_floats(metrics)


# ---- test_predictions.json ----

def export_test_predictions():
    """Export test predictions for all 100 test engines."""
    rf_path = Path("reports/results/rf_predictions_test.csv")
    mean_path = Path("reports/results/mean_predictions_test.csv")
    linear_path = Path("reports/results/linear_predictions_test.csv")

    rf_df = pd.read_csv(rf_path)
    mean_df = pd.read_csv(mean_path)
    linear_df = pd.read_csv(linear_path)

    merged = rf_df.copy()
    merged = merged.rename(columns={"predicted": "rf_predicted"})
    merged["mean_predicted"] = mean_df["predicted"]
    merged["linear_predicted"] = linear_df["predicted"]

    merged["rf_error"] = merged["rf_predicted"] - merged["true_rul"]
    merged["rf_error_capped"] = merged["rf_predicted"] - merged["capped_rul"]
    merged["mean_error"] = merged["mean_predicted"] - merged["true_rul"]
    merged["linear_error"] = merged["linear_predicted"] - merged["true_rul"]

    predictions = merged.to_dict(orient="records")

    engine_ids = sorted(int(p["unit_number"]) for p in predictions)

    return {
        "dataset": "FD001",
        "description": "Test set predictions (100 engines, last cycle only)",
        "n_engines": 100,
        "provenance": provenance(
            rf_path, "test",
            engine_count=100, row_count=100,
            model_name="rf_fd001",
            model_meta_path=Path("ml/saved_models/rf_fd001_meta.json"),
            engine_ids=engine_ids,
        ),
        "predictions": round_floats(predictions),
        "exported_at": datetime.now().isoformat()
    }


# ---- val_predictions.json ----

def export_val_predictions():
    """Export validation predictions summary per engine (all cycles)."""
    val_path = Path("reports/results/rf_predictions_val.csv")

    df = pd.read_csv(val_path)

    summaries = []
    for unit in sorted(df["unit_number"].unique()):
        unit_df = df[df["unit_number"] == unit]
        summaries.append({
            "unit": int(unit),
            "n_cycles": int(len(unit_df)),
            "true_rul_capped_start": float(unit_df.iloc[0]["true"]),
            "true_rul_capped_end": float(unit_df.iloc[-1]["true"]),
            "predicted_start": float(unit_df.iloc[0]["predicted"]),
            "predicted_end": float(unit_df.iloc[-1]["predicted"]),
            "mean_predicted": float(unit_df["predicted"].mean()),
            "mae": float(np.abs(unit_df["predicted"] - unit_df["true"]).mean()),
            "rmse": float(np.sqrt(((unit_df["predicted"] - unit_df["true"]) ** 2).mean()))
        })

    engine_ids = sorted(int(s["unit"]) for s in summaries)

    return {
        "dataset": "FD001",
        "description": "Validation set predictions summary per engine (20 engines, all cycles)",
        "n_engines": 20,
        "total_rows": int(len(df)),
        "provenance": provenance(
            val_path, "val_all_rows",
            engine_count=20, row_count=int(len(df)),
            model_name="rf_fd001",
            model_meta_path=Path("ml/saved_models/rf_fd001_meta.json"),
            engine_ids=engine_ids,
        ),
        "engine_summaries": round_floats(summaries),
        "exported_at": datetime.now().isoformat()
    }


# ---- val_per_cycle_predictions.json ----

def export_val_per_cycle_predictions():
    """Export per-cycle validation predictions for all 20 val engines."""
    val_path = Path("reports/results/rf_predictions_val.csv")

    df = pd.read_csv(val_path)

    engines = []
    for unit in sorted(df["unit_number"].unique()):
        unit_df = df[df["unit_number"] == unit].sort_values("cycle")
        cycles = []
        for _, row in unit_df.iterrows():
            cycles.append({
                "cycle": int(row["cycle"]),
                "true_rul": round_floats(row["true"]),
                "predicted": round_floats(row["predicted"])
            })
        engines.append({
            "unit": int(unit),
            "n_cycles": len(cycles),
            "cycles": cycles
        })

    engine_ids = sorted(int(e["unit"]) for e in engines)

    return {
        "dataset": "FD001",
        "description": "Validation set per-cycle predictions (RF, 20 engines)",
        "n_engines": 20,
        "total_rows": int(len(df)),
        "provenance": provenance(
            val_path, "val_all_rows",
            engine_count=20, row_count=int(len(df)),
            model_name="rf_fd001",
            model_meta_path=Path("ml/saved_models/rf_fd001_meta.json"),
            engine_ids=engine_ids,
        ),
        "engines": round_floats(engines),
        "exported_at": datetime.now().isoformat()
    }


# ---- engine_sensors_test.json ----

def export_engine_sensors_test():
    """Export test engine sensor data (original unscaled values for non-constant sensors)."""
    test_path = Path("dataset/raw/test_FD001.txt")

    columns = ["unit", "cycle", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
    df = pd.read_csv(test_path, sep=r"\s+", header=None, names=columns)

    non_constant_sensors = ["sensor_2", "sensor_3", "sensor_4", "sensor_6", "sensor_7",
                            "sensor_8", "sensor_9", "sensor_11", "sensor_12", "sensor_13",
                            "sensor_14", "sensor_15", "sensor_17", "sensor_20", "sensor_21"]
    non_constant_settings = ["setting_1", "setting_2"]

    keep_cols = ["unit", "cycle"] + non_constant_settings + non_constant_sensors
    df = df[keep_cols]

    engines = []
    for unit in sorted(df["unit"].unique()):
        unit_df = df[df["unit"] == unit].copy()
        engines.append({
            "unit": int(unit),
            "n_cycles": int(len(unit_df)),
            "cycles": round_floats(unit_df.to_dict(orient="records"))
        })

    return {
        "dataset": "FD001",
        "description": "Test engine sensor readings (unscaled, non-constant sensors + settings only)",
        "n_engines": 100,
        "provenance": provenance(
            test_path, "test",
            engine_count=100,
            model_name="rf_fd001",
            model_meta_path=Path("ml/saved_models/rf_fd001_meta.json"),
            engine_ids=list(range(1, 101)),
        ),
        "sensors": non_constant_sensors,
        "settings": non_constant_settings,
        "engines": engines,
        "exported_at": datetime.now().isoformat()
    }


# ---- engine_sensors_val.json (NEW) ----

def export_engine_sensors_val():
    """Export validation engine sensor data from raw TRAINING file using saved split ids.

    Validation engines are a subset of training engines (engine-level 80/20 split).
    Read original unscaled values from dataset/raw/train_FD001.txt for val engine ids only.
    """
    train_path = Path("dataset/raw/train_FD001.txt")
    splits_path = Path("dataset/processed/FD001/engine_splits.json")

    with open(splits_path) as f:
        splits = json.load(f)

    val_engine_ids = splits["val_engines"]

    columns = ["unit", "cycle", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
    df = pd.read_csv(train_path, sep=r"\s+", header=None, names=columns)

    non_constant_sensors = ["sensor_2", "sensor_3", "sensor_4", "sensor_6", "sensor_7",
                            "sensor_8", "sensor_9", "sensor_11", "sensor_12", "sensor_13",
                            "sensor_14", "sensor_15", "sensor_17", "sensor_20", "sensor_21"]
    non_constant_settings = ["setting_1", "setting_2"]

    keep_cols = ["unit", "cycle"] + non_constant_settings + non_constant_sensors
    df = df[keep_cols]

    # Filter to validation engine ids only
    df = df[df["unit"].isin(val_engine_ids)]

    engines = []
    for unit in sorted(df["unit"].unique()):
        unit_df = df[df["unit"] == unit].copy()
        engines.append({
            "unit": int(unit),
            "n_cycles": int(len(unit_df)),
            "cycles": round_floats(unit_df.to_dict(orient="records"))
        })

    return {
        "dataset": "FD001",
        "description": "Validation engine sensor readings from raw training file (unscaled, non-constant sensors + settings only), filtered to val split engine ids",
        "n_engines": len(val_engine_ids),
        "provenance": provenance(
            train_path, "val_all_rows",
            engine_count=len(val_engine_ids),
            model_name="rf_fd001",
            model_meta_path=Path("ml/saved_models/rf_fd001_meta.json"),
            engine_ids=sorted(val_engine_ids),
        ),
        "sensors": non_constant_sensors,
        "settings": non_constant_settings,
        "engine_ids": sorted(val_engine_ids),
        "engines": engines,
        "exported_at": datetime.now().isoformat()
    }


# ---- feature_importances.json ----

def export_feature_importances():
    """Export feature importances from RF."""
    fi_path = Path("reports/results/rf_feature_importances.csv")
    df = pd.read_csv(fi_path)

    importances = df.to_dict(orient="records")

    return {
        "model": "rf_fd001",
        "dataset": "FD001",
        "n_features": len(importances),
        "provenance": provenance(
            fi_path, "val_all_rows",
            model_name="rf_fd001",
            model_meta_path=Path("ml/saved_models/rf_fd001_meta.json"),
        ),
        "importances": round_floats(importances),
        "exported_at": datetime.now().isoformat()
    }


# ---- dataset_summary.json ----

def export_dataset_summary():
    """Export dataset summary from preprocessing metadata."""
    meta_path = Path("dataset/processed/FD001/preprocessing_metadata.json")
    splits_path = Path("dataset/processed/FD001/engine_splits.json")

    with open(meta_path) as f:
        meta = json.load(f)

    with open(splits_path) as f:
        splits = json.load(f)

    summary = {
        "dataset": "FD001",
        "subset_info": {
            "operating_conditions": 1,
            "fault_modes": 1,
            "description": "Single condition (Sea Level), single fault mode (HPC degradation)"
        },
        "engine_counts": {
            "train": splits["n_train"],
            "val": splits["n_val"],
            "test": 100,
            "total": 200
        },
        "row_counts": {
            "train_sequences": meta["sequence_shapes"]["train"]["X"][0],
            "val_sequences": meta["sequence_shapes"]["val"]["X"][0],
            "test_sequences": meta["sequence_shapes"]["test"]["X"][0],
            "train_tabular": meta["tabular_shapes"]["train"][0],
            "val_tabular": meta["tabular_shapes"]["val"][0],
            "test_tabular": meta["tabular_shapes"]["test"][0]
        },
        "feature_engineering": {
            "original_features": 24,
            "kept_features": meta["feature_selection"]["n_kept_features"],
            "dropped_features": meta["feature_selection"]["n_dropped_features"],
            "dropped_list": meta["feature_selection"]["features_dropped"],
            "kept_list": meta["feature_selection"]["features_kept"],
            "tabular_features_with_rolling": meta["tabular_shapes"]["train"][1],
            "sequence_features": meta["sequence_shapes"]["train"]["X"][2],
            "window_size": meta["window_size"],
            "rul_cap": meta["rul_cap"]
        },
        "preprocessing": {
            "scaler": "MinMaxScaler [0,1]",
            "fit_on": "training split only (80 engines)",
            "split_seed": meta["seed"],
            "split_strategy": "engine-level 80/20"
        },
        "provenance": provenance(
            meta_path, "val_all_rows + test",
            engine_count=200,
            row_count={
                "train_tabular": meta["tabular_shapes"]["train"][0],
                "val_tabular": meta["tabular_shapes"]["val"][0],
                "test_tabular": meta["tabular_shapes"]["test"][0]
            },
            model_name="rf_fd001",
            model_meta_path=Path("ml/saved_models/rf_fd001_meta.json"),
        ),
        "exported_at": datetime.now().isoformat()
    }

    return round_floats(summary)


# ---- project_status.json ----

def export_project_status():
    """Export project status from aeroguard.md roadmap table."""
    stages = [
        {"stage": 1, "name": "Project setup and dataset inspection", "status": "Done", "description": "Working Python environment and dataset analysis report"},
        {"stage": 2, "name": "Data preprocessing and RUL labelling", "status": "Done", "description": "Reproducible prepared dataset"},
        {"stage": 3, "name": "Random Forest baseline", "status": "Done", "description": "First working RUL model and evaluation"},
        {"stage": 4, "name": "XGBoost model", "status": "Not started", "description": "Second model and comparison"},
        {"stage": 5, "name": "LSTM with PyTorch", "status": "Not started", "description": "Sequential neural-network RUL model"},
        {"stage": 6, "name": "Sensor reliability and anomaly detection", "status": "Not started", "description": "Sensor quality checks and anomaly results"},
        {"stage": 7, "name": "Uncertainty and SHAP indicators and explanations", "status": "Not started", "description": "Prediction reliability indicators and explanations"},
        {"stage": 8, "name": "Maintenance optimization", "status": "Not started", "description": "Resource-constrained schedule and baseline comparison"},
        {"stage": 9, "name": "FastAPI, Express and MongoDB", "status": "Not started", "description": "Integrated backend and ML service"},
        {"stage": 10, "name": "React dashboard application", "status": "Not started", "description": "User-facing AeroGuard application"},
        {"stage": 11, "name": "Integration, testing and documentation", "status": "Not started", "description": "Demonstrable end-to-end prototype"}
    ]

    return {
        "current_stage": 3,
        "current_stage_name": "Random Forest baseline",
        "stages": stages,
        "dataset": "FD001",
        "model": "rf_fd001",
        "note": "Research prototype - NASA C-MAPSS simulated data",
        "exported_at": datetime.now().isoformat()
    }


def main():
    output_dir = Path("frontend/public/data")
    output_dir.mkdir(parents=True, exist_ok=True)

    exports = [
        ("model_metrics.json", export_model_metrics),
        ("test_predictions.json", export_test_predictions),
        ("val_predictions.json", export_val_predictions),
        ("val_per_cycle_predictions.json", export_val_per_cycle_predictions),
        ("engine_sensors_test.json", export_engine_sensors_test),
        ("engine_sensors_val.json", export_engine_sensors_val),
        ("feature_importances.json", export_feature_importances),
        ("dataset_summary.json", export_dataset_summary),
        ("project_status.json", export_project_status),
    ]

    print("Exporting UI data...")
    total_size = 0

    for filename, export_func in exports:
        try:
            data = export_func()
            filepath = output_dir / filename
            with open(filepath, "w") as f:
                json.dump(data, f, separators=(",", ":"))
            size_mb = get_file_size_mb(filepath)
            total_size += size_mb
            print(f"  [OK] {filename} ({size_mb} MB)")
        except Exception as e:
            print(f"  [ERROR] {filename} - ERROR: {e}")
            import traceback
            traceback.print_exc()

    print(f"\nTotal size: {round(total_size, 2)} MB")
    print(f"Output directory: {output_dir.absolute()}")

    print("\nFile listing:")
    for filepath in sorted(output_dir.glob("*.json")):
        size_mb = get_file_size_mb(filepath)
        print(f"  {filepath.name}: {size_mb} MB")


if __name__ == "__main__":
    main()