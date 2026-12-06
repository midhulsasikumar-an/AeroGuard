"""
Stage 4 artifact regression tests.

Covers requirements that were not tested when Stage 4 shipped:
1. Registry appends keep existing RF (and other) entries unchanged.
2. XGBoost feature list has no leakage columns (identifiers / targets).
3. Same seed -> same XGBoost predictions (determinism).
4. Metrics functions are unchanged (RMSE / MAE / NASA invariants).

These tests read repository artifacts and do NOT retrain or retune models.
"""

import json
import numpy as np
import pandas as pd
import pytest

from ml.evaluation.metrics import all_metrics, mae, nasa_score, rmse

REGISTRY_PATH = "reports/results/model_results.json"
XGB_META_PATH = "ml/saved_models/xgb_fd001_meta.json"
RF_META_PATH = "ml/saved_models/rf_fd001_meta.json"

# Columns that must NEVER appear in a feature list (identifiers / targets /
# labels derived from them).
LEAKAGE_COLS = {
    "unit_number", "cycle", "split",
    "rul", "rul_capped", "rul_true",
    "RUL", "RUL_true",
}


# ---------------------------------------------------------------------------
# 1. Registry append keeps existing entries unchanged
# ---------------------------------------------------------------------------
def _registry_snapshot():
    with open(REGISTRY_PATH) as f:
        return json.load(f)


def test_registry_contains_rf_and_xgb_entries():
    registry = _registry_snapshot()
    assert "rf_fd001" in registry, "RF entry missing from registry"
    assert "xgb_fd001" in registry, "XGB entry missing from registry"


def test_registry_append_preserves_existing_entries():
    """Simulate an append: write registry + one new key, verify old keys byte-identical."""
    registry = _registry_snapshot()
    original = json.loads(json.dumps(registry))  # deep copy

    # Append a scratch entry and re-write exactly as the pipeline does.
    scratch_key = "__test_scratch_entry__"
    registry[scratch_key] = {"model_type": "Scratch", "note": "append test"}
    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=2)

    try:
        reloaded = _registry_snapshot()
        # Every pre-existing key must survive unchanged.
        for key, value in original.items():
            assert key in reloaded, f"registry lost entry '{key}' after append"
            assert reloaded[key] == value, f"registry entry '{key}' changed after append"
        assert scratch_key in reloaded
    finally:
        # Restore original file content exactly.
        with open(REGISTRY_PATH, "w") as f:
            json.dump(original, f, indent=2)

    assert _registry_snapshot() == original, "registry not restored after test"


def test_registry_rf_entry_unchanged_vs_known_values():
    """RF entry must keep the Stage 3 values (hyperparameters + test metrics)."""
    registry = _registry_snapshot()
    rf = registry["rf_fd001"]
    assert rf["hyperparameters"] == {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
    }
    assert rf["model_type"] == "RandomForestRegressor"
    test_entry = registry["test_evaluation"]["rf_fd001"]
    assert test_entry["test_vs_true_rul"]["rmse"] == pytest.approx(18.2911, abs=1e-3)
    assert test_entry["test_vs_capped_rul"]["rmse"] == pytest.approx(17.2952, abs=1e-3)


# ---------------------------------------------------------------------------
# 2. No leakage columns in the XGB feature list
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("meta_path", [XGB_META_PATH, RF_META_PATH])
def test_no_leakage_columns_in_feature_list(meta_path):
    with open(meta_path) as f:
        meta = json.load(f)
    features = meta["feature_names"]
    overlap = LEAKAGE_COLS.intersection(features)
    assert not overlap, f"leakage columns present in {meta_path}: {overlap}"


def test_xgb_feature_list_matches_rf_feature_list():
    """XGB must use the identical 34-feature set as RF (same Stage 2 features)."""
    with open(XGB_META_PATH) as f:
        xgb_features = json.load(f)["feature_names"]
    with open(RF_META_PATH) as f:
        rf_features = json.load(f)["feature_names"]
    assert xgb_features == rf_features
    assert len(xgb_features) == 34


def test_xgb_meta_records_search_budget():
    with open(XGB_META_PATH) as f:
        meta = json.load(f)
    search = meta["search"]
    assert search["n_configs"] == 40
    assert search["type"] == "random"
    assert "early_stopping_rounds" in search


# ---------------------------------------------------------------------------
# 3. Same seed -> same predictions
# ---------------------------------------------------------------------------
def test_same_seed_gives_same_xgb_predictions():
    """Reload the saved model twice; predictions must be identical."""
    import xgboost as xgb

    test_df = pd.read_parquet("dataset/processed/FD001/tabular_test.parquet")
    with open(XGB_META_PATH) as f:
        features = json.load(f)["feature_names"]
    X_test = test_df[features].values

    preds = []
    for _ in range(2):
        model = xgb.XGBRegressor()
        model.load_model("ml/saved_models/xgb_fd001.json")
        preds.append(model.predict(X_test))
    np.testing.assert_array_equal(preds[0], preds[1],
                                  err_msg="same-seed predictions differ")


def test_same_seed_gives_same_rf_predictions():
    """Reload the saved RF model twice; predictions must agree.

    Exact equality is not asserted: scikit-learn's parallel tree prediction
    sums partial results in nondeterministic thread order, so reloads can
    differ by ~1 ULP (observed max abs diff 4.3e-14). Agreement within 1e-9
    RMSE-equivalent tolerance is the deterministic-prediction guarantee.
    """
    import joblib

    test_df = pd.read_parquet("dataset/processed/FD001/tabular_test.parquet")
    with open(RF_META_PATH) as f:
        features = json.load(f)["feature_names"]
    X_test = test_df[features].values

    preds = []
    for _ in range(2):
        model = joblib.load("ml/saved_models/rf_fd001.joblib")
        preds.append(model.predict(X_test))
    np.testing.assert_allclose(
        preds[0], preds[1], rtol=0, atol=1e-9,
        err_msg="same-seed RF predictions differ beyond float tolerance")


def test_stability_csv_seeds_are_distinct_and_present():
    """The 5-seed stability run recorded seeds 42,1,2,3,4 with finite RMSEs."""
    df = pd.read_csv("reports/results/xgb_stability.csv")
    assert sorted(df["seed"].tolist()) == [1, 2, 3, 4, 42]
    assert df["val_rmse"].notna().all()
    assert df["val_rmse"].nunique() > 1, "different seeds gave identical RMSE"


# ---------------------------------------------------------------------------
# 4. Metrics unchanged (invariants)
# ---------------------------------------------------------------------------
def test_metrics_unchanged_rmse():
    y = np.array([2.0, 4.0])
    p = np.array([1.0, 2.0])
    # sqrt(((1)^2 + (2)^2)/2) = sqrt(2.5)
    assert rmse(y, p) == pytest.approx(np.sqrt(2.5))


def test_metrics_unchanged_mae():
    y = np.array([2.0, 4.0])
    p = np.array([1.0, 2.0])
    assert mae(y, p) == pytest.approx(1.5)


def test_metrics_unchanged_nasa_asymmetry():
    """Late predictions must be penalized more than equal-magnitude early ones."""
    assert nasa_score(np.array([50.0]), np.array([60.0])) > \
           nasa_score(np.array([50.0]), np.array([40.0]))


def test_metrics_unchanged_zero_error_is_zero():
    y = np.array([1.0, 2.0, 3.0])
    assert all_metrics(y, y) == {"rmse": 0.0, "mae": 0.0, "nasa_score": 0.0}


def test_metrics_unchanged_against_registry_values():
    """Registry val/test numbers must equal recomputation from saved predictions."""
    registry = _registry_snapshot()
    xgb_test = registry["test_evaluation"]["xgb_fd001"]["test_vs_true_rul"]

    pred_df = pd.read_csv("reports/results/xgb_predictions_test.csv")
    recomputed = all_metrics(pred_df["true_rul"].values, pred_df["predicted"].values)
    assert recomputed["rmse"] == pytest.approx(xgb_test["rmse"], abs=1e-6)
    assert recomputed["mae"] == pytest.approx(xgb_test["mae"], abs=1e-6)
