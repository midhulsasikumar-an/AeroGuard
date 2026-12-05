import { useEffect, useState } from 'react';
import { getDatasetSummary, getModelMetrics, getProjectStatus } from '../data/dataClient';
import './ValidationLimits.css';

function ValidationLimits() {
  const [summary, setSummary] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [status, setStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    async function loadData() {
      try {
        const [s, m, st] = await Promise.all([
          getDatasetSummary(),
          getModelMetrics(),
          getProjectStatus(),
        ]);
        setSummary(s);
        setMetrics(m);
        setStatus(st);
        setLoading(false);
      } catch (err) {
        console.error('Failed to load validation limits data:', err);
        setError(err.message);
        setLoading(false);
      }
    }
    loadData();
  }, []);

  if (loading) {
    return (
      <div className="vl loading">
        <p className="loading-text">Loading validation limits...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="vl error">
        <h2>Failed to load validation limits</h2>
        <p>{error}</p>
      </div>
    );
  }

  const rf = metrics?.models?.random_forest;
  const counts = summary?.engine_counts || {};
  const rowCounts = summary?.row_counts || {};

  return (
    <div className="vl">
      <header className="vl__header">
        <h1 className="vl__title">§12 VALIDATION &amp; LIMITS</h1>
      </header>

      {/* Section 1: What was evaluated */}
      <section className="vl__section panel">
        <h2 className="vl__section-title">1. What was evaluated</h2>
        <dl className="vl__list">
          <div className="vl__item">
            <dt>Dataset subset</dt>
            <dd>FD001 — 1 operating condition (Sea Level), 1 fault mode (HPC degradation)</dd>
          </div>
          <div className="vl__item">
            <dt>Split strategy</dt>
            <dd>Engine-level 80/20 split, seed=42 — all cycles of an engine kept together to prevent data leakage</dd>
          </div>
          <div className="vl__item">
            <dt>Train engines</dt>
            <dd className="metric-value">{counts.train}</dd>
          </div>
          <div className="vl__item">
            <dt>Validation engines</dt>
            <dd className="metric-value">{counts.val}</dd>
          </div>
          <div className="vl__item">
            <dt>Test engines</dt>
            <dd className="metric-value">{counts.test}</dd>
          </div>
          <div className="vl__item">
            <dt>Train rows</dt>
            <dd className="metric-value">{rowCounts.train_tabular?.toLocaleString()}</dd>
          </div>
          <div className="vl__item">
            <dt>Validation rows</dt>
            <dd className="metric-value">{rowCounts.val_tabular?.toLocaleString()}</dd>
          </div>
          <div className="vl__item">
            <dt>Test rows</dt>
            <dd className="metric-value">{rowCounts.test_tabular}</dd>
          </div>
          <div className="vl__item">
            <dt>Features</dt>
            <dd>17 kept of 24 original (7 dropped: setting_3, sensor_1, sensor_5, sensor_10, sensor_16, sensor_18, sensor_19)</dd>
          </div>
          <div className="vl__item">
            <dt>RUL target</dt>
            <dd>Capped RUL (min(RUL, 125)), computed as max_cycle − cycle per engine</dd>
          </div>
          <div className="vl__item">
            <dt>Models evaluated</dt>
            <dd>Random Forest (n_estimators=200, max_depth=10, min_samples_leaf=2, max_features=sqrt), Linear Regression, Mean Predictor (baseline)</dd>
          </div>
          <div className="vl__item">
            <dt>Metrics</dt>
            <dd>RMSE, MAE, NASA C-MAPSS asymmetric scoring function</dd>
          </div>
          <div className="vl__item">
            <dt>Evaluation sets</dt>
            <dd>val_all_rows (all cycles, 20 engines), val_last_cycle (last cycle per engine), test_true_rul (100 engines, last cycle vs TRUE uncapped RUL), test_capped_rul (100 engines, last cycle vs CAPPED RUL)</dd>
          </div>
        </dl>
      </section>

      {/* Section 2: What the numbers do not show */}
      <section className="vl__section panel">
        <h2 className="vl__section-title">2. What the numbers do not show</h2>
        <ul className="vl__limits-list">
          <li>
            <strong>Single split, seed=42.</strong> All results come from one 80/20 engine split
            with random seed 42. A different split could yield different RMSE and NASA scores.
          </li>
          <li>
            <strong>One subset only.</strong> FD001 (single operating condition, single fault mode).
            Results do not generalise to FD002–FD004 without re-processing.
          </li>
          <li>
            <strong>Simulated data.</strong> NASA C-MAPSS is a simulated turbofan degradation dataset,
            not operational airline data. No claim is made about real aircraft.
          </li>
          <li>
            <strong>Capped target.</strong> RUL is capped at 125 cycles, compressing early-life
            values. Metrics reflect the capped target, not uncapped RUL (except test_true_rul).
          </li>
          <li>
            <strong>100 test engines only.</strong> Test set is the official C-MAPSS FD001 test set
            (100 engines, last cycle each). Small sample for tail-risk assessment.
          </li>
          <li>
            <strong>No uncertainty yet.</strong> Point predictions only. No prediction intervals,
            no model disagreement, no calibrated confidence scores (Stage 7 not started).
          </li>
          <li>
            <strong>NASA score sums not comparable between val and test.</strong> Val contains
            thousands of rows across 20 engines including early-life cycles; test contains only
            the final cycle of 100 engines. Different distributions, not directly comparable.
          </li>
          <li>
            <strong>XGBoost and LSTM not trained.</strong> Stages 4 and 5 are Not started.
            Only Random Forest results exist.
          </li>
        </ul>
      </section>

      {/* Section 3: Corrections and caveats */}
      <section className="vl__section panel">
        <h2 className="vl__section-title">3. Corrections and caveats</h2>
        <p className="vl__dated">Dated 2026-12-06.</p>
        <ul className="vl__corrections-list">
          <li>
            <strong>Validation last-cycle RMSE 2.27 is not comparable to test.</strong>
            In the val_last_cycle evaluation, every target value is 0 (because val_last_cycle
            uses capped RUL at the final cycle where RUL=0 for all engines). This makes the
            RMSE of 2.27 an artefact of the evaluation setup, not a meaningful accuracy figure,
            and it must not be compared to test RMSE (18.29 for RF vs TRUE RUL).
          </li>
          <li>
            <strong>Val_last_cycle NASA score is also not comparable.</strong> Same reason:
            all targets are 0 in that evaluation slice.
          </li>
          <li>
            <strong>Test evaluated only once.</strong> The test set was touched only after the
            final model configuration was chosen on validation. No test-set tuning occurred.
          </li>
          <li>
            <strong>Ablation (+cycle feature) kept separate.</strong> The +cycle ablation
            (val RMSE 17.25) is reported separately and is not the main model; cycle is an
            identifier, not a sensor.
          </li>
        </ul>
      </section>
    </div>
  );
}

export default ValidationLimits;