import { useEffect, useState, useMemo, useRef } from 'react';
import { getModelMetrics, getTestPredictions, getFeatureImportances } from '../data/dataClient';
import { baseOptions, lineDataset, unitTooltip } from '../lib/chart';
import { Chart } from 'chart.js';
import { StatBlock } from '../components/EvidenceDrawer';
import './PredictionAnalysis.css';

const RF_COLOR = '#7FA3C0';
const RESIDUAL_COLOR = '#5FB37C';

function PredictionAnalysis() {
  const [metrics, setMetrics] = useState(null);
  const [predictions, setPredictions] = useState([]);
  const [features, setFeatures] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const scatterRef = useRef(null);
  const residualRef = useRef(null);
  const importanceRef = useRef(null);

  useEffect(() => {
    async function loadData() {
      try {
        const [mets, preds, feats] = await Promise.all([
          getModelMetrics(),
          getTestPredictions(),
          getFeatureImportances(),
        ]);
        setMetrics(mets);
        setPredictions(preds.predictions);
        setFeatures(feats.importances);
        setLoading(false);
      } catch (err) {
        console.error('Failed to load prediction analysis data:', err);
        setError(err.message);
        setLoading(false);
      }
    }
    loadData();

    return () => {
      [scatterRef, residualRef, importanceRef].forEach(ref => {
        if (ref.current) ref.current.destroy();
      });
    };
  }, []);

  const rf = metrics?.models?.random_forest;
  const linear = metrics?.models?.linear_regression;
  const mean = metrics?.models?.mean_predictor;

  const modelRows = useMemo(() => {
    if (!rf || !linear || !mean) return [];

    return [
      {
        model: 'Mean Predictor (baseline)',
        type: 'Baseline',
        valAllRowsRMSE: mean.validation.all_rows.rmse,
        valAllRowsMAE: mean.validation.all_rows.mae,
        valAllRowsNASA: Math.round(mean.validation.all_rows.nasa_score).toLocaleString(),
        testTrueRMSE: mean.test.true_rul.rmse,
        testTrueMAE: mean.test.true_rul.mae,
        testCappedRMSE: mean.test.capped_rul.rmse,
        testCappedMAE: mean.test.capped_rul.mae,
      },
      {
        model: 'Linear Regression',
        type: 'Linear',
        valAllRowsRMSE: linear.validation.all_rows.rmse,
        valAllRowsMAE: linear.validation.all_rows.mae,
        valAllRowsNASA: Math.round(linear.validation.all_rows.nasa_score).toLocaleString(),
        testTrueRMSE: linear.test.true_rul.rmse,
        testTrueMAE: linear.test.true_rul.mae,
        testCappedRMSE: linear.test.capped_rul.rmse,
        testCappedMAE: linear.test.capped_rul.mae,
      },
      {
        model: 'Random Forest',
        type: 'Tree ensemble',
        valAllRowsRMSE: rf.validation.all_rows.rmse,
        valAllRowsMAE: rf.validation.all_rows.mae,
        valAllRowsNASA: Math.round(rf.validation.all_rows.nasa_score).toLocaleString(),
        testTrueRMSE: rf.test.true_rul.rmse,
        testTrueMAE: rf.test.true_rul.mae,
        testCappedRMSE: rf.test.capped_rul.rmse,
        testCappedMAE: rf.test.capped_rul.mae,
      },
    ];
  }, [rf, linear, mean]);

  // Scatter chart: RF predicted vs true
  useEffect(() => {
    if (!predictions.length) return;

    const ctx = document.getElementById('pred-vs-true-scatter');
    if (!ctx) return;

    const maxVal = Math.max(
      Math.max(...predictions.map(p => p.rf_predicted)),
      Math.max(...predictions.map(p => p.true_rul))
    );
    const minVal = Math.min(
      Math.min(...predictions.map(p => p.rf_predicted)),
      Math.min(...predictions.map(p => p.true_rul))
    );

    const scatterData = predictions.map(p => ({ x: p.true_rul, y: p.rf_predicted }));

    if (scatterRef.current) scatterRef.current.destroy();

    scatterRef.current = new Chart(ctx, {
      type: 'scatter',
      data: {
        datasets: [{
          label: 'RF: Predicted vs True RUL',
          data: scatterData,
          backgroundColor: '#7FA3C0',
          borderColor: '#7FA3C0',
          pointRadius: 3,
          pointHoverRadius: 5,
        }],
      },
      options: baseOptions({
        scales: {
          x: {
            title: { display: true, text: 'True RUL (cycles)' },
            min: minVal - 5,
            max: maxVal + 5,
          },
          y: {
            title: { display: true, text: 'Predicted RUL (cycles)' },
            min: minVal - 5,
            max: maxVal + 5,
          },
        },
        plugins: {
          tooltip: {
            callbacks: {
              label: ctx => `True: ${ctx.parsed.x}, Predicted: ${ctx.parsed.y}`,
              title: items => `Engine ${items[0].index + 1}`,
            },
          },
          legend: { display: false },
        },
      }),
    });

    return () => {
      if (scatterRef.current) scatterRef.current.destroy();
    };
  }, [predictions]);

  // Residual histogram
  useEffect(() => {
    if (!predictions.length) return;

    const ctx = document.getElementById('residual-histogram');
    if (!ctx) return;

    const residuals = predictions.map(p => p.rf_error);
    const min = Math.floor(Math.min(...residuals) / 5) * 5;
    const max = Math.ceil(Math.max(...residuals) / 5) * 5;
    const binWidth = 5;
    const nBins = Math.round((max - min) / binWidth);

    const bins = new Array(nBins).fill(0);
    residuals.forEach(v => {
      const idx = Math.min(Math.floor((v - min) / binWidth), nBins - 1);
      bins[idx]++;
    });

    const labels = [];
    const data = [];
    for (let i = 0; i < nBins; i++) {
      labels.push(`${min + i * binWidth}`);
      data.push(bins[i]);
    }

    if (residualRef.current) residualRef.current.destroy();

    residualRef.current = new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: 'Residual count',
          data,
          backgroundColor: RESIDUAL_COLOR,
          borderWidth: 0,
          borderRadius: 0,
        }],
      },
      options: baseOptions({
        scales: {
          x: { title: { display: true, text: 'Residual (predicted − true, cycles)' } },
          y: { title: { display: true, text: 'Engine count' }, beginAtZero: true, ticks: { stepSize: 1 } },
        },
        plugins: {
          tooltip: unitTooltip('engines'),
          legend: { display: false },
        },
      }),
    });

    return () => {
      if (residualRef.current) residualRef.current.destroy();
    };
  }, [predictions]);

  // Feature importances bar chart (top 15)
  useEffect(() => {
    if (!features.length) return;

    const ctx = document.getElementById('feature-importances');
    if (!ctx) return;

    const top15 = features.slice(0, 15).reverse();

    if (importanceRef.current) importanceRef.current.destroy();

    importanceRef.current = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: top15.map(f => f.feature.replace('_scaled', '').replace('_roll5', ' (roll5)')),
        datasets: [{
          label: 'Feature importance',
          data: top15.map(f => f.importance),
          backgroundColor: RF_COLOR,
          borderWidth: 0,
          borderRadius: 0,
        }],
      },
      options: baseOptions({
        indexAxis: 'y',
        scales: {
          x: {
            title: { display: true, text: 'Importance' },
            min: 0,
            max: 0.16,
            ticks: { stepSize: 0.02 },
          },
          y: {
            title: { display: true, text: 'Feature' },
          },
        },
        plugins: {
          tooltip: {
            callbacks: {
              label: ctx => `${ctx.parsed.x.toFixed(3)}`,
            },
          },
          legend: { display: false },
        },
      }),
    });

    return () => {
      if (importanceRef.current) importanceRef.current.destroy();
    };
  }, [features]);

  if (loading) {
    return (
      <div className="pa loading">
        <p className="loading-text">Loading prediction analysis data...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="pa error">
        <h2>Failed to load prediction analysis data</h2>
        <p>{error}</p>
      </div>
    );
  }

  return (
    <div className="pa">
      <header className="pa__header">
        <h1 className="pa__title">§03 PREDICTION ANALYSIS</h1>
      </header>

      {/* Model stat blocks */}
      <section className="pa__stats panel">
        <h2 className="pa__section-title">Headline Figures</h2>
        <div className="pa__stats-grid">
          {rf && (
            <>
              <StatBlock
                value={rf.validation.all_rows.rmse}
                caption="RF RMSE, val_all_rows, 20 engines, 4,186 rows, capped RUL"
                evidence={rf.validation.all_rows.provenance}
              />
              <StatBlock
                value={rf.test.true_rul.rmse}
                caption="RF RMSE, test vs TRUE uncapped RUL, 100 engines, last cycle"
                evidence={rf.test.true_rul.provenance}
              />
              <StatBlock
                value={rf.test.capped_rul.rmse}
                caption="RF RMSE, test vs CAPPED RUL (max 125), 100 engines, last cycle"
                evidence={rf.test.capped_rul.provenance}
              />
              <StatBlock
                value={rf.test.true_rul.mae}
                caption="RF MAE, test vs TRUE uncapped RUL, 100 engines, last cycle"
                evidence={rf.test.true_rul.provenance}
              />
            </>
          )}
          {linear && (
            <>
              <StatBlock
                value={linear.validation.all_rows.rmse}
                caption="Linear Regression RMSE, val_all_rows, 20 engines, 4,186 rows, capped RUL"
                evidence={linear.validation.all_rows.provenance}
              />
              <StatBlock
                value={linear.test.true_rul.rmse}
                caption="Linear Regression RMSE, test vs TRUE uncapped RUL, 100 engines, last cycle"
                evidence={linear.test.true_rul.provenance}
              />
            </>
          )}
          {mean && (
            <>
              <StatBlock
                value={mean.validation.all_rows.rmse}
                caption="Mean Predictor (baseline) RMSE, val_all_rows, 20 engines, 4,186 rows, capped RUL"
                evidence={mean.validation.all_rows.provenance}
              />
              <StatBlock
                value={mean.test.true_rul.rmse}
                caption="Mean Predictor (baseline) RMSE, test vs TRUE uncapped RUL, 100 engines, last cycle"
                evidence={mean.test.true_rul.provenance}
              />
            </>
          )}
        </div>
      </section>

      {/* Model comparison table */}
      <section className="pa__comparison panel">
        <h2 className="pa__section-title">Model Comparison — Mean vs Linear vs RF</h2>
        <div className="table-wrapper">
          <table className="table" role="table">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Type</th>
                <th scope="col">Val All Rows RMSE</th>
                <th scope="col">Val All Rows MAE</th>
                <th scope="col">Val All Rows NASA</th>
                <th scope="col">Test True RUL RMSE</th>
                <th scope="col">Test True RUL MAE</th>
                <th scope="col">Test Capped RUL RMSE</th>
                <th scope="col">Test Capped RUL MAE</th>
              </tr>
            </thead>
            <tbody>
              {modelRows.map((row, i) => (
                <tr key={i}>
                  <td>
                    <strong>{row.model}</strong>
                    <br />
                    <span className="text-muted" style={{ fontSize: '0.6875rem' }}>{row.type}</span>
                  </td>
                  <td className="metric-value">{row.valAllRowsRMSE.toFixed(1)}</td>
                  <td className="metric-value">{row.valAllRowsMAE.toFixed(1)}</td>
                  <td className="metric-value">{row.valAllRowsNASA}</td>
                  <td className="metric-value">{row.testTrueRMSE.toFixed(1)}</td>
                  <td className="metric-value">{row.testTrueMAE.toFixed(1)}</td>
                  <td className="metric-value">{row.testCappedRMSE.toFixed(1)}</td>
                  <td className="metric-value">{row.testCappedMAE.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="pa__note text-muted">
          All metrics computed on identical splits (seed=42). Val All Rows = all cycles from 20 validation engines.
          Test = 100 engines, last cycle only. Val last-cycle RMSE is not featured here:
          all targets are 0 in this evaluation, not comparable to test.
        </p>
      </section>

      {/* Charts row */}
      <section className="pa__charts">
        <div className="charts-grid">
          <div className="chart-card panel">
            <h2 className="chart-card__title">Predicted vs True (RF, Test Set)</h2>
            <div className="chart-wrapper">
              <canvas id="pred-vs-true-scatter"></canvas>
            </div>
          </div>
          <div className="chart-card panel">
            <h2 className="chart-card__title">Residual Histogram (RF, Test Set)</h2>
            <div className="chart-wrapper">
              <canvas id="residual-histogram"></canvas>
            </div>
          </div>
        </div>
      </section>

      {/* Feature importances */}
      <section className="pa__importance panel">
        <h2 className="pa__section-title">Top 15 Feature Importances (Random Forest)</h2>
        <div className="chart-wrapper">
          <canvas id="feature-importances"></canvas>
        </div>
      </section>

      {/* NASA score note */}
      <section className="pa__nasa panel">
        <h2 className="pa__section-title">NASA Score — Important Caveats</h2>
        <ul className="nasa__list">
          <li>
            <strong>Late predictions are penalised more.</strong> The NASA C-MAPSS scoring
            function applies an asymmetric penalty: under-predicting RUL late in an engine's
            life (when true RUL is small) incurs a much heavier penalty than the same error
            early in life. This reflects the operational reality that missing an imminent
            failure is more costly than misjudging a new engine.
          </li>
          <li>
            <strong>Val and test NASA scores are not comparable.</strong> The validation
            set contains all cycles across 20 engines (thousands of rows, including early-life
            rows where RUL is large), while the test set contains only the final cycle of each
            of 100 engines. Their score sums come from different distributions and should not
            be directly compared.
          </li>
        </ul>
      </section>
    </div>
  );
}

export default PredictionAnalysis;