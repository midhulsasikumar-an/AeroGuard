import { useEffect, useState, useMemo, useRef } from 'react';
import { Link } from 'react-router-dom';
import { getTestPredictions, getModelMetrics } from '../data/dataClient';
import { baseOptions, barDataset, unitTooltip } from '../lib/chart';
import { Chart } from 'chart.js';
import './FleetOverview.css';

const BAR_COLOR = '#7FA3C0';

function FleetOverview() {
  const [predictions, setPredictions] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [sortKey, setSortKey] = useState('unit');
  const [sortDir, setSortDir] = useState('asc');
  const chartRef = useRef(null);

  useEffect(() => {
    async function loadData() {
      try {
        const [preds, mets] = await Promise.all([
          getTestPredictions(),
          getModelMetrics(),
        ]);
        setPredictions(preds.predictions);
        setMetrics(mets);
        setLoading(false);
      } catch (err) {
        console.error('Failed to load fleet data:', err);
        setError(err.message);
        setLoading(false);
      }
    }
    loadData();
  }, []);

  // Compute summary figures from real data
  const summary = useMemo(() => {
    if (!predictions.length || !metrics) return null;

    const rf = metrics.models.random_forest;
    const linear = metrics.models.linear_regression;
    const mean = metrics.models.mean_predictor;

    const rfPreds = predictions.map(p => p.rf_predicted);
    const errors = predictions.map(p => p.rf_error);

    const meanPredictedRUL = rfPreds.reduce((a, b) => a + b, 0) / rfPreds.length;
    const meanAbsError = errors.map(Math.abs).reduce((a, b) => a + b, 0) / errors.length;
    const meanSignedError = errors.reduce((a, b) => a + b, 0) / errors.length;
    const maxError = Math.max(...errors.map(Math.abs));
    const enginesWithin10 = predictions.filter(p => Math.abs(p.rf_error) <= 10).length;

    return {
      meanPredictedRUL,
      meanAbsError,
      meanSignedError,
      maxError,
      enginesWithin10,
      nEngines: predictions.length,
      rfValAllRowsRMSE: rf.validation.all_rows.rmse,
      rfTestTrueRULRMSE: rf.test.true_rul.rmse,
      linearValAllRowsRMSE: linear.validation.all_rows.rmse,
      linearTestTrueRULRMSE: linear.test.true_rul.rmse,
      meanValAllRowsRMSE: mean.validation.all_rows.rmse,
      meanTestTrueRULRMSE: mean.test.true_rul.rmse,
    };
  }, [predictions, metrics]);

  // Histogram bins for predicted RUL
  const histogramData = useMemo(() => {
    if (!predictions.length) return { labels: [], data: [] };

    const rfPreds = predictions.map(p => p.rf_predicted);
    const min = Math.floor(Math.min(...rfPreds) / 10) * 10;
    const max = Math.ceil(Math.max(...rfPreds) / 10) * 10;
    const binWidth = 10;
    const nBins = Math.round((max - min) / binWidth);

    const bins = new Array(nBins).fill(0);
    rfPreds.forEach(v => {
      const idx = Math.min(Math.floor((v - min) / binWidth), nBins - 1);
      bins[idx]++;
    });

    const labels = [];
    const data = [];
    for (let i = 0; i < nBins; i++) {
      labels.push(`${min + i * binWidth}–${min + (i + 1) * binWidth}`);
      data.push(bins[i]);
    }

    return { labels, data };
  }, [predictions]);

  // Render histogram
  useEffect(() => {
    if (!histogramData || !histogramData.labels.length) return;

    const ctx = document.getElementById('pred-rul-histogram');
    if (!ctx) return;

    if (chartRef.current) {
      chartRef.current.destroy();
    }

    chartRef.current = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: histogramData.labels,
        datasets: [barDataset('Engines', histogramData.data, BAR_COLOR)],
      },
      options: baseOptions({
        plugins: {
          tooltip: unitTooltip('engines'),
        },
        scales: {
          x: {
            title: { display: true, text: 'Predicted RUL bin (cycles)' },
          },
          y: {
            title: { display: true, text: 'Engine count' },
            beginAtZero: true,
            ticks: { stepSize: 1 },
          },
        },
      }),
    });

    return () => {
      if (chartRef.current) {
        chartRef.current.destroy();
      }
    };
  }, [histogramData]);

  // Sort the table data
  const sortedData = useMemo(() => {
    return [...predictions].sort((a, b) => {
      let valA, valB;
      switch (sortKey) {
        case 'unit': valA = a.unit_number; valB = b.unit_number; break;
        case 'predicted': valA = a.rf_predicted; valB = b.rf_predicted; break;
        case 'true': valA = a.true_rul; valB = b.true_rul; break;
        case 'error': valA = a.rf_error; valB = b.rf_error; break;
        default: valA = a.unit_number; valB = b.unit_number;
      }
      const cmp = valA < valB ? -1 : valA > valB ? 1 : 0;
      return sortDir === 'asc' ? cmp : -cmp;
    });
  }, [predictions, sortKey, sortDir]);

  const formatSigned = (v) => (v >= 0 ? `+${v.toFixed(1)}` : v.toFixed(1));

  if (loading) {
    return (
      <div className="fleet loading">
        <p className="loading-text">Loading fleet data...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="fleet error">
        <h2>Failed to load fleet data</h2>
        <p>{error}</p>
      </div>
    );
  }

  return (
    <div className="fleet">
      <header className="fleet__header">
        <h1 className="fleet__title">§01 FLEET OVERVIEW</h1>
      </header>

      {/* Summary figures */}
      {summary && (
        <section className="fleet__summary panel">
          <dl className="summary__list">
            <div className="summary__item">
              <dt>Engines in test set</dt>
              <dd className="metric-value">{summary.nEngines}</dd>
            </div>
            <div className="summary__item">
              <dt>Mean predicted RUL (RF)</dt>
              <dd className="metric-value">{summary.meanPredictedRUL.toFixed(1)}</dd>
            </div>
            <div className="summary__item">
              <dt>Mean absolute error</dt>
              <dd className="metric-value">{summary.meanAbsError.toFixed(1)} cycles</dd>
            </div>
            <div className="summary__item">
              <dt>Mean signed error</dt>
              <dd className="metric-value">{summary.meanSignedError.toFixed(1)} cycles</dd>
            </div>
            <div className="summary__item">
              <dt>Max |error|</dt>
              <dd className="metric-value">{summary.maxError.toFixed(1)} cycles</dd>
            </div>
            <div className="summary__item">
              <dt>Engines within ±10 cycles</dt>
              <dd className="metric-value">{summary.enginesWithin10} / {summary.nEngines}</dd>
            </div>
          </dl>
        </section>
      )}

      {/* Histogram */}
      <section className="fleet__chart panel">
        <h2 className="chart__title">Predicted RUL Distribution (RF)</h2>
        <div className="chart-wrapper">
          <canvas id="pred-rul-histogram"></canvas>
        </div>
      </section>

      {/* Sortable table */}
      <section className="fleet__table panel">
        <h2 className="table__title">Test Engine Predictions — 100 Engines</h2>
        <p className="table__note text-muted">
          True RUL values are shown for evaluation only — not available in real operation.
        </p>
        <div className="table-wrapper">
          <table className="table" role="table">
            <thead>
              <tr>
                <th scope="col" onClick={() => toggleSort('unit')}>
                  Engine{' '}
                  {sortKey === 'unit' ? (sortDir === 'asc' ? '▲' : '▼') : ''}
                </th>
                <th scope="col" onClick={() => toggleSort('predicted')}>
                  Predicted RUL (cycles) {' '}
                  {sortKey === 'predicted' ? (sortDir === 'asc' ? '▲' : '▼') : ''}
                </th>
                <th scope="col" onClick={() => toggleSort('true')}>
                  True RUL (cycles) <span className="text-muted" style={{ fontSize: '0.6875rem', marginLeft: '4px' }}>evaluation only</span>{' '}
                  {sortKey === 'true' ? (sortDir === 'asc' ? '▲' : '▼') : ''}
                </th>
                <th scope="col" onClick={() => toggleSort('error')}>
                  Signed Error (cycles) {' '}
                  {sortKey === 'error' ? (sortDir === 'asc' ? '▲' : '▼') : ''}
                </th>
              </tr>
            </thead>
            <tbody>
              {sortedData.map((p) => (
                <tr key={p.unit_number}>
                  <td className="metric-value">{p.unit_number}</td>
                  <td className="metric-value">{p.rf_predicted.toFixed(1)}</td>
                  <td className="metric-value text-muted">{p.true_rul}</td>
                  <td className={`metric-value ${p.rf_error >= 0 ? 'text-caution' : 'text-nominal'}`}>
                    {formatSigned(p.rf_error)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );

  function toggleSort(key) {
    if (sortKey === key) {
      setSortDir(sortDir === 'asc' ? 'desc' : 'asc');
    } else {
      setSortKey(key);
      setSortDir('asc');
    }
  }
}

export default FleetOverview;