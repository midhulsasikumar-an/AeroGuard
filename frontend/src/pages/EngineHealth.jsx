import { useEffect, useState, useMemo, useRef } from 'react';
import { getTestPredictions, getEngineSensorsTest, getValPerCyclePredictions } from '../data/dataClient';
import { baseOptions, lineDataset, referenceLine } from '../lib/chart';
import { Chart } from 'chart.js';
import SensorChart from './SensorChart';
import './EngineHealth.css';

const CAP_LINE_COLOR = '#D9534F';

function EngineHealth() {
  // ---- All hooks must be called unconditionally, before any early return ----
  const [testPreds, setTestPreds] = useState([]);
  const [sensorsData, setSensorsData] = useState(null);
  const [valPerCycle, setValPerCycle] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [selectedEngine, setSelectedEngine] = useState(null);
  const [engineType, setEngineType] = useState('test');

  const valChartRef = useRef(null);

  useEffect(() => {
    async function loadData() {
      try {
        const [tp, sd, vp] = await Promise.all([
          getTestPredictions(),
          getEngineSensorsTest(),
          getValPerCyclePredictions(),
        ]);
        setTestPreds(tp.predictions);
        setSensorsData(sd);
        setValPerCycle(vp);
        setLoading(false);
      } catch (err) {
        console.error('Failed to load engine health data:', err);
        setError(err.message);
        setLoading(false);
      }
    }
    loadData();

    return () => {
      if (valChartRef.current) {
        valChartRef.current.destroy();
        valChartRef.current = null;
      }
    };
  }, []);

  const engineInfo = useMemo(() => {
    if (!selectedEngine) return null;

    const unit = parseInt(selectedEngine, 10);
    const testPred = testPreds.find(p => p.unit_number === unit);
    const valEngine = valPerCycle?.engines.find(e => e.unit === unit);

    if (testPred) {
      const sensorEngine = sensorsData?.engines.find(e => e.unit === unit);
      return {
        type: 'test',
        unit,
        finalPred: testPred.rf_predicted,
        finalTrue: testPred.true_rul,
        sensorCycles: sensorEngine?.cycles || [],
        testPred,
      };
    }

    if (valEngine) {
      return {
        type: 'val',
        unit,
        valCycles: valEngine.cycles,
        valEngine,
      };
    }

    return null;
  }, [selectedEngine, testPreds, valPerCycle, sensorsData]);

  useEffect(() => {
    if (valChartRef.current) {
      valChartRef.current.destroy();
      valChartRef.current = null;
    }
  }, [selectedEngine]);

  useEffect(() => {
    if (!engineInfo || engineInfo.type !== 'val' || !engineInfo.valCycles.length) return;

    const ctx = document.getElementById(`val-${engineInfo.unit}`);
    if (!ctx) return;

    const trueData = engineInfo.valCycles.map(c => ({ x: c.cycle, y: c.true_rul }));
    const predData = engineInfo.valCycles.map(c => ({ x: c.cycle, y: c.predicted }));

    valChartRef.current = new Chart(ctx, {
      type: 'line',
      data: {
        datasets: [
          lineDataset('True RUL', trueData, '#5FB37C'),
          lineDataset('Predicted RUL (RF)', predData, '#7FA3C0'),
          referenceLine(125, 'Cap (125)', CAP_LINE_COLOR),
        ],
      },
      options: baseOptions({
        scales: {
          x: { title: { display: true, text: 'Cycle' } },
          y: {
            title: { display: true, text: 'RUL (cycles)' },
            min: 0,
            max: 130,
          },
        },
        plugins: {
          tooltip: {
            callbacks: {
              label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y} cycles`,
              title: items => `Cycle ${items[0].label}`,
            },
          },
        },
      }),
    });

    return () => {
      if (valChartRef.current) {
        valChartRef.current.destroy();
        valChartRef.current = null;
      }
    };
  }, [engineInfo]);

  const testEngines = testPreds.map(p => p.unit_number);
  const valEngines = valPerCycle?.engines.map(e => e.unit) || [];
  const availableEngines = engineType === 'test' ? testEngines : valEngines;

  // Default selection: must be before any conditional return
  useEffect(() => {
    if (availableEngines.length && !selectedEngine) {
      setSelectedEngine(availableEngines[0].toString());
    }
  }, [availableEngines, selectedEngine]);

  const SENSORS = [
    'sensor_2', 'sensor_3', 'sensor_4', 'sensor_6', 'sensor_7',
    'sensor_8', 'sensor_9', 'sensor_11', 'sensor_12', 'sensor_13',
    'sensor_14', 'sensor_15', 'sensor_17', 'sensor_20', 'sensor_21',
  ];

  if (loading) {
    return (
      <div className="eh loading">
        <p className="loading-text">Loading engine health data...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="eh error">
        <h2>Failed to load engine health data</h2>
        <p>{error}</p>
      </div>
    );
  }

  return (
    <div className="eh">
      <header className="eh__header">
        <h1 className="eh__title">§02 ENGINE HEALTH</h1>
      </header>

      {/* Engine selector */}
      <section className="eh__selector panel">
        <div className="selector__controls">
          <label className="selector__label">Engine type</label>
          <div className="selector__type-toggle">
            <button
              className={`selector__type-btn ${engineType === 'test' ? 'selector__type-btn--active' : ''}`}
              onClick={() => { setEngineType('test'); setSelectedEngine(testEngines[0].toString()); }}
            >
              Test engines (100)
            </button>
            <button
              className={`selector__type-btn ${engineType === 'val' ? 'selector__type-btn--active' : ''}`}
              onClick={() => { setEngineType('val'); setSelectedEngine(valEngines[0].toString()); }}
            >
              Validation engines (20)
            </button>
          </div>

          <label className="selector__label">Select engine</label>
          <select
            className="selector__input"
            value={selectedEngine ?? ''}
            onChange={e => setSelectedEngine(e.target.value)}
          >
            {availableEngines.map(unit => (
              <option key={unit} value={unit.toString()}>
                Engine {unit}
              </option>
            ))}
          </select>
        </div>
      </section>

      {engineInfo && (
        <>
          {engineInfo.type === 'test' && (
            <>
              {/* Sensor trend lines */}
              <section className="eh__sensors panel">
                <h2 className="eh__section-title">Sensor Trend Lines (Original Units)</h2>
                <div className="sensor-grid">
                  {SENSORS.map((sensor) => {
                    const data = engineInfo.sensorCycles.map(c => ({
                      x: c.cycle,
                      y: c[sensor],
                    }));
                    return (
                      <SensorChart key={sensor} sensor={sensor} data={data} unit={engineInfo.unit} />
                    );
                  })}
                </div>
              </section>

              {/* Final-cycle predicted vs true */}
              <section className="eh__final panel">
                <h2 className="eh__section-title">Final-Cycle RUL: Predicted vs True</h2>
                <div className="eh__final-grid">
                  <div className="eh__metric">
                    <span className="eh__metric-label">Predicted RUL</span>
                    <span className="eh__metric-value">{engineInfo.finalPred.toFixed(1)}</span>
                    <span className="eh__metric-unit">cycles</span>
                  </div>
                  <div className="eh__metric">
                    <span className="eh__metric-label">True RUL</span>
                    <span className="eh__metric-value text-muted">{engineInfo.finalTrue}</span>
                    <span className="eh__metric-unit">cycles</span>
                    <span className="eh__metric-note">evaluation only</span>
                  </div>
                  <div className="eh__metric eh__metric--error">
                    <span className="eh__metric-label">Signed Error</span>
                    <span className={`eh__metric-value ${engineInfo.testPred.rf_error >= 0 ? 'text-caution' : 'text-nominal'}`}>
                      {(engineInfo.testPred.rf_error >= 0 ? '+' : '') + engineInfo.testPred.rf_error.toFixed(1)}
                    </span>
                    <span className="eh__metric-unit">cycles</span>
                  </div>
                </div>
              </section>
            </>
          )}

          {engineInfo.type === 'val' && (
            <section className="eh__val panel">
              <h2 className="eh__section-title">Predicted vs True RUL Over Engine Life</h2>
              <div className="chart-wrapper">
                <canvas id={`val-${engineInfo.unit}`} className="eh__val-canvas"></canvas>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}

export default EngineHealth;