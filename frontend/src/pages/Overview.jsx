import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { 
  getProjectStatus, 
  getModelMetrics, 
  getDatasetSummary,
  getPipelineStatus 
} from '../data/dataClient';
import { StatBlock, EvidenceDrawer } from '../components/EvidenceDrawer';
import './Overview.css';

function Overview() {
  const [projectStatus, setProjectStatus] = useState(null);
  const [modelMetrics, setModelMetrics] = useState(null);
  const [datasetSummary, setDatasetSummary] = useState(null);
  const [pipelineStatus, setPipelineStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    async function loadData() {
      try {
        const [status, metrics, summary, pipeline] = await Promise.all([
          getProjectStatus(),
          getModelMetrics(),
          getDatasetSummary(),
          getPipelineStatus(),
        ]);
        setProjectStatus(status);
        setModelMetrics(metrics);
        setDatasetSummary(summary);
        setPipelineStatus(pipeline);
        setLoading(false);
      } catch (err) {
        console.error('Failed to load overview data:', err);
        setError(err.message);
        setLoading(false);
      }
    }
    loadData();
  }, []);

  if (loading) {
    return (
      <div className="overview loading">
        <div className="loading-spinner" aria-label="Loading overview data"></div>
        <p className="loading-text">Loading overview...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="overview error">
        <h2>Failed to load overview</h2>
        <p>{error}</p>
      </div>
    );
  }

  const rf = modelMetrics?.models?.random_forest;
  const linear = modelMetrics?.models?.linear_regression;
  const mean = modelMetrics?.models?.mean_predictor;

  const counts = datasetSummary?.engine_counts || {};
  const rowCounts = datasetSummary?.row_counts || {};

  const pipelineBoxes = pipelineStatus ? Object.entries(pipelineStatus).map(([key, info]) => ({
    label: key,
    covers: info.covers,
    status: info.status,
  })) : [];

  const roadmapStages = projectStatus?.stages || [];

  return (
    <div className="overview">
      {/* Section 1: What AeroGuard does + scope note */}
      <section className="overview__intro panel" aria-labelledby="intro-heading">
        <h2 id="intro-heading" className="overview__section-title">§00 OVERVIEW</h2>
        <p className="overview__description">
          AeroGuard analyses NASA C-MAPSS turbofan engine sensor data to estimate Remaining Useful Life (RUL), 
          evaluate sensor reliability, assess prediction uncertainty, and support maintenance prioritisation 
          under resource constraints.
        </p>
        <p className="overview__scope-note">
          <strong>Scope:</strong> This prototype uses simulated NASA C-MAPSS data (FD001 subset: 100 training, 
          20 validation, 100 test engines, single operating condition, HPC degradation fault mode). 
          It is a research decision-support tool, not a certified aviation maintenance system. 
          All results are estimates based on the dataset and modelling assumptions.
        </p>
      </section>

      {/* Section 2: Pipeline strip */}
      <section className="overview__pipeline" aria-labelledby="pipeline-heading">
        <h2 id="pipeline-heading" className="overview__section-title">§00 PIPELINE STATUS</h2>
        <div className="pipeline-strip" role="list">
          {pipelineBoxes.map((box, index) => (
            <article key={box.label} className="pipeline-box panel" role="listitem">
              <div className="pipeline-box__header">
                <span className="pipeline-box__label">{box.label}</span>
                <span className={`status-badge ${getStatusClass(box.status)}`}>
                  {formatStatus(box.status)}
                </span>
              </div>
              <p className="pipeline-box__covers">{box.covers}</p>
            </article>
          ))}
        </div>
      </section>

      {/* Section 3: Roadmap table */}
      <section className="overview__roadmap panel" aria-labelledby="roadmap-heading">
        <h2 id="roadmap-heading" className="overview__section-title">§00 DEVELOPMENT ROADMAP</h2>
        <div className="table-wrapper">
          <table className="table" role="table">
            <thead>
              <tr>
                <th scope="col" style={{ width: '60px' }}>Stage</th>
                <th scope="col">Work</th>
                <th scope="col">Expected Outcome</th>
                <th scope="col" style={{ width: '140px' }}>Status</th>
              </tr>
            </thead>
            <tbody>
              {roadmapStages.map((stage) => (
                <tr key={stage.stage}>
                  <td className="metric-value">{stage.stage}</td>
                  <td><strong>{stage.name}</strong></td>
                  <td className="text-muted">{stage.description}</td>
                  <td>
                    <span className={`status-badge ${getStatusClass(stage.status)}`}>
                      {formatStatus(stage.status)}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Section 4: What is measured so far — stat blocks with denominators */}
      <section className="overview__measured panel" aria-labelledby="measured-heading">
        <h2 id="measured-heading" className="overview__section-title">§00 WHAT IS MEASURED SO FAR</h2>

        <div className="measured__grid">
          {/* Dataset stat blocks */}
          <article className="measured__card panel">
            <h3 className="measured__card-title">FD001 Dataset</h3>
            <div className="measured__stats">
              <StatBlock
                value={counts.train || 80}
                caption="Training engines, 80/20 engine-level split, seed=42"
                evidence={datasetSummary?.provenance}
              />
              <StatBlock
                value={counts.val || 20}
                caption="Validation engines, held-out from training split"
                evidence={datasetSummary?.provenance}
              />
              <StatBlock
                value={counts.test || 100}
                caption="Test engines, official C-MAPSS test set"
                evidence={datasetSummary?.provenance}
              />
              <StatBlock
                value={rowCounts.train_tabular?.toLocaleString() || '16,445'}
                caption="Tabular train rows (5-cycle rolling means, 39 columns)"
                evidence={datasetSummary?.provenance}
              />
              <StatBlock
                value={rowCounts.val_tabular?.toLocaleString() || '4,186'}
                caption="Tabular validation rows (all cycles, 20 engines)"
                evidence={datasetSummary?.provenance}
              />
              <StatBlock
                value={rowCounts.test_tabular || 100}
                caption="Tabular test rows (100 engines, last cycle only)"
                evidence={datasetSummary?.provenance}
              />
            </div>
          </article>

          {/* Model metrics stat blocks */}
          <article className="measured__card panel measured__card--wide">
            <h3 className="measured__card-title">Model Performance (FD001, RUL capped at 125)</h3>
            <div className="measured__stats">
              {rf && (
                <>
                  <StatBlock
                    value={rf.validation.all_rows.rmse}
                    caption="RF RMSE, val_all_rows, 20 engines, 4,186 rows, capped RUL target"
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
                    caption="Linear Regression RMSE, val_all_rows, 20 engines, 4,186 rows, capped RUL target"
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
                    caption="Mean Predictor (baseline) RMSE, val_all_rows, 20 engines, 4,186 rows, capped RUL target"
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
          </article>
        </div>
      </section>

      {/* Section 5: CTA button */}
      <section className="overview__cta">
        <Link to="/fleet" className="btn btn--primary btn--large">
          Open fleet console
        </Link>
      </section>
    </div>
  );
}

function getStatusClass(status) {
  switch (status) {
    case 'Done': return 'status-badge--built';
    case 'Partly built': return 'status-badge--partly';
    case 'Not started': return 'status-badge--planned';
    default: return 'status-badge--planned';
  }
}

function formatStatus(status) {
  switch (status) {
    case 'Done': return 'Built';
    case 'Partly built': return 'Partly built';
    case 'Not started': return 'Planned';
    default: return status;
  }
}

export default Overview;