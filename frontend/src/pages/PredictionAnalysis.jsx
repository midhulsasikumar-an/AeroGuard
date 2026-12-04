import { useEffect, useState } from 'react';
import { getProjectStatus } from '../data/dataClient';
import './PlaceholderPage.css';

function PredictionAnalysis() {
  const [projectStatus, setProjectStatus] = useState(null);

  useEffect(() => {
    getProjectStatus().then(setProjectStatus).catch(console.error);
  }, []);

  const stageInfo = projectStatus?.stages?.find(s => s.stage === 5) || { status: 'Not started', name: 'Prediction Analysis' };

  return (
    <div className="placeholder-page">
      <header className="placeholder-page__header">
        <h1 className="placeholder-page__title">§03 PREDICTION ANALYSIS</h1>
        <span className={`status-badge ${getStatusClass(stageInfo.status)} placeholder-page__status`}>
          {formatStatus(stageInfo.status)}
        </span>
      </header>
      <div className="placeholder-page__content panel">
        <p className="placeholder-page__description">
          This page will compare model predictions including:
        </p>
        <ul className="placeholder-page__features">
          <li>Random Forest, XGBoost, and LSTM comparison</li>
          <li>Predicted vs actual RUL for evaluation records</li>
          <li>Model disagreement and uncertainty indicators</li>
          <li>SHAP feature contribution explanations</li>
          <li>Per-engine error analysis</li>
        </ul>
        <p className="placeholder-page__note">
          Implementation planned for Stage 10. XGBoost (Stage 4) and LSTM (Stage 5) not yet trained.
        </p>
      </div>
    </div>
  );
}

function getStatusClass(status) {
  switch (status) {
    case 'Done': return 'status-badge--built';
    case 'Partly built': return 'status-badge--partly';
    default: return 'status-badge--planned';
  }
}

function formatStatus(status) {
  switch (status) {
    case 'Done': return 'Built';
    case 'Partly built': return 'Partly built';
    default: return 'Planned';
  }
}

export default PredictionAnalysis;