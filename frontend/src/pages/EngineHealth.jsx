import { useEffect, useState } from 'react';
import { getProjectStatus } from '../data/dataClient';
import './PlaceholderPage.css';

function EngineHealth() {
  const [projectStatus, setProjectStatus] = useState(null);

  useEffect(() => {
    getProjectStatus().then(setProjectStatus).catch(console.error);
  }, []);

  const stageInfo = projectStatus?.stages?.find(s => s.stage === 2) || { status: 'Not started', name: 'Engine Health' };

  return (
    <div className="placeholder-page">
      <header className="placeholder-page__header">
        <h1 className="placeholder-page__title">§02 ENGINE HEALTH</h1>
        <span className={`status-badge ${getStatusClass(stageInfo.status)} placeholder-page__status`}>
          {formatStatus(stageInfo.status)}
        </span>
      </header>
      <div className="placeholder-page__content panel">
        <p className="placeholder-page__description">
          This page will display individual engine details including:
        </p>
        <ul className="placeholder-page__features">
          <li>Engine identifier and current operating cycle</li>
          <li>Sensor readings and historical trends</li>
          <li>Predicted RUL with uncertainty bounds</li>
          <li>Degradation trajectory visualisation</li>
          <li>Sensor reliability status per channel</li>
        </ul>
        <p className="placeholder-page__note">
          Implementation planned for Stage 10 (React dashboard application).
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

export default EngineHealth;