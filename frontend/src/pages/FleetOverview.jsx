import { useEffect, useState } from 'react';
import { getProjectStatus } from '../data/dataClient';
import './PlaceholderPage.css';

function FleetOverview() {
  const [projectStatus, setProjectStatus] = useState(null);

  useEffect(() => {
    getProjectStatus().then(setProjectStatus).catch(console.error);
  }, []);

  const stageInfo = projectStatus?.stages?.find(s => s.stage === 1) || { status: 'Not started', name: 'Fleet Overview' };

  return (
    <div className="placeholder-page">
      <header className="placeholder-page__header">
        <h1 className="placeholder-page__title">§01 FLEET OVERVIEW</h1>
        <span className={`status-badge ${getStatusClass(stageInfo.status)} placeholder-page__status`}>
          {formatStatus(stageInfo.status)}
        </span>
      </header>
      <div className="placeholder-page__content panel">
        <p className="placeholder-page__description">
          This page will display fleet-level summaries including:
        </p>
        <ul className="placeholder-page__features">
          <li>Number of monitored engines</li>
          <li>Engine health and attention summaries</li>
          <li>Distribution of predicted RUL across the fleet</li>
          <li>Sensor reliability alerts</li>
          <li>Maintenance schedule summary</li>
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

export default FleetOverview;