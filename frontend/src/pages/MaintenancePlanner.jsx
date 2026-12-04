import { useEffect, useState } from 'react';
import { getProjectStatus } from '../data/dataClient';
import './PlaceholderPage.css';

function MaintenancePlanner() {
  const [projectStatus, setProjectStatus] = useState(null);

  useEffect(() => {
    getProjectStatus().then(setProjectStatus).catch(console.error);
  }, []);

  const stageInfo = projectStatus?.stages?.find(s => s.stage === 8) || { status: 'Not started', name: 'Maintenance Planner' };

  return (
    <div className="placeholder-page">
      <header className="placeholder-page__header">
        <h1 className="placeholder-page__title">§05 MAINTENANCE PLANNER</h1>
        <span className={`status-badge ${getStatusClass(stageInfo.status)} placeholder-page__status`}>
          {formatStatus(stageInfo.status)}
        </span>
      </header>
      <div className="placeholder-page__content panel">
        <p className="placeholder-page__description">
          This page will provide maintenance scheduling including:
        </p>
        <ul className="placeholder-page__features">
          <li>Available maintenance slots and configured constraints</li>
          <li>Recommended engine priority based on risk-aware optimisation</li>
          <li>Optimised schedule vs lowest-RUL-first baseline comparison</li>
          <li>Clear display of cost and risk assumptions</li>
          <li>Resource utilisation summary</li>
        </ul>
        <p className="placeholder-page__note">
          Implementation planned for Stage 8 (Maintenance optimization). Uses Google OR-Tools.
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

export default MaintenancePlanner;