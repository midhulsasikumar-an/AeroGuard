import { useEffect, useState } from 'react';
import { getProjectStatus } from '../data/dataClient';
import './PlaceholderPage.css';

function HistoryReports() {
  const [projectStatus, setProjectStatus] = useState(null);

  useEffect(() => {
    getProjectStatus().then(setProjectStatus).catch(console.error);
  }, []);

  const stageInfo = projectStatus?.stages?.find(s => s.stage === 11) || { status: 'Not started', name: 'History & Reports' };

  return (
    <div className="placeholder-page">
      <header className="placeholder-page__header">
        <h1 className="placeholder-page__title">§06 HISTORY &amp; REPORTS</h1>
        <span className={`status-badge ${getStatusClass(stageInfo.status)} placeholder-page__status`}>
          {formatStatus(stageInfo.status)}
        </span>
      </header>
      <div className="placeholder-page__content panel">
        <p className="placeholder-page__description">
          This page will preserve and display historical data including:
        </p>
        <ul className="placeholder-page__features">
          <li>Previous RUL predictions over time</li>
          <li>Sensor alerts and anomaly history</li>
          <li>Model versions and configuration changes</li>
          <li>Maintenance recommendations and recorded actions</li>
          <li>Exportable summaries (CSV, PDF)</li>
        </ul>
        <p className="placeholder-page__note">
          Implementation planned for Stage 11 (Integration, testing and documentation).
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

export default HistoryReports;