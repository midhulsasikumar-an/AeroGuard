import { useEffect, useState } from 'react';
import { getProjectStatus } from '../data/dataClient';
import './PlaceholderPage.css';

function SensorMonitoring() {
  const [projectStatus, setProjectStatus] = useState(null);

  useEffect(() => {
    getProjectStatus().then(setProjectStatus).catch(console.error);
  }, []);

  const stageInfo = projectStatus?.stages?.find(s => s.stage === 6) || { status: 'Not started', name: 'Sensor Monitoring' };

  return (
    <div className="placeholder-page">
      <header className="placeholder-page__header">
        <h1 className="placeholder-page__title">§04 SENSOR MONITORING</h1>
        <span className={`status-badge ${getStatusClass(stageInfo.status)} placeholder-page__status`}>
          {formatStatus(stageInfo.status)}
        </span>
      </header>
      <div className="placeholder-page__content panel">
        <p className="placeholder-page__description">
          This page will display sensor reliability information including:
        </p>
        <ul className="placeholder-page__features">
          <li>Missing, abnormal, or stuck sensor readings</li>
          <li>Per-sensor anomaly scores and flags</li>
          <li>Explanation of how problematic readings were handled</li>
          <li>Isolation Forest anomaly detection results</li>
          <li>Distinction between sensor faults and engine degradation</li>
        </ul>
        <p className="placeholder-page__note">
          Implementation planned for Stage 6 (Sensor reliability and anomaly detection).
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

export default SensorMonitoring;