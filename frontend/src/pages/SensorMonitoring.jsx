import { useEffect, useState } from 'react';
import { getProjectStatus } from '../data/dataClient';
import './PlannedPage.css';

function SensorMonitoring() {
  const [projectStatus, setProjectStatus] = useState(null);

  useEffect(() => {
    getProjectStatus().then(setProjectStatus).catch(console.error);
  }, []);

  const stageInfo = projectStatus?.stages?.find(s => s.stage === 6) || { status: 'Not started', name: 'Sensor reliability and anomaly detection' };

  return (
    <div className="planned-page">
      <header className="planned-page__header">
        <h1 className="planned-page__title">§04 SENSOR MONITORING</h1>
        <span className={`status-badge status-badge--planned planned-page__status`}>
          Planned — Stage 6
        </span>
      </header>
      <div className="planned-page__content panel">
        <p className="planned-page__description">
          This page will show missing, abnormal, stuck or suspicious sensor readings, with
          per-sensor anomaly scores and flags, plus an explanation of how problematic readings
          were handled. It will distinguish sensor faults from engine degradation.
        </p>
        <p className="planned-page__note">
          Implementation planned for Stage 6 (Sensor reliability and anomaly detection).
          Not yet implemented — no data shown.
        </p>
      </div>
    </div>
  );
}

export default SensorMonitoring;