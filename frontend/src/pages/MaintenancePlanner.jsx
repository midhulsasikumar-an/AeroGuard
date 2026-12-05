import { useEffect, useState } from 'react';
import { getProjectStatus } from '../data/dataClient';
import './PlannedPage.css';

function MaintenancePlanner() {
  const [projectStatus, setProjectStatus] = useState(null);

  useEffect(() => {
    getProjectStatus().then(setProjectStatus).catch(console.error);
  }, []);

  const stageInfo = projectStatus?.stages?.find(s => s.stage === 8) || { status: 'Not started', name: 'Maintenance optimization' };

  return (
    <div className="planned-page">
      <header className="planned-page__header">
        <h1 className="planned-page__title">§05 MAINTENANCE PLANNER</h1>
        <span className={`status-badge status-badge--planned planned-page__status`}>
          Planned — Stage 8
        </span>
      </header>
      <div className="planned-page__content panel">
        <p className="planned-page__description">
          This page will recommend which engines receive maintenance first when resources are
          limited, showing an optimised schedule versus a lowest-RUL-first baseline, with clear
          display of configured cost and risk assumptions.
        </p>
        <p className="planned-page__note">
          Implementation planned for Stage 8 (Maintenance optimization).
          Not yet implemented — no data shown.
        </p>
      </div>
    </div>
  );
}

export default MaintenancePlanner;