import { useEffect, useState } from 'react';
import { getProjectStatus } from '../data/dataClient';
import './PlannedPage.css';

function HistoryReports() {
  const [projectStatus, setProjectStatus] = useState(null);

  useEffect(() => {
    getProjectStatus().then(setProjectStatus).catch(console.error);
  }, []);

  const stageInfo = projectStatus?.stages?.find(s => s.stage === 9) || { status: 'Not started', name: 'FastAPI, Express and MongoDB' };

  return (
    <div className="planned-page">
      <header className="planned-page__header">
        <h1 className="planned-page__title">§06 HISTORY &amp; REPORTS</h1>
        <span className={`status-badge status-badge--planned planned-page__status`}>
          Planned — Stage 9
        </span>
      </header>
      <div className="planned-page__content panel">
        <p className="planned-page__description">
          This page will preserve and display previous predictions, sensor alerts, model
          versions, maintenance recommendations and recorded actions, with exportable summaries.
        </p>
        <p className="planned-page__note">
          Implementation planned for Stage 9 (FastAPI, Express and MongoDB).
          Not yet implemented — no data shown.
        </p>
      </div>
    </div>
  );
}

export default HistoryReports;