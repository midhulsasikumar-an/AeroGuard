/**
 * EvidenceDrawer - side drawer showing provenance for a figure or table row.
 * Not a modal: slides in from the right, keeps page context visible.
 */
import { useEffect, useState, useCallback } from 'react';
import './EvidenceDrawer.css';

function EvidenceDrawer({ open, onClose, evidence }) {
  const [anchorEl, setAnchorEl] = useState(null);

  useEffect(() => {
    if (open) {
      document.body.style.overflow = 'hidden';
    }
    return () => {
      document.body.style.overflow = '';
    };
  }, [open]);

  if (!open) return null;

  const formatIds = (ids) => {
    if (!ids) return '—';
    if (Array.isArray(ids) && ids.length <= 10) return ids.join(', ');
    if (Array.isArray(ids)) return `${ids[0]}…${ids[ids.length - 1]} (${ids.length} engines)`;
    return String(ids);
  };

  return (
    <>
      <div
        className="evidence__backdrop"
        onClick={onClose}
        role="presentation"
      />
      <div className="evidence__drawer" role="dialog" aria-modal="true" aria-label="Evidence provenance">
        <button className="evidence__close" onClick={onClose} aria-label="Close evidence drawer">
          ×
        </button>
        <h2 className="evidence__title">Evidence — data provenance</h2>

        {evidence && (
          <dl className="evidence__list">
            <div className="evidence__item">
              <dt>Source file</dt>
              <dd className="evidence__value font-mono">{evidence.source_file || '—'}</dd>
            </div>
            {evidence.secondary_source && (
              <div className="evidence__item">
                <dt>Secondary source</dt>
                <dd className="evidence__value font-mono">{evidence.secondary_source}</dd>
              </div>
            )}
            <div className="evidence__item">
              <dt>SHA-256</dt>
              <dd className="evidence__value font-mono">{evidence.sha256 || '—'}</dd>
            </div>
            <div className="evidence__item">
              <dt>Evaluation set</dt>
              <dd className="evidence__value">{evidence.evaluation_set || '—'}</dd>
            </div>
            {evidence.engine_count !== undefined && (
              <div className="evidence__item">
                <dt>Engine count</dt>
                <dd className="evidence__value">{evidence.engine_count}</dd>
              </div>
            )}
            {evidence.row_count !== undefined && (
              <div className="evidence__item">
                <dt>Row count</dt>
                <dd className="evidence__value font-mono">
                  {typeof evidence.row_count === 'object'
                    ? JSON.stringify(evidence.row_count)
                    : evidence.row_count}
                </dd>
              </div>
            )}
            {evidence.model_name && (
              <div className="evidence__item">
                <dt>Model</dt>
                <dd className="evidence__value">{evidence.model_name}</dd>
              </div>
            )}
            {evidence.model_meta_path && (
              <div className="evidence__item">
                <dt>Model meta file</dt>
                <dd className="evidence__value font-mono">{evidence.model_meta_path}</dd>
              </div>
            )}
            {evidence.engine_ids && (
              <div className="evidence__item">
                <dt>Engine ids</dt>
                <dd className="evidence__value font-mono">{formatIds(evidence.engine_ids)}</dd>
              </div>
            )}
          </dl>
        )}

        <p className="evidence__note text-muted">
          All figures are computed from the exported JSON artifacts above.
          No invented or mock data is shown anywhere in AeroGuard.
        </p>
      </div>
    </>
  );
}

export { EvidenceDrawer, StatBlock };
export default EvidenceDrawer;

/**
 * StatBlock - a headline figure with a denominator caption and evidence trigger.
 * Usage:
 *   <StatBlock value={18.291} caption="RF RMSE, test vs TRUE RUL, 100 engines, last cycle" evidence={provenance} />
 */
function StatBlock({ value, caption, evidence, onEvidenceClick }) {
  const [drawerOpen, setDrawerOpen] = useState(false);

  const handleClick = useCallback(() => {
    setDrawerOpen(true);
    if (onEvidenceClick) onEvidenceClick(evidence);
  }, [evidence, onEvidenceClick]);

  return (
    <div className="statblock" role="region" aria-label={caption}>
      <div className="statblock__value" onClick={handleClick} tabIndex={0} role="button" onKeyDown={e => e.key === 'Enter' && handleClick()}>
        {typeof value === 'number' ? value.toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 3 }) : value}
      </div>
      <div className="statblock__caption">{caption}</div>
      <button
        className="statblock__evidence"
        onClick={handleClick}
        aria-label={`Show evidence for ${caption}`}
        title="Show source provenance"
      >
        ↳
      </button>
      {drawerOpen && <EvidenceDrawer open={drawerOpen} onClose={() => setDrawerOpen(false)} evidence={evidence} />}
    </div>
  );
}