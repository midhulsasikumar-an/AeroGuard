import { Outlet, NavLink, useLocation } from 'react-router-dom';
import { useState, useEffect } from 'react';
import { getProjectStatus } from '../data/dataClient';
import { buildInfoText } from '../data/buildInfo';
import './Layout.css';

const NAV_ITEMS = [
  { path: '/', label: 'Overview', code: '§00' },
  { path: '/fleet', label: 'Fleet Overview', code: '§01' },
  { path: '/engine-health', label: 'Engine Health', code: '§02' },
  { path: '/prediction', label: 'Prediction Analysis', code: '§03' },
  { path: '/sensors', label: 'Sensor Monitoring', code: '§04' },
  { path: '/maintenance', label: 'Maintenance Planner', code: '§05' },
  { path: '/history', label: 'History & Reports', code: '§06' },
  { path: '/validation', label: 'Validation & Limits', code: '§12' },
];

function Layout() {
  const location = useLocation();
  const [projectInfo, setProjectInfo] = useState(null);
  const [buildInfo, setBuildInfo] = useState(null);

  useEffect(() => {
    getProjectStatus().then(setProjectInfo).catch(console.error);
    buildInfoText().then(setBuildInfo).catch(console.error);
  }, []);

  return (
    <div className="app-layout">
      {/* Top Status Strip */}
      <header className="status-strip" role="banner">
        <div className="status-strip__left">
          <span className="status-strip__badge">Dataset: FD001</span>
          <span className="status-strip__divider" aria-hidden="true">|</span>
          <span className="status-strip__badge">Model: rf_fd001</span>
        </div>
        <div className="status-strip__right">
          {buildInfo && (
            <span className="status-strip__prototype">{buildInfo}</span>
          )}
          <span className="status-strip__prototype">Research prototype — NASA C-MAPSS simulated data</span>
        </div>
      </header>

      <div className="app-main">
        {/* Left Rail Navigation */}
        <nav className="nav-rail" role="navigation" aria-label="Main navigation">
          <div className="nav-rail__header">
            <span className="nav-rail__brand">AeroGuard</span>
          </div>
          <ul className="nav-rail__list" role="list">
            {NAV_ITEMS.map((item) => (
              <li key={item.path} className="nav-rail__item">
                <NavLink
                  to={item.path}
                  className={({ isActive }) =>
                    `nav-rail__link ${isActive ? 'nav-rail__link--active' : ''}`
                  }
                  aria-current={location.pathname === item.path || (item.path === '/' && location.pathname === '/') ? 'page' : undefined}
                >
                  <span className="nav-rail__code" aria-hidden="true">{item.code}</span>
                  <span className="nav-rail__label">{item.label}</span>
                </NavLink>
              </li>
            ))}
          </ul>
          {projectInfo && (
            <div className="nav-rail__footer">
              <span className="nav-rail__stage">Stage {projectInfo.current_stage}: {projectInfo.current_stage_name}</span>
            </div>
          )}
        </nav>

        {/* Main Content Area */}
        <main className="app-content" role="main" id="main-content">
          <Outlet />
        </main>
      </div>
    </div>
  );
}

export default Layout;