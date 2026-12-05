import { BrowserRouter, Routes, Route } from 'react-router-dom';
import Layout from './components/Layout';
import Overview from './pages/Overview';
import FleetOverview from './pages/FleetOverview';
import EngineHealth from './pages/EngineHealth';
import PredictionAnalysis from './pages/PredictionAnalysis';
import SensorMonitoring from './pages/SensorMonitoring';
import MaintenancePlanner from './pages/MaintenancePlanner';
import HistoryReports from './pages/HistoryReports';
import ValidationLimits from './pages/ValidationLimits';

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Overview />} />
          <Route path="fleet" element={<FleetOverview />} />
          <Route path="engine-health" element={<EngineHealth />} />
          <Route path="prediction" element={<PredictionAnalysis />} />
          <Route path="sensors" element={<SensorMonitoring />} />
          <Route path="maintenance" element={<MaintenancePlanner />} />
          <Route path="history" element={<HistoryReports />} />
          <Route path="validation" element={<ValidationLimits />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}

export default App;