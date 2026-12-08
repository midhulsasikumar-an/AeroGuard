/**
 * AeroGuard Data Client
 * 
 * SINGLE SOURCE OF TRUTH for all data fetching.
 * Stage 9 will swap this for Express API calls.
 * Currently loads static JSON from /public/data/
 */

// Base path for static JSON. import.meta.env.BASE_URL respects the Vite
// `base` option ("/" locally, "/AeroGuard/" on GitHub Pages builds), and
// always ends with a trailing slash.
const BASE_PATH = `${import.meta.env.BASE_URL}data`;

// Cache for loaded data
const cache = new Map();

/**
 * Fetch a file at the site base path (e.g. "build-info.json" ->
 * "/AeroGuard/build-info.json" on Pages). Not cached, non-fatal by design.
 */
export async function fetchWithBase(filename) {
  const base = import.meta.env.BASE_URL.endsWith('/')
    ? import.meta.env.BASE_URL
    : `${import.meta.env.BASE_URL}/`;
  const response = await fetch(`${base}${filename}`);
  if (!response.ok) {
    throw new Error(`Failed to load ${filename}: ${response.status}`);
  }
  return response.json();
}

/**
 * Generic fetch with caching
 */
async function fetchJSON(filename) {
  if (cache.has(filename)) {
    return cache.get(filename);
  }

  try {
    const response = await fetch(`${BASE_PATH}/${filename}`);
    if (!response.ok) {
      throw new Error(`Failed to load ${filename}: ${response.status}`);
    }
    const data = await response.json();
    cache.set(filename, data);
    return data;
  } catch (error) {
    console.error(`[dataClient] Error loading ${filename}:`, error);
    throw error;
  }
}

/**
 * Clear cache (useful for testing or forced refresh)
 */
export function clearCache() {
  cache.clear();
}

/**
 * Model metrics - all models, val and test splits
 * Returns: { dataset, target, cap, models, provenance, note, exported_at }
 */
export async function getModelMetrics() {
  return fetchJSON('model_metrics.json');
}

/**
 * Test predictions for all 100 engines
 * Returns: { dataset, description, n_engines, provenance, predictions, exported_at }
 */
export async function getTestPredictions() {
  return fetchJSON('test_predictions.json');
}

/**
 * Validation predictions summary per engine (20 engines, all cycles)
 * Returns: { dataset, description, n_engines, total_rows, provenance, engine_summaries, exported_at }
 */
export async function getValPredictions() {
  return fetchJSON('val_predictions.json');
}

/**
 * Test engine sensor readings (unscaled, non-constant sensors only)
 * Returns: { dataset, description, n_engines, provenance, sensors, settings, engines, exported_at }
 */
export async function getEngineSensorsTest() {
  return fetchJSON('engine_sensors_test.json');
}

/**
 * Validation engine sensor readings (unscaled, non-constant sensors only)
 * Read from raw training file, filtered to val split engine ids.
 * Returns: { dataset, description, n_engines, provenance, sensors, settings, engine_ids, engines, exported_at }
 */
export async function getEngineSensorsVal() {
  return fetchJSON('engine_sensors_val.json');
}

/**
 * Validation predictions per-cycle (whole engine life, RF)
 * Returns: { dataset, description, n_engines, total_rows, provenance, engines, exported_at }
 */
export async function getValPerCyclePredictions() {
  return fetchJSON('val_per_cycle_predictions.json');
}

/**
 * Feature importances from Random Forest
 * Returns: { model, dataset, n_features, provenance, importances, exported_at }
 */
export async function getFeatureImportances() {
  return fetchJSON('feature_importances.json');
}

/**
 * Dataset summary - engine counts, row counts, feature engineering details
 * Returns: { dataset, subset_info, engine_counts, row_counts, feature_engineering, preprocessing, provenance, exported_at }
 */
export async function getDatasetSummary() {
  return fetchJSON('dataset_summary.json');
}

/**
 * Project status from roadmap
 * Returns: { current_stage, current_stage_name, stages, dataset, model, note, exported_at }
 */
export async function getProjectStatus() {
  return fetchJSON('project_status.json');
}

/**
 * Load multiple data files in parallel
 */
export async function loadDashboardData() {
  const [metrics, testPreds, valPreds, testSensors, valSensors, valPerCycle, features, summary, status] = await Promise.all([
    getModelMetrics(),
    getTestPredictions(),
    getValPredictions(),
    getEngineSensorsTest(),
    getEngineSensorsVal(),
    getValPerCyclePredictions(),
    getFeatureImportances(),
    getDatasetSummary(),
    getProjectStatus(),
  ]);

  return {
    metrics,
    testPredictions: testPreds,
    valPredictions: valPreds,
    engineSensorsTest: testSensors,
    engineSensorsVal: valSensors,
    valPerCyclePredictions: valPerCycle,
    featureImportances: features,
    datasetSummary: summary,
    projectStatus: status,
  };
}

/**
 * Helper: Get RF test metrics for quick display
 */
export async function getRFTestMetrics() {
  const metrics = await getModelMetrics();
  return metrics.models.random_forest.test;
}

/**
 * Helper: Get dataset counts for overview
 */
export async function getDatasetCounts() {
  const summary = await getDatasetSummary();
  return {
    trainEngines: summary.engine_counts.train,
    valEngines: summary.engine_counts.val,
    testEngines: summary.engine_counts.test,
    totalEngines: summary.engine_counts.total,
    trainRows: summary.row_counts.train_tabular,
    valRows: summary.row_counts.val_tabular,
    testRows: summary.row_counts.test_tabular,
  };
}

/**
 * Helper: Get pipeline status for overview strip
 */
export async function getPipelineStatus() {
  const status = await getProjectStatus();

  const pipelineMap = {
    'Sense': { stage: 2, name: 'Data preprocessing & RUL labelling', covers: 'Data ingestion, RUL labelling, scaling, sequences' },
    'Predict': { stage: 3, name: 'Random Forest baseline', covers: 'RUL regression, baselines, evaluation' },
    'Question': { stage: 6, name: 'Sensor reliability & anomaly detection', covers: 'Sensor quality checks, anomaly scores, stuck/spike detection' },
    'Decide': { stage: 8, name: 'Maintenance optimization', covers: 'Resource-constrained scheduling, baseline comparison' },
  };

  const pipeline = {};
  for (const [key, info] of Object.entries(pipelineMap)) {
    const stageInfo = status.stages.find(s => s.stage === info.stage);
    pipeline[key] = {
      label: key,
      covers: info.covers,
      status: stageInfo?.status || 'Not started',
      stageName: info.name,
    };
  }

  return pipeline;
}

export default {
  getModelMetrics,
  getTestPredictions,
  getValPredictions,
  getEngineSensorsTest,
  getEngineSensorsVal,
  getValPerCyclePredictions,
  getFeatureImportances,
  getDatasetSummary,
  getProjectStatus,
  loadDashboardData,
  getRFTestMetrics,
  getDatasetCounts,
  getPipelineStatus,
  clearCache,
};