/**
 * AeroGuard Data Client
 * 
 * SINGLE SOURCE OF TRUTH for all data fetching.
 * Stage 9 will swap this for Express API calls.
 * Currently loads static JSON from /public/data/
 */

const BASE_PATH = '/data';

// Cache for loaded data
const cache = new Map();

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
 * Returns: { dataset, target, cap, models: { random_forest, linear_regression, mean_predictor }, note, exported_at }
 */
export async function getModelMetrics() {
  return fetchJSON('model_metrics.json');
}

/**
 * Test predictions for all 100 engines
 * Returns: { dataset, description, n_engines, predictions: [{ unit, cycle, true_rul, capped_rul, rf_predicted, mean_predicted, linear_predicted, rf_error, rf_error_capped, mean_error, linear_error }], exported_at }
 */
export async function getTestPredictions() {
  return fetchJSON('test_predictions.json');
}

/**
 * Validation predictions summary per engine (20 engines, all cycles)
 * Returns: { dataset, description, n_engines, total_rows, engine_summaries: [{ unit, n_cycles, true_rul_capped_start, true_rul_capped_end, predicted_start, predicted_end, mean_predicted, mae, rmse }], exported_at }
 */
export async function getValPredictions() {
  return fetchJSON('val_predictions.json');
}

/**
 * Test engine sensor readings (unscaled, non-constant sensors only)
 * Returns: { dataset, description, n_engines, sensors, settings, engines: [{ unit, n_cycles, cycles: [{ unit, cycle, setting_1, setting_2, sensor_2, ... }] }], exported_at }
 */
export async function getEngineSensorsTest() {
  return fetchJSON('engine_sensors_test.json');
}

/**
 * Feature importances from Random Forest
 * Returns: { model, dataset, n_features, importances: [{ feature, importance }], exported_at }
 */
export async function getFeatureImportances() {
  return fetchJSON('feature_importances.json');
}

/**
 * Dataset summary - engine counts, row counts, feature engineering details
 * Returns: { dataset, subset_info, engine_counts, row_counts, feature_engineering, preprocessing, exported_at }
 */
export async function getDatasetSummary() {
  return fetchJSON('dataset_summary.json');
}

/**
 * Project status from roadmap
 * Returns: { current_stage, current_stage_name, stages: [{ stage, name, status, description }], dataset, model, note, exported_at }
 */
export async function getProjectStatus() {
  return fetchJSON('project_status.json');
}

/**
 * Load multiple data files in parallel
 */
export async function loadDashboardData() {
  const [metrics, testPreds, valPreds, sensors, features, summary, status] = await Promise.all([
    getModelMetrics(),
    getTestPredictions(),
    getValPredictions(),
    getEngineSensorsTest(),
    getFeatureImportances(),
    getDatasetSummary(),
    getProjectStatus(),
  ]);

  return {
    metrics,
    testPredictions: testPreds,
    valPredictions: valPreds,
    engineSensors: sensors,
    featureImportances: features,
    datasetSummary: summary,
    projectStatus: status,
  };
}

/**
 * Validation predictions per-cycle (whole engine life, RF)
 * Returns: { dataset, description, n_engines, total_rows, engines: [{ unit, n_cycles, cycles: [{ cycle, true_rul, predicted }] }], exported_at }
 */
export async function getValPerCyclePredictions() {
  return fetchJSON('val_per_cycle_predictions.json');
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
  
  // Map roadmap stages to pipeline boxes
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
  getValPerCyclePredictions,
  getEngineSensorsTest,
  getFeatureImportances,
  getDatasetSummary,
  getProjectStatus,
  loadDashboardData,
  getRFTestMetrics,
  getDatasetCounts,
  getPipelineStatus,
  clearCache,
};