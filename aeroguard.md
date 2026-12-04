# AeroGuard

## AI-Powered Predictive Maintenance and Engine Health Intelligence Platform

> **Project status:** Stage 2 complete — reproducible preprocessing pipeline for FD001\
> **Project type:** AI/ML-powered web application\
> **Primary domain:** Predictive maintenance, engine health monitoring
> and maintenance decision support

------------------------------------------------------------------------

## 1. Project overview

AeroGuard is an AI-powered predictive maintenance and engine health
intelligence platform. It analyses aircraft turbofan engine sensor data
to estimate Remaining Useful Life (RUL), monitor sensor reliability,
assess prediction uncertainty and help maintenance teams prioritize
maintenance under limited resources.

The platform is intended to support maintenance engineers and fleet
planners by turning historical engine sensor readings into
understandable health information and maintenance recommendations.

**In simple terms:** AeroGuard helps maintenance teams understand how an
engine's condition is changing, estimate how much useful operating life
may remain, identify questionable sensor data and plan which engines
should receive attention first.

### Important scope limitation

The initial project uses the NASA C-MAPSS turbofan engine degradation
**simulation dataset**. It is a research and academic decision-support
prototype, not a certified aviation maintenance system. It does not
control aircraft engines, diagnose every real-world engine fault,
guarantee failure dates or establish that an aircraft is safe to fly.
Results must be described as estimates based on the dataset and the
assumptions used in the project.

------------------------------------------------------------------------

## 2. Problem statement

Aircraft engines operate under demanding conditions. Their performance
and component condition can change over repeated operating cycles.
Engine monitoring produces measurements such as temperatures, pressures,
speeds and other sensor values.

Maintenance teams need to interpret this information and decide when
engines should be inspected or maintained. Fixed maintenance intervals
may not reflect the condition of every engine, while waiting until a
fault occurs can lead to unplanned disruption.

AeroGuard explores how machine learning and supporting analytical
modules can: - Estimate engine Remaining Useful Life from sensor
history. - Identify unusual, missing, stuck or otherwise questionable
sensor readings. - Assess how reliable a prediction may be. - Explain
which sensor features influence a model's prediction. - Prioritize
maintenance when the number of available maintenance slots is limited. -
Preserve prediction and monitoring history for review.

------------------------------------------------------------------------

## 3. Main objective

Develop a web-based predictive maintenance platform that analyses NASA
C-MAPSS turbofan engine data, estimates RUL, evaluates sensor and
prediction reliability, explains model outputs and produces
resource-aware maintenance recommendations.

### Research question

Can a reliability-aware predictive maintenance workflow that combines
sensor quality assessment, prediction uncertainty and maintenance
resource optimization support better simulated maintenance decisions
than conventional RUL-only scheduling?

### Intended users

-   Aircraft maintenance planners.
-   Maintenance engineers.
-   Fleet monitoring teams.
-   Academic evaluators and researchers.

------------------------------------------------------------------------

## 4. Dataset

### Primary dataset: NASA C-MAPSS

The planned primary dataset is the **NASA C-MAPSS Turbofan Engine
Degradation Simulation Dataset**. C-MAPSS contains simulated
multivariate sensor readings for turbofan engines over operating cycles.

The commonly distributed dataset includes four subsets:

  Subset     Operating conditions   Fault modes
  -------- ---------------------- -------------
  FD001                         1             1
  FD002                         6             1
  FD003                         1             2
  FD004                         6             2

The development plan is to begin with **FD001** because it is the
simplest subset, then extend the pipeline and evaluation to FD002, FD003
and FD004 if time and results permit.

### Data files

The standard C-MAPSS release commonly provides: - `train_FD001.txt`
through `train_FD004.txt` - `test_FD001.txt` through `test_FD004.txt` -
`RUL_FD001.txt` through `RUL_FD004.txt`

The actual downloaded files must be inspected before assuming that every
subset is present. The files are whitespace-separated text files and
normally do not contain a header row.

### Standard columns

Each engine record has 26 columns:

1.  Unit number / engine ID.
2.  Operating cycle.
3.  Three operational setting values.
4.  Twenty-one sensor measurements (`sensor_1` through `sensor_21`).

The sensor channels measure different aspects of engine operation. Their
exact physical interpretations should not be guessed from column numbers
alone; use the dataset documentation and describe them conservatively.

### RUL labels

For a training engine, the standard uncapped RUL label at a given cycle
is calculated as:

`RUL = (maximum observed cycle for that engine) - (current cycle)`

Some predictive-maintenance experiments use a capped RUL target, for
example a maximum label value, to reduce the influence of early-life
cycles. If a cap is used, its value and rationale must be documented and
applied consistently.

The test files contain only the observed portion of each test engine's
history. The separate `RUL_FD00x.txt` file provides the true RUL at the
final observed cycle of each corresponding test engine. Labels for
earlier test cycles can be derived by adding the number of cycles
between that record and the final observed test cycle.

### Data preparation principles

-   Preserve the original downloaded files unchanged.
-   Check file structure, dimensions, engine counts, cycle ranges and
    data types.
-   Check missing values, duplicates, constant columns and sensor
    distributions.
-   Investigate operating conditions and sensor trends.
-   Fit scalers and other preprocessing transformations using training
    data only.
-   Avoid data leakage: split by engine/unit where appropriate, not by
    randomly mixing individual rows from the same engine between
    training and validation.
-   Build fixed-length sequences for LSTM using chronological sensor
    histories.
-   Keep the test set and its RUL labels separate from model training.

------------------------------------------------------------------------

## 5. Planned machine learning models

AeroGuard will use existing, established algorithms and train
project-specific models on prepared C-MAPSS data. The project does
**not** require implementing the mathematical internals of these
algorithms from scratch.

  -----------------------------------------------------------------------
  Model / technique       Category                Planned role
  ----------------------- ----------------------- -----------------------
  Random Forest Regressor Traditional supervised  RUL regression baseline
                          ML                      

  XGBoost Regressor       Gradient-boosted tree   RUL regression and
                          ML                      model comparison

  LSTM                    Deep learning /         Learn temporal patterns
                          recurrent neural        in sequential sensor
                          network                 readings

  Isolation Forest        Unsupervised anomaly    Flag unusual sensor
                          detection               patterns

  SHAP                    Model explainability    Explain feature
                                                  contributions to
                                                  predictions
  -----------------------------------------------------------------------

### Training approach

-   Train Random Forest and XGBoost using prepared C-MAPSS training
    features.
-   Build and train an LSTM sequence model using PyTorch.
-   Compare models using held-out validation/test data and appropriate
    C-MAPSS evaluation methods.
-   Save trained model artifacts and the preprocessing objects required
    for inference.
-   Do not assume one model is best in advance; select or combine models
    based on measured results.

### What "training from scratch" means here

AeroGuard will use established libraries such as Scikit-learn, XGBoost
and PyTorch. We will define the model configuration and train its
parameters using our prepared dataset. We are not writing Random Forest,
XGBoost or neural-network algorithms from zero, and we are not initially
relying on a downloaded GitHub model with pre-trained weights.

GitHub repositories and research implementations may be consulted to
understand established approaches, but the AeroGuard pipeline,
experiments, evaluation and application integration should be
implemented and documented by the project team.

### Model evaluation

Planned regression metrics: - MAE (Mean Absolute Error). - RMSE (Root
Mean Squared Error). - NASA C-MAPSS asymmetric scoring function, where
appropriate. - Training time and inference time.

Use consistent data splits and clearly document the evaluation setup. Do
not compare results produced with different splits or preprocessing as
if they were directly equivalent.

------------------------------------------------------------------------

## 6. Core modules and features

### Module 1 --- Data ingestion and preprocessing

**Purpose:** Convert raw engine data into consistent inputs for analysis
and prediction.

Planned functions: - Load supported C-MAPSS files. - Validate expected
columns and data types. - Check missing, duplicated and invalid
records. - Calculate RUL labels for training. - Scale and transform
sensor features. - Create engineered features and LSTM sequences. -
Record preprocessing configuration for reproducibility.

### Module 2 --- RUL prediction engine

**Purpose:** Estimate the remaining useful life of an engine in
operating cycles.

Planned functions: - Run Random Forest, XGBoost and LSTM models. -
Produce an RUL estimate for an engine record or sequence. - Compare
model performance. - Display actual-versus-predicted values during
evaluation. - Save model artifacts and prediction outputs.

### Module 3 --- Sensor reliability and anomaly monitoring

**Purpose:** Identify sensor inputs that may be unreliable before or
alongside RUL prediction.

Planned checks: - Missing or non-numeric values. - Invalid values
outside defined validation rules. - Sudden spikes or unusual changes. -
Stuck or nearly constant readings over a defined window. - Statistical
outliers and multivariate anomalies. - Isolation Forest anomaly scores.

A sensor anomaly is not automatically an engine fault. The interface
should distinguish questionable sensor data from predicted engine
degradation. The system should flag, reject or cautiously handle
problematic inputs rather than silently replacing every unusual value
with a normal value.

For evaluation, synthetic sensor faults may be injected into copies of
the data (for example, missing segments, spikes or stuck values). The
original dataset must remain unchanged. Detection can be assessed with
precision, recall, F1 and false-positive rate when injected fault labels
are known.

### Module 4 --- Prediction uncertainty and model disagreement

**Purpose:** Communicate when an RUL prediction may deserve additional
review.

Planned functions: - Compare predictions from multiple trained models. -
Measure disagreement or spread between model outputs. - Investigate
suitable prediction-interval or uncertainty methods. - Combine
uncertainty information with sensor reliability indicators. - Flag
predictions that need human review.

**Important:** Model disagreement is only an uncertainty indicator; it
is not automatically a calibrated probability or guaranteed confidence
score. Evaluate whether uncertainty indicators correspond to actual
prediction errors on held-out data. If prediction intervals are used,
assess their coverage and width.

### Module 5 --- Explainable AI

**Purpose:** Help users understand which input features influenced a
model output.

Planned functions: - Use SHAP with supported models. - Display global
feature importance. - Show per-prediction feature contributions where
appropriate. - Explain that feature contribution is not proof of
physical causation.

SHAP is an explanation technique, not a separate prediction model or a
sensor-fault detector.

### Module 6 --- Maintenance capacity optimizer

**Purpose:** Recommend which engines should receive maintenance first
when resources are limited.

Planned inputs: - Predicted RUL. - Sensor reliability indicators. -
Prediction uncertainty. - Configurable risk and cost assumptions. -
Available maintenance slots or resource constraints.

Planned implementation: - Use Google OR-Tools and an appropriate
optimization formulation. - Compare a simple baseline (for example,
lowest predicted RUL first) with the reliability-/risk-aware optimized
schedule. - Display the selected engines, priorities and resource use.

Possible evaluation measures: - Simulated failure-related cost. -
Simulated failures before scheduled maintenance. - Early or unnecessary
maintenance actions. - Resource/slot utilization.

C-MAPSS does not provide actual airline maintenance costs, maintenance
slots or real operational consequences. These must be explicitly stated
as configurable assumptions in a simulation. Do not present simulated
cost savings as measured airline savings.

### Module 7 --- Engine history and audit trail

**Purpose:** Preserve information needed to review engine trends and
prior decisions.

Planned stored information: - Engine identifier and uploaded/processed
record references. - RUL predictions over time. - Model/version
information. - Sensor anomaly and reliability results. - Uncertainty
indicators. - Explanations and maintenance recommendations. - Schedule
decisions and recorded actions, if entered by a user.

### Module 8 --- Web dashboard and reporting

The web application is the user-facing layer for inspecting data and
results. It should make estimates and limitations clear and avoid
implying that the system directly controls an aircraft.

------------------------------------------------------------------------

## 7. Planned user interface

The proposed React web application will contain these pages:

1.  **Fleet Overview**
    -   Number of monitored engines.
    -   Engine health and attention summaries.
    -   Average or distribution of predicted RUL.
    -   Sensor reliability alerts.
    -   Maintenance schedule summary.
2.  **Engine Health Monitoring**
    -   Individual engine details.
    -   Sensor readings and historical trends.
    -   Predicted RUL.
    -   Degradation visualizations.
    -   Sensor reliability status.
3.  **Prediction Analysis**
    -   Random Forest, XGBoost and LSTM comparison.
    -   Predicted versus actual RUL for evaluation records.
    -   Model disagreement and uncertainty indicators.
    -   SHAP explanations.
4.  **Sensor Monitoring**
    -   Missing, abnormal, stuck or suspicious readings.
    -   Sensor-level flags and anomaly scores.
    -   Explanation of how problematic readings were handled.
5.  **Maintenance Planner**
    -   Available maintenance slots and configured constraints.
    -   Recommended engine priority.
    -   Optimized schedule.
    -   Comparison with lowest-RUL-first baseline.
    -   Clear display of assumptions.
6.  **History and Reports**
    -   Previous predictions.
    -   Sensor alerts.
    -   Model versions.
    -   Maintenance recommendations and recorded actions.
    -   Exportable summaries, if implemented.

------------------------------------------------------------------------

## 8. End-to-end system workflow

### Offline model development workflow

`NASA C-MAPSS raw data → Dataset inspection → Preprocessing and RUL labelling → Feature engineering / sequence creation → Model training → Model evaluation and comparison → Saved model and preprocessing artifacts`

This workflow is performed during development and whenever models are
deliberately retrained.

### Application runtime workflow

`User selects or uploads supported engine data → Input validation → Sensor reliability checks → Data preparation → Saved ML model inference → RUL estimates → Uncertainty and model comparison → SHAP explanations → Risk assessment → Maintenance optimizer → Dashboard, reports and history`

The sensor reliability checks and prediction pipeline should share
validated data and status information. Unreliable readings must not be
silently treated as trustworthy model inputs.

The optimizer uses prediction and reliability outputs together with
user-configured resource and cost assumptions. Results are
decision-support recommendations for human review.

------------------------------------------------------------------------

## 9. Technology stack

  -----------------------------------------------------------------------
  Layer                   Planned technology      Responsibility
  ----------------------- ----------------------- -----------------------
  Frontend                React                   Web interface

  UI styling              Bootstrap 5             Responsive layout and
                                                  components

  Charts                  Chart.js                Sensor trends, RUL and
                                                  model visualizations

  Main backend            Node.js + Express       Application APIs and
                                                  business logic

  ML service              Python + FastAPI        Serve trained ML models
                                                  and analytical
                                                  functions

  Data processing         Pandas, NumPy, SciPy    Data loading and
                                                  numerical processing

  Traditional ML          Scikit-learn, XGBoost   RUL prediction and
                                                  anomaly detection

  Deep learning           PyTorch                 LSTM neural network

  Explainability          SHAP                    Feature contribution
                                                  explanations

  Optimization            Google OR-Tools         Maintenance resource
                                                  scheduling

  Database                MongoDB                 Engine records,
                                                  prediction history and
                                                  application data

  Development             VS Code, Python virtual Local development
                          environment             

  Optional cloud training Google Colab            Heavier LSTM
                                                  experiments if local
                                                  resources are
                                                  insufficient
  -----------------------------------------------------------------------

### Why use both Node.js and FastAPI?

-   **Node.js/Express** handles the main web application APIs, users,
    application logic and database interactions.
-   **Python/FastAPI** exposes the Python-based prediction and analysis
    functions to the application.
-   The frontend communicates with the main backend. The backend calls
    the ML service when an inference or analysis operation is required.
-   MongoDB stores application data and prediction history.

This separation keeps the Python ML code independent from the JavaScript
application layer.

------------------------------------------------------------------------

## 10. Hardware and development constraints

The development machine details previously supplied are: - CPU: Intel
Core i5-1235U. - RAM: 8 GB. - GPU: Intel UHD Graphics (no NVIDIA CUDA
GPU). - Storage: approximately 477 GB usable SSD capacity.

Expected development approach: - Run data inspection, preprocessing,
Random Forest, XGBoost and Isolation Forest locally with manageable data
sizes. - Begin LSTM training locally using modest sequence sizes and
batch sizes. - Use Google Colab only if LSTM training or memory use
becomes impractical. - Train models in Colab if needed, then export
compatible model artifacts and load them in the local FastAPI service. -
Model inference does not require an active Colab session if the saved
artifacts and dependencies are available locally. - Avoid running every
service and a large training job simultaneously on an 8 GB machine.

------------------------------------------------------------------------

## 11. Development roadmap

The work should be completed incrementally, validating each stage before
starting the next.

  -----------------------------------------------------------------------
  Stage   Work                              Expected outcome            Status
  ------- --------------------------------- --------------------------- -----------
  1       Project setup and                 Working Python              Done
          dataset inspection                environment and dataset
                                        analysis report

  2       Data preprocessing and            Reproducible prepared       Done
          RUL labelling                     dataset

  3       Random Forest baseline            First working RUL model     Not started
                                        and evaluation

  4       XGBoost model                     Second model and            Not started
                                        comparison

  5       LSTM with PyTorch                 Sequential                  Not started
                                        neural-network RUL
                          model

  6       Sensor reliability and            Sensor quality checks       Not started
          anomaly detection                 and anomaly results

  7       Uncertainty and SHAP              Prediction reliability      Not started
          indicators and
          explanations

  8       Maintenance                       Resource-constrained        Not started
          optimization                      schedule and baseline
          comparison

  9       FastAPI, Express and              Integrated backend and      Not started
          MongoDB                           ML service

  10      React dashboard                   User-facing AeroGuard       Not started
          application

  11      Integration, testing              Demonstrable end-to-end     Not started
          and documentation                 prototype
  -----------------------------------------------------------------------

### Stage 1 --- Initial setup and dataset inspection

The first implementation task is to: 1. Inspect the existing project
folder and downloaded dataset. 2. Check the installed Python version. 3.
Create a local virtual environment named `venv`. 4. Create
`requirements.txt` with the initial dependencies. 5. Install
dependencies inside the virtual environment. 6. Create the planned
project directories. 7. Inspect all dataset files and subsets actually
present. 8. Generate a reusable dataset inspection script. 9. Produce
`reports/dataset_analysis.md` and relevant figures. 10. Verify the
environment and analysis outputs.

Initial Python dependencies planned: - pandas - numpy - matplotlib -
seaborn - scikit-learn - xgboost - joblib - jupyter - scipy

PyTorch, SHAP, FastAPI and OR-Tools can be installed when their
development stages begin.

------------------------------------------------------------------------

## 12. Current project status --- confirmed versus planned

This section is important for any person or AI assistant continuing the
project. Do not confuse proposed work with completed implementation.

### Confirmed decisions and information

-   The project has been selected and named **AeroGuard -- AI-Powered
    Predictive Maintenance and Engine Health Intelligence Platform**.
-   NASA C-MAPSS has been selected as the primary dataset.
-   The dataset has been downloaded and inspected; all four subsets
    (FD001, FD002, FD003, FD004) are present.
-   The starting subset is **FD001** (100 training / 100 test engines, 1
    operating condition, 1 fault mode — HPC degradation).
-   The planned RUL models are Random Forest, XGBoost and LSTM.
-   Isolation Forest is planned for anomaly detection.
-   SHAP is planned for model explanations.
-   Prediction uncertainty/model disagreement and maintenance capacity
    optimization are planned additional features.
-   The proposed interface is a React and Bootstrap web dashboard.
-   The proposed application architecture includes Node.js/Express,
    Python/FastAPI and MongoDB.
-   The user wants to understand the project and its implementation, not
    merely copy code.

### Confirmed as completed (Stage 1 & 2)

-   Project folder and directory structure created (see Section 11 roadmap).
-   Dataset files placed in `dataset/raw/` and preserved in `CMAPSSData/`.
-   Python 3.11.9 virtual environment created at `venv/` and activated.
-   `requirements.txt` created with pandas 3.1.2, numpy 2.4.6, matplotlib
    3.11.2, seaborn 0.13.2, scikit-learn 1.9.1, xgboost 3.2.0, joblib
    1.6.0, jupyter 1.1.1, scipy 1.17.1, pytest 9.2.0, pyarrow 26.0.1 —
    all installed in venv.
-   Dataset inspection and statistical analysis completed
    (`reports/dataset_analysis.md` with 6 figures, `ml/preprocessing/inspect_dataset.py`).
-   **Stage 2 preprocessing pipeline for FD001 completed and verified:**
    -   RUL labels: uncapped RUL = max_cycle - cycle; capped at 125.
    -   Engine-level 80/20 train/val split (seed=42): 80 train / 20 val engines.
    -   Feature selection on training split only (threshold std ≤ 1e-6):
        24 → 17 features; dropped `setting_3`, `sensor_1`, `sensor_5`,
        `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`.
    -   MinMaxScaler fit on training split only, applied to val/test; saved
        as `scaler.joblib`.
    -   Sequences (window=30): train 14,125, val 3,606, test 100 (0 padded);
        shape (N, 30, 17).
    -   Tabular data with 5-cycle rolling means: train 16,445, val 4,186,
        test 100 rows; 39 columns each.
    -   All outputs saved to `dataset/processed/FD001/` (16 files).
    -   Reproducibility verified: two identical pipeline runs produce
        bitwise-identical SHA256 hashes for all 12 output files.
    -   17 pytest tests pass (RUL correctness, split integrity, scaling,
        sequence shapes, tabular NaN check, feature selection, file existence).
    -   Preprocessing report generated: `reports/preprocessing_report.md`
        with 4 figures in `reports/figures/`.
-   Git repository initialized with `.gitignore` excluding venv, raw data,
    processed data, model artifacts; two commits (Stage 1, Stage 2).

### Not yet confirmed as completed

-   No model has been trained or evaluated (Stage 3+).
-   The backend (Node.js/Express), frontend (React), and database (MongoDB)
    have not been implemented.
-   FD002/FD004 not yet processed (require condition-wise normalization).
-   FD003 compatible with current pipeline but not yet run.
-   Sensor anomaly detection, uncertainty quantification, SHAP explanations,
    maintenance optimizer not yet implemented.

Update this status only after checking the actual project files and
execution results.

------------------------------------------------------------------------

## 13. Project principles and implementation rules

1.  **Do not fabricate results.** All dataset statistics and model
    scores must come from actual analysis and experiments.
2.  **Preserve raw data.** Never overwrite the original NASA files.
3.  **Prevent data leakage.** Fit preprocessing only on training data
    and use appropriate engine-level splits.
4.  **Build incrementally.** Validate each stage before moving to the
    next.
5.  **Compare models fairly.** Use consistent data splits and evaluation
    metrics.
6.  **Keep experiments reproducible.** Record random seeds,
    preprocessing settings, model configurations and dataset subsets.
7.  **Explain limitations.** C-MAPSS is simulated data; do not claim
    direct validation on operational aircraft.
8.  **Distinguish anomaly from failure.** An unusual sensor reading does
    not necessarily mean the engine is failing.
9.  **Avoid false confidence.** Model disagreement is not automatically
    a calibrated probability.
10. **Document assumptions.** Maintenance costs, resource limits and
    simulated outcomes must be clearly identified as assumptions.
11. **Use Git/version control.** Keep source code and configuration
    under version control; do not commit virtual environments, large raw
    datasets or secrets.
12. **Keep the user involved.** Explain what each file, command, model
    and result does before proceeding to the next major stage.

------------------------------------------------------------------------

## 14. Guidance for another developer or AI assistant

When continuing AeroGuard:

-   First inspect the existing repository and this document.
-   Check the current project status and actual files rather than
    assuming every planned stage is complete.
-   Ask for or inspect the dataset structure if it is not available.
-   Continue from the earliest incomplete stage.
-   Do not start by generating the entire application or training every
    model at once.
-   Explain technical concepts in clear, beginner-friendly language
    while keeping the implementation technically sound.
-   Provide code in small, testable steps with exact file paths and
    terminal commands.
-   Explain expected outputs and how to verify them.
-   Diagnose errors using the actual traceback and environment.
-   Do not replace the selected dataset, models or architecture without
    explaining the reason and discussing the change.
-   Do not claim the system is aviation-certified or suitable for
    real-world flight-safety decisions.

**Immediate next action:** Begin Stage 3 — train Random Forest baseline
on the FD001 tabular data (`dataset/processed/FD001/tabular_train.parquet`
and `tabular_val.parquet` with `rul_capped` target). Evaluate using RMSE
and NASA asymmetric score on the validation set. Save model artifact to
`ml/saved_models/`. Do not proceed to XGBoost or LSTM until baseline is
established and evaluated.

------------------------------------------------------------------------

## 15. Short project summary

AeroGuard is a research-oriented AI-powered web platform for turbofan
engine predictive maintenance. It uses NASA C-MAPSS simulated engine
sensor data to train and compare Random Forest, XGBoost and LSTM models
for Remaining Useful Life estimation. It adds sensor anomaly and
reliability checks, prediction uncertainty analysis, SHAP explanations
and maintenance resource optimization. A React dashboard communicates
with a Node.js/Express application backend and a Python/FastAPI ML
service, with MongoDB for application records and prediction history.

**Core value:** AeroGuard aims to move beyond displaying an RUL estimate
by combining engine-health prediction, input reliability, prediction
transparency and resource-aware maintenance planning in one
decision-support workflow.

-----------------------------------------------------------------------

## 16. Progress log

### 2026-12-04 — Stage 2 Complete: Data Preprocessing & RUL Labelling for FD001

**What was done:**
- Built complete preprocessing pipeline (`ml/preprocessing/`) with modular
  components: config, data_loader, labels, splits, features, scaling,
  sequences, tabular, pipeline, report, and tests.
- Ran pipeline for FD001 subset via CLI: `python -m ml.preprocessing.pipeline
  --subset FD001 --verify`.
- Generated all outputs to `dataset/processed/FD001/` (16 files).

**Files created/changed:**
- New modules: `config.py`, `data_loader.py`, `labels.py`, `splits.py`,
  `features.py`, `scaling.py`, `sequences.py`, `tabular.py`, `pipeline.py`,
  `report.py`.
- Tests: `ml/tests/test_preprocessing.py` (17 tests, all passing).
- Outputs: sequences (train/val/test .npz), tabular (train/val/test .parquet),
  scaler (.joblib), metadata (.json), engine splits (.json).
- Reports: `reports/preprocessing_report.md` with 4 figures in
  `reports/figures/` (RUL capped vs uncapped, sensor before/after scaling,
  engine split distribution, feature std comparison).
- Git: committed Stage 1 and Stage 2 with .gitignore excluding venv, raw
  data, processed data.

**Decisions made (with reasons):**
- **RUL cap = 125 cycles**: Standard C-MAPSS practice; early-life RUL
  values are large and non-informative for degradation modeling. Cap
  focuses learning on the degradation phase.
- **Window size = 30 cycles**: Captures ~15% of average engine life
  (206 cycles for FD001); balances temporal context with sequence length
  for LSTM training on 8 GB RAM.
- **Engine-level 80/20 split (seed=42)**: Prevents data leakage by keeping
  all cycles of an engine together. Stratified by engine life via
  permutation.
- **Feature selection threshold std ≤ 1e-6 on training split only**:
  Removes 7 uninformative features (6 sensors + 1 setting) without data
  leakage. Stage 1 identified 6 constant sensors; pipeline also correctly
  drops `setting_3` (constant = 100 for FD001).
- **MinMaxScaler [0,1] fit on training split only**: Standardizes feature
  scales for distance-based models; scaler saved for inference.
- **Rolling mean window = 5 cycles (min_periods=1)**: Adds short-term
  trend features for tabular models without lookahead leakage.

**Real results/metrics:**
- Train/val/test split: 80 / 20 / 100 engines.
- Sequences: train 14,125, val 3,606, test 100 (0 padded); shape
  (N, 30, 17).
- Tabular: train 16,445, val 4,186, test 100 rows; 39 columns each.
- Features: 24 → 17 kept; dropped `setting_3`, `sensor_1`, `sensor_5`,
  `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`.
- Reproducibility: 2 pipeline runs → identical SHA256 hashes for all 12
  output files.
- Tests: 17/17 pytest tests pass (RUL correctness, split integrity,
  scaling, sequences, tabular, feature selection, file existence).

**Problems encountered & resolved:**
- `test_scaled` DataFrame already contained `rul_true`/`rul_capped` from
  label step, causing merge conflict in `create_tabular_test`. Fixed by
  dropping existing RUL columns before merging authoritative values from
  RUL file.
- PowerShell `&&` separator not supported; used semicolon or separate
  commands.
- Unicode encoding issue in report generation (`≈` character); replaced
  with `~`.
- Tabular test merge failed due to index vs column mismatch; fixed by
  using `reset_index()` on RUL DataFrame.

**Known limitations:**
- **FD002/FD004 deferred**: 6 operating conditions require
  condition-wise normalization (separate scalers per condition) or
  condition encoding — not implemented in this stage.
- **FD003 compatible** with current pipeline (single condition) but not
  yet run; smoke test recommended before Stage 3.
- No model training yet (Stage 3+).
- Backend, frontend, database not implemented.

**Design decisions changed from original plan:**
- Original plan mentioned "piecewise linear or capped RUL"; implemented
  simple capped RUL (min(rul, 125)) for clarity and reproducibility.
- Added explicit `near_constant_std_threshold` config parameter (1e-6)
  instead of hardcoding feature drop list.
- Added rolling mean features (window=5) for tabular models — not in
  original spec but standard practice for time-series tabular ML.
