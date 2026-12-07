# AeroGuard

## AI-Powered Predictive Maintenance and Engine Health Intelligence Platform

> **Project status:** Stage 4 complete — XGBoost model (40-config random search) with RF comparison\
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

  Optional cloud training Kaggle Notebooks        PRIMARY cloud GPU for
                                                  LSTM training, tuning
                                                  sweeps, multi-seed runs
  Optional cloud training Google Colab            BACKUP cloud GPU if
                                                  Kaggle unavailable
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

### Compute environment roles

- **Laptop (Intel i5-1235U, 8 GB RAM, Intel UHD, no NVIDIA GPU):**
  Dataset inspection, preprocessing, Linear Regression, Random Forest,
  XGBoost, lightweight experiments, FastAPI inference, backend and
  frontend development.

- **Kaggle Notebooks (PRIMARY cloud GPU):**
  LSTM training, multi-seed runs, hyperparameter tuning sweeps, larger
  subsets (FD002/FD003/FD004) when beneficial.

- **Google Colab (BACKUP cloud GPU):**
  Fallback if Kaggle is unavailable or quota exhausted.

### Expected development workflow

1.  Prepare and preprocess C-MAPSS locally (Stages 1–2). Save processed
    data, splits, scaler, and feature list.
2.  Upload prepared data and training code to Kaggle as a private Kaggle
    Dataset. Include a SHA256 manifest; verify it in the notebook before
    training.
3.  In the Kaggle notebook: verify actual GPU availability before
    training (`nvidia-smi`, device name, a tiny `torch.cuda` operation).
    Never assume a specific GPU model. Log GPU name, driver, and PyTorch
    version. Fall back to CPU with a clear message if no GPU.
4.  Train and evaluate the LSTM with the **same splits, scaler, features,
    metrics module, and results-registry format** as the other models.
    Early stopping on validation only; test set evaluated once at the end.
5.  Export: model weights (`state_dict`), metadata JSON (architecture,
    hyperparameters, seed, feature list, window size, torch version, GPU
    name, training time, date), training history, val/test predictions.
6.  Download artifacts into `ml/saved_models/`. Re-run the test evaluation
    locally on CPU; confirm it matches Kaggle numbers within tolerance.
7.  FastAPI loads the model from `ml/saved_models/` on CPU. The
    application **never** depends on an active Kaggle or Colab session.
    No `kaggle`/`colab` imports, tokens, or network calls in the backend
    or inference service.

------------------------------------------------------------------------

## 11. Development roadmap

The work should be completed incrementally, validating each stage before
starting the next.

  -----------------------------------------------------------------------
  Stage   Work                              Expected outcome            Status          Where it runs
  ------- --------------------------------- --------------------------- -----------       -------------
  1       Project setup and                 Working Python              Done              Local CPU
          dataset inspection                environment and dataset
                                        analysis report

  2       Data preprocessing and            Reproducible prepared       Done              Local CPU
          RUL labelling                     dataset

  3       Random Forest baseline            First working RUL model     Done              Local CPU
                                        and evaluation

  4       XGBoost model                     Second model and            Done              Local CPU
                                        comparison

  5       LSTM with PyTorch                 Sequential                  Not started       Kaggle GPU
                                        neural-network RUL
                          model                               (Colab backup)

  6       Sensor reliability and            Sensor quality checks       Not started       Local CPU
          anomaly detection                 and anomaly results

  7       Uncertainty and SHAP              Prediction reliability      Not started       Local CPU
          indicators and
          explanations

  8       Maintenance                       Resource-constrained        Not started       Local CPU
          optimization                      schedule and baseline
          comparison

  9       FastAPI, Express and              Integrated backend and      Not started       Local CPU
          MongoDB                           ML service

  10      React dashboard                   User-facing AeroGuard       Not started       Local CPU
          application

  11      Integration, testing              Demonstrable end-to-end     Not started       Local CPU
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

### Planned: ml/cloud/ layout (NOT YET CREATED)

The following layout is planned for cloud training support. It does not
exist yet.

```
ml/cloud/
├── train_lstm.py              # Device-agnostic LSTM training script
│                               # Runs on CPU (debug) or CUDA (Kaggle/Colab)
├── kaggle_train.ipynb         # Thin Kaggle notebook
│                               # - Mounts private dataset
│                               # - Verifies GPU (nvidia-smi, torch.cuda)
│                               # - Calls train_lstm.py with config
│                               # - Exports weights, metadata, history
├── colab_train.ipynb          # Thin Colab backup notebook (same structure)
└── README.md                  # Short cloud README:
                               #   - How to run on Kaggle/Colab
                               #   - Expected inputs (data, splits, scaler)
                               #   - Expected outputs (weights, metadata)
                               #   - How to verify GPU before training
```

**Status:** PLANNED — not yet created. Will be added when Stage 5 begins.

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
13. **Preprocessing is local and final.** Preprocessing (Stages 1–2) is
    done locally once. Kaggle/Colab never re-preprocess or re-split.
    Same engine split, scaler, and feature list for every model.
14. **Models are weights + config, not pickles.** Models are saved as
    weights plus an architecture config (JSON), not as pickled whole
    models. Record library versions (PyTorch, torchvision, etc.) in the
    metadata.
15. **Cloud credentials never committed.** Kaggle API tokens
    (`kaggle.json`) and any credentials are in `.gitignore`. Never
    hardcode tokens in notebooks or code.
16. **GPU results may differ from CPU.** Record seeds and note any
    numerical differences when comparing cloud GPU runs to local CPU
    validation.

------------------------------------------------------------------------

## 13.5 Git workflow (see docs/git_workflow.md)

The project uses a frozen-snapshot + integration-branch model:

- **main** = frozen snapshot (initial commit at end of Stage 3). Never pushed again.
  A local pre-push hook blocks pushes to `main` unless `ALLOW_MAIN_PUSH=1`.
- **Version1** = integration branch. All successful, tested work merges here via PR.
- Working branches (e.g., `stage-4-xgboost`, `ui-3-evidence`) are created from `Version1`.

**Merge rules:**
- PR to `Version1` only after **Success Checklist** passes (tests, build, no secrets, no large files, docs updated, clean tree).
- Merge with `--no-ff`. Failed work is not merged.
- `main` is never touched again after the initial snapshot.

See `docs/git_workflow.md` for the full workflow, the Success Checklist, the local pre-push hook, and tagging policy.

------------------------------------------------------------------------

## 13.6 Publishing — static frontend on GitHub Pages (see docs/publishing.md)

The frontend is deployable as a static site (no backend) at
`https://midhulsasikumar-an.github.io/AeroGuard/`:

- Build: `npm run build:pages` in `frontend/` (Vite `base=/AeroGuard/`,
  no sourcemaps, self-hosted fonts, `build-info.json` with git hash +
  build date + data export date).
- Routing: `HashRouter` — routes are `/#/<path>`, no server 404 handling
  needed.
- Deploy: `.github/workflows/deploy-pages.yml` on push to `Version1`
  touching `frontend/**` (or manual workflow_dispatch). GitHub Actions
  official actions; Pages source must be set to "GitHub Actions" once in
  repo settings.
- Status strip shows "Static demo - build <hash> - data exported <date>"
  — real values only, never claimed live before verification.

See `docs/publishing.md` for the full runbook (settings, redeploy,
rollback, offline demo fallback, static-site limitations).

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

**Immediate next action:** Begin Stage 5 — train an LSTM with PyTorch on
the saved Stage 2 sequences (`dataset/processed/FD001/sequences_*.npz`)
using the Kaggle GPU workflow described in Section 10. Reuse the identical
splits, scaler, feature list, metrics module and results-registry format.
Verify GPU availability in the notebook before training; evaluate the test
set once at the end; export weights + metadata into `ml/saved_models/` and
re-validate locally on CPU. Do not proceed to Stage 6 until the LSTM is
evaluated and compared against RF and XGBoost.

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

-----------------------------------------------------------------------

### 2026-12-04 — Stage 3 Complete: Random Forest Baseline for FD001

**What was done:**
- Built complete training & evaluation framework (`ml/training/`,
  `ml/evaluation/`) with modular components: metrics, data loader,
  baselines, RF training, test evaluation, figures.
- Ran full pipeline: baselines (Mean, Linear) → RF hyperparameter search
  (108 configs) → best model selection (val RMSE) → final training →
  ablation (+cycle) → test set evaluation (100 engines, last-cycle) →
  figures → report.
- All evaluation uses identical Stage 2 splits/features; test set touched
  only once at the end.

**Files created/changed:**
- `ml/evaluation/metrics.py` (RMSE, MAE, NASA score + 9 tests)
- `ml/training/data.py` (loads X/y/unit/cycle from parquet; 34 features;
  val last-cycle helper; no leakage assertions)
- `ml/training/train_baselines.py` (Mean + LinearRegression baselines)
- `ml/training/train_random_forest.py` (108-config grid search on val;
  best: n_estimators=200, max_depth=10, min_samples_leaf=2,
  max_features=sqrt; ablation +cycle; saves model/meta/importances/
  predictions/registry)
- `ml/training/evaluate_test.py` (test set eval vs TRUE RUL & CAPPED RUL;
  baselines; leakage check)
- `ml/evaluation/figures.py` (5 figures: scatter, error histograms,
  feature importances, per-engine error by RUL, val metrics comparison)
- `ml/tests/test_metrics.py`, `test_training_data.py` (9 + 5 tests)
- Reports: `reports/rf_baseline_report.md`, 5 new figures in
  `reports/figures/`
- Model: `ml/saved_models/rf_fd001.joblib` + meta.json
- Registry: `reports/results/model_results.json`

**Decisions made (with reasons):**
- **Validation metric for selection: val RMSE (all rows)** — standard
  regression metric; val last-cycle RMSE used only for reporting.
- **Hyperparameter grid: 108 configs (3×4×3×3)** — modest for 8 GB RAM;
  n_jobs=4; covers n_estimators, max_depth, min_samples_leaf,
  max_features.
- **Ablation: +cycle feature** — improves val RMSE by 8.8% (18.91→17.25)
  but cycle is an identifier not a sensor; kept 34-feature model as
  main for consistency with Stage 2.
- **Test set evaluated only once** — after final config chosen on val;
  baselines evaluated on test for comparison.

**Real results/metrics:**

| Split | Metric | RF | Linear | Mean |
|-------|--------|-----|--------|------|
| Val (all) | RMSE | **18.91** | 21.06 | 41.63 |
| Val (all) | MAE | **13.70** | 16.83 | 37.01 |
| Val (all) | NASA | **56,001** | 40,444 | 1,255,392 |
| Val (last) | RMSE | **2.27** | 18.64 | 86.69 |
| Test (true) | RMSE | **18.29** | 21.84 | 43.03 |
| Test (capped) | RMSE | **17.30** | 20.91 | 41.90 |

- Ablation (+cycle): Val RMSE 17.25 (8.8% better), NASA 29,507 (47% better)
- Leakage check: Val RMSE=18.91, Test RMSE=18.29 (ratio=0.97) — OK
- 31/31 pytest tests pass

**Problems encountered & resolved:**
- `evaluate_test.py` import order issue (Union not defined) — fixed imports
- PowerShell `&&` separator not supported — used separate commands
- `evaluate_test.py` needed test_df columns loaded explicitly — fixed

**Known limitations:**
- Single split (seed=42); different splits could yield different results.
- FD001 only (single condition, single fault mode); FD002/003/004 not yet evaluated.
- Capped target (max 125) compresses early-life RUL values.
- No uncertainty quantification (point predictions only).
- Simulated data; real engine data may differ.

**Design decisions changed from original plan:**
- Added explicit ablation study for +cycle feature.
- Added per-engine error analysis sorted by true RUL.
- Extended model registry to include test evaluation and ablation results.

-----------------------------------------------------------------------

### Kaggle Prerequisites Checklist (NOT YET CONFIRMED)

- [ ] Kaggle account created
- [ ] Phone verified (required for GPU access)
- [ ] Weekly GPU quota read from Settings → GPU
- [ ] Session time limit read from notebook interface (not assumed)
- [ ] Optional: Kaggle API token (`kaggle.json`) generated and stored
      outside the repo (e.g., `~/.kaggle/kaggle.json`), never committed
- [ ] Private dataset upload tested (small test file)
- [ ] GPU availability verified in a test notebook (`nvidia-smi`,
      `torch.cuda.is_available()`)

*Each item marked as NOT YET CONFIRMED until explicitly verified.*

-----------------------------------------------------------------------

### 2026-12-06 — Plan Change: Compute Environment & Cloud Training Workflow

**What changed (documentation only):**
- Kaggle Notebooks designated as PRIMARY cloud GPU environment.
- Google Colab demoted to BACKUP only.
- Laptop (Intel i5-1235U, 8 GB, Intel UHD, no NVIDIA) confirmed for:
  preprocessing, RF, XGBoost, lightweight experiments, FastAPI,
  backend/frontend.
- Kaggle GPU designated for: LSTM training, multi-seed runs, tuning
  sweeps, larger subsets.
- Added Section 10 "Compute environment roles" and workflow (7 steps).
- Added "Where it runs" column to roadmap table (Stage 5 = Kaggle GPU).
- Added 4 new project rules (13–16): local preprocessing finality,
  weights+config model saving, cloud credentials in .gitignore,
  GPU/CPU result differences.
- Added planned `ml/cloud/` layout (train_lstm.py, Kaggle/Colab
  notebooks, README) — marked PLANNED.
- Added Kaggle prerequisites checklist (all items NOT YET CONFIRMED).
- Roadmap Stage 5 description updated to reference cloud workflow.

**No code changed. No results changed. No model trained.**
This is a documentation-only plan change.

**Files edited:** `aeroguard.md`, `README.md`

-----------------------------------------------------------------------

### 2026-12-06 — Initial Snapshot & Branch Workflow Setup

**What was done:**
- Pushed the current project state (end of Stage 3) to `main` as a
  frozen snapshot.
- Created annotated tag `snapshot-2026-12-06` on `main`.
- Created `Version1` branch from `main` (same commit) as the
  integration branch.
- Added local pre-push hook (`.git/hooks/pre-push`) that blocks
  pushes to `main` unless `ALLOW_MAIN_PUSH=1`.
- Added `docs/git_workflow.md` documenting the frozen-snapshot +
  integration-branch workflow, Success Checklist, merge rules,
  local pre-push hook, and tagging policy.
- Added Git workflow subsection (13.5) to aeroguard.md pointing to
  `docs/git_workflow.md`.

**Remote & commit info:**
- Remote: `https://github.com/midhulsasikumar-an/AeroGuard.git`
- Snapshot commit (main): `d61da74` (Stage 3 complete)
- Tag: `snapshot-2026-12-06`
- Snapshot covers: Stage 1 (setup + dataset inspection), Stage 2
  (preprocessing + RUL labelling for FD001), Stage 3 (RF baseline
  with evaluation framework)
- `main` is now frozen (local hook blocks pushes).
- `Version1` is the integration branch; all future work targets it.

**Files added:** `docs/git_workflow.md`, `.git/hooks/pre-push` (local
only, not tracked)

**No code changed. No results changed. No model trained.**
This is a process/policy change.

-----------------------------------------------------------------------

### 2026-12-06 — UI-3: Stat Blocks, Evidence Drawer, Validation & Limits, Engine Life Replay

**What was done:**
- Extended `ml/export/export_ui_data.py` with provenance fields on every JSON
  export (source_file, sha256, evaluation_set, engine_count, row_count,
  model_name, model_meta_path, engine_ids). Added `engine_sensors_val.json`
  (validation engine sensor readings from raw training file using saved split
  ids). Total JSON: 5.73 MB (< 15 MB limit).
- Stat blocks with denominators on Overview and Prediction Analysis: every
  headline figure shows value (IBM Plex Mono) + one caption line stating metric,
  evaluation set, engine/row counts, true vs capped target. No figure without a
  caption.
- Evidence Drawer component: side drawer (not modal) opened by clicking any
  figure or table row. Shows source file path, SHA-256, evaluation set,
  engine/row counts, model name and meta path, engine ids. All provenance from
  JSON, nothing hard-coded.
- New Validation & Limits page (§12) with nav entry. Sections: what was
  evaluated (splits and sizes); what the numbers do not show (single split
  seed 42, one subset, simulated data, capped target, 100 test engines, no
  uncertainty yet, NASA score sums not comparable); dated Corrections and
  caveats starting with val last-cycle RMSE 2.27 not comparable to test
  (all targets are 0).
- Engine Life Replay on Engine Health for validation engines: keyboard-accessible
  cycle slider revealing sensor traces and predicted vs true capped RUL up to
  chosen cycle, with readout "cycle N of M · predicted X · true Y · error Z".
  Test engines show note that only final-cycle prediction exists.

**Files created:**
- `frontend/src/components/EvidenceDrawer.jsx`, `EvidenceDrawer.css`
- `frontend/src/pages/ValidationLimits.jsx`, `ValidationLimits.css`
- `frontend/public/data/engine_sensors_val.json`

**Files modified:**
- `ml/export/export_ui_data.py` — provenance fields + val sensors export
- `frontend/src/data/dataClient.js` — added getEngineSensorsVal()
- `frontend/src/pages/Overview.jsx` + `Overview.css` — stat blocks + captions
- `frontend/src/pages/PredictionAnalysis.jsx` + `PredictionAnalysis.css` — stat blocks + captions
- `frontend/src/pages/EngineHealth.jsx` + `EngineHealth.css` — engine life replay
- `frontend/src/components/Layout.jsx` — added Validation & Limits nav entry
- `frontend/src/App.jsx` — added /validation route

**Real results/metrics:**
- 31/31 pytest tests pass (unchanged from Stage 3)
- `npm run build` passes (47 modules, 501 kB JS gzipped to 160 kB)
- All 8 routes clean at 1440px and 390px (16/16 route/width combinations,
  zero console errors or warnings via Playwright)

**No model trained. XGBoost (Stage 4) and LSTM (Stage 5) remain Not started.**

-----------------------------------------------------------------------

### 2026-12-07 — Stage 4 Complete: XGBoost Model for FD001 (Random Search + RF Comparison)

**What was done:**
- Rewrote `ml/training/train_xgboost.py` from an exhaustive grid to a
  **40-config random search** (seed 42) after the exhaustive grid exceeded the
  time budget. learning_rate fixed at 0.05; number of trees chosen automatically
  by **early stopping (30 rounds) on validation**; tree_method=hist, n_jobs=3.
- Incremental CSV append with resume: each config's row is appended to
  `reports/results/xgb_tuning.csv` immediately; already-present configs are
  skipped on re-run. Built-in budget guard stops the search if projected total
  exceeds 25 minutes after 5 configs.
- **Full-grid correction (2026-12-07):** the exhaustive grid was
  3×4×4×2×2×3×3 = **1,728 configs** (not 6,912) and it **COMPLETED** (earlier
  statements of 432 done / 14–15 h remaining were wrong). Results kept as
  `reports/results/xgb_tuning_full_grid.csv`. A full grid was run first and
  completed; **the final model was NOT selected from it** — it comes from the
  40-config random search with early stopping, whose ranges were chosen after
  seeing part of the grid results (disclosed in `reports/xgb_report.md` and
  `model_results.json`).
- Final model trained on train only with the chosen tree count; 5-seed stability
  run; +cycle ablation (labelled ablation); test evaluation (100 engines,
  last-cycle) vs TRUE and CAPPED RUL; **paired bootstrap (1,000 resamples,
  seed 42, 95% percentile interval) for RF vs XGBoost** test-RMSE difference;
  figures extended to include XGBoost; `reports/xgb_report.md` written with
  honest search-budget reporting.
- Test set contacted exactly once by XGBoost, after search/selection completed.

**Files created/changed:**
- `ml/training/train_xgboost.py` — rewritten: random search, early stopping,
  resume-safe CSV, stability run, ablation, artifacts, registry
- `ml/training/evaluate_test.py` — added XGBoost eval + paired bootstrap
- `ml/evaluation/figures.py` — XGBoost added to scatter, histograms,
  per-engine error, val comparison
- `reports/xgb_report.md` — new report (search budget, honesty notes, bootstrap)
- `reports/results/xgb_tuning.csv` (40 rows), `xgb_tuning_full_grid.csv`
  (1,728 rows, full grid completed first, NOT used for selection),
  `xgb_predictions_test.csv`, `xgb_stability.csv`,
  `model_results.json` (xgb entry + test_evaluation + bootstrap)
- `ml/saved_models/xgb_fd001.json` (0.39 MB) + `xgb_fd001_meta.json`
- `reports/figures/*.png` — 4 of 5 figures regenerated with XGBoost panels
- `aeroguard.md` — status, roadmap, this entry

**Chosen hyperparameters:**
max_depth=6, min_child_weight=3, subsample=0.8, colsample_bytree=0.6,
reg_lambda=5.0, learning_rate=0.05 (fixed), **n_estimators=67 (early stopping
on val)**.

**Real results/metrics:**

| Split | Metric | XGBoost | RF | Linear | Mean |
|-------|--------|---------|-----|--------|------|
| Val (all) | RMSE | **19.0489** | 18.9145 | 21.06 | 41.63 |
| Val (all) | MAE | 14.1305 | 13.70 | 16.83 | 37.01 |
| Val (last) | RMSE | 5.9274 | 2.27 | 18.64 | 86.69 |
| Test (true) | RMSE | **18.3433** | **18.2911** | 21.84 | 43.03 |
| Test (capped) | RMSE | **17.3488** | **17.2952** | 20.91 | 41.90 |

- Stability (5 seeds: 42,1,2,3,4): val RMSE = 19.0901 ± 0.0428; val last-cycle
  RMSE = 5.9895 ± 0.0576.
- Ablation (+cycle, NOT the main model): val RMSE 17.4892 (vs 19.0489).
- **Paired bootstrap RF − XGB (test, true RUL): −0.0522, 95% CI
  [−0.4865, +0.4349] → interval includes 0 → no clear difference.**
- Val last-cycle targets are all 0 (capped target reaches 0) — noted in report.
- Leakage check: Val RMSE 19.05 vs Test 18.34 (ratio 0.96) — OK.
- Model file 0.39 MB (< 50 MB limit). 31/31 pytest tests pass.

**Honest search-budget note (also in report and registry):** XGBoost used a
40-config random search with early stopping on val; RF used a 108-config
exhaustive grid. Budgets are NOT comparable. Val was used for both early
stopping and selection, so val metrics may be slightly optimistic; the test
set was untouched until final evaluation.

**Problems encountered & resolved:**
- Original exhaustive-grid run (1,728 configs) ran far beyond the intended
  time budget (~15 h projected for the full plan); stopped per user decision
  and replaced with the bounded random search.
- `xgb_tuning.csv` did not exist when the stop decision was made (old script
  wrote only at the end); the old background process later finished and wrote
  it — kept as `xgb_tuning_full_grid.csv`, never used for selection.
- `select_best_config` TypeError (numpy.float64 not iterable) from a bad dict
  comprehension — fixed with explicit casts.
- Model file size reduced from 19 MB (RF joblib) context; XGBoost JSON is 0.39 MB.

**Known limitations:**
- Single split (seed 42); val used for early stopping + selection (slightly
  optimistic val numbers); search budgets differ from RF (documented, not equal).
- FD001 only; other subsets pending. Capped target compresses early-life RUL.
- XGBoost val last-cycle RMSE (5.93) is worse than RF (2.27) — different
  configs/shrinkage; not directly comparable to test-set behaviour.

**Design decisions changed from original plan:**
- Exhaustive grid replaced by 40-config random search with early stopping
  (time budget); learning_rate fixed at 0.05 instead of searched.
- n_estimators no longer a searched value — chosen per-config by early
  stopping (max 1000, patience 30).
- Added 5-seed stability run and paired bootstrap RF-vs-XGB comparison.

-----------------------------------------------------------------------

**Stage 4 done. Next: Stage 5 — LSTM with PyTorch on Kaggle GPU (see Section 10
cloud workflow and the Kaggle prerequisites checklist, all NOT YET CONFIRMED).**

-----------------------------------------------------------------------

### 2026-12-08 — Static GitHub Pages Deployment for Frontend (publish-pages)

**What was done (deployability only — no new features, no data/model/ml changes):**

- Made the existing frontend deployable as a static site on GitHub Pages at
  `https://midhulsasikumar-an.github.io/AeroGuard/`:
  - `vite.config.js`: `base` from `VITE_BASE` (default "/"); build-info plugin
    writes `dist/build-info.json` (git short hash / `GITHUB_SHA`, ISO build
    date, data export date from `model_metrics.json` provenance); production
    sourcemaps disabled.
  - `package.json`: `build:pages` script (`cross-env VITE_BASE=/AeroGuard/
    vite build`); `cross-env` added as devDependency.
  - `dataClient.js`: all data fetches via `import.meta.env.BASE_URL`
    (`/AeroGuard/data/...` on Pages); new exported `fetchWithBase` helper;
    `index.html` favicon via `%BASE_URL%`.
  - `App.jsx`: `BrowserRouter` → `HashRouter` (routes `/#/<path>`; verified
    nav, "Open fleet console" link, and evidence drawer all work under hash
    routing at 1440px and 390px).
  - Fonts: Google Fonts `@import` removed; IBM Plex Sans / IBM Plex Mono /
    Barlow Condensed self-hosted via `@fontsource` packages (only weights
    used: 400/500/600 Plex, 400/600/700 Barlow Condensed). Zero requests to
    `fonts.googleapis.com`/`fonts.gstatic.com` (grep of dist: none; runtime:
    zero external requests).
  - Status strip: one line "Static demo - build <hash> - data exported
    <date>" with real values from `build-info.json`.
  - `.github/workflows/deploy-pages.yml`: push to `Version1` (paths
    `frontend/**` + workflow file) and `workflow_dispatch`; permissions
    contents read / pages write / id-token write; concurrency group `pages`,
    cancel-in-progress false; official actions checkout@v4, setup-node@v4
    (node 24, npm cache, cache-dependency-path frontend/package-lock.json),
    configure-pages@v5, upload-pages-artifact@v3 (path frontend/dist),
    deploy-pages@v4. Deploy job is NOT conditional on the default branch.
    No secrets needed.
- **Two pre-existing frontend bugs found by the Playwright check and fixed**
  (both frontend-only; found because the check required the slider/drawer to
  actually work):
  - `EngineHealth.jsx`: val engine unit numbers (11–96) collide with test
    engine units (1–100) and `engineInfo` checked `testPreds` first, so the
    Engine Life Replay section never rendered for validation engines. Now
    looks up by active engine type first.
  - `EvidenceDrawer.css`: slide-in animation lacked `forwards`, so the drawer
    reverted to `translateX(100%)` (off-screen) after animating and its close
    button was unreachable. Added `forwards`.
- **STEP 7 verification (temporary Playwright script, NOT committed, not a
  dependency):** served `dist/` under `/AeroGuard/`; loaded all 8 routes via
  hash URLs at 1440px and 390px; deep-hash reload; assertions: zero console
  errors/warnings, zero failed requests, 18/18 data JSON requests 200 under
  `/AeroGuard/data/`, ZERO non-localhost requests (all localhost);
  engine life replay slider readout changed ("Cycle 1 → 6 of 240 · predicted
  124.5 · true 125 · error -0.5"); evidence drawer opened with real
  provenance and closed. **RESULT: ALL CHECKS PASSED at both widths.**
- **STEP 8 dist check:** 7.28 MB total, 105 files, largest file 4.27 MB
  (`data/engine_sensors_test.json`) — none over 25 MB; no `.map` source maps;
  grep of dist for `C:\`, `Users\`, `midhu`, `.env`: no matches.

**Files created/changed:** `frontend/vite.config.js`, `frontend/package.json`
+ lock, `frontend/index.html`, `frontend/src/App.jsx`,
`frontend/src/data/dataClient.js`, `frontend/src/data/buildInfo.js` (new),
`frontend/src/components/Layout.jsx`, `frontend/src/components/EvidenceDrawer.css`,
`frontend/src/pages/EngineHealth.jsx`, `frontend/src/styles/tokens.css`,
`.github/workflows/deploy-pages.yml` (new), `docs/publishing.md` (new),
`aeroguard.md` (13.6 subsection + this entry).

**NOT YET DONE:** the site is **not live yet** — the workflow must be pushed
and the GitHub Pages source set to "GitHub Actions"; HTTP 200 + build line on
the live URL have not been verified. See docs/publishing.md for settings and
verification steps.

-----------------------------------------------------------------------

### 2026-12-07 — Stage 4 Cleanup: Grid-Fact Corrections, Artifact Tests, RUL-Band Analysis, Model Files Committed

**What was done (documentation, tests and one analysis only — no model retrained,
retuned, and no prediction or metric changed):**

- **Grid-fact corrections:** the exhaustive grid was 3×4×4×2×2×3×3 =
  **1,728 configs** (not 6,912) and it **COMPLETED** (earlier "432 done /
  14–15 h remaining" statements were wrong). Renamed
  `xgb_tuning_aborted_grid.csv` → `xgb_tuning_full_grid.csv` (git mv). Stated
  exactly, everywhere relevant: a full grid was run first and completed; the
  final model was **NOT** selected from it; it comes from the 40-config random
  search with early stopping, **whose ranges were chosen after seeing part of
  the grid results (disclosed)**. Fixed in `reports/xgb_report.md`,
  `model_results.json` (xgb search.note), `ml/training/train_xgboost.py`
  docstring + meta note, and this file.
- **Sensitivity check (comparison only):** grid best val RMSE **19.0358**
  (n_estimators=100, max_depth=6, lr=0.05, subsample=0.8, colsample=0.8, mcw=1,
  lambda=1.0); random-search best **19.0489**. Chosen config sits at the
  **99.9th percentile** of the 1,728 grid configs (1,726 worse, 2 better; gap
  +0.0131 RMSE ≈ 0.07%). Both numbers are computed identically (same 4,186-row
  val set, same RMSE formula), but protocols differ: grid used fixed tree
  counts with val for selection only; random search let val also pick tree
  count (early stopping) → slightly stronger optimistic bias. Script:
  `reports/results/sensitivity_check.py`; written into `reports/xgb_report.md` §2b.
- **15 new artifact tests** (`ml/tests/test_xgb_artifacts.py`): registry append
  preserves RF/other entries (append + restore verified); no leakage columns in
  XGB/RF feature lists; XGB features identical to RF's 34; same-seed
  predictions reproduce (XGB exact; RF within 1e-9 — joblib parallel summation
  differs by ~1 ULP across reloads); stability seeds distinct; metrics
  invariants (RMSE/MAE/NASA) and registry values recomputed from saved
  predictions. **Total: 46 passed** (was 31).
- **Error-by-RUL-band analysis** (existing prediction CSVs only): bands on true
  capped RUL 0–30/31–60/61–90/91–125 for RF and XGBoost on val all-rows and
  test last-cycle. Key finding: both models over-predict in the 31–90 mid-life
  bands (signed error +12 to +16 cycles, RMSE 25–30); near-failure 0–30 band
  RF slightly better (val RMSE 11.3 vs 12.0); differences ≤ 1.6 RMSE per band,
  consistent with "no clear difference". Outputs: `reports/error_by_rul_band.md`,
  `reports/figures/error_by_rul_band.png`, `reports/results/error_by_rul_band.json`,
  appended to registry as `error_by_rul_band`. Script: `ml/analysis/error_by_rul_band.py`.
- **Model files committed:** all four `ml/saved_models/` files are < 25 MB
  (rf_fd001.joblib 18.27 MB, xgb_fd001.json 0.39 MB, two meta JSONs) →
  `.gitignore` updated (`!ml/saved_models/*.joblib`), files committed. Added
  `model_file_sha256` to `rf_fd001_meta.json` (xgb meta already had it, verified
  matching). Policy + regeneration plan documented in `docs/model_artifacts.md`
  (incl. note that `dataset/processed/FD001/scaler.joblib` stays ignored — a
  fresh clone must re-run the Stage 2 pipeline for inference).

**Files created/changed:** `ml/tests/test_xgb_artifacts.py` (new),
`ml/analysis/error_by_rul_band.py` (new), `reports/results/sensitivity_check.py`
(new), `reports/results/error_by_rul_band.json` (new),
`reports/error_by_rul_band.md` (new), `reports/figures/error_by_rul_band.png`
(new), `docs/model_artifacts.md` (new), `reports/xgb_report.md` (grid facts +
§2b), `ml/training/train_xgboost.py` (docstring/meta note only),
`reports/results/model_results.json` (search.note + error_by_rul_band),
`.gitignore`, `ml/saved_models/*` (4 files newly tracked),
`aeroguard.md` (this entry).

**Real results/metrics:** sensitivity numbers above; band table in
`reports/error_by_rul_band.md`; pytest **46 passed in 25.19s**; sha256 matches
for xgb meta; rf sha256 newly recorded (5ec61ec142cfde6b...).

**Problems encountered & resolved:** RF same-seed test initially failed with
exact equality — joblib parallel tree-prediction summation order differs by
~1 ULP (max 4.3e-14) across reloads; relaxed to `allclose` atol=1e-9 with the
reason documented in the test.

**No model, metric or prediction changed. Stage 5 (LSTM, Kaggle GPU) remains
the next action.**
