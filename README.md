# AeroGuard – AI-Powered Predictive Maintenance and Engine Health Intelligence Platform

## Project Introduction

AeroGuard is a final-year project that builds an **AI-powered predictive maintenance and engine health intelligence platform** for turbofan engines using the NASA C-MAPSS dataset. The platform aims to predict Remaining Useful Life (RUL) of aircraft engines, provide uncertainty quantification, and offer explainable AI insights for maintenance decision-making.

## Project Objective

- **Primary Goal**: Develop accurate RUL prediction models for turbofan engines
- **Secondary Goals**:
  - Quantify prediction uncertainty for risk-aware maintenance planning
  - Provide explainable AI insights (SHAP, attention visualization)
  - Build a modular, production-ready ML pipeline
  - Create sensor monitoring and anomaly detection capabilities

## Current Folder Structure

```
AeroGuard/
│
├── CMAPSSData.zip                    # Original dataset archive
├── CMAPSSData/                       # Extracted dataset (preserved)
│   ├── train_FD001.txt
│   ├── train_FD002.txt
│   ├── train_FD003.txt
│   ├── train_FD004.txt
│   ├── test_FD001.txt
│   ├── test_FD002.txt
│   ├── test_FD003.txt
│   ├── test_FD004.txt
│   ├── RUL_FD001.txt
│   ├── RUL_FD002.txt
│   ├── RUL_FD003.txt
│   ├── RUL_FD004.txt
│   ├── readme.txt
│   └── Damage Propagation Modeling.pdf
│
├── dataset/
│   ├── raw/                          # Copied original dataset files
│   │   ├── train_FD001.txt
│   │   ├── train_FD002.txt
│   │   ├── train_FD003.txt
│   │   ├── train_FD004.txt
│   │   ├── test_FD001.txt
│   │   ├── test_FD002.txt
│   │   ├── test_FD003.txt
│   │   ├── test_FD004.txt
│   │   ├── RUL_FD001.txt
│   │   ├── RUL_FD002.txt
│   │   ├── RUL_FD003.txt
│   │   ├── RUL_FD004.txt
│   │   ├── readme.txt
│   │   └── Damage Propagation Modeling.pdf
│   └── processed/                    # Processed datasets (to be created)
│
├── ml/
│   ├── notebooks/                    # Jupyter notebooks for exploration
│   ├── preprocessing/
│   │   └── inspect_dataset.py        # Dataset inspection script
│   ├── models/                       # Model implementations (to be created)
│   ├── evaluation/                   # Evaluation scripts (to be created)
│   ├── sensor_monitoring/            # Sensor monitoring (to be created)
│   ├── uncertainty/                  # Uncertainty quantification (to be created)
│   ├── explainability/               # Explainability tools (to be created)
│   └── saved_models/                 # Trained model artifacts (to be created)
│
├── reports/
│   ├── dataset_analysis.md           # Dataset analysis report
│   └── figures/                      # Generated visualizations
│       ├── engine_life_distribution.png
│       ├── sensor_distributions.png
│       ├── sensor_trends_sample_engines.png
│       ├── sensor_correlation_heatmap.png
│       ├── rul_distribution.png
│       └── settings_distributions.png
│
├── requirements.txt                  # Python dependencies
├── venv/                             # Virtual environment
└── README.md                         # This file
```

## Environment Setup Instructions

### Prerequisites
- Python 3.11 or higher
- Git (optional, for version control)

### Setup Steps

1. **Clone/Navigate to Project Directory**
   ```bash
   cd C:\Aeroguard
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv venv
   ```

3. **Activate Virtual Environment**
   - Windows (PowerShell):
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - Windows (Command Prompt):
     ```cmd
     .\venv\Scripts\activate.bat
     ```

4. **Install Dependencies**
   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

5. **Verify Installation**
   ```bash
   python -c "import pandas, numpy, matplotlib, seaborn, sklearn, xgboost, joblib, jupyter, scipy; print('All packages imported successfully')"
   ```

## Dependency Installation

The `requirements.txt` contains:

```
pandas>=2.2.0
numpy>=1.26.0
matplotlib>=3.8.0
seaborn>=0.13.0
scikit-learn>=1.4.0
xgboost>=2.1.0
joblib>=1.4.0
jupyter>=1.0.0
scipy>=1.13.0
```

All packages are installed in the virtual environment. No global installation required.

## Dataset Location

- **Original archive**: `CMAPSSData.zip`
- **Extracted (preserved)**: `CMAPSSData/`
- **Working copy**: `dataset/raw/`

The dataset contains 4 subsets (FD001, FD002, FD003, FD004) with:
- Training trajectories: 100, 260, 100, 248 engines respectively
- Test trajectories: 100, 259, 100, 249 engines respectively
- 21 sensor measurements + 3 operational settings per cycle

## How to Run the Dataset Inspection Script

```bash
# Activate virtual environment first
.\venv\Scripts\activate

# Run the inspection script
python ml/preprocessing/inspect_dataset.py
```

This will:
1. Load all 4 dataset subsets (FD001-FD004)
2. Analyze training and test data statistics
3. Analyze RUL labels
4. Generate visualizations in `reports/figures/`
5. Create comprehensive report at `reports/dataset_analysis.md`

## Key Dataset Findings (Summary)

| Subset | Train Engines | Test Engines | Conditions | Fault Modes | Constant Sensors (Train) |
|--------|--------------|--------------|------------|-------------|-------------------------|
| FD001  | 100          | 100          | 1 (Sea Level) | 1 (HPC) | sensor_1, 5, 10, 16, 18, 19 |
| FD002  | 260          | 259          | 6           | 1 (HPC)     | None |
| FD003  | 100          | 100          | 1 (Sea Level) | 2 (HPC + Fan) | sensor_1, 5, 16, 18, 19 |
| FD004  | 249          | 248          | 6           | 2 (HPC + Fan) | None |

**No missing values or duplicate rows found in any subset.**

## Recommended Next Development Steps

1. **Data Preprocessing Pipeline** (`ml/preprocessing/`)
   - Create RUL labels for training data (piecewise linear with cap at 125 cycles)
   - Remove constant/near-constant sensors
   - Implement normalization/standardization
   - Create sliding window sequence generator

2. **Baseline Models** (`ml/models/`)
   - Linear regression on aggregated features
   - Random Forest / XGBoost on engineered features
   - LSTM/GRU for time-series modeling

3. **Evaluation Framework** (`ml/evaluation/`)
   - Implement RMSE and NASA scoring metric
   - Cross-validation with engine-level splits
   - Test generalization across subsets

4. **Uncertainty Quantification** (`ml/uncertainty/`)
   - Quantile regression
   - Monte Carlo dropout
   - Conformal prediction

5. **Explainability** (`ml/explainability/`)
   - SHAP values for tree-based models
   - Attention visualization for neural networks
   - Sensor importance ranking

## License

This project is for academic purposes as a final-year project.