# Employee Attrition Prediction Using Ensemble Learning

**Product Name:** Attrition Evidence Lab (AEL)  
**Repository:** `EMPLOYEE_ATTRITION_PREDICTION`

Attrition Evidence Lab (AEL) is a full-stack machine learning application for comparing a **Logistic Regression baseline** against three ensemble candidates (**Random Forest**, **Extra Trees**, and **HistGradientBoosting**) on tabular HR attrition datasets, inspecting empirical CV and holdout performance, and generating single-profile and batch attrition risk predictions with feature-level explanations.

## Scope & Integrity Principles

- **No fabricated data or metrics:** All evaluation metrics, curves, confusion matrices, and feature importances are computed directly from a user-supplied CSV dataset during actual training runs. When no model has been trained yet, the application displays an uninitialized state.
- **Synthetic data disclaimer:** Publicly available HR attrition datasets (such as synthetic IBM HR benchmark CSVs) are useful for validating pipeline mechanics and model comparison workflows, **not** as evidence of real-world employee behavior in any specific organization.
- **Focused architecture:** Separate ML pipeline (`ml/`), FastAPI service (`backend/`), React + TypeScript + Recharts UI (`frontend/`), automated tests (`tests/`), and technical documentation (`docs/`).

## Technology Stack

- **Frontend:** React, TypeScript, Vite, Recharts
- **Backend:** Python, FastAPI, Uvicorn, Pydantic
- **Machine Learning:** Pandas, NumPy, Scikit-learn, Joblib, SciPy
- **Explainability:** SHAP (optional, subject to Python 3.14 compatibility) with model-native / perturbation fallback
- **Testing:** Pytest, HTTPX

## Project Structure

```text
EMPLOYEE_ATTRITION_PREDICTION/
├── .gitignore
├── README.md
├── requirements.txt
├── docs/
│   ├── architecture.md
│   └── methodology.md
├── ml/
│   ├── artifacts/         # Trained model bundles & real evaluation JSON outputs
│   ├── data/              # User-supplied CSV datasets (gitignored)
│   └── src/               # Schema validation, preprocessing, training, explanation, inference
├── backend/
│   └── app/               # FastAPI application, schemas, services, and API routers
├── frontend/              # React + TypeScript + Vite + Recharts UI
└── tests/
    ├── ml/                # ML pipeline unit & integration tests
    └── backend/           # FastAPI endpoint tests
```

## Setup & Installation

### 1. Python Virtual Environment

```powershell
C:\Users\mamat\AppData\Local\Programs\Python\Python314\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Frontend Dependencies

```powershell
cd frontend
npm install
```

### 3. Benchmark Dataset Download & Provenance

Download the public **IBM HR Analytics Employee Attrition** benchmark CSV (`1,470` rows × `35` columns, target `Attrition` with `Yes`/`No` labels) into `ml/data/` (gitignored):

```powershell
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv" -OutFile "ml/data/WA_Fn-UseC_-HR-Employee-Attrition.csv" -UseBasicParsing
```

> **Dataset Provenance, Fairness & Scope Limitations:** `WA_Fn-UseC_-HR-Employee-Attrition.csv` is a **synthetic benchmark dataset** created by IBM data scientists. Any evaluation metrics, feature rankings, or predictions derived from it reflect statistical patterns within that synthetic dataset only and **must not** be treated as evidence of real-world employee behavior. Note also that `Gender` is present in the benchmark features and **no validated fairness audit**, **probability calibration**, or **distribution-shift robustness experiment** has been performed.

## Training & Reproducing Benchmark Results

You can train directly from the **Dataset & Training** tab in the UI, via `POST /api/models/train`, or from Python:

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from ml.src.train import train_from_csv; train_from_csv('ml/data/WA_Fn-UseC_-HR-Employee-Attrition.csv', target_column='Attrition', cv_folds=5, selection_metric='roc_auc', class_weight='balanced', auto_exclude_identifiers=True, artifacts_dir=Path('ml/artifacts'))"
```

### Recorded Benchmark Results (`WA_Fn-UseC_-HR-Employee-Attrition.csv`)

From `ml/artifacts/evaluation_report.json` (`1,176` training rows / `190` positive; `294` untouched holdout test rows / `47` positive; 5-fold stratified CV; `class_weight="balanced"`):

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** *(Selected)* | **0.8273** | 0.8032 | 0.5612 | 0.4511 | 0.7517 |
| Random Forest | 0.8075 | 0.7975 | 0.4415 | 0.4051 | 0.8401 |
| Extra Trees | 0.8007 | 0.8096 | 0.5192 | 0.3226 | 0.8571 |
| HistGradientBoosting | 0.8035 | 0.7615 | 0.4903 | 0.4500 | 0.8503 |

**Model selection note:** Although the project focuses on ensemble learning, **Logistic Regression (Baseline)** was selected empirically because it achieved the highest 5-fold stratified CV ROC-AUC (`0.8273`) among the four candidates.

Top 5 holdout permutation feature importances: `OverTime` (`0.1061`), `NumCompaniesWorked` (`0.0317`), `MaritalStatus` (`0.0226`), `YearsSinceLastPromotion` (`0.0209`), `BusinessTravel` (`0.0193`). Permutation importance measures predictive sensitivity on the holdout split and does **not** establish causal relationships.

## Running the Application

Start the FastAPI backend (Terminal 1, from the repository root):

```powershell
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000
```

Start the Vite React frontend (Terminal 2):

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser (Vite proxies `/api` requests to `http://127.0.0.1:8000`).

## Automated Tests & Production Build

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
cd frontend && npm run build
```
