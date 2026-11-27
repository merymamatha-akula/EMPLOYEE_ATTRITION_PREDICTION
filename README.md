# Employee Attrition Prediction Using Ensemble Learning

**Product Name:** Attrition Evidence Lab (AEL)  
**Repository:** `EMPLOYEE_ATTRITION_PREDICTION`

Attrition Evidence Lab (AEL) is a full-stack machine learning application for evaluating ensemble classification models on tabular HR attrition datasets, inspecting empirical model performance, and generating single-profile and batch attrition risk predictions with feature-level explanations.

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

## Setup (Phase 1 Baseline)

### Python Virtual Environment

```powershell
C:\Users\mamat\AppData\Local\Programs\Python\Python314\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Frontend Dependencies

```powershell
cd frontend
npm install
```

*(Application modules, training endpoints, and UI views are implemented in subsequent phases.)*
