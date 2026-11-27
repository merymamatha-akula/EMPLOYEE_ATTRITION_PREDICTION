# Architecture — Attrition Evidence Lab (AEL)

## Overview

Attrition Evidence Lab follows a clean three-layer architecture with strict separation between ML computation, HTTP serving, and client visualization:

1. **ML Layer (`ml/src/`)**
   - Dynamically inspects a user-supplied CSV dataset (`schema.py`) without hardcoding dataset-specific schemas or fabricated features.
   - Constructs a leakage-free Scikit-learn `ColumnTransformer` preprocessing pipeline (`preprocessing.py`).
   - Trains a baseline model alongside ensemble classifiers (`train.py`), computes real holdout evaluation metrics, and persists both the serialized model pipeline (`.joblib`) and `evaluation_report.json` under `ml/artifacts/`.
   - Computes global feature importances and per-record explanations (`explain.py`), using SHAP when compatible and clearly labeled fallback attribution otherwise.
   - Exposes reusable single-record and batch prediction functions (`predict.py`).

2. **Backend Layer (`backend/app/`)**
   - FastAPI REST API wrapping `ml/src/` via `services.py`, with an in-process model bundle cache and locally persisted model and evaluation artifacts.
   - Reports explicit uninitialized status on `/api/health` and `/api/models/evaluation` when no trained artifact exists on disk.
   - Validates payloads with Pydantic schemas derived from actual trained artifact metadata.

3. **Frontend Layer (`frontend/src/`)**
   - React + TypeScript + Vite single-page application consuming the FastAPI endpoints.
   - Renders Recharts visualizations strictly from actual evaluation reports and live inference responses.
