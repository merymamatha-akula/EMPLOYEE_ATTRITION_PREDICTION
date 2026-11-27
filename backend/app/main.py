"""Attrition Evidence Lab (AEL) — FastAPI application entry point."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.routers import health, models, predict

app = FastAPI(
    title="Attrition Evidence Lab (AEL)",
    description=(
        "REST API for training ensemble classification models on tabular attrition datasets, "
        "inspecting evaluation results, and generating single-record and batch predictions.\n\n"
        "**Integrity note:** All metrics and predictions are computed from actual training runs "
        "on user-supplied data. No fabricated or placeholder values are returned."
    ),
    version="0.1.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(models.router)
app.include_router(predict.router)
