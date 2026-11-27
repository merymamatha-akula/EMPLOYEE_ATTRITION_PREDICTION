"""Prediction endpoints.

POST /api/predict       — score a single feature record dict.
POST /api/predict/batch — upload a CSV and score all rows.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from backend.app.schemas import BatchPredictResponse, PredictRequest, PredictResponse
from backend.app.services import run_batch_prediction, run_single_prediction

router = APIRouter(prefix="/api/predict", tags=["predict"])


@router.post(
    "",
    response_model=PredictResponse,
    summary="Score a single employee feature record",
)
def predict_single_record(request: PredictRequest) -> PredictResponse:
    """Score a single record dict against the trained model pipeline.

    - Feature values must match the trained model's schema.
    - Missing numeric values may be omitted (they are median-imputed by the pipeline).
    - Returns `attrition_probability`, `risk_band` (heuristic display tier), and optional
      per-feature contribution scores.

    Raises HTTP 404 when no model has been trained, HTTP 422 for schema errors.
    """
    try:
        result = run_single_prediction(
            request.record,
            threshold=request.threshold,
            include_explanation=request.include_explanation,
            top_k_factors=request.top_k_factors,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc

    return PredictResponse(**result)


@router.post(
    "/batch",
    response_model=BatchPredictResponse,
    summary="Score a CSV file of employee records",
)
async def predict_batch_csv(
    file: UploadFile = File(..., description="CSV file with one row per employee record."),
    threshold: float = Form(default=0.5, description="Classification threshold (0 < t < 1)."),
    id_column: str = Form(
        default="",
        description="Optional column name to use as record identifier in the response.",
    ),
) -> BatchPredictResponse:
    """Score all rows in an uploaded CSV against the trained model pipeline.

    - The CSV must contain all feature columns present in the trained model's schema.
    - Extra columns are ignored.
    - Returns risk-sorted predictions with `attrition_probability` and `risk_band` for each row.

    Raises HTTP 404 when no model has been trained, HTTP 422 for schema / parsing errors.
    """
    if not 0.0 < threshold < 1.0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"threshold must be strictly between 0 and 1; got {threshold}.",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded batch file is empty.",
        )

    try:
        result = run_batch_prediction(
            file_bytes,
            file.filename or "batch.csv",
            threshold=threshold,
            id_column=id_column.strip() if id_column.strip() else None,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc

    return BatchPredictResponse(**result)
