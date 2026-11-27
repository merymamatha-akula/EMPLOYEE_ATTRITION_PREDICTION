"""Model training and evaluation endpoints.

POST /api/models/train   — upload CSV, trigger training, return evaluation report.
GET  /api/models/evaluation — return persisted evaluation report (or uninitialized state).
"""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from backend.app.schemas import EvaluationResponse, TrainResponse
from backend.app.services import load_evaluation_report, run_training

router = APIRouter(prefix="/api/models", tags=["models"])


@router.post(
    "/train",
    response_model=TrainResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload a CSV dataset and train all candidate models",
)
async def train_model(
    file: UploadFile = File(..., description="Tabular attrition dataset as CSV."),
    target_column: str = Form(..., description="Name of the binary attrition target column."),
    positive_label: str | None = Form(
        default=None,
        description="Raw value for the positive (attrition) class (optional; inferred if omitted).",
    ),
    exclude_columns: str = Form(
        default="",
        description="Comma-separated column names to exclude from features.",
    ),
    auto_exclude_identifiers: bool = Form(
        default=True,
        description="Automatically exclude likely row-identifier columns.",
    ),
    test_size: float = Form(default=0.2, description="Holdout fraction (0.05 – 0.5)."),
    cv_folds: int = Form(default=5, description="Stratified CV folds for model selection (2 – 20)."),
    selection_metric: str = Form(
        default="roc_auc",
        description="CV metric for best-model selection: roc_auc | pr_auc | f1.",
    ),
    class_weight: str = Form(
        default="balanced",
        description="'balanced' or 'none'.",
    ),
    random_state: int = Form(default=42),
) -> TrainResponse:
    """Accept a user-supplied CSV, run dataset validation, train all candidate models with
    stratified CV, evaluate the selected model on an untouched holdout split, and persist
    the bundle and evaluation report.

    Returns the full evaluation report (never fabricated metrics).
    Raises HTTP 422 for dataset or configuration validation errors.
    """
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded file is empty.",
        )

    exclude_list = [c.strip() for c in exclude_columns.split(",") if c.strip()]

    if not 0.05 <= test_size <= 0.5:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"test_size must be between 0.05 and 0.5; got {test_size}.",
        )
    if not 2 <= cv_folds <= 20:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"cv_folds must be between 2 and 20; got {cv_folds}.",
        )
    if selection_metric not in {"roc_auc", "pr_auc", "f1"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"selection_metric must be roc_auc, pr_auc, or f1; got '{selection_metric}'.",
        )
    if class_weight not in {"balanced", "none"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"class_weight must be 'balanced' or 'none'; got '{class_weight}'.",
        )

    try:
        report = run_training(
            file_bytes,
            file.filename or "upload.csv",
            target_column=target_column,
            positive_label=positive_label,
            exclude_columns=exclude_list,
            auto_exclude_identifiers=auto_exclude_identifiers,
            test_size=test_size,
            cv_folds=cv_folds,
            selection_metric=selection_metric,
            class_weight=class_weight,
            random_state=random_state,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return TrainResponse(**report)


@router.get(
    "/evaluation",
    response_model=EvaluationResponse,
    summary="Return the most recent training evaluation report",
)
def evaluation() -> EvaluationResponse:
    """Return the full persisted evaluation report from the last successful training run.

    When no model has been trained yet, returns `{"trained": false}`.
    Never returns fabricated or placeholder metrics.
    """
    report = load_evaluation_report()
    if report is None:
        return EvaluationResponse(trained=False)
    return EvaluationResponse(trained=True, **report)
