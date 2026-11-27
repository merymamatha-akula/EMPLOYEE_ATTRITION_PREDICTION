"""Pydantic request/response models for Attrition Evidence Lab (AEL) API.

All response models wrap ML outputs that are computed from actual training runs;
no fields carry fabricated or placeholder metric values.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str = Field(description="'ready' when a trained model artifact exists, otherwise 'uninitialized'.")
    model_trained: bool
    model_name: str | None = None
    trained_at: str | None = None
    shap_available: bool
    shap_version: str | None = None
    artifact_path: str | None = None


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class TrainRequest(BaseModel):
    target_column: str = Field(description="Name of the binary attrition target column in the uploaded CSV.")
    positive_label: str | None = Field(
        default=None,
        description=(
            "Raw string value that represents the positive (attrition) class. "
            "If omitted, the system infers it from common tokens (Yes, True, 1, Left, …)."
        ),
    )
    exclude_columns: list[str] = Field(
        default_factory=list,
        description="Column names to drop from features before training.",
    )
    auto_exclude_identifiers: bool = Field(
        default=True,
        description="Automatically detect and exclude likely row-identifier columns.",
    )
    test_size: float = Field(
        default=0.2,
        ge=0.05,
        le=0.5,
        description="Fraction of rows held out for final test evaluation.",
    )
    cv_folds: int = Field(
        default=5,
        ge=2,
        le=20,
        description="Number of stratified cross-validation folds for model selection.",
    )
    selection_metric: str = Field(
        default="roc_auc",
        description="CV metric used to select the best model: 'roc_auc', 'pr_auc', or 'f1'.",
    )
    class_weight: str = Field(
        default="balanced",
        description="'balanced' weights minority class inversely; 'none' uses uniform weights.",
    )
    random_state: int = Field(default=42)

    @field_validator("selection_metric")
    @classmethod
    def _valid_metric(cls, v: str) -> str:
        allowed = {"roc_auc", "pr_auc", "f1"}
        if v not in allowed:
            raise ValueError(f"selection_metric must be one of {sorted(allowed)}; got '{v}'.")
        return v

    @field_validator("class_weight")
    @classmethod
    def _valid_class_weight(cls, v: str) -> str:
        if v not in {"balanced", "none"}:
            raise ValueError("class_weight must be 'balanced' or 'none'.")
        return v


class ConfusionMatrix(BaseModel):
    tn: int
    fp: int
    fn: int
    tp: int


class CurvePoint(BaseModel):
    x: float
    y: float


class ModelTestMetrics(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    confusion_matrix: ConfusionMatrix
    roc_curve: list[CurvePoint]
    pr_curve: list[CurvePoint]


class ModelCVMetrics(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float


class ModelCVStd(BaseModel):
    roc_auc: float
    pr_auc: float
    f1: float


class CandidateModelResult(BaseModel):
    name: str
    display_name: str
    is_ensemble: bool
    cv_score_for_selection: float
    cv_metrics: ModelCVMetrics
    cv_std: ModelCVStd
    test_metrics: ModelTestMetrics


class FeatureImportanceItem(BaseModel):
    feature: str
    importance_mean: float
    importance_std: float


class TrainResponse(BaseModel):
    trained_at: str
    source_name: str
    selected_model: str
    selected_model_display_name: str
    selected_model_is_ensemble: bool
    split_summary: dict[str, Any]
    training_config: dict[str, Any]
    global_feature_importance: list[FeatureImportanceItem]
    global_feature_importance_metadata: dict[str, Any]
    models: list[CandidateModelResult]
    disclaimer: str


# ---------------------------------------------------------------------------
# Evaluation report
# ---------------------------------------------------------------------------

class EvaluationResponse(BaseModel):
    trained: bool = Field(description="False when no model artifact exists yet.")
    trained_at: str | None = None
    source_name: str | None = None
    selected_model: str | None = None
    selected_model_display_name: str | None = None
    selected_model_is_ensemble: bool | None = None
    split_summary: dict[str, Any] | None = None
    training_config: dict[str, Any] | None = None
    global_feature_importance: list[FeatureImportanceItem] | None = None
    global_feature_importance_metadata: dict[str, Any] | None = None
    models: list[CandidateModelResult] | None = None
    feature_schema: dict[str, Any] | None = None
    disclaimer: str | None = None


# ---------------------------------------------------------------------------
# Prediction — single record
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    record: dict[str, Any] = Field(
        description=(
            "Feature values keyed by column name, matching the schema of the trained model. "
            "Missing numeric values may be omitted (they will be median-imputed by the pipeline)."
        )
    )
    threshold: float = Field(
        default=0.5,
        gt=0.0,
        lt=1.0,
        description="Classification threshold. The pipeline produces probability scores; "
                    "this threshold converts them to a binary predicted label.",
    )
    include_explanation: bool = Field(
        default=True,
        description="When True, returns per-feature contribution scores.",
    )
    top_k_factors: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Maximum number of feature contributions to return.",
    )


class ContributionItem(BaseModel):
    feature: str
    value: str | None
    contribution: float
    direction: str


class ExplanationResult(BaseModel):
    method: str
    shap_available: bool
    fallback_reason: str | None
    interpretation_note: str
    top_contributions: list[ContributionItem]


class PredictResponse(BaseModel):
    model_name: str
    display_name: str
    class_weight: str
    predicted_label: Any
    attrition_probability: float
    retention_probability: float
    risk_band: str
    risk_band_note: str
    threshold: float
    explanation: ExplanationResult | None


# ---------------------------------------------------------------------------
# Prediction — batch
# ---------------------------------------------------------------------------

class BatchPredictionRow(BaseModel):
    row_index: int
    record_id: str | None = None
    predicted_label: Any
    attrition_probability: float
    retention_probability: float
    risk_band: str


class BatchPredictResponse(BaseModel):
    model_name: str
    display_name: str
    class_weight: str
    threshold: float
    risk_band_note: str
    total_records: int
    predicted_positive_count: int
    predicted_positive_rate: float
    predictions: list[BatchPredictionRow]
