"""Single-record and batch attrition prediction with schema validation for AEL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.src.explain import explain_single_record
from ml.src.preprocessing import prepare_feature_frame


_REQUIRED_BUNDLE_KEYS = {
    "pipeline",
    "model_name",
    "positive_label",
    "negative_label",
    "numeric_features",
    "categorical_features",
    "feature_schema",
}

# Heuristic display bands only; not empirically calibrated or validated business risk categories.
RISK_BAND_THRESHOLDS = {
    "low_max_exclusive": 0.35,
    "moderate_max_exclusive": 0.65,
}
RISK_BAND_NOTE = (
    "Risk bands (low < 0.35, moderate [0.35, 0.65), high >= 0.65) are heuristic probability "
    "display tiers, not validated organizational risk thresholds."
)


def load_model_bundle(bundle_path: str | Path) -> dict[str, Any]:
    """Load and validate a serialized model bundle from disk."""
    path = Path(bundle_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at '{path}'. Run training before inference."
        )

    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or not _REQUIRED_BUNDLE_KEYS.issubset(bundle.keys()):
        missing = sorted(_REQUIRED_BUNDLE_KEYS - set(bundle.keys())) if isinstance(bundle, dict) else ["invalid_bundle"]
        raise ValueError(f"Model bundle is incomplete or corrupted; missing: {missing}")
    return bundle


def _validate_and_prepare_records(df: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    """Verify required columns and numeric parseability before preprocessing."""
    if df.empty:
        raise ValueError("Input prediction dataset is empty.")

    numeric_features: list[str] = list(bundle["numeric_features"])
    categorical_features: list[str] = list(bundle["categorical_features"])
    expected = numeric_features + categorical_features

    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input is missing required feature column(s): {missing_cols}")

    for col in numeric_features:
        raw = df[col]
        for idx, val in raw.items():
            if pd.isna(val) or (isinstance(val, str) and val.strip() == ""):
                continue
            if isinstance(val, (bool, np.bool_)):
                raise ValueError(
                    f"Column '{col}' at row {idx} expects a numeric value, got boolean {val!r}."
                )
            try:
                num = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Column '{col}' at row {idx} expects a numeric value, got {val!r}."
                ) from exc
            if not np.isfinite(num):
                raise ValueError(f"Column '{col}' at row {idx} must be finite, got {val!r}.")

    for col in categorical_features:
        for idx, val in df[col].items():
            if isinstance(val, (dict, list, tuple, set)):
                raise ValueError(
                    f"Column '{col}' at row {idx} expects a scalar categorical value, got {type(val).__name__}."
                )

    cleaned = df.copy()
    for col in numeric_features:
        cleaned[col] = cleaned[col].replace(r"^\s*$", np.nan, regex=True)

    return prepare_feature_frame(cleaned, numeric_features, categorical_features)


def _positive_class_probabilities(pipeline: Any, X: pd.DataFrame) -> np.ndarray:
    """Extract positive binary target class (1) probabilities explicitly from pipeline.classes_."""
    classes = list(pipeline.classes_)
    if 1 not in classes:
        raise ValueError(f"Model classes {classes} do not include positive class 1.")
    pos_idx = classes.index(1)
    return np.asarray(pipeline.predict_proba(X)[:, pos_idx], dtype=float)


def _classify_risk_band(probability: float) -> str:
    """Map predicted probability to a heuristic UI display tier (not a validated HR threshold)."""
    if probability >= RISK_BAND_THRESHOLDS["moderate_max_exclusive"]:
        return "high"
    if probability >= RISK_BAND_THRESHOLDS["low_max_exclusive"]:
        return "moderate"
    return "low"


def predict_single(
    bundle: dict[str, Any],
    record: dict[str, Any],
    *,
    threshold: float = 0.5,
    include_explanation: bool = True,
    top_k_factors: int = 8,
) -> dict[str, Any]:
    """Validate and score a single profile dictionary using a trained bundle."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be strictly between 0 and 1; got {threshold}.")

    row_df = pd.DataFrame([record])
    prepared = _validate_and_prepare_records(row_df, bundle)

    pipeline = bundle["pipeline"]
    attrition_prob = float(_positive_class_probabilities(pipeline, prepared)[0])
    predicted_label = (
        bundle["positive_label"] if attrition_prob >= threshold else bundle["negative_label"]
    )

    explanation = None
    if include_explanation:
        explanation = explain_single_record(
            pipeline,
            prepared,
            bundle["feature_schema"],
            numeric_features=bundle["numeric_features"],
            categorical_features=bundle["categorical_features"],
            top_k=top_k_factors,
        )

    return {
        "model_name": bundle["model_name"],
        "display_name": bundle.get("display_name", bundle["model_name"]),
        "class_weight": bundle.get("class_weight", "unknown"),
        "predicted_label": predicted_label,
        "attrition_probability": round(attrition_prob, 6),
        "retention_probability": round(1.0 - attrition_prob, 6),
        "risk_band": _classify_risk_band(attrition_prob),
        "risk_band_note": RISK_BAND_NOTE,
        "threshold": float(threshold),
        "explanation": explanation,
    }


def predict_batch(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    *,
    threshold: float = 0.5,
    id_column: str | None = None,
) -> dict[str, Any]:
    """Validate and score a DataFrame of profiles using a trained bundle."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be strictly between 0 and 1; got {threshold}.")

    prepared = _validate_and_prepare_records(df, bundle)
    pipeline = bundle["pipeline"]
    probs = _positive_class_probabilities(pipeline, prepared)

    pos_label = bundle["positive_label"]
    neg_label = bundle["negative_label"]

    predictions: list[dict[str, Any]] = []
    pos_count = 0
    for idx, prob_raw in enumerate(probs):
        prob = float(prob_raw)
        is_pos = prob >= threshold
        if is_pos:
            pos_count += 1
        item: dict[str, Any] = {
            "row_index": idx,
            "predicted_label": pos_label if is_pos else neg_label,
            "attrition_probability": round(prob, 6),
            "retention_probability": round(1.0 - prob, 6),
            "risk_band": _classify_risk_band(prob),
        }
        if id_column and id_column in df.columns:
            raw_id = df.iloc[idx][id_column]
            item["record_id"] = None if pd.isna(raw_id) else str(raw_id)
        predictions.append(item)

    total = len(predictions)
    return {
        "model_name": bundle["model_name"],
        "display_name": bundle.get("display_name", bundle["model_name"]),
        "class_weight": bundle.get("class_weight", "unknown"),
        "threshold": float(threshold),
        "risk_band_note": RISK_BAND_NOTE,
        "total_records": total,
        "predicted_positive_count": pos_count,
        "predicted_positive_rate": round(pos_count / total, 6) if total > 0 else 0.0,
        "predictions": predictions,
    }
