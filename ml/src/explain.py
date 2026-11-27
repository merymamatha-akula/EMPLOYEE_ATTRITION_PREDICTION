"""Global permutation importance and local prediction explanations for AEL."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from ml.src.preprocessing import prepare_feature_frame


def get_shap_status() -> dict[str, Any]:
    """Check whether SHAP is installed and importable in the current environment."""
    spec = importlib.util.find_spec("shap")
    if spec is None:
        return {
            "available": False,
            "version": None,
            "reason": "shap package is not installed in the active Python environment.",
        }
    try:
        module = importlib.import_module("shap")
        return {
            "available": True,
            "version": str(getattr(module, "__version__", "unknown")),
            "reason": None,
        }
    except Exception as exc:  # pragma: no cover - defensive against binary/ABI issues
        return {
            "available": False,
            "version": None,
            "reason": f"shap import failed: {type(exc).__name__}: {exc}",
        }


def compute_permutation_importance(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    *,
    scoring: str = "roc_auc",
    n_repeats: int = 8,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Compute original-feature permutation importance on an evaluation split."""
    if X_eval.empty:
        raise ValueError("X_eval must not be empty.")
    if y_eval.nunique() < 2:
        raise ValueError("y_eval must contain both classes to compute permutation importance.")

    result = permutation_importance(
        pipeline,
        X_eval,
        y_eval,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    items = [
        {
            "feature": str(col),
            "importance_mean": round(float(mean), 6),
            "importance_std": round(float(std), 6),
        }
        for col, mean, std in zip(
            X_eval.columns,
            result.importances_mean,
            result.importances_std,
        )
    ]
    items.sort(key=lambda item: item["importance_mean"], reverse=True)
    return items


def _aggregate_transformed_shap(
    shap_values: np.ndarray,
    transformed_names: Sequence[str],
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> dict[str, float]:
    """Sum one-hot encoded SHAP contributions back to original input feature names."""
    totals: dict[str, float] = {col: 0.0 for col in list(numeric_features) + list(categorical_features)}
    num_set = set(numeric_features)
    # Match longest categorical column names first to avoid prefix collisions (e.g. 'role' vs 'role_level').
    ordered_cats = sorted(categorical_features, key=len, reverse=True)

    for idx, t_name in enumerate(transformed_names):
        val = float(shap_values[idx])
        if t_name in num_set:
            totals[t_name] += val
            continue
        matched = None
        for cat_col in ordered_cats:
            prefix = f"{cat_col}_"
            if t_name.startswith(prefix):
                matched = cat_col
                break
        if matched is not None:
            totals[matched] += val
    return totals


def _try_shap_single_record(
    pipeline: Pipeline,
    prepared_row: pd.DataFrame,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> dict[str, float] | None:
    """Attempt SHAP attribution for a single prepared row; return None on incompatibility."""
    status = get_shap_status()
    if not status["available"]:
        return None

    try:
        import shap  # type: ignore[import-not-found]

        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        X_t = preprocessor.transform(prepared_row)
        t_names = [str(n) for n in preprocessor.get_feature_names_out()]

        explainer = shap.Explainer(classifier, X_t)
        explanation = explainer(X_t)
        vals = np.asarray(explanation.values)
        if vals.ndim == 3:
            row_vals = vals[0, :, 1]
        elif vals.ndim == 2:
            row_vals = vals[0]
        else:
            return None

        return _aggregate_transformed_shap(
            row_vals, t_names, numeric_features, categorical_features
        )
    except Exception:
        return None


def _perturbation_fallback(
    pipeline: Pipeline,
    prepared_row: pd.DataFrame,
    feature_schema: dict[str, dict[str, Any]],
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> dict[str, float]:
    """Compute signed single-feature probability shift relative to training-set baseline values."""
    base_prob = float(pipeline.predict_proba(prepared_row)[:, 1][0])
    contributions: dict[str, float] = {}

    for col in list(numeric_features) + list(categorical_features):
        meta = feature_schema.get(col, {})
        baseline_val = meta.get("median") if col in numeric_features else meta.get("default")
        if baseline_val is None or baseline_val == "":
            contributions[col] = 0.0
            continue

        perturbed = prepared_row.copy()
        perturbed.iloc[0, perturbed.columns.get_loc(col)] = baseline_val
        perturbed_prepared = prepare_feature_frame(
            perturbed, numeric_features, categorical_features
        )
        baseline_prob = float(pipeline.predict_proba(perturbed_prepared)[:, 1][0])
        contributions[col] = round(base_prob - baseline_prob, 6)

    return contributions


def explain_single_record(
    pipeline: Pipeline,
    record_df: pd.DataFrame,
    feature_schema: dict[str, dict[str, Any]],
    *,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    top_k: int = 8,
    force_fallback: bool = False,
) -> dict[str, Any]:
    """Return local feature contributions for a single record using SHAP or clear fallback."""
    if len(record_df) != 1:
        raise ValueError("explain_single_record expects a DataFrame with exactly 1 row.")

    prepared = prepare_feature_frame(record_df, numeric_features, categorical_features)
    shap_status = get_shap_status()

    shap_map = None
    if not force_fallback and shap_status["available"]:
        shap_map = _try_shap_single_record(
            pipeline, prepared, numeric_features, categorical_features
        )

    if shap_map is not None:
        method = "shap"
        fallback_reason = None
        raw_map = shap_map
    else:
        method = "baseline_perturbation_fallback"
        fallback_reason = (
            "Fallback forced by caller."
            if force_fallback
            else (shap_status["reason"] or "SHAP explainer incompatible with selected estimator.")
        )
        raw_map = _perturbation_fallback(
            pipeline, prepared, feature_schema, numeric_features, categorical_features
        )

    sorted_items = sorted(
        (
            {
                "feature": col,
                "value": None if pd.isna(record_df.iloc[0][col]) else str(record_df.iloc[0][col]),
                "contribution": round(float(val), 6),
                "direction": (
                    "increases_predicted_score"
                    if val > 0
                    else ("decreases_predicted_score" if val < 0 else "neutral")
                ),
            }
            for col, val in raw_map.items()
        ),
        key=lambda item: abs(item["contribution"]),
        reverse=True,
    )[:top_k]

    return {
        "method": method,
        "shap_available": bool(shap_status["available"]),
        "fallback_reason": fallback_reason,
        "interpretation_note": (
            "Feature contributions indicate local sensitivity of the model's predicted score relative to "
            "training-set baseline values (or SHAP values when available); they do not establish causation."
        ),
        "top_contributions": sorted_items,
    }
