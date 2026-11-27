"""Model training, stratified CV selection, and untouched holdout evaluation for AEL."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from ml.src.explain import compute_permutation_importance
from ml.src.preprocessing import build_preprocessor, split_features_and_target
from ml.src.schema import DatasetValidationReport, load_csv, validate_dataset


_SELECTION_METRICS = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
}


@dataclass
class CandidateSpec:
    """Definition for a candidate classifier evaluated during training."""

    name: str
    display_name: str
    is_ensemble: bool
    scale_numeric: bool
    estimator_factory: Any


def build_candidate_specs(
    *,
    random_state: int = 42,
    class_weight: str | None = "balanced",
) -> list[CandidateSpec]:
    """Return the baseline and ensemble candidate models (no Voting/Stacking yet)."""
    cw = class_weight if class_weight == "balanced" else None
    return [
        CandidateSpec(
            name="logistic_regression",
            display_name="Logistic Regression (Baseline)",
            is_ensemble=False,
            scale_numeric=True,
            estimator_factory=lambda: LogisticRegression(
                max_iter=1000,
                class_weight=cw,
                random_state=random_state,
            ),
        ),
        CandidateSpec(
            name="random_forest",
            display_name="Random Forest",
            is_ensemble=True,
            scale_numeric=False,
            estimator_factory=lambda: RandomForestClassifier(
                n_estimators=200,
                class_weight=cw,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        CandidateSpec(
            name="extra_trees",
            display_name="Extra Trees",
            is_ensemble=True,
            scale_numeric=False,
            estimator_factory=lambda: ExtraTreesClassifier(
                n_estimators=200,
                class_weight=cw,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        CandidateSpec(
            name="gradient_boosting",
            display_name="HistGradientBoosting",
            is_ensemble=True,
            scale_numeric=False,
            estimator_factory=lambda: HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.05,
                class_weight=cw,
                random_state=random_state,
            ),
        ),
    ]


def _downsample_curve(x_vals: np.ndarray, y_vals: np.ndarray, max_points: int = 60) -> list[dict[str, float]]:
    """Convert curve coordinates to compact JSON-safe points."""
    if len(x_vals) > max_points:
        idx = np.linspace(0, len(x_vals) - 1, num=max_points, dtype=int)
        x_vals = x_vals[idx]
        y_vals = y_vals[idx]
    return [{"x": round(float(x), 4), "y": round(float(y), 4)} for x, y in zip(x_vals, y_vals)]


def _positive_class_probabilities(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Extract predicted probability for positive binary target class (1) explicitly."""
    classes = list(pipeline.classes_)
    if 1 not in classes:
        raise ValueError(f"Trained classifier classes {classes} do not contain positive class 1.")
    pos_idx = classes.index(1)
    return np.asarray(pipeline.predict_proba(X)[:, pos_idx], dtype=float)


def _compute_binary_metrics(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute binary classification metrics on a holdout split at a fixed threshold."""
    if y_true.nunique() < 2:
        raise ValueError("Holdout evaluation split must contain both classes (0 and 1).")
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "roc_curve": _downsample_curve(fpr, tpr),
        "pr_curve": _downsample_curve(rec_curve, prec_curve),
    }


def _extract_feature_metadata(
    X_train: pd.DataFrame,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Summarize training-set feature distributions for inference validation (no test leakage)."""
    metadata: dict[str, dict[str, Any]] = {}
    for col in numeric_features:
        s = X_train[col].dropna()
        metadata[col] = {
            "type": "numeric",
            "min": float(s.min()) if not s.empty else 0.0,
            "max": float(s.max()) if not s.empty else 0.0,
            "median": float(s.median()) if not s.empty else 0.0,
        }
    for col in categorical_features:
        s = X_train[col].dropna().astype(str)
        categories = sorted(s.unique().tolist())
        mode_val = str(s.mode().iloc[0]) if not s.empty else ""
        metadata[col] = {
            "type": "categorical",
            "categories": categories,
            "default": mode_val,
        }
    return metadata


def _select_best_model(
    model_results: list[dict[str, Any]],
    selection_metric: str,
) -> dict[str, Any]:
    """Select best model strictly by CV score with explicit deterministic tie-breaking.

    Tie-breaking order:
    1. Higher mean CV score for `selection_metric`.
    2. Lower CV standard deviation for `selection_metric` (more stable folds).
    3. Non-ensemble baseline over ensembles (parsimony).
    4. Earlier candidate order.
    """
    return max(
        enumerate(model_results),
        key=lambda pair: (
            pair[1]["cv_score_for_selection"],
            -pair[1]["cv_std"][selection_metric],
            not pair[1]["is_ensemble"],
            -pair[0],
        ),
    )[1]


def train_and_evaluate(
    df: pd.DataFrame,
    target_column: str,
    *,
    source_name: str = "dataset",
    positive_label: Any = None,
    exclude_columns: Sequence[str] | None = None,
    auto_exclude_identifiers: bool = True,
    test_size: float = 0.2,
    cv_folds: int = 5,
    selection_metric: str = "roc_auc",
    class_weight: str = "balanced",
    random_state: int = 42,
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate dataset, run CV model selection, evaluate on untouched test set, and optionally save artifacts.

    Model selection uses stratified CV on `X_train` only (`_select_best_model`), never `X_test`.
    Test-set metrics and holdout permutation importance are computed only after selection.
    """
    if selection_metric not in _SELECTION_METRICS:
        raise ValueError(
            f"Unsupported selection_metric '{selection_metric}'. Choose from {list(_SELECTION_METRICS)}."
        )
    if class_weight not in {"balanced", "none"}:
        raise ValueError("class_weight must be 'balanced' or 'none'.")

    report: DatasetValidationReport = validate_dataset(
        df,
        target_column=target_column,
        source_name=source_name,
        positive_label=positive_label,
        exclude_columns=exclude_columns,
        auto_exclude_identifiers=auto_exclude_identifiers,
    )
    if not report.is_valid:
        raise ValueError(f"Dataset validation failed: {'; '.join(report.errors)}")

    split = split_features_and_target(
        df,
        report,
        test_size=test_size,
        random_state=random_state,
    )

    min_train_class = int(split.y_train.value_counts().min())
    effective_folds = min(cv_folds, min_train_class)
    if effective_folds < 2:
        raise ValueError(
            f"Training split minority class has {min_train_class} sample(s); need at least 2 for stratified CV."
        )

    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    cw_param = "balanced" if class_weight == "balanced" else None
    specs = build_candidate_specs(random_state=random_state, class_weight=cw_param)

    model_results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    selection_key = _SELECTION_METRICS[selection_metric]

    for spec in specs:
        preprocessor = build_preprocessor(
            split.numeric_features,
            split.categorical_features,
            scale_numeric=spec.scale_numeric,
        )
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("classifier", spec.estimator_factory()),
            ]
        )

        cv_out = cross_validate(
            pipeline,
            split.X_train,
            split.y_train,
            cv=cv,
            scoring=scoring,
            error_score="raise",
        )

        cv_metrics = {
            "accuracy": round(float(np.mean(cv_out["test_accuracy"])), 4),
            "precision": round(float(np.mean(cv_out["test_precision"])), 4),
            "recall": round(float(np.mean(cv_out["test_recall"])), 4),
            "f1": round(float(np.mean(cv_out["test_f1"])), 4),
            "roc_auc": round(float(np.mean(cv_out["test_roc_auc"])), 4),
            "pr_auc": round(float(np.mean(cv_out["test_average_precision"])), 4),
        }
        cv_std = {
            "roc_auc": round(float(np.std(cv_out["test_roc_auc"])), 4),
            "pr_auc": round(float(np.std(cv_out["test_average_precision"])), 4),
            "f1": round(float(np.std(cv_out["test_f1"])), 4),
        }

        # Fit strictly on full X_train after CV, then evaluate once on untouched X_test
        pipeline.fit(split.X_train, split.y_train)
        test_prob = _positive_class_probabilities(pipeline, split.X_test)
        test_metrics = _compute_binary_metrics(split.y_test, test_prob)

        fitted_pipelines[spec.name] = pipeline
        model_results.append(
            {
                "name": spec.name,
                "display_name": spec.display_name,
                "is_ensemble": spec.is_ensemble,
                "cv_score_for_selection": round(float(np.mean(cv_out[f"test_{selection_key}"])), 6),
                "cv_metrics": cv_metrics,
                "cv_std": cv_std,
                "test_metrics": test_metrics,
            }
        )

    # Select solely by CV score + explicit tie-breaking (never by test score)
    best_record = _select_best_model(model_results, selection_metric)
    selected_name = best_record["name"]
    selected_pipeline = fitted_pipelines[selected_name]

    feature_metadata = _extract_feature_metadata(
        split.X_train,
        split.numeric_features,
        split.categorical_features,
    )
    global_importance = compute_permutation_importance(
        selected_pipeline,
        split.X_test,
        split.y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=random_state,
    )

    trained_at = datetime.now(timezone.utc).isoformat()
    calibration_note = (
        "Trained with class_weight='balanced': ranking metrics (ROC-AUC/PR-AUC) are preserved, "
        "but raw predicted probabilities are shifted relative to empirical base rates and are not post-hoc calibrated."
        if class_weight == "balanced"
        else "Trained with unweighted class priors (class_weight='none')."
    )
    disclaimer_text = (
        "Reported metrics reflect evaluation on the provided dataset only. "
        "Synthetic or benchmark datasets must not be assumed to represent real employee behavior."
    )
    evaluation_report: dict[str, Any] = {
        "trained_at": trained_at,
        "source_name": source_name,
        "dataset_validation": report.to_dict(),
        "split_summary": {
            "train_rows": int(len(split.X_train)),
            "test_rows": int(len(split.X_test)),
            "train_positive_count": int(split.y_train.sum()),
            "test_positive_count": int(split.y_test.sum()),
            "test_size": float(test_size),
            "random_state": int(random_state),
        },
        "training_config": {
            "cv_folds_requested": int(cv_folds),
            "cv_folds_used": int(effective_folds),
            "selection_metric": selection_metric,
            "tie_breaking_policy": (
                "highest_cv_mean_score -> lowest_cv_std -> non_ensemble_parsimony -> candidate_order"
            ),
            "decision_threshold": 0.5,
            "class_weight": class_weight,
            "probability_calibration_note": calibration_note,
        },
        "selected_model": selected_name,
        "selected_model_display_name": best_record["display_name"],
        "selected_model_is_ensemble": best_record["is_ensemble"],
        "feature_schema": feature_metadata,
        "global_feature_importance": global_importance,
        "global_feature_importance_metadata": {
            "model_name": selected_name,
            "evaluation_split": "holdout_test",
            "scoring_metric": "roc_auc",
            "n_repeats": 5,
            "interpretation_note": (
                "Permutation importance measures predictive sensitivity on the holdout test split, "
                "not causal drivers of attrition."
            ),
        },
        "models": model_results,
        "disclaimer": disclaimer_text,
    }

    if artifacts_dir is not None:
        out_dir = Path(artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        bundle = {
            "artifact_version": "1.0",
            "pipeline": selected_pipeline,
            "model_name": selected_name,
            "display_name": best_record["display_name"],
            "is_ensemble": best_record["is_ensemble"],
            "target_column": report.target_column,
            "positive_label": split.positive_label,
            "negative_label": split.negative_label,
            "numeric_features": split.numeric_features,
            "categorical_features": split.categorical_features,
            "excluded_columns": report.excluded_columns,
            "feature_schema": feature_metadata,
            "class_weight": class_weight,
            "selection_metric": selection_metric,
            "cv_folds_used": int(effective_folds),
            "trained_at": trained_at,
            "source_name": source_name,
            "disclaimer": disclaimer_text,
        }

        bundle_path = out_dir / "model_bundle.joblib"
        report_path = out_dir / "evaluation_report.json"

        joblib.dump(bundle, bundle_path)
        report_path.write_text(json.dumps(evaluation_report, indent=2), encoding="utf-8")

        evaluation_report["artifacts"] = {
            "bundle_path": str(bundle_path),
            "report_path": str(report_path),
        }

    return evaluation_report


def train_from_csv(
    csv_path: str | Path,
    target_column: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Load a CSV file from disk and execute full training and evaluation."""
    path = Path(csv_path)
    df = load_csv(path)
    kwargs.setdefault("source_name", path.name)
    return train_and_evaluate(df, target_column=target_column, **kwargs)
