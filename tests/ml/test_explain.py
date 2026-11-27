"""Unit tests for ml.src.explain using synthetic software-test fixtures only."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.src.explain import (
    _aggregate_transformed_shap,
    compute_permutation_importance,
    explain_single_record,
    get_shap_status,
)
from ml.src.preprocessing import prepare_feature_frame
from ml.src.train import train_and_evaluate


def _synthetic_explain_fixture(n_rows: int = 80) -> pd.DataFrame:
    """Create a synthetic software-test fixture with one dominant numeric driver."""
    rng = np.random.default_rng(7)
    f_signal = rng.normal(0.0, 1.0, size=n_rows)
    f_noise = rng.normal(0.0, 1.0, size=n_rows)
    f_cat = np.where(f_signal > 0.2, "High", "Low")
    target = np.where(f_signal > 0.2, "Yes", "No")

    return pd.DataFrame(
        {
            "f_signal": f_signal,
            "f_noise": f_noise,
            "f_cat": f_cat,
            "target_flag": target,
        }
    )


def test_permutation_importance_ranks_signal_feature_above_noise(tmp_path: Path) -> None:
    df = _synthetic_explain_fixture()
    train_and_evaluate(
        df,
        target_column="target_flag",
        source_name="explain_fixture",
        cv_folds=3,
        artifacts_dir=tmp_path,
    )
    bundle = joblib.load(tmp_path / "model_bundle.joblib")
    pipeline = bundle["pipeline"]

    X_eval = prepare_feature_frame(
        df, bundle["numeric_features"], bundle["categorical_features"]
    )
    y_eval = (df["target_flag"] == "Yes").astype(int)

    importances = compute_permutation_importance(
        pipeline, X_eval, y_eval, n_repeats=5, random_state=42
    )
    assert len(importances) == 3
    top_features = {item["feature"]: item["importance_mean"] for item in importances}
    assert top_features["f_signal"] >= top_features["f_noise"]


def test_explain_single_record_reports_shap_or_clear_fallback(tmp_path: Path) -> None:
    df = _synthetic_explain_fixture()
    train_and_evaluate(
        df,
        target_column="target_flag",
        source_name="explain_fixture",
        cv_folds=3,
        artifacts_dir=tmp_path,
    )
    bundle = joblib.load(tmp_path / "model_bundle.joblib")

    sample = pd.DataFrame([{"f_signal": 2.5, "f_noise": 0.0, "f_cat": "High"}])
    explanation = explain_single_record(
        bundle["pipeline"],
        sample,
        bundle["feature_schema"],
        numeric_features=bundle["numeric_features"],
        categorical_features=bundle["categorical_features"],
        force_fallback=True,
    )

    shap_status = get_shap_status()
    assert isinstance(shap_status["available"], bool)
    assert explanation["method"] == "baseline_perturbation_fallback"
    assert explanation["fallback_reason"] is not None
    assert "do not establish causation" in explanation["interpretation_note"]
    assert len(explanation["top_contributions"]) == 3
    for item in explanation["top_contributions"]:
        assert item["direction"] in {"increases_predicted_score", "decreases_predicted_score", "neutral"}


def test_aggregate_transformed_shap_avoids_prefix_collision() -> None:
    totals = _aggregate_transformed_shap(
        shap_values=np.array([0.2, -0.5, 0.1]),
        transformed_names=["role_Eng", "role_level_Senior", "f_num"],
        numeric_features=["f_num"],
        categorical_features=["role", "role_level"],
    )
    assert pytest.approx(totals["role"]) == 0.2
    assert pytest.approx(totals["role_level"]) == -0.5
    assert pytest.approx(totals["f_num"]) == 0.1
