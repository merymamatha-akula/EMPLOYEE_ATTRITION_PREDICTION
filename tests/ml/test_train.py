"""Unit tests for ml.src.train using synthetic software-test fixtures only."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.src.train import _select_best_model, train_and_evaluate, train_from_csv


def _synthetic_linearly_separable_fixture(n_rows: int = 80) -> pd.DataFrame:
    """Create a synthetic software-test fixture (not real employee data)."""
    rng = np.random.default_rng(42)
    f_num_1 = rng.normal(0.0, 1.0, size=n_rows)
    f_num_2 = rng.uniform(0.0, 10.0, size=n_rows)
    f_cat_1 = np.where(rng.random(n_rows) > 0.5, "GroupA", "GroupB")
    logits = 2.0 * f_num_1 + np.where(f_cat_1 == "GroupA", 0.8, -0.8)
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = np.where(probs > 0.65, "Yes", "No")

    return pd.DataFrame(
        {
            "record_id": [f"TST-{i:04d}" for i in range(n_rows)],
            "f_num_1": f_num_1,
            "f_num_2": f_num_2,
            "f_cat_1": f_cat_1,
            "target_flag": target,
        }
    )


def test_train_and_evaluate_runs_baseline_and_ensembles_and_saves_artifacts(tmp_path: Path) -> None:
    df = _synthetic_linearly_separable_fixture()
    report = train_and_evaluate(
        df,
        target_column="target_flag",
        source_name="software_test_fixture",
        cv_folds=3,
        selection_metric="roc_auc",
        artifacts_dir=tmp_path,
    )

    model_names = [m["name"] for m in report["models"]]
    assert model_names == [
        "logistic_regression",
        "random_forest",
        "extra_trees",
        "gradient_boosting",
    ]
    assert report["selected_model"] in model_names
    assert report["split_summary"]["train_rows"] + report["split_summary"]["test_rows"] == len(df)
    assert report["training_config"]["cv_folds_used"] == 3
    assert "tie_breaking_policy" in report["training_config"]
    assert "probability_calibration_note" in report["training_config"]
    assert len(report["global_feature_importance"]) == 3
    assert report["global_feature_importance_metadata"]["evaluation_split"] == "holdout_test"

    for model_rec in report["models"]:
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
            assert 0.0 <= model_rec["cv_metrics"][key] <= 1.0
            assert 0.0 <= model_rec["test_metrics"][key] <= 1.0
        cm = model_rec["test_metrics"]["confusion_matrix"]
        assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == report["split_summary"]["test_rows"]

    bundle_path = tmp_path / "model_bundle.joblib"
    report_path = tmp_path / "evaluation_report.json"
    assert bundle_path.exists()
    assert report_path.exists()

    bundle = joblib.load(bundle_path)
    for key in ("artifact_version", "class_weight", "selection_metric", "excluded_columns", "disclaimer"):
        assert key in bundle

    saved_json = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_json["selected_model"] == report["selected_model"]


def test_train_from_csv_and_invalid_inputs(tmp_path: Path) -> None:
    df = _synthetic_linearly_separable_fixture(60)
    csv_path = tmp_path / "fixture.csv"
    df.to_csv(csv_path, index=False)

    report = train_from_csv(csv_path, target_column="target_flag", cv_folds=3)
    assert report["source_name"] == "fixture.csv"
    assert report["dataset_validation"]["is_valid"] is True

    with pytest.raises(ValueError, match="Unsupported selection_metric"):
        train_and_evaluate(df, target_column="target_flag", selection_metric="invalid")

    with pytest.raises(ValueError, match="Dataset validation failed"):
        train_and_evaluate(df, target_column="nonexistent")


def test_select_best_model_explicit_tie_breaking() -> None:
    candidates = [
        {"name": "random_forest", "is_ensemble": True, "cv_score_for_selection": 0.9, "cv_std": {"roc_auc": 0.05}},
        {"name": "extra_trees", "is_ensemble": True, "cv_score_for_selection": 0.9, "cv_std": {"roc_auc": 0.02}},
        {"name": "logistic_regression", "is_ensemble": False, "cv_score_for_selection": 0.9, "cv_std": {"roc_auc": 0.02}},
    ]
    chosen = _select_best_model(candidates, "roc_auc")
    assert chosen["name"] == "logistic_regression"
