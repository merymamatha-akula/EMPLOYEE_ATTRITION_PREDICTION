"""Unit tests for ml.src.schema using synthetic software-test fixtures only."""

from pathlib import Path

import pandas as pd
import pytest

from ml.src.schema import load_csv, normalize_binary_target, validate_dataset


def _synthetic_test_frame() -> pd.DataFrame:
    """Create a small synthetic tabular fixture strictly for testing schema validation."""
    rows = 24
    return pd.DataFrame(
        {
            "employee_id": [f"TEST-{i:03d}" for i in range(rows)],
            "f_num_1": [10.0 + i for i in range(rows)],
            "f_num_2": [None if i % 6 == 0 else float(i * 2) for i in range(rows)],
            "f_cat_1": ["Alpha" if i % 2 == 0 else "Beta" for i in range(rows)],
            "f_const": ["SAME"] * rows,
            "target_flag": ["Yes" if i % 4 == 0 else "No" for i in range(rows)],
        }
    )


def test_load_csv_and_missing_file(tmp_path: Path) -> None:
    df = _synthetic_test_frame()
    csv_path = tmp_path / "fixture.csv"
    df.to_csv(csv_path, index=False)

    loaded = load_csv(csv_path)
    assert loaded.shape == df.shape

    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "does_not_exist.csv")

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_csv(empty_csv)


def test_normalize_binary_target() -> None:
    s = pd.Series(["No", "Yes", "No", "Yes"])
    y, pos, neg = normalize_binary_target(s)
    assert pos == "Yes"
    assert neg == "No"
    assert y.tolist() == [0, 1, 0, 1]

    with pytest.raises(ValueError, match="missing"):
        normalize_binary_target(pd.Series(["No", None, "Yes"]))

    with pytest.raises(ValueError, match="2 distinct"):
        normalize_binary_target(pd.Series(["A", "B", "C"]))


def test_validate_dataset_detects_identifiers_constants_and_leakage() -> None:
    df = _synthetic_test_frame()
    df["exit_date"] = ["2025-01-01" if v == "Yes" else "" for v in df["target_flag"]]
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    report = validate_dataset(df, target_column="target_flag", source_name="unit_fixture")

    assert report.is_valid is True
    assert report.duplicate_row_count == 1
    assert "employee_id" in report.identifier_candidates
    assert "f_const" in report.constant_columns
    assert "employee_id" in report.excluded_columns
    assert "f_const" in report.excluded_columns
    assert report.numeric_features == ["f_num_1", "f_num_2"]
    assert "f_cat_1" in report.categorical_features
    assert any(f.column == "exit_date" and f.severity == "high" for f in report.leakage_findings)
    assert report.class_distribution == {"No": 18, "Yes": 7}


def test_validate_dataset_invalid_target_fails() -> None:
    df = _synthetic_test_frame()
    report = validate_dataset(df, target_column="missing_col")
    assert report.is_valid is False
    assert any("does not exist" in err for err in report.errors)
