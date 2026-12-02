
import pandas as pd
import pytest

from evolyrn.observation.drift_detection.drift_detector import (
    DataDriftDetector,
    DriftDetectionRules,
)


def test_detects_drift_across_dataframe():
    reference = pd.DataFrame({
        "age": [20, 22, 24, 25, 26, 28, 30],
        "salary": [30000, 32000, 34000, 35000, 36000, 38000, 40000],
        "city": ["Delhi", "Delhi", "Delhi", "Mumbai", "Delhi", "Mumbai", "Delhi"],
    })

    current = pd.DataFrame({
        "age": [50, 52, 54, 55, 56, 58, 60],
        "salary": [90000, 92000, 94000, 95000, 96000, 98000, 100000],
        "city": ["Mumbai", "Mumbai", "Mumbai", "Delhi", "Mumbai", "Delhi", "Mumbai"],
    })

    detector = DataDriftDetector()

    result = detector.detect(reference, current)

    assert result.total_features == 3
    assert result.numerical_features == 2
    assert result.categorical_features == 1
    assert result.overall_drift_detected is True
    assert len(result.drifted_features) >= 1


def test_no_drift_for_identical_datasets():
    reference = pd.DataFrame({
        "age": [20, 22, 24, 25, 26, 28, 30],
        "city": ["Delhi", "Mumbai", "Delhi", "Mumbai", "Delhi", "Mumbai", "Delhi"],
    })

    current = reference.copy()

    detector = DataDriftDetector()

    result = detector.detect(reference, current)

    assert result.overall_drift_detected is False
    assert result.drifted_features == []


def test_selected_features_are_supported():
    reference = pd.DataFrame({
        "age": [20, 22, 24, 25],
        "salary": [30000, 32000, 34000, 35000],
    })

    current = reference.copy()

    rules = DriftDetectionRules(
        feature_columns=["age"],
    )

    detector = DataDriftDetector(rules)

    result = detector.detect(reference, current)

    assert result.total_features == 1
    assert result.feature_results[0].feature_name == "age"


def test_mismatched_columns_are_rejected():
    reference = pd.DataFrame({
        "age": [20, 22, 24],
    })

    current = pd.DataFrame({
        "salary": [30000, 32000, 34000],
    })

    detector = DataDriftDetector()

    with pytest.raises(ValueError, match="matching columns"):
        detector.detect(reference, current)


def test_unsupported_feature_type_is_rejected():
    reference = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=4),
    })

    current = pd.DataFrame({
        "date": pd.date_range("2026-02-01", periods=4),
    })

    detector = DataDriftDetector()

    with pytest.raises(ValueError, match="unsupported data type"):
        detector.detect(reference, current)


def test_incompatible_feature_types_are_rejected():
    reference = pd.DataFrame({
        "age": [20, 22, 24, 25],
    })

    current = pd.DataFrame({
        "age": ["20", "22", "24", "25"],
    })

    detector = DataDriftDetector()

    with pytest.raises(ValueError, match="incompatible data types"):
        detector.detect(reference, current)


def test_missing_selected_feature_is_rejected():
    reference = pd.DataFrame({
        "age": [20, 22, 24],
    })

    current = reference.copy()

    detector = DataDriftDetector(
        DriftDetectionRules(feature_columns=["salary"])
    )

    with pytest.raises(ValueError, match="missing from the datasets"):
        detector.detect(reference, current)
