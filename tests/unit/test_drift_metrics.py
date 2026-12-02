
import numpy as np
import pandas as pd
import pytest

from evolyrn.observation.drift_detection.drift_metrics import (
    detect_categorical_drift,
    detect_numerical_drift,
)


def test_numerical_drift_detected():
    reference = pd.Series(
        [20, 22, 24, 25, 26, 28, 30],
        name="age",
    )

    current = pd.Series(
        [50, 52, 54, 55, 56, 58, 60],
        name="age",
    )

    result = detect_numerical_drift(reference, current)

    assert result.feature_name == "age"
    assert result.feature_type == "numerical"
    assert result.drift_detected is True
    assert 0 <= result.p_value <= 1


def test_numerical_drift_not_detected():
    reference = pd.Series(
        [20, 22, 24, 25, 26, 28, 30],
        name="age",
    )

    current = pd.Series(
        [20, 22, 24, 25, 26, 28, 30],
        name="age",
    )

    result = detect_numerical_drift(reference, current)

    assert result.drift_detected is False
    assert result.statistic == 0.0


def test_numerical_missing_values_are_reported():
    reference = pd.Series([20, 22, np.nan, 25], name="age")
    current = pd.Series([21, np.nan, 24, 26], name="age")

    result = detect_numerical_drift(reference, current)

    assert result.reference_missing_percentage == 25.0
    assert result.current_missing_percentage == 25.0
    assert result.reference_samples == 3
    assert result.current_samples == 3


def test_numerical_non_finite_values_are_rejected():
    reference = pd.Series([20, 22, np.inf], name="age")
    current = pd.Series([21, 23, 25], name="age")

    with pytest.raises(ValueError, match="non-finite"):
        detect_numerical_drift(reference, current)


def test_categorical_drift_detected():
    reference = pd.Series(
        ["A"] * 80 + ["B"] * 20,
        name="category",
    )

    current = pd.Series(
        ["A"] * 20 + ["B"] * 80,
        name="category",
    )

    result = detect_categorical_drift(reference, current)

    assert result.feature_type == "categorical"
    assert result.feature_name == "category"
    assert result.drift_detected is True


def test_categorical_drift_not_detected():
    reference = pd.Series(
        ["A", "B"] * 50,
        name="category",
    )

    current = pd.Series(
        ["A", "B"] * 50,
        name="category",
    )

    result = detect_categorical_drift(reference, current)

    assert result.drift_detected is False
    assert result.statistic == 0.0


def test_categorical_missing_values_are_reported():
    reference = pd.Series(["A", "B", None, "A"], name="category")
    current = pd.Series(["A", None, "B", "A"], name="category")

    result = detect_categorical_drift(reference, current)

    assert result.reference_missing_percentage == 25.0
    assert result.current_missing_percentage == 25.0


def test_empty_series_is_rejected():
    reference = pd.Series([], dtype=float)
    current = pd.Series([1, 2, 3])

    with pytest.raises(ValueError, match="cannot be empty"):
        detect_numerical_drift(reference, current)


def test_invalid_significance_level_is_rejected():
    reference = pd.Series([1, 2, 3])
    current = pd.Series([4, 5, 6])

    with pytest.raises(ValueError, match="between 0 and 1"):
        detect_numerical_drift(
            reference,
            current,
            significance_level=2,
        )

def test_numerical_effect_size_is_ks_statistic():
    reference = pd.Series([1, 2, 3, 4, 5])
    current = pd.Series([6, 7, 8, 9, 10])

    result = detect_numerical_drift(reference, current)

    assert result.effect_size == result.statistic
    assert result.effect_size_name == "ks_statistic"
    assert 0 <= result.effect_size <= 1

def test_categorical_effect_size_is_cramers_v():
    reference = pd.Series(
        ["A", "A", "A", "B", "B", "B"]
    )
    current = pd.Series(
        ["A", "A", "B", "B", "B", "B"]
    )

    result = detect_categorical_drift(reference, current)

    assert 0 <= result.effect_size <= 1
    assert result.effect_size_name == "cramers_v"
