
import pandas as pd

from evolyrn.observation.drift_detection.drift_detector import (
    DataDriftDetector,
)
from evolyrn.observation.drift_detection.drift_report import (
    generate_drift_report,
)


def create_reference_dataset():
    """Simulate historical customer training data."""

    return pd.DataFrame({
        "age": [
            22, 24, 25, 27, 28, 30, 31, 23, 26, 29,
            24, 27, 28, 30, 32, 25, 26, 29, 31, 33,
        ],
        "salary": [
            25000, 28000, 30000, 32000, 35000,
            27000, 29000, 31000, 33000, 34000,
            26000, 28500, 30500, 32500, 35500,
            27500, 29500, 31500, 33500, 34500,
        ],
        "city": [
            "Delhi", "Mumbai", "Delhi", "Pune", "Mumbai",
            "Delhi", "Pune", "Mumbai", "Delhi", "Pune",
            "Mumbai", "Delhi", "Pune", "Mumbai", "Delhi",
            "Pune", "Mumbai", "Delhi", "Pune", "Mumbai",
        ],
    })


def create_drifted_dataset():
    """Simulate incoming customer data with changed distributions."""

    return pd.DataFrame({
        "age": [
            48, 50, 52, 54, 55, 57, 59, 60, 51, 53,
            56, 58, 61, 62, 49, 52, 55, 57, 60, 63,
        ],
        "salary": [
            75000, 78000, 80000, 82000, 85000,
            77000, 79000, 81000, 83000, 84000,
            76000, 78500, 80500, 82500, 85500,
            77500, 79500, 81500, 83500, 84500,
        ],
        "city": [
            "Delhi", "Mumbai", "Delhi", "Pune", "Mumbai",
            "Delhi", "Pune", "Mumbai", "Delhi", "Pune",
            "Mumbai", "Delhi", "Pune", "Mumbai", "Delhi",
            "Pune", "Mumbai", "Delhi", "Pune", "Mumbai",
        ],
    })


def test_complete_drift_detection_pipeline():
    """Test metrics, detection and reporting together."""

    reference = create_reference_dataset()
    current = create_drifted_dataset()

    detector = DataDriftDetector()

    detection_result = detector.detect(
        reference,
        current,
    )

    report = generate_drift_report(detection_result)

    assert report.total_features == 3
    assert report.numerical_features == 2
    assert report.categorical_features == 1

    assert report.overall_drift_detected is True

    assert "age" in report.drifted_features
    assert "salary" in report.drifted_features

    assert "city" not in report.drifted_features


def test_pipeline_reports_no_drift_for_identical_datasets():
    """Verify that unchanged data does not trigger drift."""

    reference = create_reference_dataset()
    current = reference.copy(deep=True)

    detector = DataDriftDetector()

    detection_result = detector.detect(
        reference,
        current,
    )

    report = generate_drift_report(detection_result)

    assert report.total_features == 3
    assert report.drifted_feature_count == 0
    assert report.drifted_features == []
    assert report.overall_drift_detected is False
