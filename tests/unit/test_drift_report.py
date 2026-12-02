
import json

import pytest

from evolyrn.observation.drift_detection.drift_detector import (
    DataDriftDetector,
    DriftDetectionResult,
)
from evolyrn.observation.drift_detection.drift_report import (
    DriftReport,
    generate_drift_report,
)


@pytest.fixture
def detection_result():
    reference = __import__("pandas").DataFrame({
        "age": [20, 22, 24, 25, 26, 28, 30],
        "salary": [30000, 32000, 34000, 35000, 36000, 38000, 40000],
        "city": ["Delhi", "Delhi", "Mumbai", "Delhi", "Mumbai", "Delhi", "Mumbai"],
    })

    current = __import__("pandas").DataFrame({
        "age": [50, 52, 54, 55, 56, 58, 60],
        "salary": [90000, 92000, 94000, 95000, 96000, 98000, 100000],
        "city": ["Delhi", "Delhi", "Mumbai", "Delhi", "Mumbai", "Delhi", "Mumbai"],
    })

    detector = DataDriftDetector()

    return detector.detect(reference, current)


def test_generate_drift_report(detection_result):
    report = generate_drift_report(detection_result)

    assert isinstance(report, DriftReport)
    assert report.total_features == 3
    assert report.numerical_features == 2
    assert report.categorical_features == 1


def test_drifted_feature_count_is_correct(detection_result):
    report = generate_drift_report(detection_result)

    assert report.drifted_feature_count == len(report.drifted_features)


def test_overall_drift_status_is_correct(detection_result):
    report = generate_drift_report(detection_result)

    assert report.overall_drift_detected is (
        report.drifted_feature_count > 0
    )


def test_feature_reports_contain_statistical_information(detection_result):
    report = generate_drift_report(detection_result)

    age_report = next(
        feature
        for feature in report.feature_reports
        if feature.feature_name == "age"
    )

    assert age_report.feature_type == "numerical"
    assert isinstance(age_report.statistic, float)
    assert 0 <= age_report.p_value <= 1
    assert age_report.reference_samples > 0
    assert age_report.current_samples > 0


def test_report_has_generation_timestamp(detection_result):
    report = generate_drift_report(detection_result)

    assert isinstance(report.generated_at, str)
    assert report.generated_at.endswith("+00:00")


def test_report_can_be_converted_to_dictionary(detection_result):
    report = generate_drift_report(detection_result)

    report_dict = report.to_dict()

    assert isinstance(report_dict, dict)
    assert report_dict["total_features"] == 3
    assert isinstance(report_dict["feature_reports"], list)


def test_report_can_be_serialized_to_json(detection_result):
    report = generate_drift_report(detection_result)

    serialized = json.dumps(report.to_dict())

    assert isinstance(serialized, str)
    assert '"overall_drift_detected"' in serialized


def test_invalid_detection_result_is_rejected():
    with pytest.raises(TypeError, match="DriftDetectionResult"):
        generate_drift_report(object())


def test_empty_detection_result_produces_empty_report():
    result = DriftDetectionResult()

    report = generate_drift_report(result)

    assert report.total_features == 0
    assert report.drifted_feature_count == 0
    assert report.overall_drift_detected is False
    assert report.feature_reports == []
