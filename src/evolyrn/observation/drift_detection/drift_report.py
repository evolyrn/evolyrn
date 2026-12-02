
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

from evolyrn.observation.drift_detection.drift_detector import (
    DriftDetectionResult,
)
from evolyrn.observation.drift_detection.drift_metrics import (
    DriftMetricResult,
)


@dataclass
class DriftFeatureReport:
    """Contains drift information for an individual feature."""

    feature_name: str
    feature_type: str

    drift_detected: bool

    statistic: float
    p_value: float
    significance_level: float

    effect_size: float
    effect_size_name: str

    reference_missing_percentage: float
    current_missing_percentage: float

    reference_samples: int
    current_samples: int


@dataclass
class DriftReport:
    """Contains the complete dataset drift report."""

    generated_at: str

    total_features: int
    numerical_features: int
    categorical_features: int

    drifted_feature_count: int
    drifted_features: list[str]

    overall_drift_detected: bool

    feature_reports: list[DriftFeatureReport]

    def to_dict(self) -> dict:
        """Convert the report into a JSON-compatible dictionary."""

        return asdict(self)


def _create_feature_report(
    result: DriftMetricResult,
) -> DriftFeatureReport:
    """Convert a statistical result into a feature report."""

    return DriftFeatureReport(
        feature_name=result.feature_name,
        feature_type=result.feature_type,
        drift_detected=result.drift_detected,
        statistic=result.statistic,
        p_value=result.p_value,
        significance_level=result.significance_level,
        effect_size=result.effect_size,
        effect_size_name=result.effect_size_name,
        reference_missing_percentage=result.reference_missing_percentage,
        current_missing_percentage=result.current_missing_percentage,
        reference_samples=result.reference_samples,
        current_samples=result.current_samples,
    )


def generate_drift_report(
    detection_result: DriftDetectionResult,
) -> DriftReport:
    """
    Generate a structured report from drift detection results.

    This function does not perform statistical calculations.
    It only organizes existing detection results.
    """

    if not isinstance(detection_result, DriftDetectionResult):
        raise TypeError(
            "Expected DriftDetectionResult as input."
        )

    if not isinstance(detection_result.feature_results, list):
        raise TypeError(
            "feature_results must be a list."
        )

    feature_reports = []

    for result in detection_result.feature_results:
        if not isinstance(result, DriftMetricResult):
            raise TypeError(
                "Every feature result must be a DriftMetricResult."
            )

        feature_reports.append(
            _create_feature_report(result)
        )

    drifted_features = [
        result.feature_name
        for result in feature_reports
        if result.drift_detected
    ]

    numerical_count = sum(
        result.feature_type == "numerical"
        for result in feature_reports
    )

    categorical_count = sum(
        result.feature_type == "categorical"
        for result in feature_reports
    )

    return DriftReport(
        generated_at=datetime.now(UTC).isoformat(),
        total_features=len(feature_reports),
        numerical_features=numerical_count,
        categorical_features=categorical_count,
        drifted_feature_count=len(drifted_features),
        drifted_features=drifted_features,
        overall_drift_detected=bool(drifted_features),
        feature_reports=feature_reports,
    )
