import json
import math

import pytest

from evolyrn.evolution import EvolutionReport, EvolutionResult, EvolutionStatus
from evolyrn.observation.drift_detection.drift_detector import DriftDetectionResult


def test_evolution_report_from_result_single_arg_and_serialization():
    drift = DriftDetectionResult(
        total_features=3,
        numerical_features=2,
        categorical_features=1,
        drifted_features=["age"],
        overall_drift_detected=True,
    )
    result = EvolutionResult(
        model_id="customer_churn",
        run_id="run-123",
        status=EvolutionStatus.COMPLETED,
        started_at="2026-12-30T10:00:00+00:00",
        completed_at="2026-12-30T10:01:00+00:00",
        evolution_triggered=True,
        drift_detected=True,
        labels_available=True,
        reason="Candidate promoted.",
        previous_model_version=1,
        candidate_model_version=2,
        active_model_version=2,
        selected_model_type="random_forest",
        drift_result=drift,
        incumbent_metrics={"f1_score": 0.80},
        candidate_metrics={"f1_score": 0.85},
        metric_deltas={"f1_score": 0.05},
        evaluation_metrics={"f1_score": 0.85},
        window_metadata={"current_window": ["2026-12-01", "2026-12-30"]},
    )

    report = EvolutionReport.from_result(result)
    assert report.run_id == "run-123"
    assert report.model_id == "customer_churn"
    assert report.status == EvolutionStatus.COMPLETED
    assert report.labels_available is True
    assert report.drift_summary == {
        "total_features": 3,
        "numerical_features": 2,
        "categorical_features": 1,
        "drifted_features": ["age"],
        "overall_drift_detected": True,
    }
    assert report.incumbent_metrics == {"f1_score": 0.80}
    assert report.candidate_metrics == {"f1_score": 0.85}
    assert report.metric_deltas == {"f1_score": 0.05}

    payload = report.to_dict()
    assert payload["status"] == "completed"
    serialized = json.dumps(payload, allow_nan=False)
    assert "customer_churn" in serialized


def test_evolution_report_missing_drift_and_completed_at():
    result = EvolutionResult(
        model_id="churn",
        run_id="run-no-drift",
        status=EvolutionStatus.AWAITING_LABELS,
        completed_at=None,
        drift_result=None,
    )
    report = EvolutionReport.from_result(result)
    assert report.drift_summary == {}
    assert report.completed_at is not None


def test_evolution_report_isolates_source_dictionaries():
    result = EvolutionResult(
        model_id="churn",
        run_id="run-iso",
        status=EvolutionStatus.COMPLETED,
        incumbent_metrics={"accuracy": 0.8},
        candidate_metrics={"accuracy": 0.9},
        window_metadata={"nested": {"start": "2026-01-01"}},
    )
    report = EvolutionReport.from_result(result)

    result.incumbent_metrics["accuracy"] = 0.1
    result.window_metadata["nested"]["start"] = "mutated"
    assert report.incumbent_metrics == {"accuracy": 0.8}
    assert report.window_metadata == {"nested": {"start": "2026-01-01"}}

    report.candidate_metrics["accuracy"] = 0.2
    assert result.candidate_metrics == {"accuracy": 0.9}


@pytest.mark.parametrize(
    "field_name",
    [
        "incumbent_metrics",
        "candidate_metrics",
        "metric_deltas",
        "evaluation_metrics",
    ],
)
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_evolution_report_rejects_non_finite_metrics(field_name, bad_value):
    result = EvolutionResult(model_id="churn", run_id="run-bad-metric")
    setattr(result, field_name, {"f1_score": bad_value})
    with pytest.raises(ValueError, match="must be finite"):
        EvolutionReport.from_result(result)


@pytest.mark.parametrize("bad_run_id", ["", "   ", 123, None])
def test_evolution_report_rejects_invalid_run_id(bad_run_id):
    result = EvolutionResult(model_id="churn", run_id="valid-run")
    with pytest.raises(ValueError, match="run_id must be a non-empty string"):
        EvolutionReport.from_result(bad_run_id, result, "2026-12-30T00:00:00+00:00")  # type: ignore[arg-type]

    if bad_run_id is not None:
        bad_result = EvolutionResult(model_id="churn", run_id=bad_run_id)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="run_id must be a non-empty string"):
            EvolutionReport.from_result(bad_result)


def test_evolution_report_rejects_non_json_serializable_window_metadata():
    result = EvolutionResult(
        model_id="churn",
        run_id="run-bad-meta",
        window_metadata={"bad": {"nested_set": {1, 2, 3}}},
    )
    with pytest.raises(ValueError, match="JSON-serializable"):
        EvolutionReport.from_result(result)


def test_evolution_report_from_result_legacy_three_arg_signature():
    result = EvolutionResult(
        model_id="churn",
        run_id="ignored-run-id",
        status=EvolutionStatus.SKIPPED,
        reason="No drift.",
    )
    report = EvolutionReport.from_result(
        "explicit-run-id",
        result,
        "2026-12-30T09:00:00+00:00",
    )
    assert report.run_id == "explicit-run-id"
    assert report.started_at == "2026-12-30T09:00:00+00:00"
    assert report.status == EvolutionStatus.SKIPPED
    assert report.drift_summary == {}


def test_evolution_report_from_result_rejects_invalid_input():
    with pytest.raises(TypeError):
        EvolutionReport.from_result("run-1", "not-a-result", "2026-12-30T00:00:00+00:00")  # type: ignore[arg-type]
