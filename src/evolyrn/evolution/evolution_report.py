
import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from evolyrn.evolution.evolution_models import (
    EvolutionResult,
    EvolutionStatus,
)


def _validate_metrics(
    metrics: dict[str, float],
    field_name: str,
) -> dict[str, float]:
    """Validate that a metrics mapping contains only finite numeric values."""
    if not isinstance(metrics, dict):
        raise TypeError(f"{field_name} must be a dictionary.")

    validated: dict[str, float] = {}
    for name, value in metrics.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"{field_name} metric names must be non-empty strings."
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"{field_name}['{name}'] must be numeric."
            )
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError(
                f"{field_name}['{name}'] must be finite (got {value!r})."
            )
        validated[name] = numeric_value
    return validated


def _validate_json_dict(
    data: dict[str, Any],
    field_name: str,
) -> dict[str, Any]:
    """Validate that a dictionary is JSON-serializable and return a deep copy."""
    if not isinstance(data, dict):
        raise TypeError(f"{field_name} must be a dictionary.")

    try:
        json.dumps(data, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must contain JSON-serializable values."
        ) from exc

    return deepcopy(data)


@dataclass
class EvolutionReport:
    """
    Provides an auditable record of a model evolution cycle.
    """

    run_id: str
    model_id: str

    status: EvolutionStatus

    started_at: str
    completed_at: str | None = None

    evolution_triggered: bool = False
    drift_detected: bool = False
    labels_available: bool = False

    reason: str = ""

    previous_model_version: int | None = None
    candidate_model_version: int | None = None
    active_model_version: int | None = None

    selected_model_type: str = ""

    drift_summary: dict[str, Any] = field(default_factory=dict)
    incumbent_metrics: dict[str, float] = field(default_factory=dict)
    candidate_metrics: dict[str, float] = field(default_factory=dict)
    metric_deltas: dict[str, float] = field(default_factory=dict)
    evaluation_metrics: dict[str, float] = field(
        default_factory=dict
    )
    window_metadata: dict[str, Any] = field(default_factory=dict)

    error_message: str | None = None

    def __post_init__(self) -> None:
        """Validate report identifiers, metrics, and JSON-serializable metadata."""
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be a non-empty string.")

        self.incumbent_metrics = _validate_metrics(
            self.incumbent_metrics, "incumbent_metrics"
        )
        self.candidate_metrics = _validate_metrics(
            self.candidate_metrics, "candidate_metrics"
        )
        self.metric_deltas = _validate_metrics(
            self.metric_deltas, "metric_deltas"
        )
        self.evaluation_metrics = _validate_metrics(
            self.evaluation_metrics, "evaluation_metrics"
        )

        self.drift_summary = _validate_json_dict(
            self.drift_summary, "drift_summary"
        )
        self.window_metadata = _validate_json_dict(
            self.window_metadata, "window_metadata"
        )

    @classmethod
    def from_result(
        cls,
        run_id: str | EvolutionResult,
        result: EvolutionResult | None = None,
        started_at: str | None = None,
    ) -> "EvolutionReport":
        """Create an evolution report from an evolution result.

        Supports both ``from_result(result)`` and the legacy
        ``from_result(run_id, result, started_at)`` signature.
        """
        if isinstance(run_id, EvolutionResult):
            actual_result = run_id
            actual_run_id = actual_result.run_id
            actual_started_at = started_at or actual_result.started_at
        else:
            if not isinstance(run_id, str) or not run_id.strip():
                raise ValueError("run_id must be a non-empty string.")
            if not isinstance(result, EvolutionResult):
                raise TypeError("Expected EvolutionResult.")
            actual_result = result
            actual_run_id = run_id
            actual_started_at = started_at or actual_result.started_at

        drift_summary: dict[str, Any] = {}
        if actual_result.drift_result is not None:
            drift_summary = {
                "total_features": actual_result.drift_result.total_features,
                "numerical_features": actual_result.drift_result.numerical_features,
                "categorical_features": actual_result.drift_result.categorical_features,
                "drifted_features": list(actual_result.drift_result.drifted_features),
                "overall_drift_detected": actual_result.drift_result.overall_drift_detected,
            }

        return cls(
            run_id=actual_run_id,
            model_id=actual_result.model_id,
            status=actual_result.status,
            started_at=actual_started_at,
            completed_at=actual_result.completed_at or datetime.now(UTC).isoformat(),
            evolution_triggered=actual_result.evolution_triggered,
            drift_detected=actual_result.drift_detected,
            labels_available=actual_result.labels_available,
            reason=actual_result.reason,
            previous_model_version=actual_result.previous_model_version,
            candidate_model_version=actual_result.candidate_model_version,
            active_model_version=actual_result.active_model_version,
            selected_model_type=actual_result.selected_model_type,
            drift_summary=drift_summary,
            incumbent_metrics=dict(actual_result.incumbent_metrics),
            candidate_metrics=dict(actual_result.candidate_metrics),
            metric_deltas=dict(actual_result.metric_deltas),
            evaluation_metrics=dict(actual_result.evaluation_metrics),
            window_metadata=dict(actual_result.window_metadata),
            error_message=actual_result.error_message,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the report into a JSON-compatible dictionary."""

        report_data = asdict(self)
        report_data["status"] = self.status.value

        return report_data
