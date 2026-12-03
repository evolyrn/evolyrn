
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from evolyrn.evolution.evolution_models import (
    EvolutionResult,
    EvolutionStatus,
)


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

    reason: str = ""

    previous_model_version: int | None = None
    candidate_model_version: int | None = None
    active_model_version: int | None = None

    selected_model_type: str = ""

    evaluation_metrics: dict[str, float] = field(
        default_factory=dict
    )

    error_message: str | None = None

    @classmethod
    def from_result(
        cls,
        run_id: str,
        result: EvolutionResult,
        started_at: str,
    ) -> "EvolutionReport":
        """Create an evolution report from an evolution result."""

        if not isinstance(result, EvolutionResult):
            raise TypeError("Expected EvolutionResult.")

        return cls(
            run_id=run_id,
            model_id=result.model_id,
            status=result.status,
            started_at=started_at,
            completed_at=datetime.now(UTC).isoformat(),
            evolution_triggered=result.evolution_triggered,
            drift_detected=result.drift_detected,
            reason=result.reason,
            previous_model_version=result.previous_model_version,
            candidate_model_version=result.candidate_model_version,
            active_model_version=result.active_model_version,
            selected_model_type=result.selected_model_type,
            evaluation_metrics=dict(result.evaluation_metrics),
            error_message=result.error_message,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the report into a JSON-compatible dictionary."""

        report_data = asdict(self)
        report_data["status"] = self.status.value

        return report_data
