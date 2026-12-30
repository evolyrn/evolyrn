
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any

import pandas as pd

from evolyrn.data.preprocessing.data_cleaner import CleaningRules
from evolyrn.data.preprocessing.data_encoder import EncodingRules
from evolyrn.data.preprocessing.data_scaler import ScalingRules
from evolyrn.evaluation.model_evaluator import ModelEvaluationRules
from evolyrn.observation.drift_detection.drift_detector import (
    DriftDetectionResult,
    DriftDetectionRules,
)
from evolyrn.preparation.feature_preparer import FeaturePreparationRules
from evolyrn.selection.model_selector import ModelSelectionRules
from evolyrn.training.model_trainer import ModelTrainingRules


class EvolutionStatus(str, Enum):
    """Represents the lifecycle status of an evolution run."""

    PENDING = "pending"
    VALIDATING = "validating"
    OBSERVING = "observing"
    DETECTING_DRIFT = "detecting_drift"
    AWAITING_LABELS = "awaiting_labels"
    TRAINING = "training"
    EVALUATING = "evaluating"
    SELECTING = "selecting"
    PROMOTING = "promoting"
    COMPLETED = "completed"
    REJECTED = "rejected"
    SKIPPED = "skipped"
    BLOCKED = "blocked"
    FAILED = "failed"


INTERMEDIATE_EVOLUTION_STATUSES: frozenset[EvolutionStatus] = frozenset(
    {
        EvolutionStatus.PENDING,
        EvolutionStatus.VALIDATING,
        EvolutionStatus.OBSERVING,
        EvolutionStatus.DETECTING_DRIFT,
        EvolutionStatus.TRAINING,
        EvolutionStatus.EVALUATING,
        EvolutionStatus.SELECTING,
        EvolutionStatus.PROMOTING,
    }
)

TERMINAL_EVOLUTION_STATUSES: frozenset[EvolutionStatus] = frozenset(
    {
        EvolutionStatus.AWAITING_LABELS,
        EvolutionStatus.COMPLETED,
        EvolutionStatus.REJECTED,
        EvolutionStatus.SKIPPED,
        EvolutionStatus.BLOCKED,
        EvolutionStatus.FAILED,
    }
)

ALLOWED_EVOLUTION_TRANSITIONS: dict[EvolutionStatus, frozenset[EvolutionStatus]] = {
    EvolutionStatus.PENDING: frozenset(
        {
            EvolutionStatus.VALIDATING,
            EvolutionStatus.BLOCKED,
            EvolutionStatus.FAILED,
        }
    ),
    EvolutionStatus.VALIDATING: frozenset(
        {
            EvolutionStatus.OBSERVING,
            EvolutionStatus.DETECTING_DRIFT,
            EvolutionStatus.BLOCKED,
            EvolutionStatus.FAILED,
        }
    ),
    EvolutionStatus.OBSERVING: frozenset(
        {
            EvolutionStatus.DETECTING_DRIFT,
            EvolutionStatus.AWAITING_LABELS,
            EvolutionStatus.TRAINING,
            EvolutionStatus.SKIPPED,
            EvolutionStatus.BLOCKED,
            EvolutionStatus.FAILED,
        }
    ),
    EvolutionStatus.DETECTING_DRIFT: frozenset(
        {
            EvolutionStatus.AWAITING_LABELS,
            EvolutionStatus.TRAINING,
            EvolutionStatus.SKIPPED,
            EvolutionStatus.BLOCKED,
            EvolutionStatus.FAILED,
        }
    ),
    EvolutionStatus.TRAINING: frozenset(
        {
            EvolutionStatus.EVALUATING,
            EvolutionStatus.BLOCKED,
            EvolutionStatus.FAILED,
        }
    ),
    EvolutionStatus.EVALUATING: frozenset(
        {
            EvolutionStatus.SELECTING,
            EvolutionStatus.BLOCKED,
            EvolutionStatus.FAILED,
        }
    ),
    EvolutionStatus.SELECTING: frozenset(
        {
            EvolutionStatus.PROMOTING,
            EvolutionStatus.REJECTED,
            EvolutionStatus.BLOCKED,
            EvolutionStatus.FAILED,
        }
    ),
    EvolutionStatus.PROMOTING: frozenset(
        {
            EvolutionStatus.COMPLETED,
            EvolutionStatus.REJECTED,
            EvolutionStatus.FAILED,
        }
    ),
    EvolutionStatus.AWAITING_LABELS: frozenset(),
    EvolutionStatus.COMPLETED: frozenset(),
    EvolutionStatus.REJECTED: frozenset(),
    EvolutionStatus.SKIPPED: frozenset(),
    EvolutionStatus.BLOCKED: frozenset(),
    EvolutionStatus.FAILED: frozenset(),
}


def is_terminal_status(status: EvolutionStatus) -> bool:
    """Return True if the given evolution status is terminal."""
    if not isinstance(status, EvolutionStatus):
        raise TypeError("Expected EvolutionStatus.")
    return status in TERMINAL_EVOLUTION_STATUSES


def validate_status_transition(
    current: EvolutionStatus,
    next_status: EvolutionStatus,
) -> EvolutionStatus:
    """Validate and return the next lifecycle status."""
    if not isinstance(current, EvolutionStatus) or not isinstance(
        next_status, EvolutionStatus
    ):
        raise TypeError("Expected EvolutionStatus values.")
    allowed = ALLOWED_EVOLUTION_TRANSITIONS.get(current, frozenset())
    if next_status not in allowed:
        raise ValueError(
            f"Invalid evolution status transition from '{current.value}' "
            f"to '{next_status.value}'."
        )
    return next_status


@dataclass
class EvolutionRequest:
    """
    Contains all information required to initiate
    a model evolution process.

    MVP supports one model per evolution request.
    """

    model_id: str

    reference_data: pd.DataFrame
    current_data: pd.DataFrame

    target_column: str

    training_rules: ModelTrainingRules | None = None
    evaluation_rules: ModelEvaluationRules | None = None
    selection_rules: ModelSelectionRules | None = None

    reference_model_version: int | None = None

    # Optional temporal and context metadata.
    timestamp_column: str | None = None
    reference_window: tuple[str, str] | None = None
    current_window: tuple[str, str] | None = None
    context_columns: list[str] = field(default_factory=list)
    allow_unlabeled_observation: bool = True

    # Optional preprocessing configuration. Defaults support numeric features;
    # categorical features can be configured through encoding_rules.
    feature_rules: FeaturePreparationRules | None = None
    cleaning_rules: CleaningRules = field(default_factory=CleaningRules)
    encoding_rules: EncodingRules = field(default_factory=EncodingRules)
    scaling_rules: ScalingRules = field(default_factory=ScalingRules)
    drift_rules: DriftDetectionRules = field(default_factory=DriftDetectionRules)

    def __post_init__(self) -> None:
        """Validate optional temporal, window, and context metadata."""
        if self.timestamp_column is not None and (
            not isinstance(self.timestamp_column, str)
            or not self.timestamp_column.strip()
        ):
            raise ValueError(
                "timestamp_column must be None or a non-empty string."
            )

        for window_name, window in (
            ("reference_window", self.reference_window),
            ("current_window", self.current_window),
        ):
            if window is not None:
                if not isinstance(window, tuple) or len(window) != 2:
                    raise ValueError(
                        f"{window_name} must be a two-element tuple of strings."
                    )
                if not all(
                    isinstance(item, str) and item.strip() for item in window
                ):
                    raise ValueError(
                        f"{window_name} elements must be non-empty strings."
                    )

        if not isinstance(self.context_columns, list):
            raise TypeError("context_columns must be a list of strings.")
        if not all(
            isinstance(col, str) and col.strip() for col in self.context_columns
        ):
            raise ValueError(
                "context_columns must contain non-empty strings."
            )
        if len(self.context_columns) != len(set(self.context_columns)):
            raise ValueError("context_columns cannot contain duplicates.")

        if not isinstance(self.allow_unlabeled_observation, bool):
            raise TypeError("allow_unlabeled_observation must be a boolean.")


@dataclass
class EvolutionResult:
    """
    Contains the outcome of a model evolution process.
    """

    model_id: str = ""
    run_id: str = ""

    status: EvolutionStatus = EvolutionStatus.PENDING

    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    completed_at: str | None = None

    evolution_triggered: bool = False
    drift_detected: bool = False
    labels_available: bool = False

    reason: str = ""

    previous_model_version: int | None = None
    candidate_model_version: int | None = None
    active_model_version: int | None = None

    selected_model_type: str = ""

    drift_result: DriftDetectionResult | None = None

    # Separated observation vs. evaluation evidence.
    incumbent_metrics: dict[str, float] = field(default_factory=dict)
    candidate_metrics: dict[str, float] = field(default_factory=dict)
    metric_deltas: dict[str, float] = field(default_factory=dict)
    evaluation_metrics: dict[str, float] = field(default_factory=dict)

    window_metadata: dict[str, Any] = field(default_factory=dict)

    error_message: str | None = None

    def transition_to(self, next_status: EvolutionStatus) -> EvolutionStatus:
        """Transition this result to a valid next lifecycle status."""
        validated = validate_status_transition(self.status, next_status)
        self.status = validated
        if is_terminal_status(validated) and self.completed_at is None:
            self.completed_at = datetime.now(UTC).isoformat()
        return validated
