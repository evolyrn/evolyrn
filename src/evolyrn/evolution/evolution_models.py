
from dataclasses import dataclass, field
from enum import Enum

import pandas as pd

from evolyrn.evaluation.model_evaluator import ModelEvaluationRules
from evolyrn.observation.drift_detection.drift_detector import (
    DriftDetectionResult,
)
from evolyrn.selection.model_selector import ModelSelectionRules
from evolyrn.training.model_trainer import ModelTrainingRules


class EvolutionStatus(str, Enum):
    """Represents the lifecycle status of an evolution run."""

    PENDING = "pending"
    VALIDATING = "validating"
    DETECTING_DRIFT = "detecting_drift"
    TRAINING = "training"
    EVALUATING = "evaluating"
    SELECTING = "selecting"
    PROMOTING = "promoting"
    COMPLETED = "completed"
    REJECTED = "rejected"
    SKIPPED = "skipped"
    FAILED = "failed"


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

    training_rules: ModelTrainingRules
    evaluation_rules: ModelEvaluationRules
    selection_rules: ModelSelectionRules

    reference_model_version: int | None = None


@dataclass
class EvolutionResult:
    """
    Contains the outcome of a model evolution process.
    """

    model_id: str = ""

    status: EvolutionStatus = EvolutionStatus.PENDING

    evolution_triggered: bool = False
    drift_detected: bool = False

    reason: str = ""

    previous_model_version: int | None = None
    candidate_model_version: int | None = None
    active_model_version: int | None = None

    selected_model_type: str = ""

    drift_result: DriftDetectionResult | None = None

    evaluation_metrics: dict[str, float] = field(
        default_factory=dict
    )

    error_message: str | None = None
