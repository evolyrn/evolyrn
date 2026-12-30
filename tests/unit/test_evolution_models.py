import pandas as pd
import pytest

from evolyrn.evaluation.model_evaluator import ModelEvaluationRules
from evolyrn.evolution import (
    ALLOWED_EVOLUTION_TRANSITIONS,
    INTERMEDIATE_EVOLUTION_STATUSES,
    TERMINAL_EVOLUTION_STATUSES,
    EvolutionRequest,
    EvolutionResult,
    EvolutionStatus,
    is_terminal_status,
    validate_status_transition,
)
from evolyrn.selection.model_selector import ModelSelectionRules
from evolyrn.training.model_trainer import ModelTrainingRules


def test_status_partition_covers_all_statuses():
    all_statuses = set(EvolutionStatus)
    assert INTERMEDIATE_EVOLUTION_STATUSES | TERMINAL_EVOLUTION_STATUSES == all_statuses
    assert INTERMEDIATE_EVOLUTION_STATUSES & TERMINAL_EVOLUTION_STATUSES == set()
    assert set(ALLOWED_EVOLUTION_TRANSITIONS.keys()) == all_statuses


def test_terminal_statuses_have_no_outgoing_transitions():
    for status in TERMINAL_EVOLUTION_STATUSES:
        assert is_terminal_status(status) is True
        assert ALLOWED_EVOLUTION_TRANSITIONS[status] == frozenset()

    for status in INTERMEDIATE_EVOLUTION_STATUSES:
        assert is_terminal_status(status) is False


def test_is_terminal_status_rejects_non_enum():
    with pytest.raises(TypeError):
        is_terminal_status("completed")  # type: ignore[arg-type]


def test_validate_status_transition_allows_valid_paths():
    assert (
        validate_status_transition(EvolutionStatus.PENDING, EvolutionStatus.VALIDATING)
        == EvolutionStatus.VALIDATING
    )
    assert (
        validate_status_transition(
            EvolutionStatus.OBSERVING, EvolutionStatus.AWAITING_LABELS
        )
        == EvolutionStatus.AWAITING_LABELS
    )
    assert (
        validate_status_transition(EvolutionStatus.PROMOTING, EvolutionStatus.COMPLETED)
        == EvolutionStatus.COMPLETED
    )


def test_validate_status_transition_rejects_invalid_paths():
    with pytest.raises(ValueError, match="Invalid evolution status transition"):
        validate_status_transition(EvolutionStatus.PENDING, EvolutionStatus.COMPLETED)

    with pytest.raises(ValueError, match="Invalid evolution status transition"):
        validate_status_transition(
            EvolutionStatus.COMPLETED, EvolutionStatus.VALIDATING
        )

    with pytest.raises(TypeError):
        validate_status_transition("pending", EvolutionStatus.VALIDATING)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        validate_status_transition(EvolutionStatus.PENDING, "validating")  # type: ignore[arg-type]


def test_observing_to_detecting_drift_is_one_way():
    assert (
        validate_status_transition(
            EvolutionStatus.OBSERVING, EvolutionStatus.DETECTING_DRIFT
        )
        == EvolutionStatus.DETECTING_DRIFT
    )
    with pytest.raises(ValueError, match="Invalid evolution status transition"):
        validate_status_transition(
            EvolutionStatus.DETECTING_DRIFT, EvolutionStatus.OBSERVING
        )


def test_evolution_result_transition_to_sets_completed_at_on_terminal():
    result = EvolutionResult(model_id="churn", run_id="run-1")
    assert result.status == EvolutionStatus.PENDING
    assert result.completed_at is None

    result.transition_to(EvolutionStatus.VALIDATING)
    assert result.status == EvolutionStatus.VALIDATING
    assert result.completed_at is None

    result.transition_to(EvolutionStatus.OBSERVING)
    result.transition_to(EvolutionStatus.AWAITING_LABELS)
    assert result.status == EvolutionStatus.AWAITING_LABELS
    assert result.completed_at is not None

    recorded_completed_at = result.completed_at
    with pytest.raises(ValueError, match="Invalid evolution status transition"):
        result.transition_to(EvolutionStatus.TRAINING)
    assert result.status == EvolutionStatus.AWAITING_LABELS
    assert result.completed_at == recorded_completed_at


def test_evolution_result_preserves_existing_completed_at():
    preset_time = "2026-12-30T08:00:00+00:00"
    result = EvolutionResult(
        model_id="churn",
        run_id="run-1",
        status=EvolutionStatus.PROMOTING,
        completed_at=preset_time,
    )
    result.transition_to(EvolutionStatus.COMPLETED)
    assert result.completed_at == preset_time


def test_mutable_default_factory_isolation():
    r1 = EvolutionResult(model_id="m1", run_id="r1")
    r2 = EvolutionResult(model_id="m2", run_id="r2")
    r1.incumbent_metrics["f1_score"] = 0.8
    r1.candidate_metrics["f1_score"] = 0.9
    r1.metric_deltas["f1_score"] = 0.1
    r1.evaluation_metrics["f1_score"] = 0.9
    r1.window_metadata["window"] = "w1"
    assert r2.incumbent_metrics == {}
    assert r2.candidate_metrics == {}
    assert r2.metric_deltas == {}
    assert r2.evaluation_metrics == {}
    assert r2.window_metadata == {}

    df = pd.DataFrame({"x": [1.0, 2.0], "y": [0, 1]})
    req1 = EvolutionRequest(
        model_id="m1", reference_data=df, current_data=df, target_column="y"
    )
    req2 = EvolutionRequest(
        model_id="m2", reference_data=df, current_data=df, target_column="y"
    )
    req1.context_columns.append("region")
    assert req2.context_columns == []


def test_evolution_request_supports_observation_and_full_configs():
    df = pd.DataFrame({"x": [1.0, 2.0], "y": [0, 1]})

    observe_request = EvolutionRequest(
        model_id="churn",
        reference_data=df,
        current_data=df[["x"]],
        target_column="y",
        timestamp_column="ts",
        reference_window=("2026-01-01", "2026-01-31"),
        current_window=("2026-02-01", "2026-02-28"),
        context_columns=["region"],
    )
    assert observe_request.training_rules is None
    assert observe_request.allow_unlabeled_observation is True
    assert observe_request.timestamp_column == "ts"

    full_request = EvolutionRequest(
        model_id="churn",
        reference_data=df,
        current_data=df,
        target_column="y",
        training_rules=ModelTrainingRules(
            task_type="classification", model_type="random_forest"
        ),
        evaluation_rules=ModelEvaluationRules(task_type="classification"),
        selection_rules=ModelSelectionRules(task_type="classification"),
    )
    assert full_request.training_rules is not None
    assert full_request.context_columns == []


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"timestamp_column": ""}, ValueError),
        ({"timestamp_column": "   "}, ValueError),
        ({"timestamp_column": 123}, ValueError),
        ({"reference_window": ("2026-01-01",)}, ValueError),
        ({"reference_window": ["2026-01-01", "2026-01-31"]}, ValueError),
        ({"current_window": ("2026-02-01", "")}, ValueError),
        ({"current_window": (1, 2)}, ValueError),
        ({"context_columns": "region"}, TypeError),
        ({"context_columns": ["region", ""]}, ValueError),
        ({"context_columns": ["region", "region"]}, ValueError),
        ({"allow_unlabeled_observation": "yes"}, TypeError),
    ],
)
def test_evolution_request_metadata_validation(kwargs, exc_type):
    df = pd.DataFrame({"x": [1.0, 2.0], "y": [0, 1]})
    with pytest.raises(exc_type):
        EvolutionRequest(
            model_id="churn",
            reference_data=df,
            current_data=df,
            target_column="y",
            **kwargs,
        )
