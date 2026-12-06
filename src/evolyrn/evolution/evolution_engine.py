"""Orchestrate one complete tabular model evolution run."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pandas as pd
from sklearn.model_selection import train_test_split

from evolyrn.evaluation.model_evaluator import evaluate_model
from evolyrn.evolution.evolution_models import (
    EvolutionRequest,
    EvolutionResult,
    EvolutionStatus,
)
from evolyrn.evolution.evolution_rules import EvolutionRules
from evolyrn.evolution.evolution_strategy import EvolutionStrategy
from evolyrn.observation.drift_detection.drift_detector import (
    DataDriftDetector,
    DriftDetectionRules,
)
from evolyrn.preparation.feature_preparer import (
    FeaturePreparationRules,
    prepare_features,
)
from evolyrn.preparation.preprocessing_pipeline import UnifiedPreprocessingPipeline
from evolyrn.registry.model_registry import ModelRegistry
from evolyrn.selection.model_selector import (
    ModelSelectionCandidate,
    select_best_model,
)
from evolyrn.training.model_trainer import train_model_on_split


class ModelEvolutionEngine:
    """Run drift checks, retraining, evaluation, and model promotion."""

    def __init__(
        self,
        registry: ModelRegistry,
        rules: EvolutionRules | None = None,
    ) -> None:
        if not isinstance(registry, ModelRegistry):
            raise TypeError("Expected a ModelRegistry instance.")
        self.registry = registry
        self.rules = rules or EvolutionRules()
        if not isinstance(self.rules, EvolutionRules):
            raise TypeError("Expected EvolutionRules configuration.")

    @staticmethod
    def _validate_request(request: EvolutionRequest) -> None:
        if not isinstance(request, EvolutionRequest):
            raise TypeError("Expected EvolutionRequest.")
        if not isinstance(request.model_id, str) or not request.model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        for name, data in (
            ("reference_data", request.reference_data),
            ("current_data", request.current_data),
        ):
            if not isinstance(data, pd.DataFrame):
                raise TypeError(f"{name} must be a Pandas DataFrame.")
            if data.empty:
                raise ValueError(f"{name} cannot be empty.")
            if not data.columns.is_unique:
                raise ValueError(f"{name} must have unique column names.")
        if list(request.reference_data.columns) != list(request.current_data.columns):
            raise ValueError(
                "Reference and current data must have matching columns and order."
            )
        if request.target_column not in request.reference_data.columns:
            raise ValueError("target_column must exist in both datasets.")
        if request.reference_data[request.target_column].isna().any():
            raise ValueError("Reference target contains missing values.")
        if request.current_data[request.target_column].isna().any():
            raise ValueError("Current target contains missing values.")
        if request.training_rules.task_type != request.evaluation_rules.task_type:
            raise ValueError("Training and evaluation task types must match.")
        if request.training_rules.task_type != request.selection_rules.task_type:
            raise ValueError("Training and selection task types must match.")

    @staticmethod
    def _pipeline(request: EvolutionRequest) -> UnifiedPreprocessingPipeline:
        feature_rules = request.feature_rules or FeaturePreparationRules(
            target_column=request.target_column
        )
        if feature_rules.target_column != request.target_column:
            raise ValueError("Feature preparation target must match target_column.")
        return UnifiedPreprocessingPipeline(
            feature_rules=feature_rules,
            cleaning_rules=request.cleaning_rules,
            encoding_rules=request.encoding_rules,
            scaling_rules=request.scaling_rules,
        )

    @staticmethod
    def _metric_direction(metric_name: str) -> int:
        """Return +1 for higher-is-better metrics and -1 for losses."""
        return (
            1
            if metric_name
            in {"accuracy", "precision", "recall", "f1_score", "r2_score"}
            else -1
        )

    def run(self, request: EvolutionRequest) -> EvolutionResult:
        """Execute a single evolution cycle and return its auditable outcome.

        Both datasets must contain labels. The candidate is trained on the
        reference data plus the training portion of current data, then scored
        on a holdout drawn only from current data.
        """
        run_id = str(uuid4())
        result = EvolutionResult(
            model_id=getattr(request, "model_id", ""),
            run_id=run_id,
        )
        try:
            result.status = EvolutionStatus.VALIDATING
            self._validate_request(request)
            result.previous_model_version = request.reference_model_version

            if result.previous_model_version is None:
                active = [
                    item
                    for item in self.registry.list_models(request.model_id)
                    if item.status == "active"
                ]
                if active:
                    result.previous_model_version = max(
                        active, key=lambda item: item.version
                    ).version
            result.active_model_version = result.previous_model_version

            feature_rules = request.feature_rules or FeaturePreparationRules(
                target_column=request.target_column
            )
            selected_features = list(
                prepare_features(request.reference_data, feature_rules).X.columns
            )
            drift_columns = request.drift_rules.feature_columns
            if drift_columns is None:
                drift_columns = selected_features
            invalid_drift_columns = set(drift_columns) - set(selected_features)
            if invalid_drift_columns:
                raise ValueError(
                    "Drift features must be selected model features: "
                    f"{sorted(invalid_drift_columns)}"
                )
            detector = DataDriftDetector(
                DriftDetectionRules(
                    significance_level=request.drift_rules.significance_level,
                    feature_columns=list(drift_columns),
                )
            )
            result.status = EvolutionStatus.DETECTING_DRIFT
            result.drift_result = detector.detect(
                request.reference_data.loc[:, drift_columns],
                request.current_data.loc[:, drift_columns],
            )

            decision = EvolutionStrategy(self.rules).decide(
                result.drift_result, len(request.current_data)
            )
            result.drift_detected = decision.drift_detected
            result.reason = decision.reason
            if result.drift_detected:
                result.reason += (
                    " Drifted features: "
                    + ", ".join(result.drift_result.drifted_features)
                    + "."
                )
            if not decision.should_evolve:
                result.status = EvolutionStatus.SKIPPED
                return result
            result.evolution_triggered = True

            # Keep the newest distribution represented in both training and
            # validation, while reserving the validation rows from fitting.
            current_train, current_test = train_test_split(
                request.current_data.copy(deep=True),
                test_size=request.training_rules.test_size,
                random_state=request.training_rules.random_state,
                stratify=(
                    request.current_data[request.target_column]
                    if request.training_rules.task_type == "classification"
                    else None
                ),
            )
            training_data = pd.concat(
                [request.reference_data, current_train], ignore_index=True
            )
            training_data = training_data.reset_index(drop=True)
            current_test = current_test.reset_index(drop=True)

            pipeline = self._pipeline(request)
            pipeline.fit(training_data)
            prepared_train = pipeline.transform(training_data)
            prepared_test = pipeline.transform(current_test)

            result.status = EvolutionStatus.TRAINING
            trained = train_model_on_split(
                X_train=prepared_train.X,
                X_test=prepared_test.X,
                y_train=prepared_train.y,
                y_test=prepared_test.y,
                rules=request.training_rules,
            )
            result.status = EvolutionStatus.EVALUATING
            candidate_evaluation = evaluate_model(
                trained.model,
                trained.X_test,
                trained.y_test,
                request.evaluation_rules,
            ).report
            selection = select_best_model(
                [
                    ModelSelectionCandidate(
                        model_type=request.training_rules.model_type,
                        model=trained.model,
                        evaluation_report=candidate_evaluation,
                    )
                ],
                request.selection_rules,
            )
            metric_name = selection.metric_name
            candidate_score = selection.selected_score

            baseline_score = None
            if result.previous_model_version is not None:
                previous_metadata = self.registry.get_metadata(
                    request.model_id, result.previous_model_version
                )
                previous_model = self.registry.get_model(
                    request.model_id, result.previous_model_version
                )
                previous_pipeline = self._pipeline(request)
                previous_pipeline.set_state(previous_metadata.preprocessing_state)
                baseline_data = previous_pipeline.transform(current_test)
                comparable_indexes = prepared_test.X.index.intersection(
                    baseline_data.X.index
                )
                if comparable_indexes.empty:
                    raise ValueError(
                        "Candidate and active model preprocessing produced no common evaluation rows."
                    )
                candidate_evaluation = evaluate_model(
                    trained.model,
                    prepared_test.X.loc[comparable_indexes],
                    prepared_test.y.loc[comparable_indexes],
                    request.evaluation_rules,
                ).report
                candidate_score = getattr(candidate_evaluation, metric_name)
                baseline_score = getattr(
                    evaluate_model(
                        previous_model,
                        baseline_data.X.loc[comparable_indexes],
                        baseline_data.y.loc[comparable_indexes],
                        request.evaluation_rules,
                    ).report,
                    metric_name,
                )

            direction = self._metric_direction(metric_name)
            improvement = (
                None
                if baseline_score is None
                else direction * (float(candidate_score) - float(baseline_score))
            )
            accepted = (
                baseline_score is None
                or self.rules.allow_model_downgrade
                or improvement >= self.rules.minimum_improvement
            )

            result.status = EvolutionStatus.SELECTING
            result.selected_model_type = selection.selected_model_type
            result.evaluation_metrics = {
                metric_name: float(candidate_score),
                **(
                    {"baseline_" + metric_name: float(baseline_score)}
                    if baseline_score is not None
                    else {}
                ),
                **(
                    {"improvement": float(improvement)}
                    if improvement is not None
                    else {}
                ),
            }
            result.reason = (
                f"Candidate improved {metric_name} by {improvement:.6g}; "
                f"acceptance threshold is "
                f"{self.rules.minimum_improvement:.6g}."
                if baseline_score is not None
                else "Candidate evaluated successfully; no previous version was "
                "available for comparison."
            )
            if result.drift_detected:
                result.reason += (
                    " Drifted features: "
                    + ", ".join(result.drift_result.drifted_features)
                    + "."
                )

            result.status = EvolutionStatus.PROMOTING
            registered = self.registry.register_model(
                model=trained.model,
                model_type=request.training_rules.model_type,
                model_id=request.model_id,
                metrics=result.evaluation_metrics,
                preprocessing_state=pipeline.get_state(),
                metadata={
                    "run_id": run_id,
                    "target_column": request.target_column,
                    "drifted_features": result.drift_result.drifted_features,
                    "training_rows": len(training_data),
                    "evaluation_rows": len(prepared_test.X),
                    "created_at": datetime.now(UTC).isoformat(),
                },
                status="candidate" if accepted else "retired",
            )
            result.candidate_model_version = registered.version
            if accepted:
                self.registry.update_status(
                    request.model_id, registered.version, "active"
                )
                result.active_model_version = registered.version
                result.status = EvolutionStatus.COMPLETED
                if baseline_score is not None:
                    result.reason += " Candidate promoted."
            else:
                result.active_model_version = result.previous_model_version
                result.status = EvolutionStatus.REJECTED
                result.reason += (
                    " Candidate retained as a retired version; active model unchanged."
                )
            return result
        except Exception as exc:
            result.status = EvolutionStatus.FAILED
            result.error_message = f"{type(exc).__name__}: {exc}"
            result.reason = "Evolution run failed before completion."
            return result
