
from dataclasses import dataclass

from evolyrn.evolution.evolution_rules import EvolutionRules
from evolyrn.observation.drift_detection.drift_detector import (
    DriftDetectionResult,
)


@dataclass
class EvolutionDecision:
    """Contains the outcome of an evolution decision."""

    should_evolve: bool
    drift_detected: bool
    new_samples: int
    reason: str


class EvolutionStrategy:
    """
    Determines whether a model evolution process should begin.

    MVP decision factors:
    - Drift detection result
    - Minimum number of incoming samples
    - Configured evolution rules
    """

    def __init__(self, rules: EvolutionRules):
        if not isinstance(rules, EvolutionRules):
            raise TypeError("Expected EvolutionRules configuration.")

        self.rules = rules

    def decide(
        self,
        drift_result: DriftDetectionResult,
        new_samples: int,
    ) -> EvolutionDecision:
        """
        Decide whether model evolution should proceed.

        Returns a structured decision with an explanation.
        """

        if not isinstance(drift_result, DriftDetectionResult):
            raise TypeError(
                "Expected DriftDetectionResult for drift_result."
            )

        if isinstance(new_samples, bool) or not isinstance(
            new_samples, int
        ):
            raise TypeError("new_samples must be an integer.")

        if new_samples < 0:
            raise ValueError("new_samples cannot be negative.")

        drift_detected = drift_result.overall_drift_detected

        # Check minimum incoming data requirement.
        if new_samples < self.rules.minimum_new_samples:
            return EvolutionDecision(
                should_evolve=False,
                drift_detected=drift_detected,
                new_samples=new_samples,
                reason=(
                    f"Insufficient new samples: received {new_samples}, "
                    f"but at least {self.rules.minimum_new_samples} "
                    "are required."
                ),
            )

        # Check whether drift is required.
        if self.rules.drift_required and not drift_detected:
            return EvolutionDecision(
                should_evolve=False,
                drift_detected=False,
                new_samples=new_samples,
                reason=(
                    "Evolution skipped because no data drift "
                    "was detected."
                ),
            )

        # All configured trigger conditions are satisfied.
        return EvolutionDecision(
            should_evolve=True,
            drift_detected=drift_detected,
            new_samples=new_samples,
            reason=(
                "Evolution triggered. Incoming data satisfies "
                "the configured evolution requirements."
            ),
        )
