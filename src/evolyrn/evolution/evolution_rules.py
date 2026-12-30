
import math
from dataclasses import dataclass


@dataclass
class EvolutionRules:
    """
    Configurable policies governing the model evolution process.

    MVP supports full retraining only.
    """

    # Evolution trigger configuration.
    drift_required: bool = True
    minimum_new_samples: int = 100

    # Model acceptance configuration.
    minimum_improvement: float = 0.02
    allow_model_downgrade: bool = False

    # Retraining strategy and lifecycle guards.
    evolution_strategy: str = "full_retraining"
    require_labels_for_training: bool = True
    preserve_time_order: bool = True

    def __post_init__(self) -> None:
        """Validate evolution configuration."""

        if not isinstance(self.drift_required, bool):
            raise TypeError("drift_required must be a boolean.")

        if (
            isinstance(self.minimum_new_samples, bool)
            or not isinstance(self.minimum_new_samples, int)
        ):
            raise TypeError("minimum_new_samples must be an integer.")

        if self.minimum_new_samples < 1:
            raise ValueError(
                "minimum_new_samples must be at least 1."
            )

        if isinstance(self.minimum_improvement, bool) or not isinstance(
            self.minimum_improvement,
            (int, float),
        ):
            raise TypeError(
                "minimum_improvement must be numeric."
            )

        if not math.isfinite(self.minimum_improvement):
            raise ValueError(
                "minimum_improvement must be finite."
            )

        if self.minimum_improvement < 0:
            raise ValueError(
                "minimum_improvement cannot be negative."
            )

        if not isinstance(self.allow_model_downgrade, bool):
            raise TypeError(
                "allow_model_downgrade must be a boolean."
            )

        if not isinstance(self.require_labels_for_training, bool):
            raise TypeError(
                "require_labels_for_training must be a boolean."
            )

        if not isinstance(self.preserve_time_order, bool):
            raise TypeError(
                "preserve_time_order must be a boolean."
            )

        if self.evolution_strategy != "full_retraining":
            raise ValueError(
                "Currently, only 'full_retraining' is supported."
            )
