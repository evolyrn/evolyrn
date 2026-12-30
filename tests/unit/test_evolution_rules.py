import math

import pytest

from evolyrn.evolution import EvolutionRules


def test_evolution_rules_defaults():
    rules = EvolutionRules()
    assert rules.drift_required is True
    assert rules.minimum_new_samples == 100
    assert rules.minimum_improvement == 0.02
    assert rules.allow_model_downgrade is False
    assert rules.evolution_strategy == "full_retraining"
    assert rules.require_labels_for_training is True
    assert rules.preserve_time_order is True


def test_evolution_rules_boundary_values():
    rules = EvolutionRules(minimum_new_samples=1, minimum_improvement=0.0)
    assert rules.minimum_new_samples == 1
    assert rules.minimum_improvement == 0.0


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"drift_required": "yes"}, TypeError),
        ({"minimum_new_samples": True}, TypeError),
        ({"minimum_new_samples": 1.5}, TypeError),
        ({"minimum_new_samples": 0}, ValueError),
        ({"minimum_new_samples": -5}, ValueError),
        ({"minimum_improvement": False}, TypeError),
        ({"minimum_improvement": math.nan}, ValueError),
        ({"minimum_improvement": math.inf}, ValueError),
        ({"minimum_improvement": -0.01}, ValueError),
        ({"allow_model_downgrade": 1}, TypeError),
        ({"require_labels_for_training": "true"}, TypeError),
        ({"preserve_time_order": 0}, TypeError),
        ({"evolution_strategy": "incremental"}, ValueError),
    ],
)
def test_evolution_rules_validation(kwargs, exc_type):
    with pytest.raises(exc_type):
        EvolutionRules(**kwargs)
