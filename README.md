# evolyrn

Evolyrn is a Python toolkit for monitoring tabular data changes and managing
machine learning model evolution.

## Model evolution lifecycle

`ModelEvolutionEngine` connects drift detection, preprocessing, retraining,
evaluation, and model version promotion. Both the reference and current
datasets must include the target column so a candidate can be evaluated on
labeled current data.

```python
from evolyrn.evaluation.model_evaluator import ModelEvaluationRules
from evolyrn.evolution import EvolutionRequest, EvolutionRules, ModelEvolutionEngine
from evolyrn.registry.model_registry import ModelRegistry
from evolyrn.selection.model_selector import ModelSelectionRules
from evolyrn.training.model_trainer import ModelTrainingRules

engine = ModelEvolutionEngine(
    registry=ModelRegistry("artifacts/model_registry"),
    rules=EvolutionRules(minimum_new_samples=100),
)

result = engine.run(
    EvolutionRequest(
        model_id="customer_churn",
        reference_data=historical_labeled_data,
        current_data=new_labeled_data,
        target_column="churned",
        training_rules=ModelTrainingRules(
            task_type="classification",
            model_type="random_forest",
        ),
        evaluation_rules=ModelEvaluationRules(task_type="classification"),
        selection_rules=ModelSelectionRules(task_type="classification"),
    )
)
```

The engine uses a holdout from current data for evaluation. It trains on
reference data plus the remaining current data. The first evaluated model is
promoted when no active version exists. Later candidates are compared with
the active model on the same holdout and promoted only when they meet
`minimum_improvement` (unless downgrades are allowed). Preprocessing settings
can be provided on `EvolutionRequest`; categorical features need encoding
rules.

Current drift signals come from feature distributions in the supplied data.
External context such as market, policy, weather, or operational signals is
not ingested automatically yet.
