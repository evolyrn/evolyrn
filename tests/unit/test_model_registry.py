import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from evolyrn.registry.model_registry import ModelRegistry


@pytest.fixture
def trained_model():
    """Create a small trained classification model."""
    X = np.array(
        [
            [1, 2],
            [2, 3],
            [3, 4],
            [6, 7],
            [7, 8],
            [8, 9],
        ]
    )
    y = np.array([0, 0, 0, 1, 1, 1])

    model = LogisticRegression()
    model.fit(X, y)

    return model


@pytest.fixture
def registry(tmp_path):
    """Create an isolated temporary model registry."""
    return ModelRegistry(registry_path=tmp_path / "model_registry")


@pytest.fixture
def registered_model(registry, trained_model):
    """Register a model for tests that need an existing version."""
    return registry.register_model(
        model=trained_model,
        model_type="LogisticRegression",
        model_id="customer_churn",
        metrics={"accuracy": 0.95, "f1_score": 0.93},
        preprocessing_state={
            "scaler": {
                "strategy": "standard",
                "mean": [4.5, 5.5],
                "scale": [2.5, 2.5],
            }
        },
        metadata={"dataset": "customer_data_v1"},
    )


def test_register_model_creates_first_version(
    registry,
    trained_model,
):
    registered = registry.register_model(
        model=trained_model,
        model_type="LogisticRegression",
        model_id="customer_churn",
        metrics={"accuracy": 0.95},
    )

    assert registered.model_id == "customer_churn"
    assert registered.version == 1
    assert registered.model_type == "LogisticRegression"
    assert registered.status == "candidate"

    assert (registry.registry_path / "customer_churn" / "v1" / "model.joblib").is_file()
    assert (
        registry.registry_path / "customer_churn" / "v1" / "metadata.json"
    ).is_file()


def test_register_model_increments_version(
    registry,
    trained_model,
):
    first = registry.register_model(
        model=trained_model,
        model_type="LogisticRegression",
        model_id="customer_churn",
        metrics={"accuracy": 0.90},
    )

    second = registry.register_model(
        model=trained_model,
        model_type="LogisticRegression",
        model_id="customer_churn",
        metrics={"accuracy": 0.95},
    )

    assert first.version == 1
    assert second.version == 2


def test_load_model_preserves_predictions(
    registry,
    trained_model,
    registered_model,
):
    X = np.array(
        [
            [2, 3],
            [7, 8],
        ]
    )

    original_predictions = trained_model.predict(X)

    loaded_model = registry.get_model(
        model_id="customer_churn",
        version=registered_model.version,
    )

    loaded_predictions = loaded_model.predict(X)

    np.testing.assert_array_equal(
        original_predictions,
        loaded_predictions,
    )


def test_get_metadata_returns_registered_information(
    registry,
    registered_model,
):
    metadata = registry.get_metadata(
        model_id="customer_churn",
        version=1,
    )

    assert metadata.model_id == "customer_churn"
    assert metadata.version == 1
    assert metadata.model_type == "LogisticRegression"
    assert metadata.metrics["accuracy"] == 0.95
    assert metadata.metadata["dataset"] == "customer_data_v1"
    assert metadata.preprocessing_state["scaler"]["strategy"] == "standard"


def test_list_models_returns_all_versions(
    registry,
    trained_model,
):
    for accuracy in (0.90, 0.95):
        registry.register_model(
            model=trained_model,
            model_type="LogisticRegression",
            model_id="customer_churn",
            metrics={"accuracy": accuracy},
        )

    registry.register_model(
        model=trained_model,
        model_type="LogisticRegression",
        model_id="fraud_detection",
        metrics={"accuracy": 0.92},
    )

    all_models = registry.list_models()

    assert len(all_models) == 3
    assert [
        model.version for model in all_models if model.model_id == "customer_churn"
    ] == [1, 2]

    churn_models = registry.list_models("customer_churn")

    assert len(churn_models) == 2
    assert all(model.model_id == "customer_churn" for model in churn_models)


def test_activating_new_version_retires_previous_version(
    registry,
    trained_model,
):
    registry.register_model(
        model=trained_model,
        model_type="LogisticRegression",
        model_id="customer_churn",
        metrics={"accuracy": 0.90},
    )

    registry.register_model(
        model=trained_model,
        model_type="LogisticRegression",
        model_id="customer_churn",
        metrics={"accuracy": 0.96},
    )

    registry.update_status("customer_churn", 1, "active")
    registry.update_status("customer_churn", 2, "active")

    version_1 = registry.get_metadata("customer_churn", 1)
    version_2 = registry.get_metadata("customer_churn", 2)

    assert version_1.status == "retired"
    assert version_2.status == "active"


def test_invalid_model_id_is_rejected(
    registry,
    trained_model,
):
    with pytest.raises(ValueError, match="model_id"):
        registry.register_model(
            model=trained_model,
            model_type="LogisticRegression",
            model_id="../invalid",
            metrics={"accuracy": 0.95},
        )


def test_invalid_status_is_rejected(
    registry,
    trained_model,
):
    with pytest.raises(ValueError, match="Invalid status"):
        registry.register_model(
            model=trained_model,
            model_type="LogisticRegression",
            model_id="customer_churn",
            metrics={"accuracy": 0.95},
            status="production",
        )


def test_non_numeric_metric_is_rejected(
    registry,
    trained_model,
):
    with pytest.raises(TypeError, match="must be numeric"):
        registry.register_model(
            model=trained_model,
            model_type="LogisticRegression",
            model_id="customer_churn",
            metrics={"accuracy": "high"},
        )


def test_non_serializable_preprocessing_state_is_rejected(
    registry,
    trained_model,
):
    with pytest.raises(ValueError, match="JSON-serializable"):
        registry.register_model(
            model=trained_model,
            model_type="LogisticRegression",
            model_id="customer_churn",
            metrics={"accuracy": 0.95},
            preprocessing_state={"invalid": object()},
        )


def test_missing_model_version_raises_error(registry):
    with pytest.raises(FileNotFoundError, match="was not found"):
        registry.get_model(
            model_id="customer_churn",
            version=99,
        )


def test_missing_metadata_raises_error(registry):
    with pytest.raises(FileNotFoundError, match="was not found"):
        registry.get_metadata(
            model_id="customer_churn",
            version=99,
        )
