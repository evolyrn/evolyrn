
import pandas as pd
import pytest

from evolyrn.training.model_trainer import (
    ModelTrainingRules,
    train_model,
    train_model_on_split,
)


def create_classification_data():
    X = pd.DataFrame(
        {
            "age": range(40),
            "salary": range(30000, 70000, 1000),
        }
    )

    y = pd.Series([0, 1] * 20, name="purchased")

    return X, y


def create_regression_data():
    X = pd.DataFrame(
        {
            "area": range(1, 41),
            "bedrooms": [2, 3, 4, 5] * 10,
        }
    )

    y = pd.Series(
        [100000 + value * 5000 for value in range(40)],
        name="price",
    )

    return X, y


def create_classification_split():
    X, y = create_classification_data()

    X_train = X.iloc[:30].copy()
    X_test = X.iloc[30:].copy()

    y_train = y.iloc[:30].copy()
    y_test = y.iloc[30:].copy()

    return X_train, X_test, y_train, y_test


def test_random_forest_classification_training():
    X, y = create_classification_data()

    rules = ModelTrainingRules(
        task_type="classification",
        model_type="random_forest",
    )

    result = train_model(X, y, rules)

    assert result.model is not None
    assert len(result.X_train) == 32
    assert len(result.X_test) == 8
    assert result.report.task_type == "classification"
    assert result.report.model_type == "random_forest"


def test_logistic_regression_training():
    X, y = create_classification_data()

    rules = ModelTrainingRules(
        task_type="classification",
        model_type="logistic_regression",
    )

    result = train_model(X, y, rules)

    assert result.model is not None
    assert result.report.training_rows == 32


def test_random_forest_regression_training():
    X, y = create_regression_data()

    rules = ModelTrainingRules(
        task_type="regression",
        model_type="random_forest",
    )

    result = train_model(X, y, rules)

    assert result.model is not None
    assert len(result.X_train) == 32
    assert len(result.X_test) == 8


def test_linear_regression_training():
    X, y = create_regression_data()

    rules = ModelTrainingRules(
        task_type="regression",
        model_type="linear_regression",
    )

    result = train_model(X, y, rules)

    assert result.model is not None
    assert result.report.task_type == "regression"


def test_invalid_task_type():
    X, y = create_classification_data()

    rules = ModelTrainingRules(
        task_type="invalid",
        model_type="random_forest",
    )

    with pytest.raises(ValueError):
        train_model(X, y, rules)


def test_invalid_model_type():
    X, y = create_classification_data()

    rules = ModelTrainingRules(
        task_type="classification",
        model_type="linear_regression",
    )

    with pytest.raises(ValueError):
        train_model(X, y, rules)


def test_mismatched_row_count():
    X, y = create_classification_data()

    y = y.iloc[:-1]

    rules = ModelTrainingRules(
        task_type="classification",
        model_type="random_forest",
    )

    with pytest.raises(ValueError):
        train_model(X, y, rules)


def test_missing_feature_values():
    X, y = create_classification_data()

    X.loc[0, "age"] = None

    rules = ModelTrainingRules(
        task_type="classification",
        model_type="random_forest",
    )

    with pytest.raises(ValueError):
        train_model(X, y, rules)


def test_original_data_is_not_modified():
    X, y = create_classification_data()

    original_X = X.copy(deep=True)
    original_y = y.copy(deep=True)

    rules = ModelTrainingRules(
        task_type="classification",
        model_type="random_forest",
    )

    train_model(X, y, rules)

    pd.testing.assert_frame_equal(X, original_X)
    pd.testing.assert_series_equal(y, original_y)


def test_training_report_contains_feature_columns():
    X, y = create_classification_data()

    rules = ModelTrainingRules(
        task_type="classification",
        model_type="random_forest",
    )

    result = train_model(X, y, rules)

    assert result.report.feature_columns == [
        "age",
        "salary",
    ]

    assert result.report.target_classes == ["0", "1"]


# Tests for train_model_on_split()


def test_train_model_on_split_uses_supplied_partitions():
    X_train, X_test, y_train, y_test = create_classification_split()

    rules = ModelTrainingRules(
        task_type="classification",
        model_type="random_forest",
    )

    result = train_model_on_split(
        X_train,
        X_test,
        y_train,
        y_test,
        rules,
    )

    assert result.model is not None

    assert len(result.X_train) == 30
    assert len(result.X_test) == 10

    assert result.report.training_rows == 30
    assert result.report.testing_rows == 10
    assert result.report.total_rows == 40


def test_train_model_on_split_preserves_original_data():
    X_train, X_test, y_train, y_test = create_classification_split()

    original_X_train = X_train.copy(deep=True)
    original_X_test = X_test.copy(deep=True)

    original_y_train = y_train.copy(deep=True)
    original_y_test = y_test.copy(deep=True)

    rules = ModelTrainingRules(
        task_type="classification",
        model_type="random_forest",
    )

    train_model_on_split(
        X_train,
        X_test,
        y_train,
        y_test,
        rules,
    )

    pd.testing.assert_frame_equal(X_train, original_X_train)
    pd.testing.assert_frame_equal(X_test, original_X_test)

    pd.testing.assert_series_equal(y_train, original_y_train)
    pd.testing.assert_series_equal(y_test, original_y_test)


def test_train_model_on_split_preserves_supplied_indexes():
    X_train, X_test, y_train, y_test = create_classification_split()

    rules = ModelTrainingRules(
        task_type="classification",
        model_type="random_forest",
    )

    result = train_model_on_split(
        X_train,
        X_test,
        y_train,
        y_test,
        rules,
    )

    assert result.X_train.index.equals(X_train.index)
    assert result.X_test.index.equals(X_test.index)

    assert result.y_train.index.equals(y_train.index)
    assert result.y_test.index.equals(y_test.index)


def test_train_model_on_split_rejects_mismatched_columns():
    X_train, X_test, y_train, y_test = create_classification_split()

    X_test = X_test.rename(
        columns={"salary": "income"}
    )

    rules = ModelTrainingRules(
        task_type="classification",
        model_type="random_forest",
    )

    with pytest.raises(ValueError, match="identical feature columns"):
        train_model_on_split(
            X_train,
            X_test,
            y_train,
            y_test,
            rules,
        )


def test_train_model_on_split_rejects_mismatched_row_count():
    X_train, X_test, y_train, y_test = create_classification_split()

    y_test = y_test.iloc[:-1]

    rules = ModelTrainingRules(
        task_type="classification",
        model_type="random_forest",
    )

    with pytest.raises(ValueError, match="same number of rows"):
        train_model_on_split(
            X_train,
            X_test,
            y_train,
            y_test,
            rules,
        )
