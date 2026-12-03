
from dataclasses import dataclass, field

import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression,
)
from sklearn.model_selection import train_test_split


@dataclass
class ModelTrainingRules:
    """Configurable rules for model training."""

    task_type: str
    model_type: str

    test_size: float = 0.2
    random_state: int = 42

    n_estimators: int = 100
    max_iter: int = 1000


@dataclass
class ModelTrainingReport:
    """Contains information about the model training process."""

    task_type: str = ""
    model_type: str = ""

    total_rows: int = 0
    training_rows: int = 0
    testing_rows: int = 0

    feature_columns: list[str] = field(default_factory=list)

    target_classes: list[str] = field(default_factory=list)


@dataclass
class ModelTrainingResult:
    """Contains the trained model, dataset splits and report."""

    model: object

    X_train: pd.DataFrame
    X_test: pd.DataFrame

    y_train: pd.Series
    y_test: pd.Series

    report: ModelTrainingReport


def _validate_rules(rules: ModelTrainingRules) -> None:
    """Validate model training configuration."""

    if not isinstance(rules, ModelTrainingRules):
        raise TypeError("Expected ModelTrainingRules configuration.")

    if rules.task_type not in ("classification", "regression"):
        raise ValueError(
            "task_type must be 'classification' or 'regression'."
        )

    supported_models = {
        "classification": [
            "logistic_regression",
            "random_forest",
        ],
        "regression": [
            "linear_regression",
            "random_forest",
        ],
    }

    if rules.model_type not in supported_models[rules.task_type]:
        raise ValueError(
            f"Model '{rules.model_type}' is not supported "
            f"for {rules.task_type}."
        )

    if isinstance(rules.test_size, bool) or not isinstance(
        rules.test_size, (int, float)
    ):
        raise TypeError("test_size must be numeric.")

    if not 0 < rules.test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if isinstance(rules.random_state, bool) or not isinstance(
        rules.random_state, int
    ):
        raise TypeError("random_state must be an integer.")

    if isinstance(rules.n_estimators, bool) or not isinstance(
        rules.n_estimators, int
    ):
        raise TypeError("n_estimators must be an integer.")

    if rules.n_estimators < 1:
        raise ValueError("n_estimators must be at least 1.")

    if isinstance(rules.max_iter, bool) or not isinstance(
        rules.max_iter, int
    ):
        raise TypeError("max_iter must be an integer.")

    if rules.max_iter < 1:
        raise ValueError("max_iter must be at least 1.")


def _validate_training_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> None:
    """Validate a training feature dataset and target."""

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("Expected X_train to be a Pandas DataFrame.")

    if X_train.empty:
        raise ValueError("Training feature dataset cannot be empty.")

    if not X_train.columns.is_unique:
        raise ValueError(
            "Training feature dataset must have unique column names."
        )

    if not all(
        isinstance(column, str) and column.strip()
        for column in X_train.columns
    ):
        raise ValueError(
            "Training feature columns must be non-empty strings."
        )

    if not isinstance(y_train, pd.Series):
        raise TypeError("Expected y_train to be a Pandas Series.")

    if y_train.empty:
        raise ValueError("Training target dataset cannot be empty.")

    if len(X_train) != len(y_train):
        raise ValueError(
            "Training features and target must have the same number of rows."
        )

    if X_train.index.has_duplicates or y_train.index.has_duplicates:
        raise ValueError("Training feature and target indexes must be unique.")

    if not X_train.index.equals(y_train.index):
        raise ValueError("Training feature and target indexes must match.")

    if X_train.isnull().any().any():
        raise ValueError(
            "Training features contain missing values."
        )

    if y_train.isnull().any():
        raise ValueError("Training target contains missing values.")

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X_train.dtypes
    ):
        raise ValueError(
            "All features must be numeric. Encode categorical features first."
        )


def _validate_testing_data(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_train: pd.DataFrame,
) -> None:
    """Validate testing data and its compatibility with training data."""

    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("Expected X_test to be a Pandas DataFrame.")

    if X_test.empty:
        raise ValueError("Testing feature dataset cannot be empty.")

    if not X_test.columns.is_unique:
        raise ValueError(
            "Testing feature dataset must have unique column names."
        )

    if not isinstance(y_test, pd.Series):
        raise TypeError("Expected y_test to be a Pandas Series.")

    if y_test.empty:
        raise ValueError("Testing target dataset cannot be empty.")

    if len(X_test) != len(y_test):
        raise ValueError(
            "Testing features and target must have the same number of rows."
        )

    if X_test.index.has_duplicates or y_test.index.has_duplicates:
        raise ValueError("Testing feature and target indexes must be unique.")

    if not X_test.index.equals(y_test.index):
        raise ValueError("Testing feature and target indexes must match.")

    if X_test.isnull().any().any():
        raise ValueError("Testing features contain missing values.")

    if y_test.isnull().any():
        raise ValueError("Testing target contains missing values.")

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X_test.dtypes
    ):
        raise ValueError(
            "All testing features must be numeric."
        )

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and testing datasets must have identical "
            "feature columns in the same order."
        )


def _create_model(rules: ModelTrainingRules) -> object:
    """Create the configured machine learning model."""

    if rules.task_type == "classification":
        if rules.model_type == "logistic_regression":
            return LogisticRegression(
                max_iter=rules.max_iter,
                random_state=rules.random_state,
            )

        return RandomForestClassifier(
            n_estimators=rules.n_estimators,
            random_state=rules.random_state,
        )

    if rules.model_type == "linear_regression":
        return LinearRegression()

    return RandomForestRegressor(
        n_estimators=rules.n_estimators,
        random_state=rules.random_state,
    )


def train_model_on_split(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    rules: ModelTrainingRules,
) -> ModelTrainingResult:
    """
    Train a model using datasets that have already been split.

    This function does not perform train/test splitting.

    It is intended for workflows where preprocessing must be
    fitted only on training data and applied separately to
    testing data.
    """

    _validate_rules(rules)

    _validate_training_data(X_train, y_train)

    _validate_testing_data(
        X_test=X_test,
        y_test=y_test,
        X_train=X_train,
    )

    if rules.task_type == "classification":
        if y_train.nunique() < 2:
            raise ValueError(
                "Classification training requires at least two target classes."
            )

        if y_test.nunique() < 1:
            raise ValueError(
                "Classification testing requires at least one target class."
            )

    # Create and train the configured model.
    model = _create_model(rules)

    model.fit(
        X_train.copy(deep=True),
        y_train.copy(deep=True),
    )

    # Generate training report.
    report = ModelTrainingReport(
        task_type=rules.task_type,
        model_type=rules.model_type,
        total_rows=len(X_train) + len(X_test),
        training_rows=len(X_train),
        testing_rows=len(X_test),
        feature_columns=list(X_train.columns),
        target_classes=(
            [str(value) for value in y_train.unique()]
            if rules.task_type == "classification"
            else []
        ),
    )

    return ModelTrainingResult(
        model=model,
        X_train=X_train.copy(deep=True),
        X_test=X_test.copy(deep=True),
        y_train=y_train.copy(deep=True),
        y_test=y_test.copy(deep=True),
        report=report,
    )


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    rules: ModelTrainingRules,
) -> ModelTrainingResult:
    """
    Train a machine learning model with automatic train/test splitting.

    Preserves the original training interface.

    For preprocessing-aware workflows, use train_model_on_split()
    instead.
    """

    _validate_rules(rules)

    if not isinstance(X, pd.DataFrame):
        raise TypeError("Expected X to be a Pandas DataFrame.")

    if X.empty:
        raise ValueError("Feature dataset cannot be empty.")

    if not isinstance(y, pd.Series):
        raise TypeError("Expected y to be a Pandas Series.")

    if y.empty:
        raise ValueError("Target dataset cannot be empty.")

    if len(X) != len(y):
        raise ValueError(
            "Feature and target datasets must have the same number of rows."
        )

    if X.index.has_duplicates or y.index.has_duplicates:
        raise ValueError("Feature and target indexes must be unique.")

    if not X.index.equals(y.index):
        raise ValueError("Feature and target indexes must match.")

    _validate_training_data(X, y)

    if len(X) < 2:
        raise ValueError("At least two rows are required for training.")

    if rules.task_type == "classification":
        if y.nunique() < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        class_counts = y.value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                "Each target class must contain at least "
                "two rows for stratified splitting."
            )

        test_rows = max(
            1,
            int(len(X) * rules.test_size + 0.999999),
        )

        train_rows = len(X) - test_rows

        if test_rows < y.nunique() or train_rows < y.nunique():
            raise ValueError(
                "Not enough rows for stratified training and testing splits."
            )

    # Split the original dataset.
    X_train, X_test, y_train, y_test = train_test_split(
        X.copy(deep=True),
        y.copy(deep=True),
        test_size=rules.test_size,
        random_state=rules.random_state,
        stratify=y if rules.task_type == "classification" else None,
    )

    # Delegate model training to the split-based function.
    return train_model_on_split(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        rules=rules,
    )
