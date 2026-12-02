
from dataclasses import dataclass, field

import pandas as pd

from evolyrn.observation.drift_detection.drift_metrics import (
    DriftMetricResult,
    detect_categorical_drift,
    detect_numerical_drift,
)


@dataclass
class DriftDetectionRules:
    """Configuration rules for DataFrame-level drift detection."""

    significance_level: float = 0.05
    feature_columns: list[str] | None = None


@dataclass
class DriftDetectionResult:
    """Contains the complete drift detection results."""

    total_features: int = 0
    numerical_features: int = 0
    categorical_features: int = 0

    drifted_features: list[str] = field(default_factory=list)
    feature_results: list[DriftMetricResult] = field(default_factory=list)

    overall_drift_detected: bool = False


class DataDriftDetector:
    """
    Detect data drift between reference and current DataFrames.

    Numerical features use the Kolmogorov-Smirnov test.
    Categorical features use the Chi-square test.
    """

    def __init__(
        self,
        rules: DriftDetectionRules | None = None,
    ):
        if rules is None:
            rules = DriftDetectionRules()

        if not isinstance(rules, DriftDetectionRules):
            raise TypeError("Expected DriftDetectionRules configuration.")

        self.rules = rules

        self._validate_significance_level(
            self.rules.significance_level
        )

        if self.rules.feature_columns is not None:
            if not isinstance(self.rules.feature_columns, list):
                raise TypeError("feature_columns must be a list.")

            if not self.rules.feature_columns:
                raise ValueError("feature_columns cannot be empty.")

            if not all(
                isinstance(column, str) and column.strip()
                for column in self.rules.feature_columns
            ):
                raise ValueError(
                    "feature_columns must contain non-empty strings."
                )

            if len(self.rules.feature_columns) != len(
                set(self.rules.feature_columns)
            ):
                raise ValueError("feature_columns cannot contain duplicates.")

    @staticmethod
    def _validate_significance_level(value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("significance_level must be numeric.")

        if not 0 < value < 1:
            raise ValueError(
                "significance_level must be between 0 and 1."
            )

    @staticmethod
    def _validate_dataframe(
        dataframe: pd.DataFrame,
        name: str,
    ) -> None:
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(f"{name} must be a Pandas DataFrame.")

        if dataframe.empty:
            raise ValueError(f"{name} cannot be empty.")

        if not dataframe.columns.is_unique:
            raise ValueError(f"{name} must have unique column names.")

        if not all(
            isinstance(column, str) and column.strip()
            for column in dataframe.columns
        ):
            raise ValueError(
                f"{name} must contain non-empty string column names."
            )

    @staticmethod
    def _get_feature_type(
        reference: pd.Series,
        current: pd.Series,
        feature_name: str,
    ) -> str:
        reference_numeric = pd.api.types.is_numeric_dtype(reference)
        current_numeric = pd.api.types.is_numeric_dtype(current)

        if reference_numeric != current_numeric:
            raise ValueError(
                f"Feature '{feature_name}' has incompatible data types "
                "between reference and current datasets."
            )

        if reference_numeric:
            return "numerical"

        reference_supported = (
            pd.api.types.is_object_dtype(reference)
            or isinstance(reference.dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(reference)
            or pd.api.types.is_bool_dtype(reference)
        )

        current_supported = (
            pd.api.types.is_object_dtype(current)
            or isinstance(current.dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(current)
            or pd.api.types.is_bool_dtype(current)
        )

        if reference_supported and current_supported:
            return "categorical"

        raise ValueError(
            f"Feature '{feature_name}' has an unsupported data type."
        )

    def detect(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
    ) -> DriftDetectionResult:
        """
        Compare reference and current datasets.

        Returns feature-level results and an overall
        dataset drift status.
        """

        self._validate_dataframe(reference_data, "reference_data")
        self._validate_dataframe(current_data, "current_data")

        reference_columns = set(reference_data.columns)
        current_columns = set(current_data.columns)

        if reference_columns != current_columns:
            missing_columns = sorted(reference_columns - current_columns)
            unexpected_columns = sorted(current_columns - reference_columns)

            raise ValueError(
                "Reference and current datasets must have matching columns. "
                f"Missing columns: {missing_columns}. "
                f"Unexpected columns: {unexpected_columns}."
            )

        if self.rules.feature_columns is None:
            selected_columns = list(reference_data.columns)
        else:
            selected_columns = self.rules.feature_columns

            missing_features = (
                set(selected_columns) - reference_columns
            )

            if missing_features:
                raise ValueError(
                    "Selected features are missing from the datasets: "
                    f"{sorted(missing_features)}"
                )

        feature_results = []

        numerical_count = 0
        categorical_count = 0

        for feature_name in selected_columns:
            reference_feature = reference_data[feature_name]
            current_feature = current_data[feature_name]

            feature_type = self._get_feature_type(
                reference_feature,
                current_feature,
                feature_name,
            )

            if feature_type == "numerical":
                result = detect_numerical_drift(
                    reference=reference_feature,
                    current=current_feature,
                    significance_level=self.rules.significance_level,
                )

                numerical_count += 1

            else:
                result = detect_categorical_drift(
                    reference=reference_feature,
                    current=current_feature,
                    significance_level=self.rules.significance_level,
                )

                categorical_count += 1

            feature_results.append(result)

        drifted_features = [
            result.feature_name
            for result in feature_results
            if result.drift_detected
        ]

        return DriftDetectionResult(
            total_features=len(feature_results),
            numerical_features=numerical_count,
            categorical_features=categorical_count,
            drifted_features=drifted_features,
            feature_results=feature_results,
            overall_drift_detected=bool(drifted_features),
        )
