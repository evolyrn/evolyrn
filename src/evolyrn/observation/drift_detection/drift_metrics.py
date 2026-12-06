
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


@dataclass
class DriftMetricResult:
    """Statistical drift result for a single feature."""

    feature_name: str
    feature_type: str
    statistic: float
    p_value: float
    significance_level: float
    drift_detected: bool
    reference_missing_percentage: float
    current_missing_percentage: float
    reference_samples: int
    current_samples: int

    effect_size: float = 0.0
    effect_size_name: str = ""


def _validate_significance_level(significance_level: float) -> None:
    if isinstance(significance_level, bool) or not isinstance(
        significance_level, (int, float)
    ):
        raise TypeError("significance_level must be numeric.")

    if not np.isfinite(significance_level) or not 0 < significance_level < 1:
        raise ValueError("significance_level must be between 0 and 1.")


def _missing_percentage(series: pd.Series) -> float:
    return float(series.isna().mean() * 100)


def _calculate_cramers_v(
    chi_square: float,
    total_samples: int,
    rows: int,
    columns: int,
) -> float:
    """Calculate Cramér's V effect size."""

    denominator = total_samples * min(rows - 1, columns - 1)

    if denominator <= 0:
        raise ValueError(
            "Cramér's V requires at least two rows and two columns."
        )

    effect_size = np.sqrt(chi_square / denominator)

    return float(effect_size)


def detect_numerical_drift(
    reference: pd.Series,
    current: pd.Series,
    significance_level: float = 0.05,
) -> DriftMetricResult:
    """Detect numerical drift using the two-sample KS test."""

    _validate_significance_level(significance_level)

    if not isinstance(reference, pd.Series):
        raise TypeError("reference must be a Pandas Series.")

    if not isinstance(current, pd.Series):
        raise TypeError("current must be a Pandas Series.")

    if reference.empty or current.empty:
        raise ValueError("Input series cannot be empty.")

    if not pd.api.types.is_numeric_dtype(reference):
        raise ValueError("Reference feature must be numeric.")

    if not pd.api.types.is_numeric_dtype(current):
        raise ValueError("Current feature must be numeric.")

    reference_clean = reference.dropna().to_numpy(dtype=float)
    current_clean = current.dropna().to_numpy(dtype=float)

    if len(reference_clean) == 0 or len(current_clean) == 0:
        raise ValueError(
            "Both datasets must contain at least one non-missing value."
        )

    if not np.isfinite(reference_clean).all():
        raise ValueError("Reference contains non-finite values.")

    if not np.isfinite(current_clean).all():
        raise ValueError("Current data contains non-finite values.")

    result = ks_2samp(
        reference_clean,
        current_clean,
        alternative="two-sided",
        method="auto",
    )

    p_value = float(result.pvalue)
    statistic = float(result.statistic)

    return DriftMetricResult(
        feature_name=reference.name or "unnamed_feature",
        feature_type="numerical",
        statistic=statistic,
        p_value=p_value,
        significance_level=significance_level,
        drift_detected=p_value < significance_level,
        reference_missing_percentage=_missing_percentage(reference),
        current_missing_percentage=_missing_percentage(current),
        reference_samples=len(reference_clean),
        current_samples=len(current_clean),
        effect_size=statistic,
        effect_size_name="ks_statistic",
    )


def detect_categorical_drift(
    reference: pd.Series,
    current: pd.Series,
    significance_level: float = 0.05,
) -> DriftMetricResult:
    """Detect categorical drift using Chi-square and Cramér's V."""

    _validate_significance_level(significance_level)

    if not isinstance(reference, pd.Series):
        raise TypeError("reference must be a Pandas Series.")

    if not isinstance(current, pd.Series):
        raise TypeError("current must be a Pandas Series.")

    if reference.empty or current.empty:
        raise ValueError("Input series cannot be empty.")

    reference_clean = reference.dropna()
    current_clean = current.dropna()

    if reference_clean.empty or current_clean.empty:
        raise ValueError(
            "Both datasets must contain at least one non-missing value."
        )

    categories = sorted(
        set(reference_clean.unique()) | set(current_clean.unique()),
        key=str,
    )

    if len(categories) == 1:
        return DriftMetricResult(
            feature_name=reference.name or "unnamed_feature",
            feature_type="categorical",
            statistic=0.0,
            p_value=1.0,
            significance_level=significance_level,
            drift_detected=False,
            reference_missing_percentage=_missing_percentage(reference),
            current_missing_percentage=_missing_percentage(current),
            reference_samples=len(reference_clean),
            current_samples=len(current_clean),
            effect_size=0.0,
            effect_size_name="cramers_v",
        )

    reference_counts = reference_clean.value_counts().reindex(
        categories, fill_value=0
    )
    current_counts = current_clean.value_counts().reindex(
        categories, fill_value=0
    )

    contingency_table = np.array(
        [reference_counts.to_numpy(), current_counts.to_numpy()]
    )

    statistic, p_value, _, _ = chi2_contingency(
        contingency_table,
        correction=False,
    )

    statistic = float(statistic)
    p_value = float(p_value)

    effect_size = _calculate_cramers_v(
        chi_square=statistic,
        total_samples=int(contingency_table.sum()),
        rows=contingency_table.shape[0],
        columns=contingency_table.shape[1],
    )

    return DriftMetricResult(
        feature_name=reference.name or "unnamed_feature",
        feature_type="categorical",
        statistic=statistic,
        p_value=p_value,
        significance_level=significance_level,
        drift_detected=p_value < significance_level,
        reference_missing_percentage=_missing_percentage(reference),
        current_missing_percentage=_missing_percentage(current),
        reference_samples=len(reference_clean),
        current_samples=len(current_clean),
        effect_size=effect_size,
        effect_size_name="cramers_v",
    )
