
"""
DataPilot AI - Exploratory Data Analysis Engine

Analyzes numerical relationships, distribution skewness,
feature-target associations, and class-specific patterns.

Reuses the existing data profiling engine and preserves
the original dataset.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_profiler import profile_dataset, save_profile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda"


def prepare_eda_data(
    df: pd.DataFrame,
    profile: dict,
    target_column: str
) -> pd.DataFrame:
    """Prepare a temporary copy for exploratory analysis."""

    data = df.copy(deep=True)

    # Exclude potential identifiers from analysis.
    identifiers = [
        col for col in profile["potential_identifiers"]
        if col != target_column
    ]

    data = data.drop(columns=identifiers)

    # Normalize whitespace-only values.
    categorical_columns = data.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    for col in categorical_columns:

        values = data[col].astype("string").str.strip()

        data[col] = values.mask(values.eq(""))

    # Temporarily convert numerical strings for EDA.
    candidates = profile["feature_types"][
        "potential_numeric_strings"
    ]

    for col in candidates:

        if col in data.columns and col != target_column:

            data[col] = pd.to_numeric(
                data[col], errors="coerce"
            )

    # Treat infinite numerical values as missing.
    numerical_columns = data.select_dtypes(
        include="number"
    ).columns

    for col in numerical_columns:

        data[col] = data[col].replace(
            [np.inf, -np.inf], np.nan
        )

    return data


def analyze_correlations(
    df: pd.DataFrame
) -> dict:
    """Calculate Pearson and Spearman correlations."""

    numerical = df.select_dtypes(include="number")

    if numerical.shape[1] < 2:
        return {
            "pearson": {},
            "spearman": {}
        }

    pearson = numerical.corr(
        method="pearson"
    ).round(4)

    spearman = numerical.corr(
        method="spearman"
    ).round(4)

    return {
        "pearson": json.loads(pearson.to_json()),
        "spearman": json.loads(spearman.to_json())
    }


def analyze_skewness(
    df: pd.DataFrame
) -> dict:
    """Measure numerical distribution asymmetry."""

    results = {}

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    for col in numerical_columns:

        values = df[col].dropna()

        if len(values) < 3 or values.nunique() <= 2:
            continue

        skewness = values.skew()

        if not np.isfinite(skewness):
            continue

        magnitude = abs(skewness)

        if magnitude < 0.5:
            interpretation = "approximately symmetric"

        elif magnitude < 1:
            interpretation = "moderately skewed"

        else:
            interpretation = "highly skewed"

        if skewness > 0:
            direction = "right"

        elif skewness < 0:
            direction = "left"

        else:
            direction = "none"

        results[col] = {
            "skewness": round(float(skewness), 4),
            "direction": direction,
            "interpretation": interpretation
        }

    return results


def analyze_regression_target(
    df: pd.DataFrame,
    target_column: str
) -> dict:
    """Measure numerical feature-target associations."""

    if not pd.api.types.is_numeric_dtype(
        df[target_column]
    ):
        raise ValueError(
            "Regression target must be numerical."
        )

    numerical = df.select_dtypes(include="number")

    results = []

    for col in numerical.columns:

        if col == target_column:
            continue

        paired = numerical[
            [col, target_column]
        ].dropna()

        if (
            len(paired) < 3
            or paired[col].nunique() < 2
            or paired[target_column].nunique() < 2
        ):
            continue

        pearson = paired[col].corr(
            paired[target_column],
            method="pearson"
        )

        spearman = paired[col].corr(
            paired[target_column],
            method="spearman"
        )

        if not (
            np.isfinite(pearson)
            and np.isfinite(spearman)
        ):
            continue

        results.append({
            "feature": col,
            "pearson_correlation": round(
                float(pearson), 4
            ),
            "spearman_correlation": round(
                float(spearman), 4
            ),
            "valid_observations": int(len(paired))
        })

    # Rank features by absolute Pearson correlation.
    results.sort(
        key=lambda item: abs(
            item["pearson_correlation"]
        ),
        reverse=True
    )

    return {
        "target_column": target_column,
        "feature_target_correlations": results
    }


def analyze_classification_target(
    df: pd.DataFrame,
    target_column: str
) -> dict:
    """Compare numerical features across target classes."""

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    results = {}

    for col in numerical_columns:

        if col == target_column:
            continue

        groups = {}

        for label, group in df.groupby(
            target_column,
            dropna=True,
            observed=True
        ):

            values = group[col].dropna()

            if values.empty:
                continue

            groups[str(label)] = {
                "count": int(len(values)),
                "mean": round(
                    float(values.mean()), 4
                ),
                "median": round(
                    float(values.median()), 4
                ),
                "std": (
                    round(float(values.std()), 4)
                    if len(values) > 1
                    else None
                )
            }

        results[col] = groups

    return {
        "target_column": target_column,
        "numerical_features_by_class": results
    }


def analyze_categorical_relationships(
    df: pd.DataFrame,
    target_column: str,
    max_categories: int = 20
) -> dict:
    """Calculate target proportions within each category."""

    categorical_columns = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()

    # Include binary numerical features such as SeniorCitizen.
    for col in df.select_dtypes(include="number").columns:

        if df[col].nunique() == 2:
            categorical_columns.append(col)

    results = {}

    for col in categorical_columns:

        if col == target_column:
            continue

        if df[col].nunique() > max_categories:
            continue

        paired = df[[col, target_column]].dropna()

        if paired.empty:
            continue

        table = pd.crosstab(
            paired[col],
            paired[target_column]
        )

        categories = {}

        for category, row in table.iterrows():

            total = int(row.sum())

            categories[str(category)] = {
                "total_observations": total,
                "class_counts": {
                    str(label): int(count)
                    for label, count in row.items()
                },
                "class_percentages": {
                    str(label): round(
                        float(count / total * 100), 2
                    )
                    for label, count in row.items()
                }
            }

        results[col] = categories

    return results


def generate_eda_report(
    df: pd.DataFrame,
    target_column: str,
    task_type: str
) -> dict:
    """Generate a reusable exploratory analysis report."""

    if df.empty:
        raise ValueError("Dataset must not be empty.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    if task_type not in [
        "regression", "classification"
    ]:
        raise ValueError("Unsupported task type.")

    # Reuse the existing profiling engine.
    profile = profile_dataset(
        df,
        target_column=target_column,
        task_type=task_type
    )

    data = prepare_eda_data(
        df, profile, target_column
    )

    report = {
        "dataset_overview":
            profile["dataset_overview"],

        "task_type": task_type,

        "target_column": target_column,

        "data_quality":
            profile["data_quality"],

        "target_analysis":
            profile["target_analysis"],

        "analysis_preparation": {
            "excluded_identifiers": [
                col for col in df.columns
                if col not in data.columns
            ],
            "temporarily_converted_columns": [
                col for col in profile["feature_types"][
                    "potential_numeric_strings"
                ]
                if col in data.columns
                and col != target_column
            ],
            "original_data_modified": False,
            "rows_removed": 0,
            "missing_values_imputed": False
        },

        "correlations":
            analyze_correlations(data),

        "distribution_skewness":
            analyze_skewness(data)
    }

    if task_type == "regression":

        report["regression_analysis"] = (
            analyze_regression_target(
                data, target_column
            )
        )

    else:

        report["classification_analysis"] = (
            analyze_classification_target(
                data, target_column
            )
        )

        report["categorical_relationships"] = (
            analyze_categorical_relationships(
                data, target_column
            )
        )

    return report


def main():
    """Run EDA on the benchmark datasets."""

    parser = argparse.ArgumentParser(
        description="DataPilot AI EDA Engine."
    )

    parser.add_argument(
        "--dataset",
        choices=["california", "telco", "all"],
        default="all"
    )

    args = parser.parse_args()

    datasets = {
        "california": {
            "filename": "california_housing.csv",
            "target": "MedHouseVal",
            "task": "regression"
        },
        "telco": {
            "filename": "telco_customer_churn.csv",
            "target": "Churn",
            "task": "classification"
        }
    }

    for name, config in datasets.items():

        if args.dataset not in ["all", name]:
            continue

        print(f"\n--- EDA: {name} ---")

        data_path = RAW_DATA_DIR / config["filename"]

        df = pd.read_csv(data_path)

        report = generate_eda_report(
            df,
            target_column=config["target"],
            task_type=config["task"]
        )

        print(f"Rows analyzed: {len(df):,}")
        print(f"Task: {config['task']}")
        print(f"Target: {config['target']}")

        print(
            "Analysis preparation:",
            json.dumps(
                report["analysis_preparation"],
                indent=4
            )
        )

        if config["task"] == "regression":

            print("\nTop 5 feature-target correlations:")

            relationships = report[
                "regression_analysis"
            ]["feature_target_correlations"]

            for item in relationships[:5]:

                print(
                    f"{item['feature']}: "
                    f"Pearson = "
                    f"{item['pearson_correlation']}, "
                    f"Spearman = "
                    f"{item['spearman_correlation']}"
                )

        else:

            print("\nNumerical features by class:")

            print(json.dumps(
                report["classification_analysis"][
                    "numerical_features_by_class"
                ],
                indent=4
            ))

            print("\nCategorical features analyzed:")

            print(list(
                report["categorical_relationships"]
            ))

        output_path = (
            OUTPUT_DIR / name / "eda_report.json"
        )

        save_profile(report, output_path)

    print("\nExploratory data analysis completed successfully.")


if __name__ == "__main__":
    main()
