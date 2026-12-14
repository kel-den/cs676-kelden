
"""
DataPilot AI - Enhanced Data Profiling Engine

Generates structured dataset profiles, including data
quality, feature characteristics, descriptive statistics,
potential outliers, and target variable analysis.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def detect_blank_values(df: pd.DataFrame) -> dict:
    """Detect empty and whitespace-only string values."""

    blank_counts = {}

    for col in df.columns:
        if (
            pd.api.types.is_string_dtype(df[col])
            or isinstance(df[col].dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(df[col])
        ):
            values = df[col].astype("string")

            blank_counts[col] = int(
                values.str.strip().eq("").sum()
            )
        else:
            blank_counts[col] = 0

    return blank_counts


def detect_numeric_strings(
    df: pd.DataFrame,
    categorical_columns: list,
    threshold: float = 0.95
) -> dict:
    """Flag string columns that may contain numerical data."""

    candidates = {}

    for col in categorical_columns:

        if pd.api.types.is_bool_dtype(df[col]):
            continue

        values = df[col].astype("string").str.strip()

        nonblank = values[
            values.notna() & values.ne("")
        ]

        if nonblank.empty:
            continue

        converted = pd.to_numeric(
            nonblank, errors="coerce"
        )

        valid_count = int(
            np.isfinite(
                converted.to_numpy(
                    dtype=float, na_value=np.nan
                )
            ).sum()
        )

        ratio = valid_count / len(nonblank)

        if ratio >= threshold:
            candidates[col] = {
                "nonblank_values": int(len(nonblank)),
                "convertible_values": valid_count,
                "conversion_ratio": round(ratio, 4),
                "suggested_type": "numeric"
            }

    return candidates


def analyze_cardinality(df: pd.DataFrame) -> dict:
    """Calculate cardinality and flag potential identifiers."""

    cardinality = {}
    potential_identifiers = []

    for col in df.columns:

        unique_count = int(df[col].nunique())
        nonmissing_count = int(df[col].notna().sum())

        uniqueness_ratio = (
            unique_count / nonmissing_count
            if nonmissing_count > 0
            else 0.0
        )

        cardinality[col] = {
            "unique_values": unique_count,
            "uniqueness_ratio": round(
                uniqueness_ratio, 4
            )
        }

        is_text = (
            pd.api.types.is_string_dtype(df[col])
            or pd.api.types.is_object_dtype(df[col])
        )

        if (
            is_text
            and len(df) >= 20
            and nonmissing_count == len(df)
            and uniqueness_ratio >= 0.98
        ):
            potential_identifiers.append(col)

    return {
        "cardinality": cardinality,
        "potential_identifiers": potential_identifiers
    }


def analyze_categorical_features(
    df: pd.DataFrame,
    categorical_columns: list,
    max_categories: int = 10
) -> dict:
    """Calculate bounded categorical value distributions."""

    distributions = {}

    for col in categorical_columns:

        values = df[col].astype("string").str.strip()

        values = values.mask(values.eq(""))

        unique_count = int(values.nunique())

        # Avoid exposing high-cardinality values such as IDs.
        if unique_count > 50:
            distributions[col] = {
                "unique_values": unique_count,
                "distribution_omitted": True
            }
            continue

        counts = values.value_counts().head(
            max_categories
        )

        valid_count = int(values.notna().sum())

        distributions[col] = {
            "unique_values": unique_count,
            "missing_or_blank": int(
                values.isna().sum()
            ),
            "top_categories": {
                str(value): {
                    "count": int(count),
                    "percentage": round(
                        count / valid_count * 100, 2
                    )
                }
                for value, count in counts.items()
            }
        }

    return distributions


def detect_outliers(
    df: pd.DataFrame,
    numerical_columns: list
) -> dict:
    """Identify potential numerical outliers using IQR."""

    results = {}

    for col in numerical_columns:

        values = df[col].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        # Skip empty, constant, and binary variables.
        if len(values) < 4 or values.nunique() <= 2:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = int(
            (
                (values < lower_bound)
                | (values > upper_bound)
            ).sum()
        )

        results[col] = {
            "q1": round(float(q1), 4),
            "q3": round(float(q3), 4),
            "iqr": round(float(iqr), 4),
            "lower_bound": round(
                float(lower_bound), 4
            ),
            "upper_bound": round(
                float(upper_bound), 4
            ),
            "outlier_count": outlier_count,
            "outlier_percentage": round(
                outlier_count / len(values) * 100, 2
            )
        }

    return results


def analyze_target(
    df: pd.DataFrame,
    target_column: str,
    task_type: str = None
) -> dict:
    """Analyze a specified target variable."""

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    target = df[target_column].copy()

    if not pd.api.types.is_numeric_dtype(target):
        target = target.astype("string").str.strip()
        target = target.mask(target.eq(""))
    else:
        target = target.replace(
            [np.inf, -np.inf], np.nan
        )

    valid_target = target.dropna()

    result = {
        "target_column": target_column,
        "data_type": str(df[target_column].dtype),
        "unique_values": int(valid_target.nunique()),
        "missing_values": int(target.isna().sum())
    }

    if task_type not in [
        None, "classification", "regression"
    ]:
        raise ValueError("Unsupported task type.")

    if task_type is None:
        result["task_type"] = "unspecified"
        return result

    result["task_type"] = task_type

    if task_type == "classification":

        counts = valid_target.value_counts()

        result["class_distribution"] = {
            str(label): {
                "count": int(count),
                "percentage": round(
                    count / len(valid_target) * 100, 2
                )
            }
            for label, count in counts.items()
        }

        if len(counts) >= 2:
            ratio = counts.max() / counts.min()

            result["imbalance_ratio"] = round(
                float(ratio), 4
            )

            result["potential_class_imbalance"] = bool(
                ratio >= 1.5
            )

    elif task_type == "regression":

        if not pd.api.types.is_numeric_dtype(target):
            raise ValueError(
                "Regression target must be numerical."
            )

        result["descriptive_statistics"] = json.loads(
            valid_target.describe().round(4).to_json()
        )

    return result


def profile_dataset(
    df: pd.DataFrame,
    target_column: str = None,
    task_type: str = None
) -> dict:
    """Generate a structured profile of a dataset."""

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    missing_values = df.isna().sum()

    blank_values = detect_blank_values(df)

    total_missing = int(missing_values.sum())
    total_blank = sum(blank_values.values())

    memory_mib = round(
        df.memory_usage(deep=True).sum()
        / (1024 ** 2), 4
    )

    cardinality = analyze_cardinality(df)

    numeric_data = df[numerical_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    profile = {
        "dataset_overview": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": df.columns.tolist(),

            # Retained for backward compatibility.
            "memory_usage_mb": memory_mib,
            "memory_usage_mib": memory_mib
        },

        "feature_types": {
            "numerical": numerical_columns,
            "categorical": categorical_columns,
            "data_types": {
                col: str(dtype)
                for col, dtype in df.dtypes.items()
            },
            "potential_numeric_strings":
                detect_numeric_strings(
                    df, categorical_columns
                )
        },

        "data_quality": {
            "total_missing_values": total_missing,

            "missing_values_per_column": {
                col: int(count)
                for col, count in missing_values.items()
            },

            "total_blank_values": total_blank,

            "blank_values_per_column": blank_values,

            "total_missing_including_blanks":
                total_missing + total_blank,

            "missing_including_blanks_per_column": {
                col: int(missing_values[col])
                + blank_values[col]
                for col in df.columns
            },

            "duplicate_rows": int(
                df.duplicated().sum()
            )
        },

        "feature_cardinality":
            cardinality["cardinality"],

        "potential_identifiers":
            cardinality["potential_identifiers"],

        "descriptive_statistics": json.loads(
            numeric_data.describe().round(4).to_json()
        ) if numerical_columns else {},

        "categorical_distributions":
            analyze_categorical_features(
                df, categorical_columns
            ),

        "potential_outliers":
            detect_outliers(df, numerical_columns)
    }

    if target_column is not None:
        profile["target_analysis"] = analyze_target(
            df, target_column, task_type
        )

    return profile


def save_profile(profile: dict, output_path: Path):
    """Save the dataset profile as a JSON file."""

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            profile, file, indent=4, allow_nan=False
        )

    print(f"\nProfile saved to: {output_path}")


def main():
    """Generate profiles for benchmark datasets."""

    parser = argparse.ArgumentParser(
        description="DataPilot AI dataset profiler."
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

        data_path = RAW_DATA_DIR / config["filename"]

        if not data_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {data_path}. "
                "Run scripts/load_dataset.py first."
            )

        df = pd.read_csv(data_path)

        profile = profile_dataset(
            df,
            target_column=config["target"],
            task_type=config["task"]
        )

        output_path = OUTPUT_DIR / (
            data_path.stem + "_profile.json"
        )

        print(f"\n--- {data_path.stem} ---")

        print(
            f"Rows: {profile['dataset_overview']['rows']:,}"
        )

        print(
            f"Columns: "
            f"{profile['dataset_overview']['columns']}"
        )

        print(
            "Explicit missing values:",
            profile["data_quality"]["total_missing_values"]
        )

        print(
            "Blank values:",
            profile["data_quality"]["total_blank_values"]
        )

        print(
            "Potential identifiers:",
            profile["potential_identifiers"]
        )

        print(
            "Potential numerical strings:",
            list(
                profile["feature_types"]
                ["potential_numeric_strings"]
            )
        )

        print(
            "Target analysis:",
            json.dumps(
                profile["target_analysis"], indent=4
            )
        )

        save_profile(profile, output_path)

    print("\nDataset profiling completed successfully.")


if __name__ == "__main__":
    main()
