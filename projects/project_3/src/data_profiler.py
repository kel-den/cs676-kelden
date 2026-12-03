
"""
DataPilot AI - Data Profiling Engine

Generates a structured summary of a dataset, including
its dimensions, feature types, missing values, duplicate
records, and descriptive statistics.
"""

import json
from pathlib import Path

import pandas as pd


def profile_dataset(df: pd.DataFrame) -> dict:
    """Generate a structured profile of a dataset."""

    # Identify numerical and categorical features
    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    # Calculate missing values
    missing_values = df.isna().sum()

    # Generate the dataset profile
    profile = {
        "dataset_overview": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": df.columns.tolist(),
            "memory_usage_mb": round(
                df.memory_usage(deep=True).sum()
                / (1024 ** 2), 4
            )
        },

        "feature_types": {
            "numerical": numerical_columns,
            "categorical": categorical_columns,
            "data_types": {
                col: str(dtype)
                for col, dtype in df.dtypes.items()
            }
        },

        "data_quality": {
            "total_missing_values": int(
                missing_values.sum()
            ),
            "missing_values_per_column": {
                col: int(count)
                for col, count in missing_values.items()
            },
            "duplicate_rows": int(
                df.duplicated().sum()
            )
        },

        "descriptive_statistics": json.loads(
            df[numerical_columns]
            .describe()
            .round(4)
            .to_json()
        ) if numerical_columns else {}
    }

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


if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parents[1]

    DATA_PATH = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "california_housing.csv"
    )

    OUTPUT_PATH = (
        PROJECT_ROOT
        / "outputs"
        / "california_housing_profile.json"
    )

    # Load the dataset
    df = pd.read_csv(DATA_PATH)

    # Generate the profile
    profile = profile_dataset(df)

    # Display the profile
    print(json.dumps(profile, indent=4))

    # Save the profile
    save_profile(profile, OUTPUT_PATH)
