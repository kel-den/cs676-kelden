
"""
Dataset acquisition module for DataPilot AI.

Downloads and validates the benchmark datasets used
for regression and classification experiments.
"""

import argparse
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.datasets import fetch_california_housing


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

CALIFORNIA_PATH = RAW_DATA_DIR / "california_housing.csv"
TELCO_PATH = RAW_DATA_DIR / "telco_customer_churn.csv"

TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/"
    "data/Telco-Customer-Churn.csv"
)


def validate_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    expected_shape: tuple,
    target_column: str
) -> None:
    """Validate benchmark dataset structure."""

    if df.shape != expected_shape:
        raise ValueError(
            f"{dataset_name}: unexpected shape "
            f"{df.shape}. Expected {expected_shape}."
        )

    if target_column not in df.columns:
        raise ValueError(
            f"{dataset_name}: target column "
            f"'{target_column}' not found."
        )

    print(f"Dataset: {dataset_name}")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Target: {target_column}")
    print(f"Explicit missing values: {df.isna().sum().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("Dataset validation: PASSED")


def load_california_housing(
    force_download: bool = False
) -> pd.DataFrame:
    """Acquire the California Housing regression dataset."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("\n--- California Housing Dataset ---")

    if CALIFORNIA_PATH.exists() and not force_download:
        print("Using existing local dataset.")
        df = pd.read_csv(CALIFORNIA_PATH)

    else:
        print("Fetching California Housing dataset...")
        housing = fetch_california_housing(as_frame=True)
        df = housing.frame

        validate_dataset(
            df,
            "California Housing",
            (20640, 9),
            "MedHouseVal"
        )

        df.to_csv(CALIFORNIA_PATH, index=False)
        print(f"Saved to: {CALIFORNIA_PATH}")
        return df

    validate_dataset(
        df,
        "California Housing",
        (20640, 9),
        "MedHouseVal"
    )

    return df


def load_telco_churn(
    force_download: bool = False
) -> pd.DataFrame:
    """Acquire the IBM Telco Customer Churn dataset."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("\n--- IBM Telco Customer Churn Dataset ---")

    if TELCO_PATH.exists() and not force_download:
        print("Using existing local dataset.")
        df = pd.read_csv(TELCO_PATH)

        validate_dataset(
            df,
            "IBM Telco Customer Churn",
            (7043, 21),
            "Churn"
        )

    else:
        print("Downloading IBM Telco Customer Churn...")

        temporary_path = TELCO_PATH.with_suffix(".tmp")

        try:
            urlretrieve(TELCO_URL, temporary_path)
            df = pd.read_csv(temporary_path)

            validate_dataset(
                df,
                "IBM Telco Customer Churn",
                (7043, 21),
                "Churn"
            )

            temporary_path.replace(TELCO_PATH)
            print(f"Saved to: {TELCO_PATH}")

        finally:
            temporary_path.unlink(missing_ok=True)

    return df


def main():
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description="Acquire DataPilot AI benchmark datasets."
    )

    parser.add_argument(
        "--dataset",
        choices=["california", "telco", "all"],
        default="all",
        help="Select the dataset to acquire."
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Refresh existing dataset files."
    )

    args = parser.parse_args()

    if args.dataset in ["california", "all"]:
        load_california_housing(args.force)

    if args.dataset in ["telco", "all"]:
        load_telco_churn(args.force)

    print("\nDataset acquisition completed successfully.")


if __name__ == "__main__":
    main()
