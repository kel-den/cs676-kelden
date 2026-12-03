
"""
DataPilot AI - Dataset Acquisition

Downloads the California Housing dataset and saves
it locally for reproducible machine learning experiments.
"""

from pathlib import Path
from sklearn.datasets import fetch_california_housing


# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_FILE = RAW_DATA_DIR / "california_housing.csv"


def load_california_housing():
    """Download and save the California Housing dataset."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading California Housing dataset...")

    # Load dataset as a pandas DataFrame
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    # Save dataset as a CSV file
    df.to_csv(OUTPUT_FILE, index=False)

    # Display dataset information
    print("\nDataset loaded successfully!")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Target variable: {housing.target_names}")
    print(f"Missing values: {df.isna().sum().sum()}")

    print(f"\nDataset saved to: {OUTPUT_FILE}")

    print("\nFirst five rows:")
    print(df.head())

    return df


if __name__ == "__main__":
    load_california_housing()
