import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

RANDOM_STATE = 42
TEST_SIZE = 0.20


DATASET_CONFIG = {
    "california": {
        "filename": "california_housing.csv",
        "target": "MedHouseVal",
        "task": "regression",
        "numerical": [
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
            "Latitude",
            "Longitude",
        ],
        "categorical": [],
        "identifiers": [],
    },
    "telco": {
        "filename": "telco_customer_churn.csv",
        "target": "Churn",
        "task": "classification",
        "numerical": [
            "tenure",
            "MonthlyCharges",
            "TotalCharges",
        ],
        "categorical": [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
        ],
        "identifiers": ["customerID"],
    },
}


def validate_dataset(df, dataset):
    """Validate the dataset and required columns."""

    if dataset not in DATASET_CONFIG:
        raise ValueError(f"Unsupported dataset: {dataset}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    config = DATASET_CONFIG[dataset]

    required = (
        config["numerical"]
        + config["categorical"]
        + config["identifiers"]
        + [config["target"]]
    )

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def clean_dataset(df, dataset):
    """Apply deterministic cleaning without modifying raw data."""

    validate_dataset(df, dataset)

    config = DATASET_CONFIG[dataset]
    data = df.copy(deep=True)

    # Handle blank TotalCharges for zero-tenure customers.
    if dataset == "telco":
        charges = data["TotalCharges"].astype("string").str.strip()
        tenure = pd.to_numeric(data["tenure"], errors="coerce")

        zero_tenure_blank = (
            charges.eq("").fillna(False)
            & tenure.eq(0).fillna(False)
        )

        data["TotalCharges"] = charges.mask(
            zero_tenure_blank, "0"
        )

    # Convert numerical predictors.
    for column in config["numerical"]:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    # Normalize categorical predictors.
    for column in config["categorical"]:
        values = data[column].astype("string").str.strip()
        values = values.mask(values.eq(""))

        data[column] = (
            values.astype(object)
            .where(values.notna(), np.nan)
        )

    # Remove identifier columns.
    data = data.drop(columns=config["identifiers"])

    # Validate and encode the target.
    target = config["target"]

    if config["task"] == "classification":
        data[target] = (
            data[target]
            .astype("string")
            .str.strip()
            .map({"No": 0, "Yes": 1})
        )
    else:
        data[target] = pd.to_numeric(
            data[target], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    if data[target].isna().any():
        raise ValueError("Target contains missing or invalid values.")

    if config["task"] == "classification":
        data[target] = data[target].astype(int)

    return data


def create_preprocessor(dataset, scale_numeric=True):
    """Create an unfitted preprocessing transformer."""

    if dataset not in DATASET_CONFIG:
        raise ValueError(f"Unsupported dataset: {dataset}")

    config = DATASET_CONFIG[dataset]

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_steps)

    transformers = [
        (
            "numerical",
            numerical_pipeline,
            config["numerical"],
        )
    ]

    if config["categorical"]:
        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ])

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                config["categorical"],
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def prepare_dataset(
    df,
    dataset,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
):
    """Clean data and create reproducible train/test partitions."""

    data = clean_dataset(df, dataset)
    config = DATASET_CONFIG[dataset]

    features = config["numerical"] + config["categorical"]

    X = data[features]
    y = data[config["target"]]

    stratify = (
        y if config["task"] == "classification"
        else None
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    return X_train, X_test, y_train, y_test


def build_model_pipeline(dataset, model, scale_numeric=True):
    """Combine preprocessing and a model for leakage-safe training."""

    return Pipeline([
        (
            "preprocessor",
            create_preprocessor(dataset, scale_numeric),
        ),
        ("model", model),
    ])


def run_preprocessing(dataset):
    """Execute and verify preprocessing for a benchmark dataset."""

    config = DATASET_CONFIG[dataset]
    path = RAW_DATA_DIR / config["filename"]

    df = pd.read_csv(path)

    X_train, X_test, y_train, y_test = prepare_dataset(
        df, dataset
    )

    preprocessor = create_preprocessor(dataset)

    # Learn preprocessing parameters from training data only.
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    print(f"\n{'=' * 55}")
    print(f"Dataset: {dataset}")
    print(f"Task: {config['task']}")
    print(f"Target: {config['target']}")
    print(f"Original dataset shape: {df.shape}")

    print("\nBefore preprocessing:")
    print(f"Training features: {X_train.shape}")
    print(f"Testing features:  {X_test.shape}")

    print("\nAfter preprocessing:")
    print(f"Training features: {X_train_processed.shape}")
    print(f"Testing features:  {X_test_processed.shape}")
    print(f"Transformed feature count: {len(feature_names)}")

    if config["task"] == "classification":
        print("\nTraining target distribution:")
        print(y_train.value_counts().sort_index())

        print("\nTesting target distribution:")
        print(y_test.value_counts().sort_index())

    print("\nPreprocessing completed successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="DataPilot AI preprocessing engine"
    )

    parser.add_argument(
        "--dataset",
        choices=["california", "telco", "all"],
        default="all",
    )

    args = parser.parse_args()

    datasets = (
        list(DATASET_CONFIG)
        if args.dataset == "all"
        else [args.dataset]
    )

    for dataset in datasets:
        run_preprocessing(dataset)


if __name__ == "__main__":
    main()