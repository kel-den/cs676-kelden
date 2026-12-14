
import json
import time
from pathlib import Path

import pandas as pd

from src.data_profiler import profile_dataset
from src.eda_engine import generate_eda_report
from src.preprocessing import (
    DATASET_CONFIG,
    prepare_dataset,
)
from src.ml_engine import (
    get_models,
    evaluate_candidate,
)
from src.model_evaluator import reconstruct_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODEL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"

DATASET_NAMES = {
    "california": "California Housing",
    "telco": "IBM Telco Customer Churn",
}

SUPPORTED_DATASETS = list(DATASET_CONFIG)


# --------------------------------------------------
# Tool definitions for Claude
# --------------------------------------------------

def dataset_schema():
    return {
        "type": "string",
        "enum": SUPPORTED_DATASETS,
        "description": "Supported benchmark dataset.",
    }


def define_tool(name, description, properties, required):
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


TOOLS = [
    define_tool(
        "list_datasets",
        "List supported datasets, prediction targets, "
        "machine learning tasks and available algorithms.",
        {},
        [],
    ),
    define_tool(
        "profile_dataset",
        "Execute data profiling to identify dimensions, "
        "feature types, missing values, duplicates, "
        "descriptive statistics and target characteristics.",
        {"dataset": dataset_schema()},
        ["dataset"],
    ),
    define_tool(
        "explore_dataset",
        "Execute exploratory data analysis, including "
        "correlations, distributions and relationships "
        "between predictors and the target.",
        {"dataset": dataset_schema()},
        ["dataset"],
    ),
    define_tool(
        "compare_models",
        "Retrieve previously computed cross-validation "
        "results and compare candidate models. "
        "Does not retrain models.",
        {
            "dataset": dataset_schema(),
            "stage": {
                "type": "string",
                "enum": ["baseline", "optimized"],
                "description": "Model comparison stage.",
            },
        },
        ["dataset"],
    ),
    define_tool(
        "train_model",
        "Train a supported model using five-fold "
        "cross-validation on the training partition. "
        "Does not evaluate or tune against the held-out "
        "test set. Use only for explicit training requests.",
        {
            "dataset": dataset_schema(),
            "model_name": {
                "type": "string",
                "description": (
                    "Exact supported algorithm identifier."
                ),
            },
            "configuration": {
                "type": "string",
                "enum": ["default", "optimized"],
                "description": "Model parameter configuration.",
            },
        },
        ["dataset", "model_name"],
    ),
    define_tool(
        "evaluate_model",
        "Retrieve the previously computed final held-out "
        "test evaluation, baseline comparison, selected "
        "model, threshold and model interpretation.",
        {"dataset": dataset_schema()},
        ["dataset"],
    ),
]


# --------------------------------------------------
# Dataset and report utilities
# --------------------------------------------------

def validate_dataset_name(dataset):
    if dataset not in DATASET_CONFIG:
        raise ValueError(
            f"Unsupported dataset: {dataset}. "
            f"Available datasets: {SUPPORTED_DATASETS}"
        )

    return DATASET_CONFIG[dataset]


def load_dataset(dataset):
    config = validate_dataset_name(dataset)
    path = RAW_DATA_DIR / config["filename"]

    if not path.is_file():
        raise FileNotFoundError(
            "Dataset is unavailable. Run "
            "scripts/load_dataset.py first."
        )

    return pd.read_csv(path)


def load_model_report(dataset, filename):
    validate_dataset_name(dataset)

    path = MODEL_OUTPUT_DIR / dataset / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Required experiment report is missing: "
            f"{filename}"
        )

    with path.open(encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# Tool implementations
# --------------------------------------------------

def list_datasets_tool():
    datasets = []

    for dataset, config in DATASET_CONFIG.items():
        models = get_models(config["task"])

        datasets.append({
            "dataset": dataset,
            "name": DATASET_NAMES[dataset],
            "task_type": config["task"],
            "target_column": config["target"],
            "available_models": list(models),
            "numerical_features": config["numerical"],
            "categorical_features": config["categorical"],
            "excluded_identifiers": config["identifiers"],
        })

    return {
        "supported_datasets": datasets,
        "scope": (
            "Model training is restricted to the two "
            "supported benchmark datasets."
        ),
    }


def profile_dataset_tool(dataset):
    config = validate_dataset_name(dataset)
    df = load_dataset(dataset)

    report = profile_dataset(
        df,
        target_column=config["target"],
        task_type=config["task"],
    )

    return {
        "dataset": dataset,
        "execution_mode": "live_computation",
        "report": report,
    }


def explore_dataset_tool(dataset):
    config = validate_dataset_name(dataset)
    df = load_dataset(dataset)

    report = generate_eda_report(
        df,
        target_column=config["target"],
        task_type=config["task"],
    )

    return {
        "dataset": dataset,
        "execution_mode": "live_computation",
        "report": report,
    }


def compare_models_tool(dataset, stage="optimized"):
    if stage not in {"baseline", "optimized"}:
        raise ValueError("Invalid comparison stage.")

    filename = (
        "baseline_results.json"
        if stage == "baseline"
        else "optimization_results.json"
    )

    report = load_model_report(dataset, filename)

    comparison = []

    for result in report["model_results"]:
        comparison.append({
            "model_name": result["model_name"],
            "configuration": result.get(
                "selected_configuration", "default"
            ),
            "validation_metrics": {
                metric: {
                    "mean": values["mean"],
                    "std": values["std"],
                }
                for metric, values
                in result["validation_metrics"].items()
            },
            "training_metrics": {
                metric: values["mean"]
                for metric, values
                in result["training_metrics"].items()
            },
            "parameters": result["parameters"],
        })

    return {
        "dataset": dataset,
        "execution_mode": "saved_experiment",
        "stage": stage,
        "task_type": report["task_type"],
        "primary_metric": report["primary_metric"],
        "cv_folds": report["cv_folds"],
        "training_observations": report[
            "training_observations"
        ],
        "test_set_evaluated": False,
        "best_model": comparison[0]["model_name"],
        "model_comparison": comparison,
    }


def train_model_tool(
    dataset,
    model_name,
    configuration="default",
):
    config = validate_dataset_name(dataset)
    task_type = config["task"]
    models = get_models(task_type)

    if model_name not in models:
        raise ValueError(
            f"{model_name} is not supported for "
            f"{task_type}. Available models: "
            f"{list(models)}"
        )

    if configuration not in {"default", "optimized"}:
        raise ValueError("Invalid model configuration.")

    model_config = models[model_name]

    if configuration == "optimized":
        report = load_model_report(
            dataset, "optimization_results.json"
        )

        saved_result = next(
            (
                result
                for result in report["model_results"]
                if result["model_name"] == model_name
            ),
            None,
        )

        if saved_result is None:
            raise ValueError(
                "Optimized configuration is unavailable."
            )

        pipeline = reconstruct_pipeline(
            dataset, saved_result
        )

        model_config = {
            "model": pipeline.named_steps["model"],
            "scale_numeric": saved_result["scale_numeric"],
        }

        effective_configuration = saved_result.get(
            "selected_configuration", "initial"
        )
    else:
        effective_configuration = "default"

    df = load_dataset(dataset)

    X_train, _, y_train, _ = prepare_dataset(
        df, dataset
    )

    result = evaluate_candidate(
        dataset=dataset,
        model_name=model_name,
        model_config=model_config,
        X_train=X_train,
        y_train=y_train,
        n_splits=5,
        n_jobs=2,
    )

    return {
        "dataset": dataset,
        "task_type": task_type,
        "execution_mode": "live_training",
        "requested_configuration": configuration,
        "effective_configuration": effective_configuration,
        "training_observations": len(X_train),
        "test_set_evaluated": False,
        "result": result,
    }


def evaluate_model_tool(dataset):
    report = load_model_report(
        dataset, "final_results.json"
    )

    threshold_summary = []

    for result in report.get(
        "threshold_optimization", []
    ):
        threshold_summary.append({
            "model_name": result["model_name"],
            "selected_threshold": result[
                "selected_threshold"
            ],
            "default_f1": result[
                "default_threshold_metrics"
            ]["f1"],
            "optimized_f1": result[
                "optimized_threshold_metrics"
            ]["f1"],
        })

    return {
        "dataset": dataset,
        "execution_mode": "saved_experiment",
        "task_type": report["task_type"],
        "primary_metric": report["primary_metric"],
        "selected_model": report["selected_model"],
        "selected_parameters": report[
            "selected_parameters"
        ],
        "selected_threshold": report[
            "selected_threshold"
        ],
        "training_observations": report[
            "training_observations"
        ],
        "testing_observations": report[
            "testing_observations"
        ],
        "test_set_evaluated": report[
            "test_set_evaluated"
        ],
        "test_metrics": report["test_metrics"],
        "baseline_model": report["baseline_model"],
        "baseline_test_metrics": report[
            "baseline_test_metrics"
        ],
        "cross_validation_metrics": report[
            "cross_validation_metrics"
        ],
        "threshold_summary": threshold_summary,
        "residual_analysis": report[
            "residual_analysis"
        ],
        "model_interpretation": report[
            "model_interpretation"
        ],
    }


# --------------------------------------------------
# Tool dispatcher
# --------------------------------------------------

TOOL_HANDLERS = {
    "list_datasets": list_datasets_tool,
    "profile_dataset": profile_dataset_tool,
    "explore_dataset": explore_dataset_tool,
    "compare_models": compare_models_tool,
    "train_model": train_model_tool,
    "evaluate_model": evaluate_model_tool,
}


def execute_tool(tool_name, arguments):
    start = time.perf_counter()

    try:
        if tool_name not in TOOL_HANDLERS:
            raise ValueError(
                f"Unknown tool: {tool_name}"
            )

        if not isinstance(arguments, dict):
            raise ValueError(
                "Tool arguments must be a dictionary."
            )

        result = TOOL_HANDLERS[tool_name](**arguments)

        response = {
            "success": True,
            "tool": tool_name,
            "data": result,
            "execution_time_seconds": round(
                time.perf_counter() - start, 4
            ),
        }

        # Ensure the response is valid JSON.
        json.dumps(response, allow_nan=False)

        return response

    except Exception as error:
        return {
            "success": False,
            "tool": tool_name,
            "error_type": type(error).__name__,
            "error": str(error),
            "execution_time_seconds": round(
                time.perf_counter() - start, 4
            ),
        }
