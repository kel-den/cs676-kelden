import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import make_scorer, precision_score
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    LogisticRegression,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_validate,
)

from src.preprocessing import (
    DATASET_CONFIG,
    prepare_dataset,
    build_model_pipeline,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"

RANDOM_STATE = 42
CV_FOLDS = 5
N_JOBS = 2


def get_models(task_type):
    """Return candidate models and preprocessing configurations."""

    if task_type == "regression":
        return {
            "dummy_regressor": {
                "model": DummyRegressor(strategy="mean"),
                "scale_numeric": False,
            },
            "linear_regression": {
                "model": LinearRegression(),
                "scale_numeric": True,
            },
            "ridge_regression": {
                "model": Ridge(alpha=1.0),
                "scale_numeric": True,
            },
            "random_forest_regressor": {
                "model": RandomForestRegressor(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
                "scale_numeric": False,
            },
        }

    if task_type == "classification":
        return {
            "dummy_classifier": {
                "model": DummyClassifier(
                    strategy="most_frequent"
                ),
                "scale_numeric": False,
            },
            "logistic_regression": {
                "model": LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
                "scale_numeric": True,
            },
            "decision_tree": {
                "model": DecisionTreeClassifier(
                    random_state=RANDOM_STATE
                ),
                "scale_numeric": False,
            },
            "random_forest_classifier": {
                "model": RandomForestClassifier(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
                "scale_numeric": False,
            },
        }

    raise ValueError(f"Unsupported task type: {task_type}")


def get_cv_strategy(task_type, n_splits=CV_FOLDS):
    """Create a reproducible cross-validation strategy."""

    if task_type == "regression":
        return KFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

    if task_type == "classification":
        return StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

    raise ValueError(f"Unsupported task type: {task_type}")


def get_scoring_metrics(task_type):
    """Return evaluation metrics for cross-validation."""

    if task_type == "regression":
        return {
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        }

    if task_type == "classification":
        return {
            "accuracy": "accuracy",
            "precision": make_scorer( precision_score, zero_division=0,),
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
        }

    raise ValueError(f"Unsupported task type: {task_type}")


def summarize_cv_results(cv_results, task_type):
    """Convert cross-validation scores into readable statistics."""

    metrics = get_scoring_metrics(task_type)
    summary = {}

    for metric in metrics:
        scores = np.asarray(
            cv_results[f"test_{metric}"],
            dtype=float,
        )

        # Scikit-learn represents error metrics as negative scores.
        if metric in {"rmse", "mae"}:
            scores = -scores

        summary[metric] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "fold_scores": scores.tolist(),
        }

    return summary


def evaluate_candidate(
    dataset,
    model_name,
    model_config,
    X_train,
    y_train,
    n_splits=CV_FOLDS,
    n_jobs=N_JOBS,
):
    """Evaluate one candidate using training-only cross-validation."""

    task_type = DATASET_CONFIG[dataset]["task"]

    pipeline = build_model_pipeline(
        dataset=dataset,
        model=model_config["model"],
        scale_numeric=model_config["scale_numeric"],
    )

    cv = get_cv_strategy(task_type, n_splits)
    scoring = get_scoring_metrics(task_type)

    start = time.perf_counter()

    cv_results = cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=n_jobs,
        error_score="raise",
    )

    elapsed = time.perf_counter() - start

    validation_metrics = summarize_cv_results(
        cv_results, task_type
    )

    # Summarize training scores for overfitting analysis.
    training_results = {
        f"test_{metric}": cv_results[f"train_{metric}"]
        for metric in scoring
    }

    training_metrics = summarize_cv_results(
        training_results, task_type
    )

    return {
        "model_name": model_name,
        "parameters": model_config["model"].get_params(),
        "scale_numeric": model_config["scale_numeric"],
        "cv_folds": n_splits,
        "validation_metrics": validation_metrics,
        "training_metrics": training_metrics,
        "mean_fit_time_seconds": float(
            np.mean(cv_results["fit_time"])
        ),
        "total_time_seconds": round(elapsed, 4),
    }


def rank_models(results, task_type):
    """Rank candidate models using the primary validation metric."""

    if task_type == "regression":
        return sorted(
            results,
            key=lambda result: (
                result["validation_metrics"]["rmse"]["mean"]
            ),
        )

    if task_type == "classification":
        return sorted(
            results,
            key=lambda result: (
                result["validation_metrics"]["f1"]["mean"]
            ),
            reverse=True,
        )

    raise ValueError(f"Unsupported task type: {task_type}")


def save_results(results, output_path):
    """Save machine learning results as strict JSON."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False,
        )

    print(f"\nResults saved: {output_path}")

    return output_path


def print_model_comparison(results, task_type):
    """Display a concise model performance comparison."""

    print("\nCross-validation model comparison")
    print("-" * 85)

    if task_type == "regression":
        print(
            f"{'Model':<28}"
            f"{'RMSE':>10}"
            f"{'MAE':>10}"
            f"{'R2':>10}"
            f"{'Time(s)':>12}"
        )

        for result in results:
            metrics = result["validation_metrics"]

            print(
                f"{result['model_name']:<28}"
                f"{metrics['rmse']['mean']:>10.4f}"
                f"{metrics['mae']['mean']:>10.4f}"
                f"{metrics['r2']['mean']:>10.4f}"
                f"{result['total_time_seconds']:>12.2f}"
            )

    else:
        print(
            f"{'Model':<28}"
            f"{'Accuracy':>10}"
            f"{'Precision':>10}"
            f"{'Recall':>10}"
            f"{'F1':>10}"
            f"{'ROC-AUC':>10}"
        )

        for result in results:
            metrics = result["validation_metrics"]

            print(
                f"{result['model_name']:<28}"
                f"{metrics['accuracy']['mean']:>10.4f}"
                f"{metrics['precision']['mean']:>10.4f}"
                f"{metrics['recall']['mean']:>10.4f}"
                f"{metrics['f1']['mean']:>10.4f}"
                f"{metrics['roc_auc']['mean']:>10.4f}"
            )

    print("-" * 85)


def run_baseline_experiment(
    dataset,
    n_splits=CV_FOLDS,
    n_jobs=N_JOBS,
):
    """Compare initial models without evaluating the test set."""

    if dataset not in DATASET_CONFIG:
        raise ValueError(f"Unsupported dataset: {dataset}")

    config = DATASET_CONFIG[dataset]
    task_type = config["task"]

    df = pd.read_csv(
        RAW_DATA_DIR / config["filename"]
    )

    X_train, X_test, y_train, y_test = prepare_dataset(
        df, dataset
    )

    print(f"\n{'=' * 85}")
    print(f"Dataset: {dataset}")
    print(f"Task: {task_type}")
    print(f"Training observations: {len(X_train)}")
    print(f"Reserved test observations: {len(X_test)}")
    print(f"Cross-validation folds: {n_splits}")
    print(f"Parallel workers: {n_jobs}")
    print(f"{'=' * 85}")

    models = get_models(task_type)
    results = []

    experiment_start = time.perf_counter()

    for model_name, model_config in models.items():
        print(
            f"\nEvaluating {model_name}...",
            flush=True,
        )

        result = evaluate_candidate(
            dataset=dataset,
            model_name=model_name,
            model_config=model_config,
            X_train=X_train,
            y_train=y_train,
            n_splits=n_splits,
            n_jobs=n_jobs,
        )

        results.append(result)

        print(
            f"Completed in "
            f"{result['total_time_seconds']:.2f} seconds."
        )

    ranked_results = rank_models(results, task_type)

    primary_metric = (
        "rmse" if task_type == "regression" else "f1"
    )

    best_model = ranked_results[0]

    report = {
        "dataset": dataset,
        "task_type": task_type,
        "target_column": config["target"],
        "experiment_type": "initial_model_comparison",
        "random_state": RANDOM_STATE,
        "cv_folds": n_splits,
        "training_observations": len(X_train),
        "testing_observations": len(X_test),
        "original_feature_count": X_train.shape[1],
        "primary_metric": primary_metric,
        "test_set_evaluated": False,
        "models_evaluated": len(results),
        "best_initial_model": best_model["model_name"],
        "best_initial_cv_score": (
            best_model["validation_metrics"]
            [primary_metric]["mean"]
        ),
        "model_results": ranked_results,
        "total_experiment_time_seconds": round(
            time.perf_counter() - experiment_start, 4
        ),
    }

    print_model_comparison(ranked_results, task_type)

    print(
        f"\nBest initial model: "
        f"{report['best_initial_model']}"
    )

    print(
        f"Best CV {primary_metric.upper()}: "
        f"{report['best_initial_cv_score']:.4f}"
    )

    print("Held-out test set evaluated: No")

    save_results(
        report,
        OUTPUT_DIR / dataset / "baseline_results.json",
    )

    return report


def main():
    parser = argparse.ArgumentParser(
        description="DataPilot AI machine learning engine"
    )

    parser.add_argument(
        "--dataset",
        choices=["california", "telco", "all"],
        default="all",
    )

    parser.add_argument(
        "--cv-folds",
        type=int,
        default=CV_FOLDS,
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=N_JOBS,
    )

    args = parser.parse_args()

    datasets = (
        list(DATASET_CONFIG)
        if args.dataset == "all"
        else [args.dataset]
    )

    for dataset in datasets:
        run_baseline_experiment(
            dataset=dataset,
            n_splits=args.cv_folds,
            n_jobs=args.n_jobs,
        )


if __name__ == "__main__":
    main()