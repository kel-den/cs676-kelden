import argparse
import json
import time

import pandas as pd

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
)

from src.preprocessing import (
    DATASET_CONFIG,
    prepare_dataset,
    build_model_pipeline,
)

from src.ml_engine import (
    RAW_DATA_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
    CV_FOLDS,
    N_JOBS,
    get_models,
    get_cv_strategy,
    get_scoring_metrics,
    summarize_cv_results,
    rank_models,
    save_results,
    print_model_comparison,
)


def get_search_spaces(task_type):
    """Define targeted hyperparameter search spaces."""

    if task_type == "regression":
        return {
            "ridge_regression": {
                "method": "grid",
                "parameters": {
                    "model__alpha": [
                        0.01, 0.1, 1, 10, 100
                    ],
                },
            },
            "random_forest_regressor": {
                "method": "randomized",
                "n_iter": 15,
                "parameters": {
                    "model__n_estimators": [
                        100, 200, 300
                    ],
                    "model__max_depth": [
                        None, 15, 25, 35
                    ],
                    "model__min_samples_split": [
                        2, 5, 10
                    ],
                    "model__min_samples_leaf": [
                        1, 2, 4
                    ],
                    "model__max_features": [
                        0.5, 0.75, 1.0
                    ],
                },
            },
        }

    if task_type == "classification":
        return {
            "logistic_regression": {
                "method": "grid",
                "parameters": {
                    "model__C": [
                        0.01, 0.1, 1, 10, 100
                    ],
                    "model__class_weight": [
                        None, "balanced"
                    ],
                },
            },
            "decision_tree": {
                "method": "grid",
                "parameters": {
                    "model__max_depth": [
                        3, 5, 7, 10, None
                    ],
                    "model__min_samples_leaf": [
                        1, 5, 10, 20
                    ],
                    "model__class_weight": [
                        None, "balanced"
                    ],
                },
            },
            "random_forest_classifier": {
                "method": "randomized",
                "n_iter": 20,
                "parameters": {
                    "model__n_estimators": [
                        100, 200, 300
                    ],
                    "model__max_depth": [
                        None, 5, 10, 20
                    ],
                    "model__min_samples_leaf": [
                        1, 2, 5, 10
                    ],
                    "model__max_features": [
                        "sqrt", "log2", 0.5
                    ],
                    "model__class_weight": [
                        None, "balanced"
                    ],
                },
            },
        }

    raise ValueError(
        f"Unsupported task type: {task_type}"
    )


def optimize_candidate(
    dataset,
    model_name,
    model_config,
    search_config,
    X_train,
    y_train,
    n_splits=CV_FOLDS,
    n_jobs=N_JOBS,
):
    """Optimize one model using training-only CV."""

    task_type = DATASET_CONFIG[dataset]["task"]

    primary_metric = (
        "rmse"
        if task_type == "regression"
        else "f1"
    )

    pipeline = build_model_pipeline(
        dataset=dataset,
        model=model_config["model"],
        scale_numeric=model_config["scale_numeric"],
    )

    scoring = get_scoring_metrics(task_type)
    cv = get_cv_strategy(task_type, n_splits)

    common_options = {
        "estimator": pipeline,
        "scoring": scoring,
        "cv": cv,
        "refit": primary_metric,
        "n_jobs": n_jobs,
        "return_train_score": True,
        "error_score": "raise",
        "verbose": 1,
    }

    if search_config["method"] == "grid":
        search = GridSearchCV(
            param_grid=search_config["parameters"],
            **common_options,
        )

    elif search_config["method"] == "randomized":
        search = RandomizedSearchCV(
            param_distributions=(
                search_config["parameters"]
            ),
            n_iter=search_config["n_iter"],
            random_state=RANDOM_STATE,
            **common_options,
        )

    else:
        raise ValueError("Unsupported search method")

    start = time.perf_counter()

    search.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    best_index = search.best_index_
    cv_results = search.cv_results_

    validation_scores = {}
    training_scores = {}

    for metric in scoring:
        validation_scores[f"test_{metric}"] = [
            cv_results[
                f"split{fold}_test_{metric}"
            ][best_index]
            for fold in range(n_splits)
        ]

        training_scores[f"test_{metric}"] = [
            cv_results[
                f"split{fold}_train_{metric}"
            ][best_index]
            for fold in range(n_splits)
        ]

    return {
        "model_name": model_name,
        "search_method": search_config["method"],
        "search_space": search_config["parameters"],
        "configurations_evaluated": len(
            cv_results["params"]
        ),
        "best_parameters": search.best_params_,
        "parameters": (
            search.best_estimator_
            .named_steps["model"]
            .get_params()
        ),
        "scale_numeric": model_config["scale_numeric"],
        "cv_folds": n_splits,
        "validation_metrics": summarize_cv_results(
            validation_scores, task_type
        ),
        "training_metrics": summarize_cv_results(
            training_scores, task_type
        ),
        "mean_fit_time_seconds": float(
            cv_results["mean_fit_time"][best_index]
        ),
        "total_time_seconds": round(elapsed, 4),
    }


def compare_with_baseline(
    optimized_result,
    baseline_result,
    primary_metric,
):
    """Measure performance improvement after tuning."""

    baseline_score = baseline_result[
        "validation_metrics"
    ][primary_metric]["mean"]

    optimized_score = optimized_result[
        "validation_metrics"
    ][primary_metric]["mean"]

    if primary_metric == "rmse":
        improvement = baseline_score - optimized_score
    else:
        improvement = optimized_score - baseline_score

    relative_improvement = (
        improvement / abs(baseline_score) * 100
        if baseline_score != 0
        else None
    )

    return {
        "metric": primary_metric,
        "baseline_score": baseline_score,
        "optimized_score": optimized_score,
        "absolute_improvement": improvement,
        "relative_improvement_percent": (
            relative_improvement
        ),
        "improved": improvement > 0,
    }


def run_optimization(
    dataset,
    n_splits=CV_FOLDS,
    n_jobs=N_JOBS,
):
    """Optimize candidate models and retain best results."""

    if dataset not in DATASET_CONFIG:
        raise ValueError(
            f"Unsupported dataset: {dataset}"
        )

    config = DATASET_CONFIG[dataset]
    task_type = config["task"]

    primary_metric = (
        "rmse"
        if task_type == "regression"
        else "f1"
    )

    baseline_path = (
        OUTPUT_DIR
        / dataset
        / "baseline_results.json"
    )

    if not baseline_path.exists():
        raise FileNotFoundError(
            "Run the baseline experiment first."
        )

    with baseline_path.open(
        encoding="utf-8"
    ) as file:
        baseline_report = json.load(file)

    if (
        baseline_report["cv_folds"] != n_splits
        or baseline_report["random_state"] != RANDOM_STATE
    ):
        raise ValueError(
            "Baseline and optimization must use "
            "the same CV settings."
        )

    baseline_models = {
        result["model_name"]: result
        for result in baseline_report["model_results"]
    }

    df = pd.read_csv(
        RAW_DATA_DIR / config["filename"]
    )

    X_train, X_test, y_train, y_test = prepare_dataset(
        df, dataset
    )

    models = get_models(task_type)
    search_spaces = get_search_spaces(task_type)

    optimized_results = []
    final_candidates = []

    start = time.perf_counter()

    print(f"\n{'=' * 85}")
    print(f"Dataset: {dataset}")
    print(f"Task: {task_type}")
    print(f"Optimization metric: {primary_metric}")
    print(f"CV folds: {n_splits}")
    print(f"Parallel workers: {n_jobs}")
    print(f"{'=' * 85}")

    for model_name, model_config in models.items():

        baseline = baseline_models[model_name]

        if model_name not in search_spaces:
            final_candidates.append({
                **baseline,
                "selected_configuration": "initial",
            })
            continue

        print(
            f"\nOptimizing {model_name}...",
            flush=True,
        )

        result = optimize_candidate(
            dataset=dataset,
            model_name=model_name,
            model_config=model_config,
            search_config=search_spaces[model_name],
            X_train=X_train,
            y_train=y_train,
            n_splits=n_splits,
            n_jobs=n_jobs,
        )

        comparison = compare_with_baseline(
            result,
            baseline,
            primary_metric,
        )

        result["baseline_comparison"] = comparison
        optimized_results.append(result)

        # Retain the original configuration if tuning
        # does not improve the primary CV metric.
        if comparison["improved"]:
            final_candidates.append({
                **result,
                "selected_configuration": "optimized",
            })
        else:
            final_candidates.append({
                **baseline,
                "selected_configuration": "initial",
            })

        print(
            f"Best parameters: "
            f"{result['best_parameters']}"
        )

        print(
            f"Initial {primary_metric.upper()}: "
            f"{comparison['baseline_score']:.4f}"
        )

        print(
            f"Optimized {primary_metric.upper()}: "
            f"{comparison['optimized_score']:.4f}"
        )

        print(
            f"Relative improvement: "
            f"{comparison['relative_improvement_percent']:.2f}%"
            if comparison["relative_improvement_percent"]
            is not None
            else "Relative improvement: undefined"
        )

        print(
            f"Optimization time: "
            f"{result['total_time_seconds']:.2f} seconds"
        )

    ranked_results = rank_models(
        final_candidates, task_type
    )

    best_model = ranked_results[0]

    report = {
        "dataset": dataset,
        "task_type": task_type,
        "target_column": config["target"],
        "experiment_type": "hyperparameter_optimization",
        "random_state": RANDOM_STATE,
        "cv_folds": n_splits,
        "training_observations": len(X_train),
        "testing_observations": len(X_test),
        "primary_metric": primary_metric,
        "test_set_evaluated": False,
        "best_initial_model": baseline_report[
            "best_initial_model"
        ],
        "best_initial_cv_score": baseline_report[
            "best_initial_cv_score"
        ],
        "best_model": best_model["model_name"],
        "best_configuration": best_model[
            "selected_configuration"
        ],
        "best_cv_score": best_model[
            "validation_metrics"
        ][primary_metric]["mean"],
        "total_configurations_evaluated": sum(
            result["configurations_evaluated"]
            for result in optimized_results
        ),
        "optimization_results": optimized_results,
        "model_results": ranked_results,
        "total_experiment_time_seconds": round(
            time.perf_counter() - start, 4
        ),
    }

    print_model_comparison(
        ranked_results, task_type
    )

    print(f"\nBest model: {report['best_model']}")

    print(
        f"Selected configuration: "
        f"{report['best_configuration']}"
    )

    print(
        f"Best CV {primary_metric.upper()}: "
        f"{report['best_cv_score']:.4f}"
    )

    print("Held-out test set evaluated: No")

    save_results(
        report,
        OUTPUT_DIR
        / dataset
        / "optimization_results.json",
    )

    return report


def main():
    parser = argparse.ArgumentParser(
        description="DataPilot AI model optimizer"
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
        run_optimization(
            dataset=dataset,
            n_splits=args.cv_folds,
            n_jobs=args.n_jobs,
        )


if __name__ == "__main__":
    main()