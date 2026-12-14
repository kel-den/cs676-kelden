import argparse
import json
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from sklearn.model_selection import cross_val_predict

from src.preprocessing import (
    DATASET_CONFIG,
    prepare_dataset,
    build_model_pipeline,
)

from src.ml_engine import (
    RAW_DATA_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
    N_JOBS,
    get_models,
    get_cv_strategy,
    save_results,
)


def evaluate_regression(y_true, y_pred):
    """Calculate regression performance metrics."""

    return {
        "rmse": float(
            root_mean_squared_error(y_true, y_pred)
        ),
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "r2": float(
            r2_score(y_true, y_pred)
        ),
    }


def evaluate_classification(
    y_true,
    probabilities,
    threshold=0.5,
):
    """Evaluate binary classification at a given threshold."""

    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def analyze_residuals(y_true, y_pred):
    """Summarize regression prediction errors."""

    residuals = (
        np.asarray(y_true)
        - np.asarray(y_pred)
    )

    return {
        "mean": float(np.mean(residuals)),
        "median": float(np.median(residuals)),
        "std": float(np.std(residuals)),
        "minimum": float(np.min(residuals)),
        "maximum": float(np.max(residuals)),
        "q25": float(
            np.percentile(residuals, 25)
        ),
        "q75": float(
            np.percentile(residuals, 75)
        ),
        "positive_residuals": int(
            np.sum(residuals > 0)
        ),
        "negative_residuals": int(
            np.sum(residuals < 0)
        ),
    }


def reconstruct_pipeline(dataset, model_result):
    """Rebuild a model from its selected configuration."""

    task_type = DATASET_CONFIG[dataset]["task"]

    models = get_models(task_type)

    model_name = model_result["model_name"]

    model = models[model_name]["model"]

    model.set_params(
        **model_result["parameters"]
    )

    return build_model_pipeline(
        dataset=dataset,
        model=model,
        scale_numeric=model_result["scale_numeric"],
    )


def optimize_threshold(
    dataset,
    model_result,
    X_train,
    y_train,
    n_splits,
    n_jobs=N_JOBS,
):
    """Select a threshold using training-only OOF predictions."""

    pipeline = reconstruct_pipeline(
        dataset,
        model_result,
    )

    cv = get_cv_strategy(
        "classification",
        n_splits,
    )

    probabilities = cross_val_predict(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=n_jobs,
    )[:, 1]

    thresholds = np.round(
        np.linspace(0.10, 0.90, 81),
        2,
    )

    results = [
        evaluate_classification(
            y_train,
            probabilities,
            threshold,
        )
        for threshold in thresholds
    ]

    # Maximize F1. For ties, prefer higher accuracy,
    # then the threshold closest to 0.5.
    best = max(
        results,
        key=lambda result: (
            result["f1"],
            result["accuracy"],
            -abs(result["threshold"] - 0.5),
        ),
    )

    default = evaluate_classification(
        y_train,
        probabilities,
        threshold=0.5,
    )

    return {
        "model_name": model_result["model_name"],
        "default_threshold_metrics": default,
        "optimized_threshold_metrics": best,
        "selected_threshold": best["threshold"],
        "f1_improvement": (
            best["f1"] - default["f1"]
        ),
        "thresholds_evaluated": len(results),
        "threshold_results": results,
    }


def extract_model_interpretation(pipeline):
    """Extract model-specific feature importance or coefficients."""

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    model = pipeline.named_steps["model"]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    if hasattr(model, "feature_importances_"):

        importance = [
            {
                "feature": str(feature),
                "importance": float(value),
            }
            for feature, value in zip(
                feature_names,
                model.feature_importances_,
            )
        ]

        importance.sort(
            key=lambda item: item["importance"],
            reverse=True,
        )

        return {
            "method": "impurity_based_feature_importance",
            "features": importance,
        }

    if hasattr(model, "coef_"):

        coefficients = np.asarray(
            model.coef_
        ).ravel()

        features = [
            {
                "feature": str(feature),
                "coefficient": float(value),
            }
            for feature, value in zip(
                feature_names,
                coefficients,
            )
        ]

        features.sort(
            key=lambda item: abs(
                item["coefficient"]
            ),
            reverse=True,
        )

        return {
            "method": "model_coefficients",
            "features": features,
        }

    return {
        "method": "not_available",
        "features": [],
    }


def run_final_evaluation(dataset, n_jobs=N_JOBS):
    """Select final models and evaluate reserved test data."""

    if dataset not in DATASET_CONFIG:
        raise ValueError(
            f"Unsupported dataset: {dataset}"
        )

    config = DATASET_CONFIG[dataset]
    task_type = config["task"]

    optimization_path = (
        OUTPUT_DIR
        / dataset
        / "optimization_results.json"
    )

    if not optimization_path.exists():
        raise FileNotFoundError(
            "Run hyperparameter optimization first."
        )

    with optimization_path.open(
        encoding="utf-8"
    ) as file:
        optimization_report = json.load(file)

    if optimization_report["random_state"] != RANDOM_STATE:
        raise ValueError(
            "Optimization random state does not match."
        )

    df = pd.read_csv(
        RAW_DATA_DIR / config["filename"]
    )

    X_train, X_test, y_train, y_test = (
        prepare_dataset(df, dataset)
    )

    if (
        len(X_train)
        != optimization_report["training_observations"]
        or len(X_test)
        != optimization_report["testing_observations"]
    ):
        raise ValueError(
            "Dataset split does not match optimization report."
        )

    model_results = optimization_report[
        "model_results"
    ]

    n_splits = optimization_report["cv_folds"]

    start = time.perf_counter()

    print(f"\n{'=' * 75}")
    print(f"Dataset: {dataset}")
    print(f"Task: {task_type}")
    print(f"Training observations: {len(X_train)}")
    print(f"Test observations: {len(X_test)}")
    print(f"{'=' * 75}")

    threshold_results = []
    selected_threshold = None

    # Select the final model using training data only.
    if task_type == "classification":

        for result in model_results:

            if result["model_name"] == "dummy_classifier":
                continue

            print(
                f"\nOptimizing threshold for "
                f"{result['model_name']}...",
                flush=True,
            )

            threshold_result = optimize_threshold(
                dataset=dataset,
                model_result=result,
                X_train=X_train,
                y_train=y_train,
                n_splits=n_splits,
                n_jobs=n_jobs,
            )

            threshold_results.append(
                threshold_result
            )

            print(
                f"Default F1: "
                f"{threshold_result['default_threshold_metrics']['f1']:.4f}"
            )

            print(
                f"Optimized F1: "
                f"{threshold_result['optimized_threshold_metrics']['f1']:.4f}"
            )

            print(
                f"Selected threshold: "
                f"{threshold_result['selected_threshold']:.2f}"
            )

        threshold_results.sort(
            key=lambda result: (
                result["optimized_threshold_metrics"]["f1"],
                result["optimized_threshold_metrics"]["accuracy"],
            ),
            reverse=True,
        )

        winner = threshold_results[0]

        selected_threshold = winner[
            "selected_threshold"
        ]

        selected_model = next(
            result
            for result in model_results
            if result["model_name"]
            == winner["model_name"]
        )

    else:
        selected_model = model_results[0]

    print(
        f"\nSelected final model: "
        f"{selected_model['model_name']}"
    )

    if selected_threshold is not None:
        print(
            f"Selected threshold: "
            f"{selected_threshold:.2f}"
        )

    # Refit the selected model on all training data.
    pipeline = reconstruct_pipeline(
        dataset,
        selected_model,
    )

    fit_start = time.perf_counter()

    pipeline.fit(X_train, y_train)

    fit_time = time.perf_counter() - fit_start

    # Final evaluation on the reserved test partition.
    if task_type == "regression":

        predictions = pipeline.predict(X_test)

        test_metrics = evaluate_regression(
            y_test,
            predictions,
        )

        residual_analysis = analyze_residuals(
            y_test,
            predictions,
        )

        baseline_name = "dummy_regressor"

    else:

        probabilities = pipeline.predict_proba(
            X_test
        )[:, 1]

        test_metrics = evaluate_classification(
            y_test,
            probabilities,
            selected_threshold,
        )

        residual_analysis = None

        baseline_name = "dummy_classifier"

    # Evaluate the predefined dummy benchmark.
    baseline_result = next(
        result
        for result in model_results
        if result["model_name"] == baseline_name
    )

    baseline_pipeline = reconstruct_pipeline(
        dataset,
        baseline_result,
    )

    baseline_pipeline.fit(X_train, y_train)

    if task_type == "regression":

        baseline_metrics = evaluate_regression(
            y_test,
            baseline_pipeline.predict(X_test),
        )

        improvement = (
            baseline_metrics["rmse"]
            - test_metrics["rmse"]
        )

    else:

        baseline_metrics = evaluate_classification(
            y_test,
            baseline_pipeline.predict_proba(
                X_test
            )[:, 1],
            threshold=0.5,
        )

        improvement = (
            test_metrics["f1"]
            - baseline_metrics["f1"]
        )

    interpretation = extract_model_interpretation(
        pipeline
    )

    report = {
        "dataset": dataset,
        "task_type": task_type,
        "target_column": config["target"],
        "experiment_type": "final_model_evaluation",
        "random_state": RANDOM_STATE,
        "cv_folds": n_splits,
        "training_observations": len(X_train),
        "testing_observations": len(X_test),
        "primary_metric": optimization_report[
            "primary_metric"
        ],
        "selected_model": selected_model[
            "model_name"
        ],
        "selected_configuration": selected_model[
            "selected_configuration"
        ],
        "selected_parameters": selected_model[
            "parameters"
        ],
        "selected_threshold": selected_threshold,
        "test_set_evaluated": True,
        "cross_validation_metrics": selected_model[
            "validation_metrics"
        ],
        "threshold_optimization": threshold_results,
        "test_metrics": test_metrics,
        "baseline_model": baseline_name,
        "baseline_test_metrics": baseline_metrics,
        "absolute_primary_metric_improvement": (
            float(improvement)
        ),
        "residual_analysis": residual_analysis,
        "model_interpretation": interpretation,
        "final_fit_time_seconds": round(
            fit_time, 4
        ),
        "total_evaluation_time_seconds": round(
            time.perf_counter() - start, 4
        ),
    }

    print("\nFinal held-out test metrics")
    print("-" * 50)

    for metric, value in test_metrics.items():

        if isinstance(value, float):
            print(f"{metric:<25}: {value:.4f}")
        else:
            print(f"{metric:<25}: {value}")

    print("\nDummy baseline test metrics")
    print("-" * 50)

    for metric, value in baseline_metrics.items():

        if isinstance(value, float):
            print(f"{metric:<25}: {value:.4f}")
        else:
            print(f"{metric:<25}: {value}")

    print("\nTop five model features")
    print("-" * 50)

    for feature in interpretation["features"][:5]:
        print(feature)

    save_results(
        report,
        OUTPUT_DIR
        / dataset
        / "final_results.json",
    )

    return report


def main():

    parser = argparse.ArgumentParser(
        description="DataPilot AI final model evaluator"
    )

    parser.add_argument(
        "--dataset",
        choices=["california", "telco", "all"],
        default="all",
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

        run_final_evaluation(
            dataset=dataset,
            n_jobs=args.n_jobs,
        )


if __name__ == "__main__":
    main()