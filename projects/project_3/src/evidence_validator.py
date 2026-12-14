
import math

from numbers import Real


TOLERANCE = 1e-6


def is_valid_number(value):
    """Check whether a value is a finite real number."""
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def add_issue(issues, code, message, severity="error"):
    issues.append({
        "code": code,
        "severity": severity,
        "message": message,
    })


def check_metric(
    metrics,
    name,
    issues,
    minimum=None,
    maximum=None,
):
    """Validate a numerical metric and its allowed range."""

    value = metrics.get(name)

    if not is_valid_number(value):
        add_issue(
            issues,
            "INVALID_METRIC",
            f"{name} is missing or is not a finite number.",
        )
        return False

    if minimum is not None and value < minimum - TOLERANCE:
        add_issue(
            issues,
            "METRIC_OUT_OF_RANGE",
            f"{name} must be at least {minimum}.",
        )
        return False

    if maximum is not None and value > maximum + TOLERANCE:
        add_issue(
            issues,
            "METRIC_OUT_OF_RANGE",
            f"{name} must not exceed {maximum}.",
        )
        return False

    return True


# --------------------------------------------------
# Regression validation
# --------------------------------------------------

def validate_regression_metrics(metrics):
    issues = []

    rmse_valid = check_metric(
        metrics, "rmse", issues, minimum=0
    )

    mae_valid = check_metric(
        metrics, "mae", issues, minimum=0
    )

    check_metric(
        metrics, "r2", issues, maximum=1
    )

    if rmse_valid and mae_valid:
        if metrics["rmse"] + TOLERANCE < metrics["mae"]:
            add_issue(
                issues,
                "RMSE_BELOW_MAE",
                "RMSE cannot be smaller than MAE "
                "for the same set of prediction errors.",
            )

    return issues


# --------------------------------------------------
# Classification validation
# --------------------------------------------------

def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def validate_classification_metrics(
    metrics,
    expected_observations=None,
):
    issues = []

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ]

    for name in metric_names:
        check_metric(
            metrics,
            name,
            issues,
            minimum=0,
            maximum=1,
        )

    if "threshold" in metrics:
        check_metric(
            metrics,
            "threshold",
            issues,
            minimum=0,
            maximum=1,
        )

    matrix = metrics.get("confusion_matrix")

    if not isinstance(matrix, dict):
        add_issue(
            issues,
            "MISSING_CONFUSION_MATRIX",
            "Classification evidence must contain "
            "a confusion matrix.",
        )
        return issues

    required = [
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
    ]

    for name in required:
        value = matrix.get(name)

        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
        ):
            add_issue(
                issues,
                "INVALID_CONFUSION_MATRIX",
                f"{name} must be a non-negative integer.",
            )

    if any(
        issue["code"] == "INVALID_CONFUSION_MATRIX"
        for issue in issues
    ):
        return issues

    tn = matrix["true_negative"]
    fp = matrix["false_positive"]
    fn = matrix["false_negative"]
    tp = matrix["true_positive"]

    total = tn + fp + fn + tp

    if total == 0:
        add_issue(
            issues,
            "EMPTY_CONFUSION_MATRIX",
            "The confusion matrix contains no observations.",
        )
        return issues

    if (
        expected_observations is not None
        and total != expected_observations
    ):
        add_issue(
            issues,
            "OBSERVATION_COUNT_MISMATCH",
            f"Confusion matrix contains {total} observations, "
            f"but {expected_observations} were expected.",
        )

    calculated = {
        "accuracy": safe_divide(tp + tn, total),
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "f1": safe_divide(
            2 * tp,
            2 * tp + fp + fn,
        ),
    }

    for name, expected in calculated.items():
        reported = metrics.get(name)

        if is_valid_number(reported):
            if not math.isclose(
                reported,
                expected,
                rel_tol=TOLERANCE,
                abs_tol=TOLERANCE,
            ):
                add_issue(
                    issues,
                    "CONFUSION_MATRIX_METRIC_MISMATCH",
                    f"{name}: reported={reported:.6f}, "
                    f"calculated={expected:.6f}.",
                )

    return issues


# --------------------------------------------------
# Cross-validation checks
# --------------------------------------------------

def validate_cv_metrics(metrics, task_type):
    issues = []

    if not isinstance(metrics, dict) or not metrics:
        add_issue(
            issues,
            "MISSING_CV_METRICS",
            "Cross-validation metrics are unavailable.",
        )
        return issues

    means = {}

    for name, summary in metrics.items():
        if not isinstance(summary, dict):
            add_issue(
                issues,
                "INVALID_CV_SUMMARY",
                f"Invalid cross-validation summary for {name}.",
            )
            continue

        mean = summary.get("mean")
        std = summary.get("std")

        means[name] = mean

        if not is_valid_number(mean):
            add_issue(
                issues,
                "INVALID_CV_MEAN",
                f"Invalid cross-validation mean for {name}.",
            )

        if not is_valid_number(std) or std < 0:
            add_issue(
                issues,
                "INVALID_CV_STD",
                f"Invalid cross-validation standard "
                f"deviation for {name}.",
            )

    if task_type == "regression":
        issues.extend(
            validate_regression_metrics(means)
        )

    elif task_type == "classification":
        for name in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
        ]:
            check_metric(
                means,
                name,
                issues,
                minimum=0,
                maximum=1,
            )

    else:
        add_issue(
            issues,
            "INVALID_TASK_TYPE",
            f"Unsupported task type: {task_type}.",
        )

    return issues


# --------------------------------------------------
# Final evaluation evidence
# --------------------------------------------------

def validate_final_evaluation(data):
    issues = []

    task_type = data.get("task_type")
    metrics = data.get("test_metrics")
    baseline = data.get("baseline_test_metrics")
    observations = data.get("testing_observations")

    if data.get("test_set_evaluated") is not True:
        add_issue(
            issues,
            "INVALID_TEST_METADATA",
            "Final evaluation must indicate that "
            "the held-out test set was evaluated.",
        )

    if (
        not isinstance(observations, int)
        or isinstance(observations, bool)
        or observations <= 0
    ):
        add_issue(
            issues,
            "INVALID_TEST_COUNT",
            "Testing observations must be a positive integer.",
        )

    if not isinstance(metrics, dict):
        add_issue(
            issues,
            "MISSING_TEST_METRICS",
            "Final test metrics are unavailable.",
        )
        return issues

    if task_type == "regression":
        issues.extend(
            validate_regression_metrics(metrics)
        )

        if isinstance(baseline, dict):
            issues.extend(
                validate_regression_metrics(baseline)
            )

        if data.get("primary_metric") != "rmse":
            add_issue(
                issues,
                "INVALID_PRIMARY_METRIC",
                "The regression primary metric must be RMSE.",
            )

    elif task_type == "classification":
        issues.extend(
            validate_classification_metrics(
                metrics,
                observations,
            )
        )

        if isinstance(baseline, dict):
            issues.extend(
                validate_classification_metrics(
                    baseline,
                    observations,
                )
            )

        if data.get("primary_metric") != "f1":
            add_issue(
                issues,
                "INVALID_PRIMARY_METRIC",
                "The classification primary metric must be F1.",
            )

        threshold = data.get("selected_threshold")

        check_metric(
            {"threshold": threshold},
            "threshold",
            issues,
            minimum=0,
            maximum=1,
        )

        reported_threshold = metrics.get("threshold")

        if (
            is_valid_number(threshold)
            and is_valid_number(reported_threshold)
            and not math.isclose(
                threshold,
                reported_threshold,
                abs_tol=TOLERANCE,
            )
        ):
            add_issue(
                issues,
                "THRESHOLD_MISMATCH",
                "Selected threshold differs from the "
                "threshold used for final evaluation.",
            )

    else:
        add_issue(
            issues,
            "INVALID_TASK_TYPE",
            f"Unsupported task type: {task_type}.",
        )

    if not isinstance(baseline, dict):
        add_issue(
            issues,
            "MISSING_BASELINE_METRICS",
            "Baseline test metrics are unavailable.",
        )

    return issues


# --------------------------------------------------
# Live training evidence
# --------------------------------------------------

def validate_training_evidence(data):
    issues = []

    if data.get("execution_mode") != "live_training":
        add_issue(
            issues,
            "INVALID_EXECUTION_MODE",
            "Training evidence must indicate live training.",
        )

    if data.get("test_set_evaluated") is not False:
        add_issue(
            issues,
            "TEST_SET_LEAKAGE_RISK",
            "Cross-validation training must not evaluate "
            "the held-out test set.",
        )

    result = data.get("result")

    if not isinstance(result, dict):
        add_issue(
            issues,
            "MISSING_TRAINING_RESULT",
            "Training results are unavailable.",
        )
        return issues

    issues.extend(
        validate_cv_metrics(
            result.get("validation_metrics"),
            data.get("task_type"),
        )
    )

    return issues


# --------------------------------------------------
# Model comparison evidence
# --------------------------------------------------

def validate_comparison_evidence(data):
    issues = []

    if data.get("test_set_evaluated") is not False:
        add_issue(
            issues,
            "TEST_SET_LEAKAGE_RISK",
            "Model comparison must use training-partition "
            "cross-validation rather than test results.",
        )

    task_type = data.get("task_type")
    models = data.get("model_comparison", [])

    if not isinstance(models, list) or not models:
        add_issue(
            issues,
            "MISSING_MODEL_COMPARISON",
            "No candidate model results are available.",
        )
        return issues

    for model in models:
        model_issues = validate_cv_metrics(
            model.get("validation_metrics"),
            task_type,
        )

        for issue in model_issues:
            issue["model"] = model.get("model_name")

        issues.extend(model_issues)

    return issues


# --------------------------------------------------
# Main evidence validator
# --------------------------------------------------

def validate_evidence(tool_history):
    """
    Validate computational evidence returned by agent tools.

    This function checks structured evidence, not the
    natural-language claims generated by Claude.
    """

    issues = []
    tools_checked = []
    successful_tools = 0

    for entry in tool_history:
        tool_name = entry.get("tool", "unknown")
        result = entry.get("result", {})

        tools_checked.append(tool_name)

        if not result.get("success"):
            add_issue(
                issues,
                "TOOL_EXECUTION_FAILED",
                f"{tool_name} did not execute successfully.",
                severity="warning",
            )
            continue

        successful_tools += 1

        data = result.get("data")

        if not isinstance(data, dict):
            add_issue(
                issues,
                "INVALID_TOOL_EVIDENCE",
                f"{tool_name} returned invalid evidence.",
            )
            continue

        if tool_name == "evaluate_model":
            tool_issues = validate_final_evaluation(data)

        elif tool_name == "train_model":
            tool_issues = validate_training_evidence(data)

        elif tool_name == "compare_models":
            tool_issues = validate_comparison_evidence(data)

        else:
            # Profiling, EDA and dataset listing receive
            # basic evidence structure validation.
            tool_issues = []

        for issue in tool_issues:
            issue["tool"] = tool_name

        issues.extend(tool_issues)

    errors = [
        issue for issue in issues
        if issue["severity"] == "error"
    ]

    warnings = [
        issue for issue in issues
        if issue["severity"] == "warning"
    ]

    if not tool_history:
        status = "no_evidence"

    elif errors:
        status = "failed"

    elif warnings:
        status = "warning"

    else:
        status = "passed"

    return {
        "status": status,
        "valid": not errors,
        "has_evidence": successful_tools > 0,
        "tools_checked": tools_checked,
        "successful_tools": successful_tools,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "issues": issues,
    }
