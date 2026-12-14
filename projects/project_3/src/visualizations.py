
"""
DataPilot AI - Visualization Engine

Generates reusable exploratory data visualizations
for regression and classification datasets.

Uses the existing profiling and EDA engines.
"""

import argparse
from pathlib import Path

import matplotlib

# Non-interactive backend for automated image generation.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_profiler import profile_dataset
from src.eda_engine import (
    prepare_eda_data,
    generate_eda_report
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda"

sns.set_theme(style="whitegrid")


def save_figure(fig, output_path):
    """Save a figure and release its memory."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    try:
        fig.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )
    finally:
        plt.close(fig)

    print(f"Saved: {output_path}")

    return output_path


def plot_correlation_heatmap(
    df,
    output_path,
    method="pearson"
):
    """Visualize numerical feature correlations."""

    numerical = df.select_dtypes(
        include="number"
    )

    if numerical.shape[1] < 2:
        raise ValueError(
            "At least two numerical columns are required."
        )

    correlation = numerical.corr(
        method=method
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(
        f"{method.title()} Correlation Heatmap"
    )

    return save_figure(fig, output_path)


def plot_target_distribution(
    df,
    target_column,
    task_type,
    output_path
):
    """Visualize regression or classification targets."""

    if task_type not in [
        "regression", "classification"
    ]:
        raise ValueError("Unsupported task type.")

    fig, ax = plt.subplots(figsize=(8, 5))

    if task_type == "regression":

        sns.histplot(
            data=df,
            x=target_column,
            bins=40,
            ax=ax
        )

        ax.set_title("Regression Target Distribution")
        ax.set_ylabel("Frequency")

    else:

        counts = df[target_column].value_counts()

        percentages = counts / counts.sum() * 100

        bars = ax.bar(
            counts.index.astype(str),
            counts.values
        )

        labels = [
            f"{count:,}\n({percentage:.2f}%)"
            for count, percentage in zip(
                counts.values,
                percentages.values
            )
        ]

        ax.bar_label(
            bars,
            labels=labels,
            padding=5
        )

        ax.margins(y=0.15)

        ax.set_title("Classification Target Distribution")
        ax.set_xlabel(target_column)
        ax.set_ylabel("Number of observations")

    return save_figure(fig, output_path)


def plot_feature_target_scatter(
    df,
    feature,
    target_column,
    output_path,
    max_samples=5000
):
    """Visualize a numerical feature-target relationship."""

    paired = df[
        [feature, target_column]
    ].dropna()

    if len(paired) > max_samples:

        paired = paired.sample(
            n=max_samples,
            random_state=42
        )

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.scatterplot(
        data=paired,
        x=feature,
        y=target_column,
        alpha=0.35,
        s=15,
        ax=ax
    )

    ax.set_title(
        f"{feature} vs. {target_column}"
    )

    ax.set_xlabel(feature)
    ax.set_ylabel(target_column)

    ax.text(
        0.02,
        0.98,
        f"Observations plotted: {len(paired):,}",
        transform=ax.transAxes,
        verticalalignment="top"
    )

    return save_figure(fig, output_path)


def plot_feature_target_correlations(
    report,
    output_path
):
    """Visualize correlations calculated by the EDA engine."""

    relationships = report[
        "regression_analysis"
    ]["feature_target_correlations"]

    if not relationships:
        raise ValueError(
            "No valid feature-target correlations."
        )

    correlations = pd.DataFrame(relationships)

    correlations = correlations.sort_values(
        "pearson_correlation"
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.barh(
        correlations["feature"],
        correlations["pearson_correlation"]
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlim(-1, 1)

    ax.set_title(
        "Pearson Feature-Target Correlations"
    )

    ax.set_xlabel("Pearson correlation coefficient")
    ax.set_ylabel("Feature")

    return save_figure(fig, output_path)


def plot_numerical_by_class(
    df,
    feature,
    target_column,
    output_path
):
    """Compare numerical distributions across classes."""

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x=target_column,
        y=feature,
        ax=ax
    )

    ax.set_title(
        f"{feature} by {target_column} Status"
    )

    return save_figure(fig, output_path)


def plot_class_means(
    report,
    feature,
    output_path
):
    """Visualize numerical class means from the EDA report."""

    groups = report[
        "classification_analysis"
    ]["numerical_features_by_class"][feature]

    labels = list(groups)

    means = [
        groups[label]["mean"]
        for label in labels
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(labels, means)

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5
    )

    ax.margins(y=0.15)

    ax.set_title(
        f"Average {feature} by Target Class"
    )

    ax.set_xlabel(report["target_column"])
    ax.set_ylabel(f"Mean {feature}")

    return save_figure(fig, output_path)


def plot_categorical_target_rate(
    report,
    feature,
    positive_class,
    output_path
):
    """Visualize positive-class percentages by category."""

    relationships = report[
        "categorical_relationships"
    ][feature]

    categories = list(relationships)

    percentages = [
        relationships[category][
            "class_percentages"
        ].get(str(positive_class), 0.0)
        for category in categories
    ]

    observations = [
        relationships[category][
            "total_observations"
        ]
        for category in categories
    ]

    plot_data = pd.DataFrame({
        "category": categories,
        "percentage": percentages,
        "observations": observations
    }).sort_values(
        "percentage",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        plot_data["category"],
        plot_data["percentage"]
    )

    labels = [
        f"{percentage:.1f}%\n(n={count:,})"
        for percentage, count in zip(
            plot_data["percentage"],
            plot_data["observations"]
        )
    ]

    ax.bar_label(
        bars,
        labels=labels,
        padding=5
    )

    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))

    ax.set_title(
        f"{report['target_column']} Rate by {feature}"
    )

    ax.set_xlabel(feature)
    ax.set_ylabel(
        f"Percentage of class '{positive_class}'"
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=15,
        ha="right"
    )

    return save_figure(fig, output_path)


def generate_visualizations(
    df,
    target_column,
    task_type,
    output_dir,
    scatter_feature=None,
    numerical_feature=None,
    mean_feature=None,
    categorical_feature=None,
    positive_class=None
):
    """Generate visualizations for a structured dataset."""

    output_dir = Path(output_dir)

    report = generate_eda_report(
        df,
        target_column,
        task_type
    )

    profile = profile_dataset(
        df,
        target_column=target_column,
        task_type=task_type
    )

    data = prepare_eda_data(
        df,
        profile,
        target_column
    )

    generated = []

    numerical = data.select_dtypes(
        include="number"
    )

    if numerical.shape[1] >= 2:

        generated.append(
            plot_correlation_heatmap(
                data,
                output_dir / "correlation_heatmap.png"
            )
        )

    generated.append(
        plot_target_distribution(
            data,
            target_column,
            task_type,
            output_dir / "target_distribution.png"
        )
    )

    if task_type == "regression":

        relationships = report[
            "regression_analysis"
        ]["feature_target_correlations"]

        if relationships:

            generated.append(
                plot_feature_target_correlations(
                    report,
                    output_dir /
                    "feature_target_correlations.png"
                )
            )

            # Use the strongest correlation by default.
            if scatter_feature is None:
                scatter_feature = relationships[0][
                    "feature"
                ]

        if scatter_feature is not None:

            generated.append(
                plot_feature_target_scatter(
                    data,
                    scatter_feature,
                    target_column,
                    output_dir /
                    "feature_target_scatter.png"
                )
            )

    else:

        if numerical_feature is not None:

            generated.append(
                plot_numerical_by_class(
                    data,
                    numerical_feature,
                    target_column,
                    output_dir /
                    "numerical_by_class.png"
                )
            )

        if mean_feature is not None:

            generated.append(
                plot_class_means(
                    report,
                    mean_feature,
                    output_dir /
                    "class_means.png"
                )
            )

        if (
            categorical_feature is not None
            and positive_class is not None
        ):

            generated.append(
                plot_categorical_target_rate(
                    report,
                    categorical_feature,
                    positive_class,
                    output_dir /
                    "categorical_target_rate.png"
                )
            )

    return generated


def main():
    """Generate visualizations for benchmark datasets."""

    parser = argparse.ArgumentParser(
        description="DataPilot AI Visualization Engine"
    )

    parser.add_argument(
        "--dataset",
        choices=["california", "telco", "all"],
        default="all"
    )

    args = parser.parse_args()

    if args.dataset in ["california", "all"]:

        print("\n--- California Housing Visualizations ---")

        df = pd.read_csv(
            RAW_DATA_DIR / "california_housing.csv"
        )

        generated = generate_visualizations(
            df=df,
            target_column="MedHouseVal",
            task_type="regression",
            output_dir=OUTPUT_DIR / "california",
            scatter_feature="MedInc"
        )

        print(f"Generated {len(generated)} visualizations.")

    if args.dataset in ["telco", "all"]:

        print("\n--- Telco Customer Churn Visualizations ---")

        df = pd.read_csv(
            RAW_DATA_DIR / "telco_customer_churn.csv"
        )

        generated = generate_visualizations(
            df=df,
            target_column="Churn",
            task_type="classification",
            output_dir=OUTPUT_DIR / "telco",
            numerical_feature="tenure",
            mean_feature="MonthlyCharges",
            categorical_feature="Contract",
            positive_class="Yes"
        )

        print(f"Generated {len(generated)} visualizations.")

    print("\nVisualization generation completed successfully.")


if __name__ == "__main__":
    main()
