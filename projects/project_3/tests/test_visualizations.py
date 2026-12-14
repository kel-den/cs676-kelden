
"""
DataPilot AI - Visualization Engine Tests

Verifies image generation, output handling,
figure cleanup, data preservation, and integration
with the existing EDA engine.
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.visualizations import (
    save_figure,
    plot_correlation_heatmap,
    plot_target_distribution,
    generate_visualizations
)

import matplotlib.pyplot as plt
import matplotlib.image as mpimg


class TestVisualizations(unittest.TestCase):

    def setUp(self):
        """Create temporary outputs and controlled datasets."""

        self.temp_dir = tempfile.TemporaryDirectory()

        self.output_dir = Path(self.temp_dir.name)

        self.regression_df = pd.DataFrame({
            "Income": [10, 20, 30, 40, 50, 60],
            "Rooms": [2, 3, 3, 4, 5, 6],
            "Price": [100, 200, 300, 400, 500, 600]
        })

        self.classification_df = pd.DataFrame({
            "tenure": [10, 20, 30, 40, 50, 60],
            "MonthlyCharges": [80, 90, 70, 40, 50, 60],
            "Contract": [
                "Monthly", "Monthly", "Monthly",
                "Annual", "Annual", "Annual"
            ],
            "Churn": [
                "Yes", "Yes", "No",
                "No", "No", "No"
            ]
        })

    def tearDown(self):
        """Release figures and remove temporary files."""

        plt.close("all")
        self.temp_dir.cleanup()

    def assert_valid_png(self, path):
        """Verify that an output is a readable PNG image."""

        path = Path(path)

        self.assertTrue(path.is_file())

        self.assertGreater(
            path.stat().st_size, 0
        )

        self.assertEqual(
            path.suffix.lower(), ".png"
        )

        with path.open("rb") as file:

            self.assertEqual(
                file.read(8),
                b"\x89PNG\r\n\x1a\n"
            )

        image = mpimg.imread(path)

        self.assertGreater(image.shape[0], 0)
        self.assertGreater(image.shape[1], 0)

    def test_figure_export(self):
        """Verify that figures are saved as valid PNG files."""

        fig, ax = plt.subplots()

        ax.plot([1, 2, 3], [2, 4, 6])

        output = self.output_dir / "test_plot.png"

        result = save_figure(fig, output)

        self.assertEqual(result, output)

        self.assert_valid_png(result)

    def test_automatic_directory_creation(self):
        """Verify nested output directories are created."""

        fig, ax = plt.subplots()

        ax.plot([1, 2], [3, 4])

        output = (
            self.output_dir
            / "nested"
            / "plots"
            / "test_plot.png"
        )

        self.assertFalse(output.parent.exists())

        save_figure(fig, output)

        self.assertTrue(output.parent.exists())

        self.assert_valid_png(output)

    def test_figure_cleanup(self):
        """Verify saved figures are closed."""

        fig, ax = plt.subplots()

        figure_number = fig.number

        self.assertTrue(
            plt.fignum_exists(figure_number)
        )

        save_figure(
            fig,
            self.output_dir / "cleanup.png"
        )

        self.assertFalse(
            plt.fignum_exists(figure_number)
        )

    def test_correlation_heatmap(self):
        """Verify correlation heatmap generation."""

        output = plot_correlation_heatmap(
            self.regression_df,
            self.output_dir / "heatmap.png"
        )

        self.assert_valid_png(output)

    def test_insufficient_numerical_columns(self):
        """Verify heatmap rejects insufficient numerical data."""

        df = pd.DataFrame({
            "Value": [1, 2, 3],
            "Category": ["A", "B", "C"]
        })

        output = self.output_dir / "invalid_heatmap.png"

        with self.assertRaises(ValueError):

            plot_correlation_heatmap(
                df,
                output
            )

        self.assertFalse(output.exists())

    def test_regression_visualization_workflow(self):
        """Verify the complete regression plotting workflow."""

        generated = generate_visualizations(
            df=self.regression_df,
            target_column="Price",
            task_type="regression",
            output_dir=self.output_dir,
            scatter_feature="Income"
        )

        expected = {
            "correlation_heatmap.png",
            "target_distribution.png",
            "feature_target_correlations.png",
            "feature_target_scatter.png"
        }

        actual = {
            path.name for path in generated
        }

        self.assertEqual(len(generated), 4)
        self.assertEqual(actual, expected)

        for path in generated:

            self.assert_valid_png(path)

    def test_classification_visualization_workflow(self):
        """Verify the complete classification plotting workflow."""

        generated = generate_visualizations(
            df=self.classification_df,
            target_column="Churn",
            task_type="classification",
            output_dir=self.output_dir,
            numerical_feature="tenure",
            mean_feature="MonthlyCharges",
            categorical_feature="Contract",
            positive_class="Yes"
        )

        expected = {
            "correlation_heatmap.png",
            "target_distribution.png",
            "numerical_by_class.png",
            "class_means.png",
            "categorical_target_rate.png"
        }

        actual = {
            path.name for path in generated
        }

        self.assertEqual(len(generated), 5)
        self.assertEqual(actual, expected)

        for path in generated:

            self.assert_valid_png(path)

    def test_original_data_preservation(self):
        """Verify visualization does not modify input data."""

        original = self.regression_df.copy(
            deep=True
        )

        generate_visualizations(
            df=self.regression_df,
            target_column="Price",
            task_type="regression",
            output_dir=self.output_dir
        )

        pd.testing.assert_frame_equal(
            self.regression_df,
            original
        )

    def test_invalid_task_type(self):
        """Verify unsupported visualization tasks are rejected."""

        output = self.output_dir / "invalid.png"

        with self.assertRaises(ValueError):

            plot_target_distribution(
                self.regression_df,
                target_column="Price",
                task_type="unknown",
                output_path=output
            )

        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
