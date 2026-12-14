
"""
DataPilot AI - Data Profiling Tests

Verifies the correctness of the enhanced data profiling
engine using controlled datasets with known characteristics.
"""

import json
import unittest

import pandas as pd

from src.data_profiler import profile_dataset


class TestDataProfiler(unittest.TestCase):

    def setUp(self):
        """Create a dataset with known characteristics."""

        self.df = pd.DataFrame({
            "Age": [25, 30, 30, None],
            "Income": [40000, 50000, 50000, 60000],
            "Category": ["A", "B", "B", "A"]
        })

        self.profile = profile_dataset(self.df)

    # ----------------------------------------
    # Original profiling tests
    # ----------------------------------------

    def test_dataset_dimensions(self):
        """Verify the number of rows and columns."""

        overview = self.profile["dataset_overview"]

        self.assertEqual(overview["rows"], 4)
        self.assertEqual(overview["columns"], 3)

    def test_missing_values(self):
        """Verify explicit missing value detection."""

        quality = self.profile["data_quality"]

        self.assertEqual(
            quality["total_missing_values"], 1
        )

        self.assertEqual(
            quality["missing_values_per_column"]["Age"], 1
        )

    def test_duplicate_rows(self):
        """Verify duplicate row detection."""

        self.assertEqual(
            self.profile["data_quality"]["duplicate_rows"],
            1
        )

    def test_feature_types(self):
        """Verify numerical and categorical identification."""

        feature_types = self.profile["feature_types"]

        self.assertEqual(
            feature_types["numerical"],
            ["Age", "Income"]
        )

        self.assertEqual(
            feature_types["categorical"],
            ["Category"]
        )

    def test_descriptive_statistics(self):
        """Verify calculated numerical statistics."""

        statistics = self.profile["descriptive_statistics"]

        self.assertEqual(
            statistics["Income"]["mean"], 50000.0
        )

        self.assertEqual(
            statistics["Income"]["min"], 40000.0
        )

        self.assertEqual(
            statistics["Income"]["max"], 60000.0
        )

    # ----------------------------------------
    # Enhanced profiling tests
    # ----------------------------------------

    def test_whitespace_detection(self):
        """Verify empty and whitespace-only detection."""

        df = pd.DataFrame({
            "Charges": ["100", " ", "", "\t", "200"]
        })

        profile = profile_dataset(df)

        quality = profile["data_quality"]

        self.assertEqual(
            quality["total_blank_values"], 3
        )

        self.assertEqual(
            quality["blank_values_per_column"]["Charges"],
            3
        )

    def test_combined_missing_values(self):
        """Verify explicit and hidden missing values."""

        df = pd.DataFrame({
            "Charges": ["100", None, " ", "", "200"]
        })

        profile = profile_dataset(df)

        quality = profile["data_quality"]

        self.assertEqual(
            quality["total_missing_values"], 1
        )

        self.assertEqual(
            quality["total_blank_values"], 2
        )

        self.assertEqual(
            quality["total_missing_including_blanks"], 3
        )

    def test_numeric_string_detection(self):
        """Verify detection of numerical values as strings."""

        df = pd.DataFrame({
            "Charges": ["100.5", "200", "300", " "],
            "Category": ["A", "B", "A", "C"]
        })

        profile = profile_dataset(df)

        candidates = profile["feature_types"][
            "potential_numeric_strings"
        ]

        self.assertIn("Charges", candidates)
        self.assertNotIn("Category", candidates)

        self.assertEqual(
            candidates["Charges"]["conversion_ratio"],
            1.0
        )

    def test_identifier_detection(self):
        """Verify detection of highly unique text columns."""

        df = pd.DataFrame({
            "customerID": [
                f"CUST-{i:03d}" for i in range(30)
            ],
            "Category": ["A", "B"] * 15
        })

        profile = profile_dataset(df)

        identifiers = profile["potential_identifiers"]

        self.assertIn("customerID", identifiers)
        self.assertNotIn("Category", identifiers)

    def test_feature_cardinality(self):
        """Verify distinct value counts."""

        cardinality = self.profile["feature_cardinality"]

        self.assertEqual(
            cardinality["Category"]["unique_values"], 2
        )

        self.assertEqual(
            cardinality["Income"]["unique_values"], 3
        )

        self.assertEqual(
            cardinality["Category"]["uniqueness_ratio"],
            0.5
        )

    def test_categorical_distributions(self):
        """Verify categorical counts and percentages."""

        distribution = self.profile[
            "categorical_distributions"
        ]["Category"]["top_categories"]

        self.assertEqual(
            distribution["A"]["count"], 2
        )

        self.assertEqual(
            distribution["B"]["count"], 2
        )

        self.assertEqual(
            distribution["A"]["percentage"], 50.0
        )

    def test_classification_target(self):
        """Verify classification target distribution."""

        df = pd.DataFrame({
            "Churn": ["No", "No", "No", "Yes"]
        })

        profile = profile_dataset(
            df,
            target_column="Churn",
            task_type="classification"
        )

        target = profile["target_analysis"]

        self.assertEqual(
            target["task_type"], "classification"
        )

        self.assertEqual(
            target["unique_values"], 2
        )

        self.assertEqual(
            target["class_distribution"]["No"]["count"],
            3
        )

        self.assertEqual(
            target["class_distribution"]["Yes"]["percentage"],
            25.0
        )

    def test_class_imbalance(self):
        """Verify class imbalance ratio calculation."""

        df = pd.DataFrame({
            "Churn": ["No"] * 8 + ["Yes"] * 2
        })

        profile = profile_dataset(
            df,
            target_column="Churn",
            task_type="classification"
        )

        target = profile["target_analysis"]

        self.assertEqual(
            target["imbalance_ratio"], 4.0
        )

        self.assertTrue(
            target["potential_class_imbalance"]
        )

    def test_regression_target(self):
        """Verify numerical target statistics."""

        df = pd.DataFrame({
            "Price": [100, 200, 300, 400, 500]
        })

        profile = profile_dataset(
            df,
            target_column="Price",
            task_type="regression"
        )

        target = profile["target_analysis"]

        statistics = target["descriptive_statistics"]

        self.assertEqual(
            target["task_type"], "regression"
        )

        self.assertEqual(statistics["mean"], 300.0)
        self.assertEqual(statistics["min"], 100.0)
        self.assertEqual(statistics["max"], 500.0)

    def test_outlier_detection(self):
        """Verify IQR-based outlier detection."""

        df = pd.DataFrame({
            "Value": [10, 11, 12, 13, 14, 15, 100]
        })

        profile = profile_dataset(df)

        outliers = profile["potential_outliers"]["Value"]

        self.assertEqual(
            outliers["outlier_count"], 1
        )

        self.assertEqual(outliers["iqr"], 3.0)

        self.assertEqual(
            outliers["lower_bound"], 7.0
        )

        self.assertEqual(
            outliers["upper_bound"], 19.0
        )

    def test_data_preservation(self):
        """Verify profiling does not modify raw data."""

        df = pd.DataFrame({
            "Charges": ["100", " ", None, "200"],
            "Age": [25, 30, None, 40]
        })

        original = df.copy(deep=True)

        profile_dataset(df)

        pd.testing.assert_frame_equal(
            df, original
        )

    def test_json_serialization(self):
        """Verify strict JSON serialization."""

        serialized = json.dumps(
            self.profile,
            allow_nan=False
        )

        restored = json.loads(serialized)

        self.assertEqual(
            restored, self.profile
        )


if __name__ == "__main__":
    unittest.main()
