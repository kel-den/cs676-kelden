
"""
DataPilot AI - Exploratory Data Analysis Tests

Verifies statistical calculations, analytical preparation,
profiler integration, and invalid-input handling.
"""

import json
import unittest

import pandas as pd

from src.data_profiler import profile_dataset

from src.eda_engine import (
    prepare_eda_data,
    analyze_correlations,
    analyze_skewness,
    analyze_regression_target,
    analyze_classification_target,
    analyze_categorical_relationships,
    generate_eda_report
)


class TestEDAEngine(unittest.TestCase):

    def setUp(self):
        """Create controlled regression and classification data."""

        self.regression_df = pd.DataFrame({
            "Income": [10, 20, 30, 40, 50],
            "NegativeFeature": [5, 4, 3, 2, 1],
            "Constant": [1, 1, 1, 1, 1],
            "Price": [100, 200, 300, 400, 500]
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

    def test_pearson_correlation(self):
        """Verify perfect positive and negative correlations."""

        results = analyze_correlations(
            self.regression_df
        )["pearson"]

        self.assertEqual(
            results["Price"]["Income"], 1.0
        )

        self.assertEqual(
            results["Price"]["NegativeFeature"], -1.0
        )

    def test_spearman_correlation(self):
        """Verify monotonic rank correlation."""

        df = pd.DataFrame({
            "X": [1, 2, 3, 4, 5],
            "Y": [1, 4, 9, 16, 25]
        })

        results = analyze_correlations(df)

        self.assertEqual(
            results["spearman"]["X"]["Y"], 1.0
        )

        self.assertLess(
            results["pearson"]["X"]["Y"], 1.0
        )

    def test_constant_feature_correlation(self):
        """Verify undefined correlations are represented as null."""

        results = analyze_correlations(
            self.regression_df
        )

        self.assertIsNone(
            results["pearson"]["Constant"]["Price"]
        )

        self.assertIsNone(
            results["spearman"]["Constant"]["Price"]
        )

    def test_skewness(self):
        """Verify symmetric and right-skewed distributions."""

        df = pd.DataFrame({
            "Symmetric": [1, 2, 3, 4, 5],
            "RightSkewed": [1, 1, 2, 3, 100]
        })

        results = analyze_skewness(df)

        self.assertAlmostEqual(
            results["Symmetric"]["skewness"],
            0.0
        )

        self.assertEqual(
            results["RightSkewed"]["direction"],
            "right"
        )

        self.assertEqual(
            results["RightSkewed"]["interpretation"],
            "highly skewed"
        )

    def test_regression_target_analysis(self):
        """Verify feature-target correlation calculations."""

        results = analyze_regression_target(
            self.regression_df,
            "Price"
        )

        relationships = {
            item["feature"]: item
            for item in results[
                "feature_target_correlations"
            ]
        }

        self.assertEqual(
            relationships["Income"][
                "pearson_correlation"
            ],
            1.0
        )

        self.assertEqual(
            relationships["NegativeFeature"][
                "pearson_correlation"
            ],
            -1.0
        )

        self.assertNotIn("Price", relationships)
        self.assertNotIn("Constant", relationships)

    def test_classification_group_statistics(self):
        """Verify numerical summaries by target class."""

        results = analyze_classification_target(
            self.classification_df,
            "Churn"
        )

        tenure = results[
            "numerical_features_by_class"
        ]["tenure"]

        self.assertEqual(
            tenure["Yes"]["count"], 2
        )

        self.assertEqual(
            tenure["Yes"]["mean"], 15.0
        )

        self.assertEqual(
            tenure["No"]["mean"], 45.0
        )

    def test_categorical_relationships(self):
        """Verify category-level class percentages."""

        results = analyze_categorical_relationships(
            self.classification_df,
            "Churn"
        )

        contract = results["Contract"]

        self.assertEqual(
            contract["Monthly"]["total_observations"],
            3
        )

        self.assertEqual(
            contract["Monthly"]["class_counts"]["Yes"],
            2
        )

        self.assertAlmostEqual(
            contract["Monthly"][
                "class_percentages"
            ]["Yes"],
            66.67,
            places=2
        )

        self.assertEqual(
            contract["Annual"][
                "class_percentages"
            ]["Yes"],
            0.0
        )

    def test_identifier_exclusion(self):
        """Verify potential identifiers are excluded."""

        df = pd.DataFrame({
            "customerID": [
                f"CUST-{i:03d}" for i in range(30)
            ],
            "Charges": list(range(30)),
            "Churn": ["Yes", "No"] * 15
        })

        profile = profile_dataset(df)

        prepared = prepare_eda_data(
            df, profile, "Churn"
        )

        self.assertNotIn(
            "customerID", prepared.columns
        )

        self.assertEqual(len(prepared), 30)

    def test_numeric_string_conversion(self):
        """Verify temporary numerical conversion."""

        df = pd.DataFrame({
            "TotalCharges": ["100", "200", " ", "300"],
            "Churn": ["No", "Yes", "No", "Yes"]
        })

        profile = profile_dataset(df)

        prepared = prepare_eda_data(
            df, profile, "Churn"
        )

        self.assertTrue(
            pd.api.types.is_numeric_dtype(
                prepared["TotalCharges"]
            )
        )

        self.assertEqual(
            prepared["TotalCharges"].isna().sum(),
            1
        )

        self.assertEqual(len(prepared), 4)

    def test_missing_value_handling(self):
        """Verify group statistics use valid observations."""

        df = pd.DataFrame({
            "Charges": [100, None, 200, 300],
            "Churn": ["No", "No", "Yes", "Yes"]
        })

        results = analyze_classification_target(
            df, "Churn"
        )

        charges = results[
            "numerical_features_by_class"
        ]["Charges"]

        self.assertEqual(
            charges["No"]["count"], 1
        )

        self.assertEqual(
            charges["No"]["mean"], 100.0
        )

        self.assertIsNone(
            charges["No"]["std"]
        )

    def test_original_data_preservation(self):
        """Verify EDA does not modify the input dataset."""

        original = self.classification_df.copy(
            deep=True
        )

        generate_eda_report(
            self.classification_df,
            target_column="Churn",
            task_type="classification"
        )

        pd.testing.assert_frame_equal(
            self.classification_df,
            original
        )

    def test_regression_report_integration(self):
        """Verify the complete regression EDA workflow."""

        report = generate_eda_report(
            self.regression_df,
            target_column="Price",
            task_type="regression"
        )

        self.assertEqual(
            report["dataset_overview"]["rows"],
            5
        )

        self.assertIn("data_quality", report)
        self.assertIn("target_analysis", report)
        self.assertIn("correlations", report)
        self.assertIn("regression_analysis", report)

        self.assertNotIn(
            "classification_analysis", report
        )

        json.dumps(report, allow_nan=False)

    def test_classification_report_integration(self):
        """Verify the complete classification EDA workflow."""

        report = generate_eda_report(
            self.classification_df,
            target_column="Churn",
            task_type="classification"
        )

        self.assertEqual(
            report["dataset_overview"]["rows"],
            6
        )

        self.assertIn("classification_analysis", report)
        self.assertIn("categorical_relationships", report)
        self.assertIn("target_analysis", report)

        self.assertEqual(
            report["target_analysis"][
                "class_distribution"
            ]["Yes"]["count"],
            2
        )

        self.assertNotIn(
            "regression_analysis", report
        )

        json.dumps(report, allow_nan=False)

    def test_empty_dataset(self):
        """Verify empty datasets are rejected."""

        df = pd.DataFrame({
            "Price": []
        })

        with self.assertRaises(ValueError):

            generate_eda_report(
                df,
                target_column="Price",
                task_type="regression"
            )

    def test_invalid_input(self):
        """Verify invalid targets and task types are rejected."""

        with self.subTest("Missing target"):

            with self.assertRaises(ValueError):

                generate_eda_report(
                    self.regression_df,
                    target_column="Unknown",
                    task_type="regression"
                )

        with self.subTest("Unsupported task"):

            with self.assertRaises(ValueError):

                generate_eda_report(
                    self.regression_df,
                    target_column="Price",
                    task_type="unknown"
                )

        with self.subTest("Non-numerical regression target"):

            with self.assertRaises(ValueError):

                generate_eda_report(
                    self.classification_df,
                    target_column="Churn",
                    task_type="regression"
                )


if __name__ == "__main__":
    unittest.main()
