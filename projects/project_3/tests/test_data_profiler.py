
"""
DataPilot AI - Data Profiling Tests

Verifies the correctness of the reusable
data profiling engine using controlled datasets.
"""

import unittest

import pandas as pd

from src.data_profiler import profile_dataset


class TestDataProfiler(unittest.TestCase):

    def setUp(self):
        """Create a small dataset with known characteristics."""

        self.df = pd.DataFrame({
            "Age": [25, 30, 30, None],
            "Income": [40000, 50000, 50000, 60000],
            "Category": ["A", "B", "B", "A"]
        })

        self.profile = profile_dataset(self.df)

    def test_dataset_dimensions(self):
        """Verify the number of rows and columns."""

        overview = self.profile["dataset_overview"]

        self.assertEqual(overview["rows"], 4)
        self.assertEqual(overview["columns"], 3)

    def test_missing_values(self):
        """Verify missing value detection."""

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
            statistics["Income"]["mean"],
            50000.0
        )

        self.assertEqual(
            statistics["Income"]["min"],
            40000.0
        )

        self.assertEqual(
            statistics["Income"]["max"],
            60000.0
        )


if __name__ == "__main__":
    unittest.main()
