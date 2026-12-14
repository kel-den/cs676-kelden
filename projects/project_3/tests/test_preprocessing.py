import unittest

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression

from src.preprocessing import (
    DATASET_CONFIG,
    clean_dataset,
    create_preprocessor,
    prepare_dataset,
    build_model_pipeline,
)


class TestPreprocessing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.california = pd.read_csv(
            "data/raw/california_housing.csv"
        )
        cls.telco = pd.read_csv(
            "data/raw/telco_customer_churn.csv"
        )

    def test_original_data_preservation(self):
        """Cleaning must not modify the original dataset."""
        original = self.telco.copy(deep=True)

        clean_dataset(self.telco, "telco")

        pd.testing.assert_frame_equal(
            self.telco, original
        )

    def test_telco_cleaning(self):
        """Verify identifier removal and target encoding."""
        cleaned = clean_dataset(self.telco, "telco")

        self.assertNotIn("customerID", cleaned.columns)
        self.assertEqual(len(cleaned), len(self.telco))
        self.assertEqual(set(cleaned["Churn"]), {0, 1})

        self.assertTrue(
            pd.api.types.is_numeric_dtype(
                cleaned["TotalCharges"]
            )
        )

        zero_tenure = cleaned["tenure"] == 0

        self.assertTrue(
            (cleaned.loc[zero_tenure, "TotalCharges"] == 0).all()
        )

    def test_train_test_split(self):
        """Verify expected split dimensions and no overlap."""
        for dataset, df, train_size, test_size in [
            ("california", self.california, 16512, 4128),
            ("telco", self.telco, 5634, 1409),
        ]:
            with self.subTest(dataset=dataset):
                X_train, X_test, y_train, y_test = (
                    prepare_dataset(df, dataset)
                )

                self.assertEqual(len(X_train), train_size)
                self.assertEqual(len(X_test), test_size)

                self.assertEqual(len(X_train), len(y_train))
                self.assertEqual(len(X_test), len(y_test))

                self.assertTrue(
                    X_train.index.intersection(
                        X_test.index
                    ).empty
                )

                target = DATASET_CONFIG[dataset]["target"]

                self.assertNotIn(target, X_train.columns)

    def test_reproducible_split(self):
        """Identical random seeds must produce identical splits."""
        first = prepare_dataset(self.california, "california")
        second = prepare_dataset(self.california, "california")

        for a, b in zip(first, second):
            self.assertTrue(a.equals(b))

    def test_classification_stratification(self):
        """Training and testing retain similar class proportions."""
        _, _, y_train, y_test = prepare_dataset(
            self.telco, "telco"
        )

        original_rate = (
            self.telco["Churn"] == "Yes"
        ).mean()

        self.assertAlmostEqual(
            y_train.mean(), original_rate, delta=0.01
        )

        self.assertAlmostEqual(
            y_test.mean(), original_rate, delta=0.01
        )

    def test_transformed_features(self):
        """Verify transformed dimensions and finite values."""
        for dataset, df, expected_features in [
            ("california", self.california, 8),
            ("telco", self.telco, 46),
        ]:
            with self.subTest(dataset=dataset):
                X_train, X_test, _, _ = prepare_dataset(
                    df, dataset
                )

                preprocessor = create_preprocessor(dataset)

                train = preprocessor.fit_transform(X_train)
                test = preprocessor.transform(X_test)

                self.assertEqual(
                    train.shape[1], expected_features
                )

                self.assertEqual(
                    test.shape[1], expected_features
                )

                for matrix in [train, test]:
                    if hasattr(matrix, "toarray"):
                        matrix = matrix.toarray()

                    self.assertTrue(
                        np.isfinite(matrix).all()
                    )

    def test_training_only_scaling(self):
        """Test data must not influence scaling parameters."""
        X_train, X_test, _, _ = prepare_dataset(
            self.california, "california"
        )

        preprocessor = create_preprocessor("california")
        preprocessor.fit(X_train)

        scaler = (
            preprocessor.named_transformers_["numerical"]
            .named_steps["scaler"]
        )

        expected_mean = X_train.mean().to_numpy()

        np.testing.assert_allclose(
            scaler.mean_, expected_mean
        )

        original_mean = scaler.mean_.copy()

        preprocessor.transform(X_test)

        np.testing.assert_array_equal(
            scaler.mean_, original_mean
        )

    def test_model_pipeline_integration(self):
        """Verify preprocessing integrates with an ML model."""
        X_train, X_test, y_train, _ = prepare_dataset(
            self.california, "california"
        )

        pipeline = build_model_pipeline(
            "california",
            LinearRegression()
        )

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        self.assertEqual(len(predictions), len(X_test))
        self.assertTrue(np.isfinite(predictions).all())


if __name__ == "__main__":
    unittest.main()