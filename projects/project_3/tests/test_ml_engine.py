import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.ml_engine import (
    get_models,
    get_cv_strategy,
    summarize_cv_results,
    rank_models,
    save_results,
)

from src.model_optimizer import (
    get_search_spaces,
    compare_with_baseline,
)

from src.model_evaluator import (
    evaluate_regression,
    evaluate_classification,
    analyze_residuals,
    reconstruct_pipeline,
    optimize_threshold,
)


class TestMLEngine(unittest.TestCase):

    def test_regression_models(self):
        models = get_models("regression")

        self.assertEqual(
            set(models),
            {
                "dummy_regressor",
                "linear_regression",
                "ridge_regression",
                "random_forest_regressor",
            },
        )

    def test_classification_models(self):
        models = get_models("classification")

        self.assertEqual(
            set(models),
            {
                "dummy_classifier",
                "logistic_regression",
                "decision_tree",
                "random_forest_classifier",
            },
        )

    def test_invalid_task(self):
        with self.assertRaises(ValueError):
            get_models("unsupported")

    def test_cross_validation_folds(self):
        for task in ["regression", "classification"]:
            cv = get_cv_strategy(task, n_splits=5)

            self.assertEqual(cv.get_n_splits(), 5)
            self.assertTrue(cv.shuffle)
            self.assertEqual(cv.random_state, 42)

    def test_negative_error_conversion(self):
        scores = {
            "test_rmse": [-0.4, -0.6],
            "test_mae": [-0.2, -0.4],
            "test_r2": [0.7, 0.9],
        }

        result = summarize_cv_results(
            scores, "regression"
        )

        self.assertAlmostEqual(
            result["rmse"]["mean"], 0.5
        )

        self.assertAlmostEqual(
            result["mae"]["mean"], 0.3
        )

        self.assertAlmostEqual(
            result["r2"]["mean"], 0.8
        )

    def test_regression_ranking(self):
        results = [
            {
                "model_name": "A",
                "validation_metrics": {
                    "rmse": {"mean": 0.7}
                },
            },
            {
                "model_name": "B",
                "validation_metrics": {
                    "rmse": {"mean": 0.4}
                },
            },
        ]

        ranked = rank_models(
            results, "regression"
        )

        self.assertEqual(
            ranked[0]["model_name"], "B"
        )

    def test_classification_ranking(self):
        results = [
            {
                "model_name": "A",
                "validation_metrics": {
                    "f1": {"mean": 0.5}
                },
            },
            {
                "model_name": "B",
                "validation_metrics": {
                    "f1": {"mean": 0.7}
                },
            },
        ]

        ranked = rank_models(
            results, "classification"
        )

        self.assertEqual(
            ranked[0]["model_name"], "B"
        )

    def test_search_spaces(self):
        regression = get_search_spaces(
            "regression"
        )

        classification = get_search_spaces(
            "classification"
        )

        self.assertIn(
            "ridge_regression", regression
        )

        self.assertIn(
            "random_forest_regressor", regression
        )

        self.assertEqual(len(classification), 3)

    def test_optimization_improvement(self):
        baseline = {
            "validation_metrics": {
                "rmse": {"mean": 0.5}
            }
        }

        optimized = {
            "validation_metrics": {
                "rmse": {"mean": 0.4}
            }
        }

        result = compare_with_baseline(
            optimized, baseline, "rmse"
        )

        self.assertTrue(result["improved"])

        self.assertAlmostEqual(
            result["relative_improvement_percent"],
            20.0,
        )

    def test_optimization_deterioration(self):
        baseline = {
            "validation_metrics": {
                "f1": {"mean": 0.7}
            }
        }

        optimized = {
            "validation_metrics": {
                "f1": {"mean": 0.6}
            }
        }

        result = compare_with_baseline(
            optimized, baseline, "f1"
        )

        self.assertFalse(result["improved"])

    def test_perfect_regression(self):
        actual = [1, 2, 3, 4]

        metrics = evaluate_regression(
            actual, actual
        )

        self.assertAlmostEqual(metrics["rmse"], 0)
        self.assertAlmostEqual(metrics["mae"], 0)
        self.assertAlmostEqual(metrics["r2"], 1)

    def test_classification_metrics(self):
        actual = [0, 0, 1, 1]
        probabilities = [0.1, 0.7, 0.8, 0.4]

        result = evaluate_classification(
            actual, probabilities, 0.5
        )

        self.assertAlmostEqual(
            result["accuracy"], 0.5
        )

        self.assertAlmostEqual(
            result["precision"], 0.5
        )

        self.assertAlmostEqual(
            result["recall"], 0.5
        )

        self.assertAlmostEqual(
            result["f1"], 0.5
        )

        self.assertEqual(
            result["confusion_matrix"],
            {
                "true_negative": 1,
                "false_positive": 1,
                "false_negative": 1,
                "true_positive": 1,
            },
        )

    def test_threshold_effect(self):
        actual = [0, 0, 1, 1]
        probabilities = [0.1, 0.4, 0.6, 0.8]

        low = evaluate_classification(
            actual, probabilities, 0.3
        )

        high = evaluate_classification(
            actual, probabilities, 0.7
        )

        self.assertGreater(
            low["recall"], high["recall"]
        )

        self.assertAlmostEqual(
            low["roc_auc"], high["roc_auc"]
        )

    def test_zero_positive_predictions(self):
        result = evaluate_classification(
            [0, 0, 1, 1],
            [0, 0, 0, 0],
        )

        self.assertEqual(result["precision"], 0)
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["f1"], 0)
        self.assertAlmostEqual(result["roc_auc"], 0.5)

    def test_residual_analysis(self):
        actual = [3, 4, 5]
        predicted = [2, 4, 6]

        result = analyze_residuals(
            actual, predicted
        )

        self.assertAlmostEqual(result["mean"], 0)

        self.assertEqual(
            result["positive_residuals"], 1
        )

        self.assertEqual(
            result["negative_residuals"], 1
        )

    def test_pipeline_reconstruction(self):
        result = {
            "model_name": "ridge_regression",
            "parameters": {"alpha": 10},
            "scale_numeric": True,
        }

        pipeline = reconstruct_pipeline(
            "california", result
        )

        self.assertEqual(
            pipeline.named_steps["model"].alpha,
            10,
        )

        self.assertIn(
            "preprocessor", pipeline.named_steps
        )

    def test_threshold_optimization(self):
        import pandas as pd
        from src.preprocessing import DATASET_CONFIG

        config = DATASET_CONFIG["telco"]

        # Small synthetic dataset for a fast integration test.
        y = np.array([0, 1] * 20)

        X = pd.DataFrame({
            col: y.astype(float) + 1
            for col in config["numerical"]
        })

        for col in config["categorical"]:
            X[col] = "A"

        model_result = {
            "model_name": "logistic_regression",
            "parameters": {
                "max_iter": 2000,
                "random_state": 42,
            },
            "scale_numeric": True,
        }

        result = optimize_threshold(
            dataset="telco",
            model_result=model_result,
            X_train=X,
            y_train=y,
            n_splits=2,
            n_jobs=1,
        )

        self.assertEqual(
            result["thresholds_evaluated"], 81
        )

        self.assertGreaterEqual(
            result["f1_improvement"], 0
        )

        self.assertGreaterEqual(
            result["selected_threshold"], 0.10
        )

        self.assertLessEqual(
            result["selected_threshold"], 0.90
        )

    def test_json_export(self):
        with tempfile.TemporaryDirectory() as directory:
            path = (
                Path(directory)
                / "nested"
                / "results.json"
            )

            data = {"rmse": 0.4921}

            save_results(data, path)

            self.assertTrue(path.exists())

            loaded = json.loads(
                path.read_text()
            )

            self.assertEqual(loaded, data)


if __name__ == "__main__":
    unittest.main()