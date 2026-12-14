
import json
import unittest

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

from src.agent_tools import execute_tool

from src.evidence_validator import (
    validate_evidence,
    validate_regression_metrics,
    validate_classification_metrics,
)

from src.ai_judge import (
    CRITERIA,
    DataPilotJudge,
    parse_judge_response,
    determine_verdict,
)


# --------------------------------------------------
# Test fixtures
# --------------------------------------------------

def valid_review():

    return {
        "scores": {
            criterion: 2
            for criterion in CRITERIA
        },
        "issues": [],
        "summary": "The response is correct.",
        "corrected_response": "A correct response.",
    }


def sample_issue(severity="major"):

    return {
        "category": "statistical_interpretation",
        "severity": severity,
        "claim": "RMSE is average absolute error.",
        "explanation": "RMSE and MAE are different.",
        "correction": "MAE measures absolute error.",
    }


def mock_client(review=None, raw_text=None):

    client = Mock()

    if raw_text is None:
        raw_text = json.dumps(
            valid_review() if review is None else review
        )

    client.messages.create.return_value = SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(
                type="text",
                text=raw_text,
            )
        ],
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
        ),
    )

    return client


def get_evidence(dataset):

    arguments = {"dataset": dataset}

    result = execute_tool(
        "evaluate_model",
        arguments,
    )

    if not result["success"]:
        raise RuntimeError(result)

    return [{
        "tool": "evaluate_model",
        "arguments": arguments,
        "result": result,
    }]


# --------------------------------------------------
# Deterministic evidence validation
# --------------------------------------------------

class TestEvidenceValidator(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.regression = get_evidence("california")
        cls.classification = get_evidence("telco")

    def test_valid_regression_evidence(self):

        result = validate_evidence(self.regression)

        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["error_count"], 0)

    def test_valid_classification_evidence(self):

        result = validate_evidence(self.classification)

        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["error_count"], 0)

    def test_no_evidence(self):

        result = validate_evidence([])

        self.assertEqual(result["status"], "no_evidence")
        self.assertEqual(result["error_count"], 0)

    def test_incorrect_recall(self):

        evidence = deepcopy(self.classification)

        evidence[0]["result"]["data"][
            "test_metrics"
        ]["recall"] = 0.95

        result = validate_evidence(evidence)

        self.assertEqual(result["status"], "failed")
        self.assertGreater(result["error_count"], 0)

    def test_impossible_accuracy(self):

        evidence = deepcopy(self.classification)

        evidence[0]["result"]["data"][
            "test_metrics"
        ]["accuracy"] = 1.20

        result = validate_evidence(evidence)

        self.assertEqual(result["status"], "failed")

    def test_incorrect_confusion_matrix(self):

        evidence = deepcopy(self.classification)

        evidence[0]["result"]["data"][
            "test_metrics"
        ]["confusion_matrix"]["true_positive"] = 500

        result = validate_evidence(evidence)

        self.assertEqual(result["status"], "failed")

    def test_incorrect_test_metadata(self):

        evidence = deepcopy(self.classification)

        evidence[0]["result"]["data"][
            "test_set_evaluated"
        ] = False

        result = validate_evidence(evidence)

        self.assertEqual(result["status"], "failed")

    def test_invalid_regression_metrics(self):

        evidence = deepcopy(self.regression)

        evidence[0]["result"]["data"][
            "test_metrics"
        ]["rmse"] = -0.50

        result = validate_evidence(evidence)

        self.assertEqual(result["status"], "failed")


# --------------------------------------------------
# Judge JSON parsing
# --------------------------------------------------

class TestJudgeParser(unittest.TestCase):

    def test_valid_json(self):

        review = valid_review()

        result = parse_judge_response(
            json.dumps(review)
        )

        self.assertEqual(result, review)

    def test_markdown_fences(self):

        review = valid_review()

        text = (
            "```json\n"
            + json.dumps(review)
            + "\n```"
        )

        result = parse_judge_response(text)

        self.assertEqual(result, review)

    def test_invalid_json(self):

        with self.assertRaises(ValueError):

            parse_judge_response("Not valid JSON")

    def test_missing_criterion(self):

        review = valid_review()

        del review["scores"]["numerical_accuracy"]

        with self.assertRaises(ValueError):

            parse_judge_response(json.dumps(review))

    def test_invalid_score(self):

        review = valid_review()

        review["scores"]["numerical_accuracy"] = 3

        with self.assertRaises(ValueError):

            parse_judge_response(json.dumps(review))

    def test_invalid_issue_severity(self):

        review = valid_review()

        review["issues"] = [
            sample_issue("unknown")
        ]

        with self.assertRaises(ValueError):

            parse_judge_response(json.dumps(review))

    def test_missing_corrected_response(self):

        review = valid_review()

        del review["corrected_response"]

        with self.assertRaises(ValueError):

            parse_judge_response(json.dumps(review))


# --------------------------------------------------
# Verdict rules
# --------------------------------------------------

class TestVerdictRules(unittest.TestCase):

    def setUp(self):

        self.scores = valid_review()["scores"]

        self.validation = {
            "error_count": 0,
            "warning_count": 0,
        }

    def test_passed_verdict(self):

        verdict = determine_verdict(
            self.scores,
            [],
            self.validation,
        )

        self.assertEqual(verdict, "passed")

    def test_minor_issue_requires_revision(self):

        verdict = determine_verdict(
            self.scores,
            [sample_issue("minor")],
            self.validation,
        )

        self.assertEqual(verdict, "needs_revision")

    def test_major_issue_fails(self):

        verdict = determine_verdict(
            self.scores,
            [sample_issue("major")],
            self.validation,
        )

        self.assertEqual(verdict, "failed")

    def test_zero_score_fails(self):

        self.scores["numerical_accuracy"] = 0

        verdict = determine_verdict(
            self.scores,
            [],
            self.validation,
        )

        self.assertEqual(verdict, "failed")

    def test_invalid_evidence_fails(self):

        self.validation["error_count"] = 1

        verdict = determine_verdict(
            self.scores,
            [],
            self.validation,
        )

        self.assertEqual(verdict, "failed")


# --------------------------------------------------
# Mocked AI Judge execution
# --------------------------------------------------

class TestDataPilotJudge(unittest.TestCase):

    def test_correct_response_preserved(self):

        client = mock_client()

        judge = DataPilotJudge(client=client)

        original = "The original correct response."

        result = judge.evaluate(
            user_message="Explain the result.",
            agent_response=original,
            tool_history=[],
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["verdict"], "passed")
        self.assertEqual(result["total_score"], 10)
        self.assertEqual(result["final_response"], original)

        client.messages.create.assert_called_once()

    def test_incorrect_response_corrected(self):

        review = valid_review()

        review["scores"]["statistical_interpretation"] = 0

        review["issues"] = [sample_issue()]

        review["corrected_response"] = (
            "MAE measures mean absolute error."
        )

        client = mock_client(review=review)

        judge = DataPilotJudge(client=client)

        result = judge.evaluate(
            user_message="Explain RMSE.",
            agent_response="RMSE is absolute error.",
            tool_history=[],
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["verdict"], "failed")

        self.assertEqual(
            result["final_response"],
            review["corrected_response"],
        )

    def test_invalid_json_handled(self):

        client = mock_client(
            raw_text="Invalid JSON response."
        )

        judge = DataPilotJudge(client=client)

        result = judge.evaluate(
            user_message="Explain the model.",
            agent_response="Example response.",
        )

        self.assertFalse(result["success"])
        self.assertEqual(result["verdict"], "unavailable")
        self.assertIsNotNone(result["error"])

    def test_api_failure_handled(self):

        client = mock_client()

        client.messages.create.side_effect = (
            RuntimeError("Simulated API failure")
        )

        judge = DataPilotJudge(client=client)

        result = judge.evaluate(
            user_message="Explain the model.",
            agent_response="Example response.",
        )

        self.assertFalse(result["success"])
        self.assertEqual(result["verdict"], "unavailable")

    def test_invalid_evidence_blocks_api_call(self):

        evidence = get_evidence("telco")

        evidence[0]["result"]["data"][
            "test_metrics"
        ]["accuracy"] = 1.50

        client = mock_client()

        judge = DataPilotJudge(client=client)

        result = judge.evaluate(
            user_message="Explain model accuracy.",
            agent_response="Accuracy is 150 percent.",
            tool_history=evidence,
        )

        self.assertFalse(result["success"])
        self.assertEqual(result["verdict"], "failed")

        client.messages.create.assert_not_called()

    def test_agent_result_integration(self):

        client = mock_client()

        judge = DataPilotJudge(client=client)

        agent_result = {
            "success": True,
            "user_message": "Explain the result.",
            "response": "A correct response.",
            "tool_history": [],
        }

        result = judge.evaluate_agent_result(
            agent_result
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["verdict"], "passed")

    def test_unsuccessful_agent_rejected(self):

        judge = DataPilotJudge(
            client=mock_client()
        )

        with self.assertRaises(ValueError):

            judge.evaluate_agent_result({
                "success": False
            })

    def test_token_usage_recorded(self):

        judge = DataPilotJudge(
            client=mock_client()
        )

        result = judge.evaluate(
            user_message="Explain the model.",
            agent_response="Example response.",
        )

        self.assertEqual(
            result["usage"]["input_tokens"], 100
        )

        self.assertEqual(
            result["usage"]["output_tokens"], 50
        )

        self.assertEqual(
            result["usage"]["total_tokens"], 150
        )

        self.assertEqual(
            result["usage"]["api_calls"], 1
        )

# --------------------------------------------------
# Automatic retry mechanism
# --------------------------------------------------

class TestJudgeRetry(unittest.TestCase):

    def test_successful_retry(self):

        client = mock_client()

        invalid_response = mock_client(
            raw_text="Invalid JSON"
        ).messages.create.return_value

        valid_response = (
            client.messages.create.return_value
        )

        client.messages.create.side_effect = [
            invalid_response,
            valid_response,
        ]

        judge = DataPilotJudge(client=client)

        result = judge.evaluate(
            user_message="What is MAE?",
            agent_response="MAE measures absolute error.",
            tool_history=[],
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["verdict"], "passed")
        self.assertEqual(result["usage"]["api_calls"], 2)
        self.assertEqual(result["usage"]["total_tokens"], 300)
        self.assertEqual(client.messages.create.call_count, 2)

    def test_retry_limit_reached(self):

        client = mock_client(
            raw_text="Invalid JSON"
        )

        judge = DataPilotJudge(client=client)

        result = judge.evaluate(
            user_message="What is MAE?",
            agent_response="MAE measures absolute error.",
            tool_history=[],
        )

        self.assertFalse(result["success"])
        self.assertEqual(result["verdict"], "unavailable")
        self.assertEqual(result["usage"]["api_calls"], 2)
        self.assertEqual(client.messages.create.call_count, 2)
        self.assertIsNone(result["final_response"])
        self.assertIn("after 2 attempts", result["error"])

    def test_valid_response_does_not_retry(self):

        client = mock_client()

        judge = DataPilotJudge(client=client)

        result = judge.evaluate(
            user_message="What is MAE?",
            agent_response="MAE measures absolute error.",
            tool_history=[],
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["verdict"], "passed")
        self.assertEqual(result["usage"]["api_calls"], 1)

        client.messages.create.assert_called_once()


if __name__ == "__main__":
    unittest.main()
