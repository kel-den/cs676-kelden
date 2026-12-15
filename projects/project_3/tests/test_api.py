
"""
Automated tests for the DataPilot AI REST API.

Computational endpoints use existing datasets and reports.
AI Agent and Judge responses are mocked to avoid API costs.
"""

import unittest

from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api import app, sessions


# --------------------------------------------------
# Test fixtures
# --------------------------------------------------

def mock_agent_result():

    return {
        "success": True,
        "model": "mock-claude-haiku",
        "response": "The model achieved an MAE of 0.320.",
        "tools_used": ["evaluate_model"],
        "tool_history": [],
        "tool_calls": 1,
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "api_calls": 2,
        },
        "execution_time_seconds": 0.1,
    }


def mock_judge_result():

    return {
        "success": True,
        "verdict": "passed",
        "total_score": 10,
        "issues": [],
        "summary": "The response is correct.",
        "final_response": (
            "The model achieved an MAE of 0.320."
        ),
        "evidence_validation": {
            "status": "passed",
        },
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "api_calls": 1,
        },
        "execution_time_seconds": 0.1,
    }


# --------------------------------------------------
# System and computational endpoints
# --------------------------------------------------

class TestComputationalAPI(unittest.TestCase):

    def setUp(self):

        self.client = TestClient(app)

        self.addCleanup(self.client.close)

    def test_health(self):

        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["status"],
            "healthy",
        )

    def test_supported_datasets(self):

        response = self.client.get("/datasets")

        self.assertEqual(response.status_code, 200)

        payload = response.json()

        self.assertTrue(payload["success"])

        datasets = payload["data"]["supported_datasets"]

        self.assertEqual(
            {item["dataset"] for item in datasets},
            {"california", "telco"},
        )

    def test_california_profile(self):

        response = self.client.get(
            "/profile/california"
        )

        self.assertEqual(response.status_code, 200)

        overview = response.json()["data"][
            "report"
        ]["dataset_overview"]

        self.assertEqual(overview["rows"], 20640)
        self.assertEqual(overview["columns"], 9)

    def test_telco_profile(self):

        response = self.client.get("/profile/telco")

        self.assertEqual(response.status_code, 200)

        overview = response.json()["data"][
            "report"
        ]["dataset_overview"]

        self.assertEqual(overview["rows"], 7043)
        self.assertEqual(overview["columns"], 21)

    def test_california_eda(self):

        response = self.client.get("/eda/california")

        self.assertEqual(response.status_code, 200)

        report = response.json()["data"]["report"]

        self.assertEqual(
            report["task_type"],
            "regression",
        )

    def test_telco_eda(self):

        response = self.client.get("/eda/telco")

        self.assertEqual(response.status_code, 200)

        report = response.json()["data"]["report"]

        self.assertEqual(
            report["task_type"],
            "classification",
        )

    def test_california_results(self):

        response = self.client.get(
            "/results/california"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()["data"]

        self.assertEqual(
            data["selected_model"],
            "random_forest_regressor",
        )

        self.assertTrue(data["test_set_evaluated"])

    def test_telco_results(self):

        response = self.client.get("/results/telco")

        self.assertEqual(response.status_code, 200)

        data = response.json()["data"]

        self.assertEqual(
            data["selected_model"],
            "logistic_regression",
        )

        self.assertTrue(data["test_set_evaluated"])

    def test_unsupported_dataset(self):

        for endpoint in [
            "/profile/unknown",
            "/eda/unknown",
            "/results/unknown",
        ]:

            with self.subTest(endpoint=endpoint):

                response = self.client.get(endpoint)

                self.assertEqual(
                    response.status_code,
                    404,
                )

    @patch("src.api.execute_tool")
    def test_tool_failure(self, mock_tool):

        mock_tool.return_value = {
            "success": False,
            "error_type": "RuntimeError",
            "error": "Simulated failure",
        }

        response = self.client.get("/datasets")

        self.assertEqual(response.status_code, 500)

        self.assertNotIn(
            "Simulated failure",
            response.text,
        )


# --------------------------------------------------
# Chat endpoint
# --------------------------------------------------

class TestChatAPI(unittest.TestCase):

    def setUp(self):

        sessions.clear()

        self.client = TestClient(app)

        self.addCleanup(self.client.close)

        self.addCleanup(sessions.clear)

        agent_patch = patch(
            "src.api.DataPilotAgent"
        )

        judge_patch = patch(
            "src.api.DataPilotJudge"
        )

        self.mock_agent_class = agent_patch.start()

        self.mock_judge_class = judge_patch.start()

        self.addCleanup(agent_patch.stop)

        self.addCleanup(judge_patch.stop)

        self.agent = (
            self.mock_agent_class.return_value
        )

        self.judge = (
            self.mock_judge_class.return_value
        )

        self.agent.chat.return_value = (
            mock_agent_result()
        )

        self.judge.evaluate.return_value = (
            mock_judge_result()
        )

    def test_successful_chat(self):

        response = self.client.post(
            "/chat",
            json={"message": "Explain the model."},
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertTrue(result["success"])

        self.assertTrue(result["session_id"])

        self.assertEqual(
            result["judge"]["verdict"],
            "passed",
        )

        self.assertEqual(
            result["judge"]["score"],
            10,
        )

        self.agent.chat.assert_called_once_with(
            "Explain the model."
        )

        self.judge.evaluate.assert_called_once()

    def test_session_continuity(self):

        first = self.client.post(
            "/chat",
            json={"message": "Explain the model."},
        ).json()

        second = self.client.post(
            "/chat",
            json={
                "message": "What does its MAE mean?",
                "session_id": first["session_id"],
            },
        )

        self.assertEqual(second.status_code, 200)

        self.assertEqual(
            second.json()["session_id"],
            first["session_id"],
        )

        self.mock_agent_class.assert_called_once()

        self.assertEqual(
            self.agent.chat.call_count,
            2,
        )

    def test_separate_sessions(self):

        first = self.client.post(
            "/chat",
            json={"message": "First conversation"},
        ).json()

        second = self.client.post(
            "/chat",
            json={"message": "Second conversation"},
        ).json()

        self.assertNotEqual(
            first["session_id"],
            second["session_id"],
        )

        self.assertEqual(
            self.mock_agent_class.call_count,
            2,
        )

    def test_unknown_session(self):

        response = self.client.post(
            "/chat",
            json={
                "message": "Continue conversation.",
                "session_id": "unknown-session",
            },
        )

        self.assertEqual(response.status_code, 404)

        self.mock_agent_class.assert_not_called()

    def test_invalid_message(self):

        for payload in [
            {},
            {"message": ""},
            {"message": "   "},
            {"message": "x" * 4001},
        ]:

            with self.subTest(payload=payload):

                response = self.client.post(
                    "/chat",
                    json=payload,
                )

                self.assertEqual(
                    response.status_code,
                    422,
                )

        self.mock_agent_class.assert_not_called()

    def test_agent_failure(self):

        self.agent.chat.return_value = {
            "success": False,
            "error": "Simulated agent failure",
        }

        response = self.client.post(
            "/chat",
            json={"message": "Explain the model."},
        )

        self.assertEqual(response.status_code, 502)

        self.judge.evaluate.assert_not_called()

    def test_judge_unavailable(self):

        review = mock_judge_result()

        review.update({
            "success": False,
            "verdict": "unavailable",
            "total_score": None,
            "final_response": None,
        })

        self.judge.evaluate.return_value = review

        response = self.client.post(
            "/chat",
            json={"message": "Explain the model."},
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(
            result["judge"]["verdict"],
            "unavailable",
        )

        self.assertEqual(
            result["response"],
            result["original_response"],
        )

        self.assertIn(
            "not been verified",
            result["judge"]["summary"],
        )

    def test_judge_corrected_response(self):

        review = mock_judge_result()

        review.update({
            "verdict": "failed",
            "total_score": 5,
            "final_response": (
                "Corrected statistical explanation."
            ),
        })

        self.judge.evaluate.return_value = review

        response = self.client.post(
            "/chat",
            json={"message": "Explain the model."},
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(
            result["judge"]["verdict"],
            "failed",
        )

        self.assertEqual(
            result["response"],
            "Corrected statistical explanation.",
        )

    def test_invalid_evidence_blocks_answer(self):

        review = mock_judge_result()

        review.update({
            "success": False,
            "verdict": "failed",
            "total_score": None,
            "final_response": None,
            "evidence_validation": {
                "status": "failed",
            },
        })

        self.judge.evaluate.return_value = review

        response = self.client.post(
            "/chat",
            json={"message": "Explain the model."},
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(
            result["judge"]["evidence_validation"],
            "failed",
        )

        self.assertIn(
            "failed validation",
            result["response"],
        )

        self.assertNotEqual(
            result["response"],
            result["original_response"],
        )

    def test_judge_exception_handled(self):

        self.judge.evaluate.side_effect = (
            RuntimeError("Simulated judge failure")
        )

        response = self.client.post(
            "/chat",
            json={"message": "Explain the model."},
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(
            result["judge"]["verdict"],
            "unavailable",
        )

        self.assertNotIn(
            "Simulated judge failure",
            response.text,
        )


if __name__ == "__main__":
    unittest.main()
