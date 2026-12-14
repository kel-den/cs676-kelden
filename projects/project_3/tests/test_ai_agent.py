
import json
import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.agent_tools import TOOLS, execute_tool
from src.ai_agent import DataPilotAgent


# --------------------------------------------------
# Mock Claude responses
# --------------------------------------------------

def mock_response(content, stop_reason="end_turn"):
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
        ),
    )


def text_response(text):
    return mock_response([
        {
            "type": "text",
            "text": text,
        }
    ])


def tool_response(name, arguments, tool_id="tool_001"):
    return mock_response(
        content=[
            {
                "type": "tool_use",
                "id": tool_id,
                "name": name,
                "input": arguments,
            }
        ],
        stop_reason="tool_use",
    )


# --------------------------------------------------
# Agent tool tests
# --------------------------------------------------

class TestAgentTools(unittest.TestCase):

    def test_registered_tools(self):
        names = {tool["name"] for tool in TOOLS}

        expected = {
            "list_datasets",
            "profile_dataset",
            "explore_dataset",
            "compare_models",
            "train_model",
            "evaluate_model",
        }

        self.assertEqual(names, expected)

    def test_list_datasets(self):
        result = execute_tool("list_datasets", {})

        self.assertTrue(result["success"])

        datasets = result["data"]["supported_datasets"]

        self.assertEqual(len(datasets), 2)

        names = {
            dataset["dataset"]
            for dataset in datasets
        }

        self.assertEqual(
            names, {"california", "telco"}
        )

    def test_unknown_tool(self):
        result = execute_tool("unknown_tool", {})

        self.assertFalse(result["success"])
        self.assertEqual(
            result["error_type"], "ValueError"
        )

    def test_unsupported_dataset(self):
        result = execute_tool(
            "profile_dataset",
            {"dataset": "unsupported"},
        )

        self.assertFalse(result["success"])

    def test_incompatible_algorithm(self):
        result = execute_tool(
            "train_model",
            {
                "dataset": "california",
                "model_name": "logistic_regression",
            },
        )

        self.assertFalse(result["success"])
        self.assertIn(
            "not supported", result["error"]
        )

    def test_invalid_arguments(self):
        result = execute_tool(
            "profile_dataset", []
        )

        self.assertFalse(result["success"])

    def test_invalid_comparison_stage(self):
        result = execute_tool(
            "compare_models",
            {
                "dataset": "california",
                "stage": "invalid",
            },
        )

        self.assertFalse(result["success"])

    def test_json_serialization(self):
        result = execute_tool("list_datasets", {})

        serialized = json.dumps(
            result, allow_nan=False
        )

        self.assertIsInstance(serialized, str)


# --------------------------------------------------
# Agent orchestration tests
# --------------------------------------------------

class TestDataPilotAgent(unittest.TestCase):

    def setUp(self):
        self.client = Mock()

        self.agent = DataPilotAgent(
            client=self.client,
            model="test-model",
        )

    def test_initialization(self):
        self.assertEqual(
            self.agent.model, "test-model"
        )

        self.assertEqual(self.agent.history, [])

    def test_empty_message(self):
        with self.assertRaises(ValueError):
            self.agent.chat("")

    def test_clarification_without_tools(self):
        self.client.messages.create.return_value = (
            text_response(
                "Which dataset would you like to analyze?"
            )
        )

        result = self.agent.chat(
            "Which model should I use?"
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(result["tools_used"], [])
        self.assertEqual(
            result["usage"]["api_calls"], 1
        )

    def test_successful_tool_execution(self):
        self.client.messages.create.side_effect = [
            tool_response("list_datasets", {}),
            text_response(
                "Two benchmark datasets are available."
            ),
        ]

        result = self.agent.chat(
            "What datasets are supported?"
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(
            result["tools_used"], ["list_datasets"]
        )
        self.assertEqual(
            result["usage"]["api_calls"], 2
        )

        self.assertTrue(
            result["tool_history"][0]["result"]["success"]
        )

    def test_tool_result_returned_to_claude(self):
        self.client.messages.create.side_effect = [
            tool_response("list_datasets", {}),
            text_response("Datasets retrieved."),
        ]

        self.agent.chat("List available datasets.")

        messages = (
            self.client.messages.create
            .call_args.kwargs["messages"]
        )

        tool_results = [
            block
            for message in messages
            if message["role"] == "user"
            and isinstance(message["content"], list)
            for block in message["content"]
            if block["type"] == "tool_result"
        ]

        self.assertEqual(len(tool_results), 1)

        evidence = json.loads(
            tool_results[0]["content"]
        )

        self.assertTrue(evidence["success"])
        self.assertFalse(tool_results[0]["is_error"])

    def test_failed_tool_execution(self):
        self.client.messages.create.side_effect = [
            tool_response("unknown_tool", {}),
            text_response(
                "The requested tool is unavailable."
            ),
        ]

        result = self.agent.chat(
            "Execute an unavailable tool."
        )

        self.assertTrue(result["success"])

        self.assertFalse(
            result["tool_history"][0]["result"]["success"]
        )

    def test_conversation_history(self):
        self.client.messages.create.side_effect = [
            text_response("Which dataset?"),
            text_response(
                "Customer churn is a classification task."
            ),
        ]

        self.agent.chat(
            "Which model should I use?"
        )

        self.agent.chat(
            "I want to predict customer churn."
        )

        user_messages = [
            message["content"]
            for message in self.agent.history
            if message["role"] == "user"
        ]

        self.assertEqual(
            user_messages,
            [
                "Which model should I use?",
                "I want to predict customer churn.",
            ],
        )

    def test_reset_history(self):
        self.client.messages.create.return_value = (
            text_response("Hello.")
        )

        self.agent.chat("Hello.")

        self.assertGreater(
            len(self.agent.history), 0
        )

        self.agent.reset()

        self.assertEqual(self.agent.history, [])

    def test_token_usage(self):
        self.client.messages.create.return_value = (
            text_response("Response.")
        )

        result = self.agent.chat("Hello.")

        self.assertEqual(
            result["usage"]["input_tokens"], 100
        )

        self.assertEqual(
            result["usage"]["output_tokens"], 50
        )

        self.assertEqual(
            result["usage"]["total_tokens"], 150
        )

    def test_maximum_tool_rounds(self):
        self.agent.max_tool_rounds = 1

        self.client.messages.create.side_effect = [
            tool_response(
                "list_datasets", {}, "tool_001"
            ),
            tool_response(
                "list_datasets", {}, "tool_002"
            ),
        ]

        result = self.agent.chat("List datasets.")

        self.assertFalse(result["success"])
        self.assertEqual(result["tool_calls"], 1)
        self.assertIn(
            "Maximum tool-calling rounds",
            result["error"],
        )

    def test_maximum_tool_calls(self):
        self.agent.max_tool_calls = 1

        self.client.messages.create.side_effect = [
            tool_response(
                "list_datasets", {}, "tool_001"
            ),
            tool_response(
                "list_datasets", {}, "tool_002"
            ),
        ]

        result = self.agent.chat("List datasets.")

        self.assertFalse(result["success"])
        self.assertEqual(result["tool_calls"], 1)
        self.assertIn(
            "Maximum tool calls", result["error"]
        )

    def test_api_failure(self):
        self.client.messages.create.side_effect = (
            RuntimeError("Simulated API failure")
        )

        result = self.agent.chat("Hello.")

        self.assertFalse(result["success"])
        self.assertIn(
            "RuntimeError", result["error"]
        )

        self.assertEqual(self.agent.history, [])

    def test_response_token_limit(self):
        self.client.messages.create.return_value = (
            mock_response(
                [
                    {
                        "type": "text",
                        "text": "Incomplete response.",
                    }
                ],
                stop_reason="max_tokens",
            )
        )

        result = self.agent.chat("Explain the model.")

        self.assertFalse(result["success"])
        self.assertIn(
            "token limit", result["error"]
        )

    @patch("src.ai_agent.execute_tool")
    def test_live_training_dispatch(self, mock_execute):
        mock_execute.return_value = {
            "success": True,
            "tool": "train_model",
            "data": {
                "execution_mode": "live_training",
                "test_set_evaluated": False,
            },
        }

        arguments = {
            "dataset": "california",
            "model_name": "ridge_regression",
            "configuration": "default",
        }

        self.client.messages.create.side_effect = [
            tool_response("train_model", arguments),
            text_response(
                "Cross-validation completed."
            ),
        ]

        result = self.agent.chat(
            "Train a Ridge Regression model."
        )

        mock_execute.assert_called_once_with(
            "train_model", arguments
        )

        self.assertTrue(result["success"])
        self.assertEqual(
            result["tools_used"], ["train_model"]
        )


if __name__ == "__main__":
    unittest.main()
