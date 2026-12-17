
"""
DataPilot AI - Streamlit Cloud Frontend

A conversational machine learning assistant for structured
data analysis, model selection, and statistical evaluation.

The frontend communicates with the FastAPI backend in-process.
"""

from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

from fastapi.testclient import TestClient
from src.api import app as backend_app
from scripts.load_dataset import (
    load_california_housing,
    load_telco_churn,
)


# ==================================================
# Application configuration
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

EDA_DIR = PROJECT_ROOT / "outputs" / "eda"

DATASETS = {
    "California Housing": "california",
    "IBM Telco Customer Churn": "telco",
}

DATASET_DESCRIPTIONS = {
    "california": {
        "task": "Regression",
        "target": "MedHouseVal",
        "description": (
            "Predict median house values using historical "
            "California census data."
        ),
    },
    "telco": {
        "task": "Binary Classification",
        "target": "Churn",
        "description": (
            "Predict whether a telecommunications customer "
            "will discontinue their service."
        ),
    },
}

EXAMPLE_QUESTIONS = {
    "california": [
        "Summarize the California Housing dataset.",
        "Which features are most strongly associated "
        "with California house values?",
        "Compare the regression models for California Housing.",
        "Which model was selected for California Housing "
        "and how did it perform on the held-out test set?",
    ],
    "telco": [
        "Summarize the IBM Telco Customer Churn dataset.",
        "What patterns are associated with customer churn?",
        "Compare the classification models for customer churn.",
        "Which model was selected for customer churn, "
        "why was it selected, and what were its test metrics?",
    ],
}

st.set_page_config(
    page_title="DataPilot AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# Cloud initialization
# ==================================================

@st.cache_resource(show_spinner=False)
def initialize_datasets():
    load_california_housing()
    load_telco_churn()
    return True


try:
    with st.spinner("Initializing benchmark datasets..."):
        initialize_datasets()
except Exception as error:
    st.error(
        "Dataset initialization failed. "
        "Please refresh the application and try again."
    )
    st.caption(f"Error type: {type(error).__name__}")
    st.stop()


# ==================================================
# Session state
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def reset_conversation():

    st.session_state.messages = []
    st.session_state.session_id = None
    st.session_state.pending_prompt = None


def queue_question(question):

    st.session_state.pending_prompt = question


# ==================================================
# API communication
# ==================================================

def api_get(endpoint):
    with TestClient(backend_app, raise_server_exceptions=False) as client:
        response = client.get(endpoint)
        response.raise_for_status()
        return response.json()


def check_backend():
    try:
        result = api_get("/health")
        return result.get("status") == "healthy"
    except (httpx.HTTPError, ValueError):
        return False


def send_chat_request(message):
    with TestClient(backend_app, raise_server_exceptions=False) as client:
        response = client.post(
            "/chat",
            json={
                "message": message,
                "session_id": st.session_state.session_id,
            },
        )
        response.raise_for_status()
        return response.json()


def display_api_error(error):

    if isinstance(error, httpx.ConnectError):

        st.error(
            "Cannot connect to the FastAPI backend. "
            "Please refresh the application and try again."
        )

    elif isinstance(error, httpx.TimeoutException):

        st.error(
            "The request timed out. "
            "Please try again with a simpler question."
        )

    elif isinstance(error, httpx.HTTPStatusError):

        status = error.response.status_code

        if status == 404:

            st.error(
                "The requested resource or conversation "
                "was not found. Start a new conversation "
                "if your session has expired."
            )

        elif status == 502:

            st.error(
                "The AI Agent could not complete the request. "
                "Please try again."
            )

        else:

            st.error(f"Backend request failed (HTTP {status}).")

    else:

        st.error("The request could not be completed.")


# ==================================================
# AI Judge review
# ==================================================

def display_judge_review(result):

    judge = result.get("judge", {})
    agent = result.get("agent", {})

    verdict = judge.get("verdict", "unavailable")
    score = judge.get("score")
    evidence_status = judge.get("evidence_validation")

    if evidence_status == "failed":

        st.error("Computational evidence failed validation.")

    elif verdict == "passed":

        st.success(
            f"AI Judge: Passed | Original answer score: "
            f"{score}/10"
        )

    elif verdict == "needs_revision":

        st.warning(
            f"AI Judge: Revision required | "
            f"Original answer score: {score}/10"
        )

    elif verdict == "failed":

        st.warning(
            "AI Judge flagged the original answer. "
            "A corrected response is displayed when available."
        )

    else:

        st.warning(
            "AI Judge unavailable. "
            "This answer has not been verified."
        )

    with st.expander("Review and execution details"):

        st.write(
            "**Judge verdict:**",
            verdict.replace("_", " ").title(),
        )

        if score is not None:

            st.write("**Original answer score:**", f"{score}/10")

        st.write(
            "**Evidence validation:**",
            evidence_status or "Unavailable",
        )

        if judge.get("summary"):

            st.write("**Review summary:**")
            st.write(judge["summary"])

        issues = judge.get("issues", [])

        if issues:

            st.write("**Identified issues:**")

            for issue in issues:

                st.markdown(
                    f"- **{issue.get('severity', 'Issue').title()}**: "
                    f"{issue.get('explanation', '')}"
                )

                if issue.get("correction"):

                    st.write(
                        "Suggested correction:",
                        issue["correction"],
                    )

        tools = agent.get("tools_used", [])

        st.write(
            "**Computational tools:**",
            ", ".join(tools) if tools else "None this turn",
        )

        agent_usage = agent.get("usage") or {}
        judge_usage = judge.get("usage") or {}

        total_tokens = (
            agent_usage.get("total_tokens", 0)
            + judge_usage.get("total_tokens", 0)
        )

        col1, col2 = st.columns(2)

        col1.metric("Total tokens", f"{total_tokens:,}")

        col2.metric(
            "Response time",
            f"{result.get('execution_time_seconds', 0):.2f}s",
        )

        st.caption(
            "AI review is advisory and does not guarantee "
            "statistical correctness."
        )


# ==================================================
# Sidebar
# ==================================================

backend_online = check_backend()

with st.sidebar:

    st.title("DataPilot AI")

    st.caption("Agentic Machine Learning Assistant")

    if backend_online:

        st.success("Backend connected")

    else:

        st.error("Backend disconnected")

    st.button(
        "New conversation",
        on_click=reset_conversation,
        width="stretch",
    )

    st.divider()

    selected_name = st.selectbox(
        "Select a dataset",
        options=list(DATASETS.keys()),
    )

    selected_dataset = DATASETS[selected_name]

    config = DATASET_DESCRIPTIONS[selected_dataset]

    st.caption(config["description"])

    st.write("**Task:**", config["task"])

    st.write("**Target:**", config["target"])

    st.divider()

    st.subheader("Example questions")

    for index, question in enumerate(
        EXAMPLE_QUESTIONS[selected_dataset]
    ):

        st.button(
            question,
            key=f"example_{selected_dataset}_{index}",
            on_click=queue_question,
            args=(question,),
            disabled=not backend_online,
            width="stretch",
        )

    st.divider()

    st.caption("AI Provider: Anthropic Claude Haiku")

    st.caption("Machine Learning: Scikit-learn")

    st.caption("Backend: FastAPI (in-process)")

    st.caption("Frontend: Streamlit")


# ==================================================
# Main application
# ==================================================

st.title("DataPilot AI")

st.markdown(
    "Explore datasets, compare machine learning models, "
    "and receive evidence-grounded statistical explanations."
)

if not backend_online:

    st.warning(
        "The application backend is currently unavailable. "
        "Please refresh the page and try again."
    )

    st.button("Retry connection")

    st.stop()


chat_tab, explorer_tab, performance_tab = st.tabs([
    "AI Assistant",
    "Dataset Explorer",
    "Model Performance",
])


# ==================================================
# Tab 1: AI Assistant
# ==================================================

with chat_tab:

    st.subheader("AI Assistant")

    st.caption(
        "Ask questions about either supported dataset. "
        "The sidebar selection controls example questions "
        "and dataset displays."
    )

    if not st.session_state.messages:

        st.info(
            "Welcome to DataPilot AI. Ask a question "
            "or choose an example from the sidebar."
        )

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("result"):

                display_judge_review(message["result"])

    typed_prompt = st.chat_input(
        "Ask DataPilot AI a question...",
        max_chars=4000,
    )

    prompt = (
        typed_prompt
        or st.session_state.pending_prompt
    )

    st.session_state.pending_prompt = None

    if prompt and prompt.strip():

        prompt = prompt.strip()

        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
        })

        with st.chat_message("user"):

            st.markdown(prompt)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Analyzing your request and reviewing "
                    "the statistical evidence..."
                ):

                    result = send_chat_request(prompt)

                if result.get("success"):

                    st.session_state.session_id = (
                        result["session_id"]
                    )

                    answer = result["response"]

                    st.markdown(answer)

                    display_judge_review(result)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "result": result,
                    })

                else:

                    st.error(
                        "The assistant could not complete "
                        "your request."
                    )

            except (httpx.HTTPError, ValueError) as error:

                display_api_error(error)


# ==================================================
# Tab 2: Dataset Explorer
# ==================================================

with explorer_tab:

    st.subheader(selected_name)

    st.write(config["description"])

    if st.button(
        "Load dataset profile",
        key="load_profile",
    ):

        try:

            with st.spinner("Profiling dataset..."):

                result = api_get(
                    f"/profile/{selected_dataset}"
                )

            st.session_state[
                f"profile_{selected_dataset}"
            ] = result["data"]["report"]

        except (httpx.HTTPError, ValueError) as error:

            display_api_error(error)

    profile = st.session_state.get(
        f"profile_{selected_dataset}"
    )

    if profile:

        overview = profile["dataset_overview"]
        quality = profile["data_quality"]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Observations",
            f"{overview['rows']:,}",
        )

        col2.metric(
            "Columns",
            overview["columns"],
        )

        col3.metric(
            "Missing / blank values",
            quality["total_missing_including_blanks"],
        )

        col4.metric(
            "Duplicate rows",
            quality["duplicate_rows"],
        )

        st.subheader("Feature summary")

        feature_types = profile["feature_types"]

        st.write(
            "**Numerical features:**",
            ", ".join(feature_types["numerical"]),
        )

        st.write(
            "**Categorical features:**",
            ", ".join(feature_types["categorical"])
            or "None",
        )

        statistics = profile.get(
            "descriptive_statistics", {}
        )

        if statistics:

            st.subheader("Descriptive statistics")

            st.dataframe(
                pd.DataFrame(statistics).T,
                width="stretch",
            )

        with st.expander("Complete profiling report"):

            st.json(profile)

    st.divider()

    st.subheader("Exploratory data analysis")

    st.caption(
        "Visualizations generated during the "
        "dataset exploration phase."
    )

    plot_directory = EDA_DIR / selected_dataset

    plot_files = sorted(
        plot_directory.glob("*.png")
    )

    if plot_files:

        for index in range(0, len(plot_files), 2):

            columns = st.columns(2)

            for column, plot in zip(
                columns,
                plot_files[index:index + 2],
            ):

                with column:

                    st.markdown(
                        f"**{plot.stem.replace('_', ' ').title()}**"
                    )

                    st.image(
                        str(plot),
                        width="stretch",
                    )

    else:

        st.info(
            "No saved visualizations were found "
            "for this dataset."
        )


# ==================================================
# Tab 3: Model Performance
# ==================================================

with performance_tab:

    st.subheader(f"{selected_name} — Model Results")

    st.caption(
        "Results from the saved benchmark experiments. "
        "Loading this page does not retrain models."
    )

    if st.button(
        "Load model results",
        key="load_results",
    ):

        try:

            with st.spinner("Retrieving model results..."):

                result = api_get(
                    f"/results/{selected_dataset}"
                )

            st.session_state[
                f"results_{selected_dataset}"
            ] = result["data"]

        except (httpx.HTTPError, ValueError) as error:

            display_api_error(error)

    results = st.session_state.get(
        f"results_{selected_dataset}"
    )

    if results:

        model_name = results["selected_model"]

        st.success(
            f"Selected model: "
            f"{model_name.replace('_', ' ').title()}"
        )

        st.write(
            "**Primary selection metric:**",
            results["primary_metric"].upper(),
        )

        st.write(
            "**Training observations:**",
            f"{results['training_observations']:,}",
        )

        st.write(
            "**Testing observations:**",
            f"{results['testing_observations']:,}",
        )

        metrics = results["test_metrics"]

        baseline = results["baseline_test_metrics"]

        st.subheader("Held-out test performance")

        if selected_dataset == "california":

            columns = st.columns(3)

            for column, metric in zip(
                columns,
                ["rmse", "mae", "r2"],
            ):

                column.metric(
                    "R²" if metric == "r2" else metric.upper(),
                    f"{metrics[metric]:.4f}",
                )

            st.caption(
                "RMSE and MAE are measured in units "
                "of $100,000 in historical US dollars."
            )

        else:

            columns = st.columns(5)

            for column, metric in zip(
                columns,
                [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc",
                ],
            ):

                column.metric(
                    metric.replace("_", "-").upper(),
                    f"{metrics[metric]:.4f}",
                )

            st.write(
                "**Selected decision threshold:**",
                results["selected_threshold"],
            )

            matrix = metrics.get("confusion_matrix")

            if matrix:

                st.subheader("Confusion matrix")

                confusion_df = pd.DataFrame(
                    [
                        [
                            matrix["true_negative"],
                            matrix["false_positive"],
                        ],
                        [
                            matrix["false_negative"],
                            matrix["true_positive"],
                        ],
                    ],
                    index=["Actual No", "Actual Yes"],
                    columns=[
                        "Predicted No",
                        "Predicted Yes",
                    ],
                )

                st.dataframe(
                    confusion_df,
                    width="stretch",
                )

        st.divider()

        st.subheader("Baseline comparison")

        comparison = []

        for metric, value in metrics.items():

            if metric in [
                "threshold",
                "confusion_matrix",
            ]:

                continue

            if (
                isinstance(value, (int, float))
                and metric in baseline
            ):

                comparison.append({
                    "Metric": metric.upper(),
                    "Selected model": value,
                    "Dummy baseline": baseline[metric],
                })

        if comparison:

            st.dataframe(
                pd.DataFrame(comparison).round(4),
                hide_index=True,
                width="stretch",
            )

        st.subheader("Model interpretation")

        interpretation = results.get(
            "model_interpretation"
        ) or {}

        features = interpretation.get("features", [])

        if features:

            feature_df = pd.DataFrame(features)

            if "importance" in feature_df.columns:

                feature_df = feature_df.sort_values(
                    "importance",
                    ascending=False,
                ).head(10)

                st.bar_chart(
                    feature_df.set_index(
                        "feature"
                    )["importance"],
                    horizontal=True,
                )

                st.caption(
                    "Impurity-based feature importance "
                    "does not establish causality."
                )

            elif "coefficient" in feature_df.columns:

                feature_df["absolute_coefficient"] = (
                    feature_df["coefficient"].abs()
                )

                feature_df = feature_df.sort_values(
                    "absolute_coefficient",
                    ascending=False,
                ).head(10)

                st.bar_chart(
                    feature_df.set_index(
                        "feature"
                    )["coefficient"],
                    horizontal=True,
                )

                st.caption(
                    "Coefficients represent model associations "
                    "after preprocessing and regularization. "
                    "They do not establish causal effects "
                    "or statistical significance."
                )

        with st.expander("Selected hyperparameters"):

            st.json(results["selected_parameters"])

        with st.expander("Cross-validation results"):

            st.json(results["cross_validation_metrics"])

        st.caption(
            "Performance is based on the existing held-out "
            "benchmark split and may not generalize to "
            "other populations or datasets."
        )


# ==================================================
# Footer
# ==================================================

st.divider()

st.caption(
    "DataPilot AI | Agentic Machine Learning Assistant | "
    "Research Prototype"
)
