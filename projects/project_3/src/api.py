
"""
DataPilot AI REST API.

Provides access to data analysis, machine learning
results, conversational AI, and response evaluation.
"""

import logging
import time

from collections import OrderedDict
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.agent_tools import (
    SUPPORTED_DATASETS,
    execute_tool,
)
from src.ai_agent import DataPilotAgent
from src.ai_judge import DataPilotJudge


# --------------------------------------------------
# Application configuration
# --------------------------------------------------

APP_VERSION = "1.0.0"

MAX_SESSIONS = 20

logger = logging.getLogger(__name__)

app = FastAPI(
    title="DataPilot AI",
    description=(
        "An agentic machine learning assistant for "
        "data analysis, model selection, and "
        "statistical evaluation."
    ),
    version=APP_VERSION,
)


# --------------------------------------------------
# Request schema
# --------------------------------------------------

class ChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=4000,
        description="User's natural-language question.",
    )

    session_id: str | None = Field(
        default=None,
        max_length=64,
        description="Existing conversation session.",
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value):

        value = value.strip()

        if not value:
            raise ValueError(
                "Message cannot be empty."
            )

        return value


# --------------------------------------------------
# Temporary conversation management
# --------------------------------------------------

sessions = OrderedDict()

session_lock = Lock()


def get_session(session_id=None):

    with session_lock:

        if session_id is not None:

            if session_id not in sessions:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        "Conversation session not found. "
                        "Start a new conversation."
                    ),
                )

            sessions.move_to_end(session_id)

            return session_id, sessions[session_id]

        session_id = str(uuid4())

        session = {
            "agent": DataPilotAgent(),
            "lock": Lock(),
            "evidence": [],
        }

        sessions[session_id] = session

        while len(sessions) > MAX_SESSIONS:
            sessions.popitem(last=False)

        return session_id, session


# --------------------------------------------------
# Computational tool execution
# --------------------------------------------------

def run_tool(tool_name, arguments):

    dataset = arguments.get("dataset")

    if (
        dataset is not None
        and dataset not in SUPPORTED_DATASETS
    ):
        raise HTTPException(
            status_code=404,
            detail=f"Unsupported dataset: {dataset}",
        )

    result = execute_tool(
        tool_name,
        arguments,
    )

    if not result["success"]:

        logger.error(
            "Tool execution failed: %s (%s)",
            tool_name,
            result.get("error_type"),
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "The computational tool could "
                "not complete the request."
            ),
        )

    return result


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health", tags=["System"])
def health():

    return {
        "status": "healthy",
        "application": "DataPilot AI",
        "version": APP_VERSION,
    }


# --------------------------------------------------
# Dataset endpoints
# --------------------------------------------------

@app.get("/datasets", tags=["Data"])
def datasets():

    return run_tool(
        "list_datasets",
        {},
    )


@app.get("/profile/{dataset}", tags=["Data"])
def profile(dataset: str):

    return run_tool(
        "profile_dataset",
        {"dataset": dataset},
    )


@app.get("/eda/{dataset}", tags=["Data"])
def eda(dataset: str):

    return run_tool(
        "explore_dataset",
        {"dataset": dataset},
    )


# --------------------------------------------------
# Machine learning results
# --------------------------------------------------

@app.get("/results/{dataset}", tags=["Machine Learning"])
def results(dataset: str):

    return run_tool(
        "evaluate_model",
        {"dataset": dataset},
    )


# --------------------------------------------------
# Conversational AI endpoint
# --------------------------------------------------

@app.post("/chat", tags=["AI Assistant"])
def chat(request: ChatRequest):

    start = time.perf_counter()

    try:

        session_id, session = get_session(
            request.session_id
        )

        with session["lock"]:

            agent = session["agent"]

            agent_result = agent.chat(
                request.message
            )

            if not agent_result["success"]:

                logger.warning(
                    "Agent could not complete request."
                )

                raise HTTPException(
                    status_code=502,
                    detail=(
                        "The AI Agent could not "
                        "complete the request."
                    ),
                )

            # Retain recent evidence for follow-up
            # questions that reference previous results.
            session["evidence"].extend(
                agent_result["tool_history"]
            )

            session["evidence"] = (
                session["evidence"][-8:]
            )

            review_status = "unavailable"
            review_score = None
            review_issues = []
            review_summary = ""
            evidence_status = None
            judge_usage = None
            judge_time = None

            answer = agent_result["response"]

            try:

                judge = DataPilotJudge()

                judge_result = judge.evaluate(
                    user_message=request.message,
                    agent_response=agent_result["response"],
                    tool_history=session["evidence"],
                )

                review_status = judge_result["verdict"]

                review_score = judge_result["total_score"]

                review_issues = judge_result["issues"]

                review_summary = judge_result["summary"]

                evidence_status = judge_result[
                    "evidence_validation"
                ]["status"]

                judge_usage = judge_result["usage"]

                judge_time = judge_result[
                    "execution_time_seconds"
                ]

                if evidence_status == "failed":

                    answer = (
                        "The computational evidence "
                        "failed validation. The results "
                        "cannot be reliably reported."
                    )

                    review_summary = (
                        "Deterministic evidence "
                        "validation failed."
                    )

                elif judge_result["success"]:

                    answer = (
                        judge_result["final_response"]
                        or agent_result["response"]
                    )

                else:

                    review_summary = (
                        "The AI Judge could not complete "
                        "its review. The answer has "
                        "not been verified."
                    )

            except Exception as error:

                logger.warning(
                    "Judge unavailable: %s",
                    type(error).__name__,
                )

                review_summary = (
                    "The AI Judge could not complete "
                    "its review. The answer has "
                    "not been verified."
                )

            return {
                "success": True,
                "session_id": session_id,
                "message": request.message,
                "response": answer,
                "original_response": agent_result[
                    "response"
                ],
                "agent": {
                    "model": agent_result["model"],
                    "tools_used": agent_result[
                        "tools_used"
                    ],
                    "tool_calls": agent_result[
                        "tool_calls"
                    ],
                    "usage": agent_result["usage"],
                    "execution_time_seconds": (
                        agent_result[
                            "execution_time_seconds"
                        ]
                    ),
                },
                "judge": {
                    "verdict": review_status,
                    "score": review_score,
                    "maximum_score": 10,
                    "issues": review_issues,
                    "summary": review_summary,
                    "evidence_validation": (
                        evidence_status
                    ),
                    "usage": judge_usage,
                    "execution_time_seconds": judge_time,
                },
                "execution_time_seconds": round(
                    time.perf_counter() - start,
                    4,
                ),
            }

    except HTTPException:
        raise

    except Exception as error:

        logger.error(
            "Chat request failed: %s",
            type(error).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "An internal error occurred while "
                "processing the request."
            ),
        ) from error
