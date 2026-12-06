
from time import perf_counter
from typing import Literal

from app.core.exceptions import LLMServiceError
from app.core.logging import get_logger
from app.graph.state import ResearchState


logger = get_logger(__name__)


def route_after_supervisor(
    state: ResearchState,
) -> Literal["direct_answer", "research_required"]:
    """Select the next execution path."""

    task_type = state.get("task_type")

    if task_type == "direct_answer":
        return "direct_answer"

    if task_type == "research_required":
        return "research_required"

    raise LLMServiceError(
        "Workflow contains an invalid task type."
    )


def planner_handoff(
    state: ResearchState,
) -> ResearchState:
    """Record that the task requires the future Planner Agent."""

    latency = round(
        perf_counter() - state["started_at"],
        4,
    )

    logger.info(
        "Planner handoff | run_id=%s",
        state["run_id"],
    )

    return {
        "status": "awaiting_planning",
        "current_node": "planner_handoff",
        "completed_nodes": [
            *state["completed_nodes"],
            "planner_handoff",
        ],
        "total_latency_seconds": latency,
    }
