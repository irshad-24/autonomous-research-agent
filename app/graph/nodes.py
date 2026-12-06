
from time import perf_counter
from uuid import uuid4

from app.core.exceptions import InvalidInputError
from app.core.logging import get_logger
from app.graph.state import ResearchState
from app.services.llm_service import LLMService


logger = get_logger(__name__)


def process_input(state: ResearchState) -> ResearchState:
    """Validate the query and initialize workflow state."""

    query = state.get("query", "")

    if not isinstance(query, str) or not query.strip():
        raise InvalidInputError(
            "Research query cannot be empty."
        )

    query = query.strip()

    if len(query) > 10000:
        raise InvalidInputError(
            "Research query cannot exceed 10000 characters."
        )

    run_id = str(uuid4())

    logger.info(
        "Workflow initialized | run_id=%s",
        run_id,
    )

    return {
        "run_id": run_id,
        "query": query,
        "status": "initialized",
        "current_node": "process_input",
        "completed_nodes": ["process_input"],
        "started_at": perf_counter(),
    }


def execute_llm(
    state: ResearchState,
    service: LLMService,
) -> ResearchState:
    """Execute the LLM using the reusable service."""

    logger.info(
        "Executing LLM node | run_id=%s",
        state["run_id"],
    )

    response = service.generate(state["query"])

    return {
        "status": "processing",
        "current_node": "execute_llm",
        "result": response.model_dump(mode="json"),
        "completed_nodes": [
            *state["completed_nodes"],
            "execute_llm",
        ],
    }


def process_output(
    state: ResearchState,
) -> ResearchState:
    """Finalize execution and calculate workflow latency."""

    total_latency = round(
        perf_counter() - state["started_at"],
        4,
    )

    logger.info(
        "Workflow completed | run_id=%s | latency=%ss",
        state["run_id"],
        total_latency,
    )

    return {
        "status": "completed",
        "current_node": "process_output",
        "completed_nodes": [
            *state["completed_nodes"],
            "process_output",
        ],
        "total_latency_seconds": total_latency,
    }
