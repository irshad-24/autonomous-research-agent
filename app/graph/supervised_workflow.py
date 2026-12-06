
from time import perf_counter

from langgraph.graph import END, START, StateGraph

from app.agents.planner import PlannerAgent
from app.agents.supervisor import SupervisorAgent
from app.core.logging import get_logger
from app.graph.nodes import (
    execute_llm,
    process_input,
    process_output,
)
from app.graph.routing import (
    planner_handoff,
    route_after_supervisor,
)
from app.graph.state import ResearchState
from app.services.llm_service import LLMService


logger = get_logger(__name__)


def build_supervised_workflow(
    service: LLMService,
    *,
    enable_planning: bool = False,
):
    """Compile a Supervisor-controlled research workflow."""

    supervisor = SupervisorAgent(service)
    planner = PlannerAgent(service)

    def supervisor_node(
        state: ResearchState,
    ) -> ResearchState:

        decision, response = supervisor.classify(
            state["query"]
        )

        return {
            "status": "processing",
            "current_node": "supervisor",
            "task_type": decision.task_type,
            "supervisor_reason": decision.reason,
            "supervisor_metrics": {
                "model": response.model,
                "latency_seconds": response.latency_seconds,
                "token_usage": response.token_usage.model_dump(),
                "finish_reason": response.finish_reason,
            },
            "completed_nodes": [
                *state["completed_nodes"],
                "supervisor",
            ],
        }

    def llm_node(
        state: ResearchState,
    ) -> ResearchState:

        return execute_llm(state, service)

    def planner_node(
        state: ResearchState,
    ) -> ResearchState:

        logger.info(
            "Planner started | run_id=%s",
            state["run_id"],
        )

        plan, response = planner.create_plan(
            state["query"]
        )

        latency = round(
            perf_counter() - state["started_at"],
            4,
        )

        return {
            "status": "awaiting_research",
            "current_node": "planner",
            "research_plan": plan.model_dump(
                mode="json"
            ),
            "task_execution_order": (
                plan.execution_order()
            ),
            "planner_metrics": {
                "model": response.model,
                "latency_seconds": response.latency_seconds,
                "token_usage": response.token_usage.model_dump(),
                "finish_reason": response.finish_reason,
            },
            "completed_nodes": [
                *state["completed_nodes"],
                "planner",
            ],
            "total_latency_seconds": latency,
        }

    builder = StateGraph(ResearchState)

    # Core nodes
    builder.add_node(
        "process_input",
        process_input,
    )

    builder.add_node(
        "supervisor",
        supervisor_node,
    )

    builder.add_node(
        "execute_llm",
        llm_node,
    )

    builder.add_node(
        "process_output",
        process_output,
    )

    # Select research destination.
    if enable_planning:
        builder.add_node(
            "planner",
            planner_node,
        )

        research_destination = "planner"

    else:
        builder.add_node(
            "planner_handoff",
            planner_handoff,
        )

        research_destination = "planner_handoff"

    # Initial execution
    builder.add_edge(
        START,
        "process_input",
    )

    builder.add_edge(
        "process_input",
        "supervisor",
    )

    # Supervisor-controlled routing
    builder.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "direct_answer": "execute_llm",
            "research_required": research_destination,
        },
    )

    # Direct response path
    builder.add_edge(
        "execute_llm",
        "process_output",
    )

    builder.add_edge(
        "process_output",
        END,
    )

    # Research planning path
    builder.add_edge(
        research_destination,
        END,
    )

    return builder.compile()


def run_supervised_workflow(
    query: str,
    service: LLMService | None = None,
    *,
    enable_planning: bool = False,
) -> ResearchState:
    """Execute the supervised research workflow."""

    if service is None:
        service = LLMService()

    workflow = build_supervised_workflow(
        service,
        enable_planning=enable_planning,
    )

    return workflow.invoke(
        {"query": query}
    )
