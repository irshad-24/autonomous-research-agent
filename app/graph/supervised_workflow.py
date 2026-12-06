
from langgraph.graph import END, START, StateGraph

from app.agents.supervisor import SupervisorAgent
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


def build_supervised_workflow(service: LLMService):
    """Compile a Supervisor-controlled research workflow."""

    supervisor = SupervisorAgent(service)

    def supervisor_node(
        state: ResearchState,
    ) -> ResearchState:
        """Classify the task and update shared state."""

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

    builder = StateGraph(ResearchState)

    # Register nodes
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

    builder.add_node(
        "planner_handoff",
        planner_handoff,
    )

    # Initial execution path
    builder.add_edge(
        START,
        "process_input",
    )

    builder.add_edge(
        "process_input",
        "supervisor",
    )

    # Dynamic routing
    builder.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "direct_answer": "execute_llm",
            "research_required": "planner_handoff",
        },
    )

    # Direct answer path
    builder.add_edge(
        "execute_llm",
        "process_output",
    )

    builder.add_edge(
        "process_output",
        END,
    )

    # Temporary research path
    builder.add_edge(
        "planner_handoff",
        END,
    )

    return builder.compile()


def run_supervised_workflow(
    query: str,
    service: LLMService | None = None,
) -> ResearchState:
    """Execute a dynamically routed research workflow."""

    if service is None:
        service = LLMService()

    workflow = build_supervised_workflow(service)

    return workflow.invoke(
        {"query": query}
    )
