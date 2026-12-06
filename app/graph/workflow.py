
from langgraph.graph import END, START, StateGraph

from app.graph.nodes import (
    execute_llm,
    process_input,
    process_output,
)
from app.graph.state import ResearchState
from app.services.llm_service import LLMService


def build_workflow(service: LLMService):
    """Build and compile the research workflow."""

    def llm_node(state: ResearchState) -> ResearchState:
        return execute_llm(state, service)

    # Initialize the graph
    builder = StateGraph(ResearchState)

    # Register nodes
    builder.add_node(
        "process_input",
        process_input,
    )

    builder.add_node(
        "execute_llm",
        llm_node,
    )

    builder.add_node(
        "process_output",
        process_output,
    )

    # Define execution order
    builder.add_edge(
        START,
        "process_input",
    )

    builder.add_edge(
        "process_input",
        "execute_llm",
    )

    builder.add_edge(
        "execute_llm",
        "process_output",
    )

    builder.add_edge(
        "process_output",
        END,
    )

    # Compile the executable workflow
    return builder.compile()


def run_research_workflow(
    query: str,
    service: LLMService | None = None,
) -> ResearchState:
    """Execute the research workflow for a user query."""

    if service is None:
        service = LLMService()

    workflow = build_workflow(service)

    result = workflow.invoke(
        {"query": query}
    )

    return result
