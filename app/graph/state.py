
from typing import Any, Literal, TypedDict


class ResearchState(TypedDict, total=False):
    """Shared state maintained throughout a research workflow."""

    # Request information
    run_id: str
    query: str

    # Execution information
    status: Literal[
        "initialized",
        "processing",
        "awaiting_planning",
        "awaiting_research",
        "completed",
        "failed",
    ]

    current_node: str
    completed_nodes: list[str]

    # Supervisor information
    task_type: Literal[
        "direct_answer",
        "research_required",
    ]

    supervisor_reason: str
    supervisor_metrics: dict[str, Any]

    # Planner information
    research_plan: dict[str, Any]
    task_execution_order: list[str]
    planner_metrics: dict[str, Any]

    # LLM output
    result: dict[str, Any]

    # Workflow performance
    started_at: float
    total_latency_seconds: float
