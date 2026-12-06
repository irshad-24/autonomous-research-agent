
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
        "completed",
        "failed",
    ]

    current_node: str
    completed_nodes: list[str]

    # Supervisor decision
    task_type: Literal[
        "direct_answer",
        "research_required",
    ]

    supervisor_reason: str

    # Supervisor execution metrics
    supervisor_metrics: dict[str, Any]

    # LLM output
    result: dict[str, Any]

    # Workflow performance
    started_at: float
    total_latency_seconds: float
