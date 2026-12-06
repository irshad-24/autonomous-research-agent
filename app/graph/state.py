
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
        "completed",
        "failed",
    ]

    current_node: str
    completed_nodes: list[str]

    # LLM output
    result: dict[str, Any]

    # Workflow performance
    started_at: float
    total_latency_seconds: float
