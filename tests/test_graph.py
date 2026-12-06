
from unittest.mock import MagicMock
from uuid import UUID

import pytest

from app.core.exceptions import (
    InvalidInputError,
    LLMServiceError,
)
from app.graph.workflow import (
    build_workflow,
    run_research_workflow,
)
from app.schemas.llm import LLMResponse, TokenUsage


@pytest.fixture
def mock_service():
    service = MagicMock()

    service.generate.return_value = LLMResponse(
        content="Mocked workflow response.",
        provider="groq",
        model="openai/gpt-oss-20b",
        latency_seconds=0.5,
        token_usage=TokenUsage(
            input_tokens=20,
            output_tokens=30,
            total_tokens=50,
        ),
        finish_reason="stop",
    )

    return service


def test_successful_workflow(mock_service):
    result = run_research_workflow(
        "Explain Agentic AI",
        service=mock_service,
    )

    assert result["status"] == "completed"

    assert result["current_node"] == (
        "process_output"
    )

    assert result["completed_nodes"] == [
        "process_input",
        "execute_llm",
        "process_output",
    ]

    assert result["result"]["content"] == (
        "Mocked workflow response."
    )

    assert (
        result["result"]["token_usage"]["total_tokens"]
        == 50
    )

    assert result["total_latency_seconds"] >= 0

    UUID(result["run_id"])

    mock_service.generate.assert_called_once_with(
        "Explain Agentic AI"
    )


def test_query_normalization(mock_service):
    result = run_research_workflow(
        "  Explain RAG  ",
        service=mock_service,
    )

    assert result["query"] == "Explain RAG"

    mock_service.generate.assert_called_once_with(
        "Explain RAG"
    )


@pytest.mark.parametrize(
    "query",
    [
        "   ",
        "x" * 10001,
    ],
)
def test_invalid_query(mock_service, query):
    with pytest.raises(InvalidInputError):
        run_research_workflow(
            query,
            service=mock_service,
        )

    mock_service.generate.assert_not_called()


def test_unique_workflow_runs(mock_service):
    workflow = build_workflow(mock_service)

    first = workflow.invoke(
        {"query": "First research task"}
    )

    second = workflow.invoke(
        {"query": "Second research task"}
    )

    assert first["run_id"] != second["run_id"]

    assert first["query"] == "First research task"
    assert second["query"] == "Second research task"

    assert first["completed_nodes"] == (
        second["completed_nodes"]
    )

    assert len(second["completed_nodes"]) == 3


def test_llm_failure_propagation(mock_service):
    mock_service.generate.side_effect = (
        LLMServiceError("Provider failure")
    )

    with pytest.raises(LLMServiceError):
        run_research_workflow(
            "Test research query",
            service=mock_service,
        )


def test_workflow_streaming(mock_service):
    workflow = build_workflow(mock_service)

    events = list(
        workflow.stream(
            {"query": "Test streaming"},
            stream_mode="updates",
        )
    )

    node_names = [
        node_name
        for event in events
        for node_name in event
    ]

    assert node_names == [
        "process_input",
        "execute_llm",
        "process_output",
    ]

    assert (
        events[-1]["process_output"]["status"]
        == "completed"
    )

    mock_service.generate.assert_called_once()
