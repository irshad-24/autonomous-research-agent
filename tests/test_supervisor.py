
from unittest.mock import MagicMock

import pytest

from app.agents.supervisor import SupervisorAgent
from app.core.exceptions import (
    InvalidInputError,
    LLMServiceError,
)
from app.graph.routing import route_after_supervisor
from app.graph.supervised_workflow import (
    build_supervised_workflow,
    run_supervised_workflow,
)
from app.schemas.llm import LLMResponse, TokenUsage


def make_response(content: str) -> LLMResponse:
    return LLMResponse(
        content=content,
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


@pytest.fixture
def mock_service():
    return MagicMock()


def test_direct_classification(mock_service):
    mock_service.generate.return_value = make_response(
        '{"task_type":"direct_answer",'
        '"reason":"General knowledge question."}'
    )

    supervisor = SupervisorAgent(mock_service)

    decision, response = supervisor.classify(
        "What is Python?"
    )

    assert decision.task_type == "direct_answer"
    assert response.token_usage.total_tokens == 50


def test_research_classification(mock_service):
    mock_service.generate.return_value = make_response(
        '{"task_type":"research_required",'
        '"reason":"Current external data is required."}'
    )

    supervisor = SupervisorAgent(mock_service)

    decision, _ = supervisor.classify(
        "Research current AI salaries."
    )

    assert decision.task_type == "research_required"


@pytest.mark.parametrize(
    "content",
    [
        "This is not JSON.",
        '{"task_type":"invalid","reason":"Invalid route"}',
        '{"task_type":"direct_answer"}',
        '{"task_type":"direct_answer","reason":"   "}',
        '{"task_type":"direct_answer","reason":"Valid",'
        '"unexpected":"field"}',
    ],
)
def test_invalid_supervisor_output(
    mock_service,
    content,
):
    mock_service.generate.return_value = make_response(
        content
    )

    supervisor = SupervisorAgent(mock_service)

    with pytest.raises(LLMServiceError):
        supervisor.classify("Test query")


def test_markdown_json_response(mock_service):
    mock_service.generate.return_value = make_response(
        '```json\n'
        '{"task_type":"direct_answer",'
        '"reason":"Conceptual question."}\n'
        '```'
    )

    supervisor = SupervisorAgent(mock_service)

    decision, _ = supervisor.classify("Test query")

    assert decision.task_type == "direct_answer"


def test_direct_answer_workflow(mock_service):
    mock_service.generate.side_effect = [
        make_response(
            '{"task_type":"direct_answer",'
            '"reason":"General knowledge."}'
        ),
        make_response("Generated direct answer."),
    ]

    result = run_supervised_workflow(
        "Explain machine learning.",
        service=mock_service,
    )

    assert result["status"] == "completed"
    assert result["task_type"] == "direct_answer"

    assert result["completed_nodes"] == [
        "process_input",
        "supervisor",
        "execute_llm",
        "process_output",
    ]

    assert result["result"]["content"] == (
        "Generated direct answer."
    )

    assert (
        result["supervisor_metrics"]
        ["token_usage"]["total_tokens"]
        == 50
    )

    assert mock_service.generate.call_count == 2


def test_research_required_workflow(mock_service):
    mock_service.generate.return_value = make_response(
        '{"task_type":"research_required",'
        '"reason":"Requires web research."}'
    )

    result = run_supervised_workflow(
        "Research current AI hiring trends.",
        service=mock_service,
    )

    assert result["task_type"] == "research_required"
    assert result["status"] == "awaiting_planning"

    assert result["completed_nodes"] == [
        "process_input",
        "supervisor",
        "planner_handoff",
    ]

    assert "result" not in result

    mock_service.generate.assert_called_once()


def test_invalid_route():
    with pytest.raises(LLMServiceError):
        route_after_supervisor(
            {"task_type": "unknown"}
        )


def test_invalid_query(mock_service):
    with pytest.raises(InvalidInputError):
        run_supervised_workflow(
            "   ",
            service=mock_service,
        )

    mock_service.generate.assert_not_called()


def test_supervisor_failure(mock_service):
    mock_service.generate.side_effect = LLMServiceError(
        "Provider failure."
    )

    with pytest.raises(LLMServiceError):
        run_supervised_workflow(
            "Test query",
            service=mock_service,
        )

    mock_service.generate.assert_called_once()


def test_supervised_workflow_streaming(mock_service):
    mock_service.generate.return_value = make_response(
        '{"task_type":"research_required",'
        '"reason":"External research is required."}'
    )

    workflow = build_supervised_workflow(mock_service)

    events = list(
        workflow.stream(
            {"query": "Research current AI trends."},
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
        "supervisor",
        "planner_handoff",
    ]
