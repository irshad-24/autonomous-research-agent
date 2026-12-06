
import json
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from app.agents.planner import PlannerAgent
from app.core.exceptions import LLMServiceError
from app.graph.supervised_workflow import (
    run_supervised_workflow,
)
from app.schemas.llm import LLMResponse, TokenUsage
from app.schemas.planner import ResearchPlan


def make_task(
    task_id="T1",
    dependencies=None,
    **overrides,
):
    task = {
        "task_id": task_id,
        "title": "Research AI trends",
        "description": "Collect relevant evidence.",
        "search_query": "AI industry trends",
        "priority": "high",
        "depends_on": (
            dependencies
            if dependencies is not None
            else []
        ),
    }

    task.update(overrides)

    return task


def make_plan():
    return {
        "goal": "Research the AI industry",
        "tasks": [
            make_task("T2", ["T1"]),
            make_task("T1"),
        ],
    }


def make_response(content):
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


def test_valid_plan():
    plan = ResearchPlan.model_validate(
        make_plan()
    )

    assert len(plan.tasks) == 2

    assert plan.execution_order() == [
        "T1",
        "T2",
    ]


@pytest.mark.parametrize(
    "tasks",
    [
        # Empty plan
        [],

        # Duplicate task IDs
        [
            make_task("T1"),
            make_task("T1"),
        ],

        # Unknown dependency
        [
            make_task("T1", ["T9"]),
        ],

        # Self-dependency
        [
            make_task("T1", ["T1"]),
        ],

        # Duplicate dependency
        [
            make_task("T1"),
            make_task("T2", ["T1", "T1"]),
        ],

        # Circular dependency
        [
            make_task("T1", ["T2"]),
            make_task("T2", ["T1"]),
        ],

        # Invalid priority
        [
            make_task(
                "T1",
                priority="urgent",
            ),
        ],

        # Empty title
        [
            make_task(
                "T1",
                title="   ",
            ),
        ],

        # More than six tasks
        [
            make_task(f"T{i}")
            for i in range(1, 8)
        ],
    ],
)
def test_invalid_plan(tasks):
    with pytest.raises(ValidationError):
        ResearchPlan.model_validate(
            {
                "goal": "Research AI",
                "tasks": tasks,
            }
        )


@pytest.mark.parametrize(
    "markdown_fence",
    [False, True],
)
def test_planner_generation(
    mock_service,
    markdown_fence,
):
    content = json.dumps(make_plan())

    if markdown_fence:
        content = (
            "```json\n"
            + content
            + "\n```"
        )

    mock_service.generate.return_value = (
        make_response(content)
    )

    planner = PlannerAgent(mock_service)

    plan, response = planner.create_plan(
        "Research AI industry trends."
    )

    assert len(plan.tasks) == 2

    assert response.token_usage.total_tokens == 50

    mock_service.generate.assert_called_once()


@pytest.mark.parametrize(
    "content",
    [
        "This is not JSON.",
        '{"goal":"Research AI","tasks":[]}',
    ],
)
def test_invalid_planner_output(
    mock_service,
    content,
):
    mock_service.generate.return_value = (
        make_response(content)
    )

    planner = PlannerAgent(mock_service)

    with pytest.raises(LLMServiceError):
        planner.create_plan("Research AI.")


def test_planner_workflow(mock_service):
    mock_service.generate.side_effect = [
        make_response(
            '{"task_type":"research_required",'
            '"reason":"External data is required."}'
        ),
        make_response(
            json.dumps(make_plan())
        ),
    ]

    result = run_supervised_workflow(
        "Research current AI trends.",
        service=mock_service,
        enable_planning=True,
    )

    assert result["status"] == "awaiting_research"

    assert result["completed_nodes"] == [
        "process_input",
        "supervisor",
        "planner",
    ]

    assert len(
        result["research_plan"]["tasks"]
    ) == 2

    assert result["task_execution_order"] == [
        "T1",
        "T2",
    ]

    assert (
        result["planner_metrics"]
        ["token_usage"]["total_tokens"]
        == 50
    )

    assert "result" not in result

    assert mock_service.generate.call_count == 2


def test_direct_route_skips_planner(
    mock_service,
):
    mock_service.generate.side_effect = [
        make_response(
            '{"task_type":"direct_answer",'
            '"reason":"Conceptual question."}'
        ),
        make_response(
            "Generated direct answer."
        ),
    ]

    result = run_supervised_workflow(
        "Explain Python.",
        service=mock_service,
        enable_planning=True,
    )

    assert result["status"] == "completed"

    assert "planner" not in (
        result["completed_nodes"]
    )

    assert "research_plan" not in result

    assert mock_service.generate.call_count == 2


def test_planner_failure_propagation(
    mock_service,
):
    mock_service.generate.side_effect = [
        make_response(
            '{"task_type":"research_required",'
            '"reason":"External research needed."}'
        ),
        make_response("Invalid plan"),
    ]

    with pytest.raises(LLMServiceError):
        run_supervised_workflow(
            "Research AI trends.",
            service=mock_service,
            enable_planning=True,
        )

    assert mock_service.generate.call_count == 2
