
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.exceptions import (
    ConfigurationError,
    LLMServiceError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.schemas.llm import LLMResponse, TokenUsage
from app.services.llm_service import get_llm_service


@pytest.fixture
def mock_service():
    service = MagicMock()

    service.generate.return_value = LLMResponse(
        content="Mocked research response.",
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


@pytest.fixture
def client(mock_service):
    app.dependency_overrides[get_llm_service] = (
        lambda: mock_service
    )

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(
            get_llm_service, None
        )


def test_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert "version" in response.json()


def test_research_query(client, mock_service):
    response = client.post(
        "/query",
        json={"query": "Explain Agentic AI"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"
    assert data["mode"] == "llm_only"
    assert data["query"] == "Explain Agentic AI"
    assert data["result"]["content"] == (
        "Mocked research response."
    )
    assert data["result"]["token_usage"]["total_tokens"] == 50

    UUID(data["request_id"])

    mock_service.generate.assert_called_once_with(
        "Explain Agentic AI"
    )


def test_query_whitespace_trimmed(client, mock_service):
    response = client.post(
        "/query",
        json={"query": "  Explain RAG  "},
    )

    assert response.status_code == 200

    mock_service.generate.assert_called_once_with(
        "Explain RAG"
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {},
        {"query": "x" * 10001},
    ],
)
def test_invalid_queries(client, mock_service, payload):
    response = client.post(
        "/query",
        json=payload,
    )

    assert response.status_code == 422

    mock_service.generate.assert_not_called()


@pytest.mark.parametrize(
    "exception, expected_status",
    [
        (ConfigurationError("Invalid configuration"), 503),
        (LLMServiceError("Generation failed"), 502),
        (LLMRateLimitError("Rate limit exceeded"), 429),
        (LLMTimeoutError("Request timed out"), 504),
        (LLMUnavailableError("Provider unavailable"), 503),
    ],
)
def test_application_error_handling(
    client,
    mock_service,
    exception,
    expected_status,
):
    mock_service.generate.side_effect = exception

    response = client.post(
        "/query",
        json={"query": "Test research query"},
    )

    assert response.status_code == expected_status

    data = response.json()

    assert data["status"] == "error"
    assert data["error"]["type"] == type(exception).__name__
    assert data["error"]["message"] == exception.message


def test_unique_request_ids(client):
    first = client.post(
        "/query",
        json={"query": "First query"},
    )

    second = client.post(
        "/query",
        json={"query": "Second query"},
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert (
        first.json()["request_id"]
        != second.json()["request_id"]
    )
