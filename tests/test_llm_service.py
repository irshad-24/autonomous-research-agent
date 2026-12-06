
from unittest.mock import MagicMock

import httpx
import pytest

from groq import (
    APIStatusError,
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
)
from langchain_core.messages import AIMessage

from app.config.settings import Settings
from app.core.exceptions import (
    ConfigurationError,
    InvalidInputError,
    LLMServiceError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.services.llm_service import LLMService


@pytest.fixture
def service(monkeypatch):
    mock_model = MagicMock()

    monkeypatch.setattr(
        "app.services.llm_service.ChatGroq",
        lambda **kwargs: mock_model,
    )

    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_model="openai/gpt-oss-20b",
        groq_api_key="test-api-key",
    )

    return LLMService(settings=settings)


def test_successful_generation(service):
    service.model.invoke.return_value = AIMessage(
        content="This is a test response.",
        usage_metadata={
            "input_tokens": 20,
            "output_tokens": 10,
            "total_tokens": 30,
        },
        response_metadata={
            "model_name": "openai/gpt-oss-20b",
            "finish_reason": "stop",
        },
    )

    response = service.generate("Test query")

    assert response.content == "This is a test response."
    assert response.provider == "groq"
    assert response.model == "openai/gpt-oss-20b"
    assert response.token_usage.total_tokens == 30
    assert response.latency_seconds >= 0
    assert response.finish_reason == "stop"

    service.model.invoke.assert_called_once()


def test_empty_prompt(service):
    with pytest.raises(InvalidInputError):
        service.generate("   ")

    service.model.invoke.assert_not_called()


def test_missing_api_key():
    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        groq_api_key=None,
    )

    with pytest.raises(ConfigurationError):
        LLMService(settings=settings)


def test_unsupported_provider():
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
    )

    with pytest.raises(ConfigurationError):
        LLMService(settings=settings)


def test_empty_llm_response(service):
    service.model.invoke.return_value = AIMessage(
        content=""
    )

    with pytest.raises(LLMServiceError):
        service.generate("Test query")


def test_missing_token_metadata(service):
    service.model.invoke.return_value = AIMessage(
        content="Test answer"
    )

    response = service.generate("Test query")

    assert response.token_usage.input_tokens is None
    assert response.token_usage.output_tokens is None
    assert response.token_usage.total_tokens is None


def test_rate_limit_error(service):
    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )

    response = httpx.Response(
        status_code=429,
        request=request,
    )

    service.model.invoke.side_effect = RateLimitError(
        "Rate limit exceeded",
        response=response,
        body=None,
    )

    with pytest.raises(LLMRateLimitError):
        service.generate("Test query")


def test_timeout_error(service):
    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )

    service.model.invoke.side_effect = APITimeoutError(
        request=request
    )

    with pytest.raises(LLMTimeoutError):
        service.generate("Test query")


def test_connection_error(service):
    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )

    service.model.invoke.side_effect = APIConnectionError(
        request=request
    )

    with pytest.raises(LLMUnavailableError):
        service.generate("Test query")


@pytest.mark.parametrize(
    "status_code, expected_exception",
    [
        (400, LLMServiceError),
        (401, ConfigurationError),
        (403, ConfigurationError),
        (500, LLMUnavailableError),
        (503, LLMUnavailableError),
    ],
)
def test_provider_status_errors(
    service,
    status_code,
    expected_exception,
):
    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )

    response = httpx.Response(
        status_code=status_code,
        request=request,
    )

    service.model.invoke.side_effect = APIStatusError(
        "Provider error",
        response=response,
        body=None,
    )

    with pytest.raises(expected_exception):
        service.generate("Test query")
