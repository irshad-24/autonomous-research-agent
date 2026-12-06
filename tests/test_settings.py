
import pytest
from pydantic import ValidationError

from app.config.settings import Settings, get_settings


def test_settings_initialization():
    settings = Settings(
        _env_file=None,
        app_name="Research Platform",
        app_version="1.0.0",
        environment="testing",
    )

    assert settings.app_name == "Research Platform"
    assert settings.app_version == "1.0.0"
    assert settings.environment == "testing"


def test_environment_variable_loading(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.5")

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "groq"
    assert settings.llm_temperature == 0.5


def test_invalid_temperature():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_temperature=-1)


def test_invalid_api_port():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_port=70000)


def test_invalid_llm_provider():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_provider="invalid")


def test_invalid_max_tokens():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_max_tokens=0)


def test_secret_key_masking():
    settings = Settings(
        _env_file=None,
        groq_api_key="test-secret-key",
    )

    assert settings.groq_api_key.get_secret_value() == "test-secret-key"
    assert "test-secret-key" not in repr(settings)


def test_settings_cache():
    get_settings.cache_clear()

    first = get_settings()
    second = get_settings()

    assert first is second

    get_settings.cache_clear()
