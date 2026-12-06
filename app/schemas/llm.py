
from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    """Token consumption reported by the LLM provider."""

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class LLMResponse(BaseModel):
    """Standardized response returned by the LLM service."""

    content: str
    provider: str
    model: str

    latency_seconds: float = Field(ge=0)

    token_usage: TokenUsage = Field(
        default_factory=TokenUsage
    )

    finish_reason: str | None = None
