
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.schemas.llm import LLMResponse


class ResearchRequest(BaseModel):
    """Input schema for a research request."""

    query: str = Field(
        min_length=1,
        max_length=10000,
        description="Research question or task",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Research query cannot be empty.")

        return value


class ResearchResponse(BaseModel):
    """Standardized research API response."""

    request_id: UUID
    query: str

    status: Literal["completed"] = "completed"
    mode: Literal["llm_only"] = "llm_only"

    result: LLMResponse


class HealthResponse(BaseModel):
    """Application health response."""

    status: str
    application: str
    version: str
    environment: str
