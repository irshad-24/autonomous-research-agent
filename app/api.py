
from uuid import uuid4

from fastapi import APIRouter, Depends

from app.config.settings import get_settings
from app.core.logging import get_logger
from app.schemas.research import (
    HealthResponse,
    ResearchRequest,
    ResearchResponse,
)
from app.services.llm_service import (
    LLMService,
    get_llm_service,
)


router = APIRouter()

logger = get_logger(__name__)


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
)
def health_check() -> HealthResponse:
    """Check whether the application is running."""

    settings = get_settings()

    return HealthResponse(
        status="healthy",
        application=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
    )


@router.post(
    "/query",
    response_model=ResearchResponse,
    tags=["Research"],
)
def research_query(
    request: ResearchRequest,
    service: LLMService = Depends(get_llm_service),
) -> ResearchResponse:
    """Process a research query using the LLM service."""

    request_id = uuid4()

    logger.info(
        "Research request started | request_id=%s",
        request_id,
    )

    result = service.generate(request.query)

    logger.info(
        "Research request completed | request_id=%s | latency=%ss",
        request_id,
        result.latency_seconds,
    )

    return ResearchResponse(
        request_id=request_id,
        query=request.query,
        result=result,
    )
