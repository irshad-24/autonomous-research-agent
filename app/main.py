
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import router
from app.config.settings import get_settings
from app.core.exceptions import ApplicationError
from app.core.logging import configure_logging, get_logger


configure_logging()

settings = get_settings()

logger = get_logger(__name__)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "An autonomous multi-agent research and "
        "intelligence platform. Currently supports "
        "basic LLM query generation."
    ),
    debug=settings.debug,
)


@app.exception_handler(ApplicationError)
async def application_error_handler(
    request: Request,
    exc: ApplicationError,
) -> JSONResponse:
    """Convert application exceptions into API responses."""

    logger.warning(
        "Application error | path=%s | type=%s | status=%s",
        request.url.path,
        type(exc).__name__,
        exc.status_code,
    )

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "error": {
                "type": type(exc).__name__,
                "message": exc.message,
            },
        },
    )


@app.get("/", tags=["General"])
def root():
    return {
        "application": settings.app_name,
        "version": settings.app_version,
        "documentation": "/docs",
        "status": "running",
    }


app.include_router(router)

from app.research_api import router as research_router

app.include_router(research_router)

from app.managed_api import router as managed_router

app.include_router(managed_router)