
from time import perf_counter

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config.settings import Settings, get_settings
from app.core.exceptions import (
    ConfigurationError,
    InvalidInputError,
    LLMServiceError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.core.logging import get_logger
from app.schemas.llm import LLMResponse, TokenUsage


logger = get_logger(__name__)


DEFAULT_SYSTEM_PROMPT = """
You are an AI research assistant.

Provide clear, accurate and well-structured answers.
Distinguish verified facts from assumptions.
Acknowledge uncertainty when information is unavailable.
Never invent sources, citations or statistics.
Do not claim to have searched the internet.
""".strip()


class LLMService:
    """Reusable LLM service for agents and backend APIs."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

        self._validate_configuration()
        self.model = self._initialize_model()

    def _validate_configuration(self) -> None:
        if self.settings.llm_provider != "groq":
            raise ConfigurationError(
                "Only the Groq provider is currently implemented."
            )

        key = self.settings.groq_api_key

        if not key or not key.get_secret_value().strip():
            raise ConfigurationError(
                "Groq API key is not configured."
            )

    def _initialize_model(self) -> ChatGroq:
        """Initialize the configured Groq chat model."""

        logger.info(
            "Initializing LLM | provider=%s | model=%s",
            self.settings.llm_provider,
            self.settings.llm_model,
        )

        try:
            return ChatGroq(
                model=self.settings.llm_model,
                api_key=self.settings.groq_api_key.get_secret_value(),
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
                timeout=self.settings.llm_timeout,
                max_retries=0,
            )
        except Exception:
            raise ConfigurationError(
                "Unable to initialize the configured LLM."
            ) from None

    def generate(
        self,
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        *,
        response_format: dict | None = None,
    ) -> LLMResponse:
        """Generate an answer and collect execution metadata."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise InvalidInputError("Prompt cannot be empty.")

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt.strip()),
        ]

        start_time = perf_counter()

        try:
            options = {"response_format": response_format} if response_format is not None else {}
            response = self.model.invoke(messages, **options)

        except RateLimitError:
            logger.warning("Groq rate limit exceeded.")
            raise LLMRateLimitError(
                "LLM rate limit exceeded. Try again later."
            ) from None

        except APITimeoutError:
            logger.warning("Groq request timed out.")
            raise LLMTimeoutError(
                "LLM request timed out."
            ) from None

        except APIConnectionError:
            logger.warning("Groq connection failed.")
            raise LLMUnavailableError(
                "Unable to connect to the LLM provider."
            ) from None

        except APIStatusError as exc:
            from app.services.provider_output import safe_provider_error
            code, category = safe_provider_error(exc)
            logger.error(
                "Groq API failure | status=%s | code=%s | category=%s | prompt_chars=%s | system_chars=%s | structured=%s",
                exc.status_code, code, category, len(prompt), len(system_prompt), response_format is not None,
            )

            if exc.status_code in (401, 403):
                raise ConfigurationError(
                    "LLM provider authentication failed."
                ) from None

            if exc.status_code >= 500:
                raise LLMUnavailableError(
                    "LLM provider is temporarily unavailable."
                ) from None

            error = LLMServiceError("LLM provider rejected the request.")
            error.provider_status = exc.status_code
            error.provider_code = code
            error.provider_category = category
            raise error from None

        except Exception as exc:
            logger.error(
                "Unexpected LLM error | type=%s",
                type(exc).__name__,
            )
            raise LLMServiceError(
                "Unable to generate an LLM response."
            ) from None

        latency = round(perf_counter() - start_time, 4)

        if not isinstance(response.content, str):
            raise LLMServiceError(
                "Unexpected LLM response format."
            )

        if not response.content.strip():
            raise LLMServiceError(
                "The LLM returned an empty response."
            )

        usage = response.usage_metadata or {}
        metadata = response.response_metadata or {}

        token_usage = TokenUsage(
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            total_tokens=usage.get("total_tokens"),
        )

        result = LLMResponse(
            content=response.content,
            provider=self.settings.llm_provider,
            model=metadata.get(
                "model_name", self.settings.llm_model
            ),
            latency_seconds=latency,
            token_usage=token_usage,
            finish_reason=metadata.get("finish_reason"),
        )

        logger.info(
            "LLM completed | model=%s | latency=%ss | tokens=%s",
            result.model,
            result.latency_seconds,
            result.token_usage.total_tokens,
        )

        return result

    def generate_structured(self, *, prompt, system_prompt, schema):
        from app.services.provider_output import response_format_for
        response_format = response_format_for(schema, self.settings.llm_model)
        return self.generate(prompt, system_prompt, response_format=response_format)


def get_llm_service() -> LLMService:
    """Create an LLM service instance."""

    return LLMService()
