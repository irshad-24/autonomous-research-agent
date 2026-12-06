
class ApplicationError(Exception):
    """Base exception for application-level failures."""

    status_code = 500

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class ConfigurationError(ApplicationError):
    """Raised when application configuration is invalid."""

    status_code = 503


class InvalidInputError(ApplicationError):
    """Raised when user input is invalid."""

    status_code = 400


class LLMServiceError(ApplicationError):
    """Raised when LLM generation fails."""

    status_code = 502


class LLMRateLimitError(LLMServiceError):
    """Raised when the provider rate limit is exceeded."""

    status_code = 429


class LLMTimeoutError(LLMServiceError):
    """Raised when the LLM request times out."""

    status_code = 504


class LLMUnavailableError(LLMServiceError):
    """Raised when the LLM provider is unavailable."""

    status_code = 503
