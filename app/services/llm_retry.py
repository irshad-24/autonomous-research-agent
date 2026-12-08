"""Bounded per-call rate-limit recovery for the research workflow."""
import logging
import math
import os
import time

from app.core.exceptions import LLMRateLimitError

logger = logging.getLogger(__name__)


def rate_limit_headers(exc):
    """Read the original provider response without logging its body or secrets.

    The existing LLMService raises from None, which suppresses displaying
    exception context but retains it on the exception object.
    """
    for original in (exc, exc.__cause__, exc.__context__):
        response = getattr(original, 'response', None)
        headers = getattr(response, 'headers', None)
        if headers is not None:
            return headers
    return {}


def retry_delay(headers, attempt):
    """Honor numeric Retry-After seconds; otherwise use bounded backoff."""
    try:
        delay = float(headers.get('retry-after', ''))
        if math.isfinite(delay) and delay >= 0:
            return max(1.0, delay + 1.0)
    except (TypeError, ValueError):
        pass
    return min(60.0, 30.0 * 2 ** (attempt - 1))


class RetryingLLMService:
    """Retry one failed LLM call, never the whole graph.

    A separate wrapper preserves the original LLMService contract and tests.
    Long provider cooldowns and exhausted retry budgets propagate the error.
    """
    def __init__(self, service, *, max_attempts=None, max_wait_seconds=None,
                 min_call_interval=None, retry_floor=None, sleep=time.sleep,
                 clock=time.monotonic):
        # Explicit constructor values win over optional deployment settings.
        max_attempts = int(os.getenv('RESEARCH_LLM_MAX_ATTEMPTS', '3')) if max_attempts is None else max_attempts
        max_wait_seconds = float(os.getenv('RESEARCH_LLM_MAX_WAIT_SECONDS', '120')) if max_wait_seconds is None else max_wait_seconds
        min_call_interval = float(os.getenv('RESEARCH_LLM_MIN_CALL_INTERVAL', '0')) if min_call_interval is None else min_call_interval
        retry_floor = float(os.getenv('RESEARCH_LLM_RETRY_FLOOR', '0')) if retry_floor is None else retry_floor
        if (not 1 <= max_attempts <= 5 or not 0 <= max_wait_seconds <= 300
                or not 0 <= min_call_interval <= 120 or not 0 <= retry_floor <= 300):
            raise ValueError('Invalid retry or pacing budget.')
        self.service = service
        self.max_attempts = max_attempts
        self.max_wait_seconds = max_wait_seconds
        self.min_call_interval = min_call_interval
        self.retry_floor = retry_floor
        self.sleep = sleep
        self.clock = clock
        self._last_started = None

    def _remaining_interval(self):
        if not self.min_call_interval or self._last_started is None:
            return 0.0
        return max(0.0, self.min_call_interval - (self.clock() - self._last_started))

    def generate(self, *args, **kwargs):
        return self._retry(self.service.generate, *args, **kwargs)

    def generate_structured(self, *, prompt, system_prompt, schema):
        if callable(getattr(type(self.service), "generate_structured", None)):
            return self._retry(self.service.generate_structured, prompt=prompt, system_prompt=system_prompt, schema=schema)
        return self.generate(prompt=prompt, system_prompt=system_prompt)

    def _retry(self, method, *args, **kwargs):
        waited = 0.0
        # Pace consecutive calls (including successful calls), not only failures.
        gap = self._remaining_interval()
        if gap > 0:
            logger.info('LLM pacing | wait=%.1fs', gap)
            self.sleep(gap)
        for attempt in range(1, self.max_attempts + 1):
            self._last_started = self.clock()
            try:
                return method(*args, **kwargs)
            except LLMRateLimitError as exc:
                headers = rate_limit_headers(exc)
                delay = max(retry_delay(headers, attempt), self.retry_floor, self._remaining_interval())
                if attempt >= self.max_attempts or waited + delay > self.max_wait_seconds:
                    logger.warning('LLM rate limit: retry budget exhausted | attempts=%s | retry_after=%s', attempt, headers.get('retry-after'))
                    raise
                logger.warning('LLM rate limited | attempt=%s/%s | retry_in=%.1fs | remaining_tokens=%s',
                               attempt, self.max_attempts, delay, headers.get('x-ratelimit-remaining-tokens'))
                self.sleep(delay)
                waited += delay
