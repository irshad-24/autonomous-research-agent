"""Trace read-only tool calls, with local timing/error logs even when remote tracing is off."""
import logging
import os
from time import perf_counter

logger = logging.getLogger(__name__)

class TracedSearch:
    def __init__(self, backend):
        self.backend = backend

    def search(self, query):
        start = perf_counter()
        try:
            if os.getenv('LANGSMITH_TRACING', '').lower() == 'true':
                from langsmith import traceable
                invoke = traceable(name='research_web_search', run_type='tool')(self.backend.search)
                result = invoke(query)
            else:
                result = self.backend.search(query)
            logger.info('Search tool succeeded | sources=%s | latency=%.3fs', len(result), perf_counter()-start)
            return result
        except Exception as exc:
            logger.warning('Search tool failed | error_type=%s | latency=%.3fs', type(exc).__name__, perf_counter()-start)
            raise
