"""Bounded research attempts; preserve requested source restrictions."""
import logging
from time import perf_counter
from app.schemas.evidence import TaskFinding
from app.tools.web_search import (SearchError, apply_user_scope, alternate_query,
                                  split_search_scope, matches_domain)

logger = logging.getLogger(__name__)

class ResearchAgent:
    def __init__(self, search, *, allowed_domains=()):
        self.search = search
        self.allowed_domains = list(allowed_domains)

    def research(self, task) -> TaskFinding:
        start = perf_counter()
        query = task.search_query
        try:
            query = apply_user_scope(query, self.allowed_domains)
            _, domains = split_search_scope(query)
            sources = [s for s in self.search.search(query) if matches_domain(s.url, domains)]
            if not sources:
                alternative = alternate_query(query)
                if alternative != query:
                    logger.info('No usable evidence | task=%s | trying one alternative query', task.task_id)
                    query = alternative
                    sources = [s for s in self.search.search(query) if matches_domain(s.url, domains)]
            return TaskFinding(task_id=task.task_id, search_query=query,
                status='completed' if sources else 'no_evidence', sources=sources,
                error=None if sources else 'No usable sources after bounded search attempts.',
                latency_seconds=perf_counter()-start)
        except SearchError as exc:
            return TaskFinding(task_id=task.task_id, search_query=query,
                status='failed', error=str(exc), latency_seconds=perf_counter()-start)
