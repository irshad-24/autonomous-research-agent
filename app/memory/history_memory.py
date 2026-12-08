"""HTTP adapter for the local Docker-hosted Chroma semantic memory service."""
import os
import httpx
from dotenv import load_dotenv


class HistoryMemory:
    def __init__(self, directory=None, *, base_url=None, transport=None):
        # directory is retained for compatibility; persistence is server-side.
        load_dotenv()
        self.base_url = (base_url or os.getenv('RESEARCH_MEMORY_URL', 'http://127.0.0.1:18081')).rstrip('/')
        self.transport = transport
        # Preserve the existing diagnostic API: memory.collection.count().
        self.collection = self

    def _request(self, method, path, **kwargs):
        with httpx.Client(timeout=180, transport=self.transport, trust_env=False) as client:
            response = client.request(method, self.base_url + path, **kwargs)
            response.raise_for_status()
            return response.json()

    def count(self):
        return self._request('GET', '/count')['count']

    def remember(self, execution_id, state):
        if state.get('status') not in ('completed', 'partial') or not state.get('report_markdown'):
            return
        goal = state.get('research_plan', {}).get('goal') or state['query']
        self._request('POST', '/remember', json={
            'execution_id': str(execution_id), 'topic': goal[:1500], 'status': state['status'],
        })

    def recall(self, query):
        if not query.strip():
            return []
        return self._request('POST', '/recall', json={'query': query[:2000]})['results']
