import json
from uuid import uuid4
import httpx
from fastapi.testclient import TestClient
from app.memory.history_memory import HistoryMemory
from memory_service.server import app, get_collection


class FakeCollection:
    def __init__(self):
        self.rows = {}
    def count(self):
        return len(self.rows)
    def upsert(self, ids, documents, metadatas):
        self.rows[ids[0]] = (documents[0], metadatas[0])
    def query(self, query_texts, n_results, include):
        rows = list(self.rows.items())[:n_results]
        return {'ids': [[i for i,_ in rows]], 'documents': [[v[0] for _,v in rows]],
                'metadatas': [[v[1] for _,v in rows]]}


def test_server_contract_and_idempotency():
    collection = FakeCollection()
    app.dependency_overrides[get_collection] = lambda: collection
    try:
        with TestClient(app) as c:
            assert c.get('/health').json() == {'status': 'healthy', 'count': 0}
            assert c.post('/recall', json={'query': 'AI jobs'}).json() == {'results': []}
            uid = str(uuid4())
            payload = {'execution_id': uid, 'topic': 'AI jobs', 'status': 'partial'}
            for _ in range(2):
                assert c.post('/remember', json=payload).json()['stored']
            assert c.get('/count').json()['count'] == 1
            assert c.post('/recall', json={'query': 'AI jobs'}).json()['results'] == [payload]
            assert c.post('/remember', json={**payload, 'status': 'failed'}).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_adapter_contract():
    requests = []
    uid = str(uuid4())
    def handler(request):
        requests.append(request)
        if request.url.path == '/count': return httpx.Response(200, json={'count': 1})
        if request.url.path == '/recall': return httpx.Response(200, json={'results': [{'execution_id': uid, 'topic': 'AI jobs', 'status': 'partial'}]})
        return httpx.Response(200, json={'stored': True})
    m = HistoryMemory(base_url='http://test', transport=httpx.MockTransport(handler))
    m.remember(uid, {'status': 'failed', 'query': 'AI jobs'})
    assert requests == []
    m.remember(uid, {'status': 'partial', 'query': 'AI jobs', 'report_markdown': 'report'})
    assert json.loads(requests[0].content)['execution_id'] == uid
    assert m.collection.count() == 1
    assert m.recall('AI jobs')[0]['topic'] == 'AI jobs'
