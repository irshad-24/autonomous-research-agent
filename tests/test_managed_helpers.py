from unittest.mock import MagicMock
from app.monitoring.run_summary import summarize
from app.services.search_cache import CachedSearch
from app.schemas.evidence import Source


def test_summary_missing_tokens_and_price():
    result=summarize({'metrics':[{'model':'unknown','token_usage':{'input_tokens':10,'output_tokens':None,'total_tokens':None},'latency_seconds':1.2}]})
    assert result['reported_token_totals']['input_tokens']==10
    assert result['missing_token_calls']['output_tokens']==1
    assert result['estimated_llm_cost_usd'] is None


def test_summary_configured_cost():
    state={'metrics':[{'model':'m','token_usage':{'input_tokens':1000000,'output_tokens':500000,'total_tokens':1500000}}]}
    assert summarize(state,{'m':{'input':0.2,'output':0.4}})['estimated_llm_cost_usd']=='0.4'


def test_cache_hit():
    import json
    search=MagicMock(); redis=MagicMock()
    source=Source(source_id='S1',url='https://example.org',title='Test',content='Source excerpt.',retrieved_at='2026-12-07')
    redis.get.return_value=json.dumps([source.model_dump()])
    assert CachedSearch(search,redis).search('topic')==[source]
    search.search.assert_not_called()


def test_cache_miss_and_write():
    search=MagicMock(); redis=MagicMock(); redis.get.return_value=None
    search.search.return_value=[Source(source_id='S1',url='https://example.org',title='Test',content='Source excerpt.',retrieved_at='2026-12-07')]
    assert len(CachedSearch(search,redis).search('topic'))==1
    redis.setex.assert_called_once()


def test_cache_failure_falls_back():
    search=MagicMock(); redis=MagicMock(); redis.get.side_effect=RuntimeError('down'); search.search.return_value=[]
    assert CachedSearch(search,redis).search('topic')==[]
    search.search.assert_called_once_with('topic')


def test_memory_stores_only_research_topics():
    import json
    from uuid import uuid4

    import httpx
    from app.memory.history_memory import HistoryMemory

    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={'stored': True})

    mem = HistoryMemory(
        base_url='http://test',
        transport=httpx.MockTransport(handler),
    )
    run_id = str(uuid4())
    mem.remember(run_id, {
        'query': 'topic', 'status': 'failed', 'report_markdown': 'text',
    })
    mem.remember(run_id, {'query': 'topic', 'status': 'completed'})
    assert requests == []

    mem.remember(run_id, {
        'query': 'topic', 'status': 'partial', 'report_markdown': 'text',
        'research_plan': {'goal': 'Prior objective'},
    })
    assert len(requests) == 1
    assert requests[0].method == 'POST'
    assert requests[0].url.path == '/remember'
    assert json.loads(requests[0].content) == {
        'execution_id': run_id, 'topic': 'Prior objective', 'status': 'partial',
    }


def test_memory_recall_bounded():
    from fastapi.testclient import TestClient
    from memory_service.server import app, get_collection

    collection = MagicMock()
    collection.count.return_value = 4
    collection.query.return_value = {
        'ids': [['a']], 'documents': [['Prior topic']],
        'metadatas': [[{'status': 'partial'}]],
    }
    previous = app.dependency_overrides.copy()
    app.dependency_overrides[get_collection] = lambda: collection
    try:
        with TestClient(app) as client:
            response = client.post('/recall', json={'query': 'new topic'})
            assert response.status_code == 200
            assert response.json() == {'results': [
                {'execution_id': 'a', 'topic': 'Prior topic', 'status': 'partial'}
            ]}
            collection.query.assert_called_once_with(
                query_texts=['new topic'], n_results=3,
                include=['documents', 'metadatas'],
            )
            collection.count.return_value = 0
            collection.query.reset_mock()
            response = client.post('/recall', json={'query': 'new topic'})
            assert response.status_code == 200
            assert response.json() == {'results': []}
            collection.query.assert_not_called()
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)
