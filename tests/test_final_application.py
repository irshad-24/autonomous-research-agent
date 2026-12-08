"""New application contracts; all tests are offline and consume no provider credits."""
from unittest.mock import MagicMock
from uuid import UUID
import pytest
from app.services import background_jobs as jobs
from app.services.pdf_export import report_pdf
from app.tools.mcp_search import parse_sources
from app.tools.web_search import SearchError
from app.monitoring.tool_trace import TracedSearch


def test_job_submission_does_not_execute(monkeypatch):
    q = MagicMock()
    q.enqueue.side_effect = lambda *a, **kw: type('Job',(),{'id':kw['job_id']})()
    monkeypatch.setattr(jobs, 'queue', lambda: q)
    result = jobs.submit('start', query='  Research Python  ')
    UUID(result['execution_id']); UUID(result['job_id'])
    assert result['job_status'] == 'queued'
    args, kwargs = q.enqueue.call_args
    assert args[:4] == (jobs.execute_job, 'start', result['execution_id'], 'Research Python')
    assert kwargs['meta']['execution_id'] == result['execution_id']
    assert 'retry' not in kwargs


def test_invalid_submission_never_queues(monkeypatch):
    q = MagicMock(); monkeypatch.setattr(jobs,'queue',q)
    with pytest.raises(ValueError): jobs.submit('start', query='  ')
    q.assert_not_called()


def test_mcp_source_validation():
    payload = {'sources':[{'source_id':'S1','url':'https://example.org/', 'title':'Example',
                'content':'Evidence excerpt.', 'retrieved_at':'2026-12-07'}]}
    assert parse_sources(payload)[0].source_id == 'S1'
    payload['sources'][0]['url'] = 'file:///private.txt'
    with pytest.raises(SearchError): parse_sources(payload)


def test_mcp_bounds():
    with pytest.raises(SearchError): parse_sources({'sources':[{}]*6})
    with pytest.raises(SearchError): parse_sources({'wrong':[]})


def test_search_tracing_passthrough(monkeypatch):
    monkeypatch.setenv('LANGSMITH_TRACING','false')
    backend = MagicMock(); backend.search.return_value=['one']
    assert TracedSearch(backend).search('q') == ['one']
    backend.search.assert_called_once_with('q')


def test_search_failure_not_swallowed(monkeypatch):
    monkeypatch.setenv('LANGSMITH_TRACING','false')
    backend = MagicMock(); backend.search.side_effect=SearchError('no data')
    with pytest.raises(SearchError): TracedSearch(backend).search('q')


def test_pdf_export():
    result = report_pdf('# Research report\n\n## Findings\n- Python supports classes. [1]\n\n## References\n1. Example — <https://example.org/>\n')
    assert result.startswith(b'%PDF-') and b'%%EOF' in result[-100:]


def test_pdf_handles_untrusted_markup_and_unicode():
    result = report_pdf('# Research report\n\n- ₹8–16 LPA & <invalid> [1]\n' + ('A long line. '*1000))
    assert result.startswith(b'%PDF-')


def test_background_api_returns_accepted(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.final_api import router
    fake = {'job_id':'example-job','execution_id':'example-run','job_status':'queued'}
    submit = MagicMock(return_value=fake)
    monkeypatch.setattr(jobs,'submit',submit)
    app = FastAPI(); app.include_router(router)
    response = TestClient(app).post('/jobs',json={'query':'Research Python','require_approval':True})
    assert response.status_code == 202 and response.json() == fake
    submit.assert_called_once_with('start',query='Research Python',require_approval=True)


def test_pdf_api_from_saved_report(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.final_api import router, runs
    monkeypatch.setattr(runs,'get_run',lambda _:{'state':{'report_markdown':'# Research report\nFindings [1]'}})
    app = FastAPI(); app.include_router(router)
    response = TestClient(app).get('/runs/8e7333dd-2003-4d73-ae70-b50fefb745b1/pdf')
    assert response.status_code == 200 and response.headers['content-type'] == 'application/pdf'
    assert response.content.startswith(b'%PDF-')


def test_pdf_api_without_report(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.final_api import router, runs
    monkeypatch.setattr(runs,'get_run',lambda _:{'state':{}})
    app = FastAPI(); app.include_router(router)
    assert TestClient(app).get('/runs/8e7333dd-2003-4d73-ae70-b50fefb745b1/pdf').status_code == 404
