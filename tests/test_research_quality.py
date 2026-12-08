import json
from types import SimpleNamespace
from unittest.mock import MagicMock
import httpx
from app.agents.researcher import ResearchAgent
from app.schemas.evidence import Source
from app.tools.web_search import TavilySearch, split_search_scope, matches_domain


def source(host='docs.example.org'):
    return Source(source_id='S1',url=f'https://{host}/guide', title='Guide',
                  content='A useful excerpt from the documentation.',retrieved_at='2026-12-07')


def task(query):
    return SimpleNamespace(task_id='T1', search_query=query)


def test_provider_domain_restriction_and_filter():
    def handler(request):
        body=json.loads(request.content)
        assert body['query']=='Framework architecture'
        assert body['include_domains']==['docs.example.org']
        return httpx.Response(200,json={'results':[
            {'url':'https://docs.example.org/guide','content':'Official excerpt'},
            {'url':'https://docs.example.org.evil.test/guide','content':'Wrong domain'}]})
    result=TavilySearch('test',transport=httpx.MockTransport(handler)).search('Framework architecture site:docs.example.org')
    assert len(result)==1
    assert result[0].url=='https://docs.example.org/guide'


def test_empty_search_retries_once_preserving_scope():
    search=MagicMock(); search.search.side_effect=[[],[source()]]
    result=ResearchAgent(search).research(task('"Framework architecture" 2026 site:docs.example.org'))
    assert result.status=='completed'
    assert search.search.call_count==2
    queries=[c.args[0] for c in search.search.call_args_list]
    assert all('2026' in q and 'site:docs.example.org' in q for q in queries)
    assert queries[0]!=queries[1]


def test_no_evidence_stays_partial_after_two_attempts():
    search=MagicMock(); search.search.return_value=[]
    result=ResearchAgent(search).research(task('Framework site:docs.example.org'))
    assert result.status=='no_evidence'
    assert search.search.call_count==2


def test_user_scope_cannot_be_overridden_by_planner():
    search=MagicMock(); search.search.return_value=[source('unrelated.example.com')]
    result=ResearchAgent(search,allowed_domains=['docs.example.org']).research(task('Framework site:unrelated.example.com'))
    assert result.status=='no_evidence'
    assert all(split_search_scope(c.args[0])[1]==['docs.example.org'] for c in search.search.call_args_list)


def test_scope_accepts_real_subdomains_not_lookalikes():
    assert matches_domain('https://api.docs.example.org/path',['docs.example.org'])
    assert not matches_domain('https://docs.example.org.evil.test/path',['docs.example.org'])
    assert not matches_domain('https://notdocs.example.org/path',['docs.example.org'])


def test_explicit_multiple_sites_are_narrowed_per_task():
    search=MagicMock(); search.search.return_value=[source()]
    result=ResearchAgent(search,allowed_domains=['docs.example.org','docs.other.org']).research(task('Framework site:docs.example.org'))
    assert result.status=='completed'
    search.search.assert_called_once_with('Framework site:docs.example.org')
