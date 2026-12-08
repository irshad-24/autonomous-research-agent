from types import SimpleNamespace as NS
import httpx
from app.schemas.evidence import Source, TaskFinding, Analysis, Verification, ReportOutline, Review
from app.tools.web_search import TavilySearch, SearchError, canonical_url
from app.agents.researcher import ResearchAgent
from app.services.research_executor import execute_plan
from app.agents.research_intelligence import validate_verdicts, render_report, validate_outline
from threading import Barrier
import pytest


def source():
    return Source(source_id='S1',url='https://example.com/',title='Test source',content='Python supports classes and objects.',retrieved_at='2026-12-07')


def task(i,deps=()):
    return NS(task_id=i,search_query=i,priority='high',depends_on=list(deps))


def analysis():
    return Analysis.model_validate({'claims':[{'claim_id':'C1','text':'Python supports classes.','source_ids':['S1']}], 'gaps':[]})


def verification(quote='Python supports classes and objects.',sid='S1'):
    return Verification.model_validate({'verdicts':[{'claim_id':'C1','status':'supported','reason':'Directly stated.','evidence':[{'source_id':sid,'quote':quote}]}]})


def test_search_parsing_and_deduplication():
    def handler(req):
        assert req.headers['authorization']=='Bearer test-key'
        row={'url':'https://example.com/#x','title':'A','content':'Useful source text.'}
        return httpx.Response(200,json={'results':[row,row,{'url':'file:///bad','content':'bad'}]})
    result=TavilySearch('test-key',transport=httpx.MockTransport(handler)).search('test')
    assert len(result)==1 and result[0].url=='https://example.com/'


def test_search_provider_error():
    transport=httpx.MockTransport(lambda request:httpx.Response(429))
    with pytest.raises(SearchError,match='429'):
        TavilySearch('test',transport=transport).search('test')


def test_invalid_urls():
    assert canonical_url('javascript:alert(1)') is None
    assert canonical_url('https://user:password@example.com') is None


def test_parallel_and_dependency_order():
    barrier=Barrier(2,timeout=3)
    completed=set()
    class Search:
        def search(self,q):
            if q in ('T1','T2'):
                barrier.wait()
                completed.add(q)
            else:
                assert completed=={'T1','T2'}
            return [source()]
    p=NS(tasks=[task('T3',['T1','T2']),task('T1'),task('T2')])
    result=execute_plan(p,ResearchAgent(Search()),max_workers=2)
    assert all(x.status=='completed' for x in result)
    assert [x.task_id for x in result]==['T3','T1','T2']


def test_failed_prerequisite_blocks_dependents():
    class Search:
        def search(self,q):
            assert q=='T1'
            raise SearchError('Provider failure')
    result=execute_plan(NS(tasks=[task('T1'),task('T2',['T1'])]),ResearchAgent(Search()))
    assert [x.status for x in result]==['failed','blocked']


def test_missing_evidence():
    result=execute_plan(NS(tasks=[task('T1')]),ResearchAgent(NS(search=lambda q:[])))
    assert result[0].status=='no_evidence'


@pytest.mark.parametrize('quote,sid',[('This quotation was fabricated.','S1'),('Python supports classes and objects.','UNKNOWN')])
def test_invalid_evidence_downgraded(quote,sid):
    v=validate_verdicts(analysis(),verification(quote,sid),{'S1':source()})
    assert v.verdicts[0].status=='unverified'


def test_valid_quote_and_citation():
    a=analysis()
    v=validate_verdicts(a,verification(),{'S1':source()})
    assert v.verdicts[0].status=='supported'
    f=[TaskFinding(task_id='T1',search_query='Python',status='completed',sources=[source()])]
    o=ReportOutline.model_validate({'sections':[{'heading':'Python','claim_ids':['C1']}]})
    assert validate_outline(o,a.claims)
    report=render_report('Python',a,v,f,o,Review(passed=True,feedback='OK'))
    assert 'Python supports classes. [1]' in report
    assert 'https://example.com/' in report


def test_bad_outline_rejected():
    o=ReportOutline.model_validate({'sections':[{'heading':'Bad','claim_ids':['C99']}]})
    assert not validate_outline(o,analysis().claims)


def test_unverified_claim_not_in_findings():
    a=analysis()
    v=validate_verdicts(a,verification('Made up quotation.'),{'S1':source()})
    report=render_report('Python',a,v,[],ReportOutline(sections=[]),Review(passed=True,feedback='OK'))
    assert 'No claims met the evidence-support checks.' in report
    assert 'Python supports classes. [1]' not in report
