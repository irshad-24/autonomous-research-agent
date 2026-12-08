"""Integration tests run against the existing project's real LangGraph modules."""
from datetime import date
from unittest.mock import MagicMock
import json
from app.graph.research_workflow import run_research
from app.schemas.evidence import Source
from app.schemas.llm import LLMResponse, TokenUsage


def response(value):
    return LLMResponse(content=value if isinstance(value,str) else json.dumps(value),
        provider='groq',model='mock',latency_seconds=0.1,
        token_usage=TokenUsage(input_tokens=10,output_tokens=20,total_tokens=30),finish_reason='stop')


def search_source():
    search=MagicMock()
    search.search.return_value=[Source(source_id='S1',url='https://example.com/',title='Example',
        content='Python supports classes and objects.',retrieved_at='2026-12-07')]
    return search


def planned_responses():
    return [response({'task_type':'research_required','reason':'External evidence requested.'}),
            response({'goal':'Research Python','tasks':[{'task_id':'T1','title':'Python classes','description':'Find supporting evidence','search_query':'Python classes','priority':'high','depends_on':[]}]})]


def analyzed_responses():
    return [response({'claims':[{'claim_id':'C1','text':'Python supports classes.','source_ids':['S1']}],'gaps':[]}),
            response({'verdicts':[{'claim_id':'C1','status':'supported','reason':'Explicit evidence','evidence':[{'source_id':'S1','quote':'Python supports classes and objects.'}]}]})]


def outline():
    return response({'sections':[{'heading':'Python classes','claim_ids':['C1']}]})


def test_full_research_graph():
    service=MagicMock()
    service.generate.side_effect=planned_responses()+analyzed_responses()+[outline(),response({'passed':True,'feedback':'Clear.'})]
    search=search_source()
    state=run_research('Research Python classes with sources',service=service,search=search)
    assert state['status']=='completed'
    assert state['completed_nodes']==['process_input','supervisor','planner','research','analysis','fact_checker','report_writer','reviewer','finalize_report']
    assert 'Python supports classes. [1]' in state['report_markdown']
    assert len(state['metrics'])==6
    assert date.today().isoformat() in service.generate.call_args_list[1].kwargs['prompt']
    search.search.assert_called_once_with('Python classes')


def test_bounded_review_revision():
    service=MagicMock()
    service.generate.side_effect=planned_responses()+analyzed_responses()+[
        outline(),response({'passed':False,'feedback':'Reorganize.'}),outline(),response({'passed':False,'feedback':'Still unclear.'})]
    state=run_research('Research Python with sources',service=service,search=search_source())
    assert state['revision_count']==1
    assert state['status']=='partial'
    assert state['completed_nodes'].count('report_writer')==2
    assert 'deterministic fallback' in state['report_markdown']
    assert service.generate.call_count==8


def test_direct_answer_does_not_search():
    service=MagicMock()
    service.generate.side_effect=[response({'task_type':'direct_answer','reason':'General explanation.'}),response('A direct explanation.')]
    search=search_source()
    state=run_research('Explain Python',service=service,search=search)
    assert state['status']=='completed'
    assert state['result']['content']=='A direct explanation.'
    assert 'research_plan' not in state
    search.search.assert_not_called()


def test_no_sources_partial_report():
    service=MagicMock()
    service.generate.side_effect=planned_responses()
    search=MagicMock()
    search.search.return_value=[]
    state=run_research('Research Python with sources',service=service,search=search)
    assert state['status']=='partial'
    assert 'No claims met the evidence-support checks.' in state['report_markdown']
    assert service.generate.call_count==2
