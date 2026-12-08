import json
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
import pytest
from app.agents.deep_research import Narrative, draft_report, review_report
from app.agents.research_intelligence import structured
from app.schemas.evidence import Analysis, Verification, Review
from app.services.provider_output import response_format_for, safe_provider_error, recoverable_output_error
from app.services.report_checkpoints import ReportCheckpointStore


def response(obj):
    return NS(content=json.dumps(obj),model='mock',latency_seconds=.1,finish_reason='stop',token_usage=NS(model_dump=lambda:{'total_tokens':50}))


def narrative(ids):
    return response({'paragraphs':[{'text':'Evidence-supported explanation.','claim_ids':ids,'kind':'finding'}]})


def error(code='context_length_exceeded', message='SECRET raw request'):
    exc=RuntimeError('Provider rejection')
    exc.status_code=400
    exc.body={'error':{'code':code,'message':message}}
    return exc


def fixture():
    plan=NS(tasks=[NS(task_id='T1',title='Architecture',description='Investigate architecture')])
    a=Analysis(claims=[{'claim_id':f'C{i}','text':f'Claim number {i}.','source_ids':['S1']} for i in (1,2)])
    v=Verification(verdicts=[{'claim_id':f'C{i}','status':'supported','reason':'Direct evidence.','evidence':[{'source_id':'S1','quote':'A direct evidence quotation.'}]} for i in (1,2)])
    return 'Research architecture',plan,a,v,[{'task_id':'T1','claim_ids':['C1','C2'],'source_ids':['S1']}]


def test_provider_schema_is_strict_and_nested_objects_closed():
    fmt=response_format_for(Verification,'openai/gpt-oss-20b')
    assert fmt['json_schema']['strict'] is True
    root=fmt['json_schema']['schema']
    verdict=root['properties']['verdicts']['items']
    assert root['required']==['verdicts']
    assert verdict['additionalProperties'] is False
    assert 'evidence' in verdict['required']
    assert verdict['properties']['evidence']['items']['required']==['source_id','quote']
    assert response_format_for(Narrative,'other-model') is None


def test_native_structured_method_selected():
    class Native:
        def generate_structured(self, **kwargs):
            assert kwargs['schema'] is Review
            return response({'passed':True,'feedback':'Grounded.'})
        def generate(self, **kwargs): raise AssertionError('Native path not selected')
    result,_=structured(Native(),Review,'Review',{})
    assert result.passed


def test_error_diagnostics_are_redacted_and_classified():
    assert safe_provider_error(error())==('context_length_exceeded','input_size')
    assert safe_provider_error(error('secret_key_123'))==('unknown','other')
    assert recoverable_output_error(error('json_validate_failed'))
    assert not recoverable_output_error(error('invalid_schema'))
    assert not recoverable_output_error(error('model_not_found'))


def test_failed_section_splits_and_retains_all_supported_claims():
    llm=MagicMock();llm.generate.side_effect=[error(),narrative(['C1']),narrative(['C2']),narrative(['C1','C2'])]
    sections,ids,metrics=draft_report(llm,*fixture())
    assert [s['key'] for s in sections]==['T1.1','T1.2','synthesis']
    assert ids=={'T1':['C1','C2']}
    assert all(s['narrative'] for s in sections)
    assert len(metrics)==3 and llm.generate.call_count==4


def test_unknown_provider_error_propagates():
    llm=MagicMock();llm.generate.side_effect=error('model_not_found')
    with pytest.raises(RuntimeError): draft_report(llm,*fixture())
    llm.generate.assert_called_once()


class FakeStore(ReportCheckpointStore):
    def __init__(self): self.data={}
    def load(self,key): return self.data.get(key)
    def save(self,key,result): self.data[key]=result


def test_successful_report_steps_reused_on_resume():
    store=FakeStore();llm=MagicMock();llm.generate.side_effect=[narrative(['C1','C2']),TimeoutError()]
    with pytest.raises(TimeoutError): draft_report(llm,*fixture(),checkpoint=store)
    assert len(store.data)==1
    llm.reset_mock();llm.generate.side_effect=[narrative(['C1','C2'])]
    sections,_,metrics=draft_report(llm,*fixture(),checkpoint=store)
    assert len(sections)==2 and len(metrics)==2
    llm.generate.assert_called_once()


def test_rejected_review_does_not_approve_narrative():
    query,plan,a,v,b=fixture()
    llm=MagicMock();llm.generate.side_effect=[narrative(['C1','C2']),narrative(['C1','C2'])]
    sections,_,_=draft_report(llm,query,plan,a,v,b)
    llm.generate.side_effect=[error('json_validate_failed'),response({'passed':True,'feedback':'Grounded.'}),response({'passed':True,'feedback':'Covered.'})]
    reviews,_=review_report(llm,query,plan,sections,a,v)
    assert [x['passed'] for x in reviews]==[False,True,True]
