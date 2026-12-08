import json
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from app.agents.deep_research import verify_batches
from app.schemas.evidence import Analysis, Source, TaskFinding


def response(value):
    return SimpleNamespace(content=value if isinstance(value, str) else json.dumps(value),
        model='mock', latency_seconds=.1, finish_reason='stop',
        token_usage=SimpleNamespace(model_dump=lambda: {'total_tokens': 50}))


def fixture():
    source = Source(source_id='S1', url='https://docs.example.com/a', title='A',
                    content='Framework A saves checkpoints and resumes execution.', retrieved_at='2026-12-09')
    findings = [TaskFinding(task_id='T1', search_query='framework', status='completed', sources=[source])]
    analysis = Analysis(claims=[{'claim_id':'C1','text':'A saves checkpoints.','source_ids':['S1']},
                               {'claim_id':'C2','text':'A resumes execution.','source_ids':['S1']}])
    batches = [{'task_id':'T1','claim_ids':['C1','C2'],'source_ids':['S1']}]
    return analysis, findings, batches


def supported(cid, quote='Framework A saves checkpoints and resumes execution.'):
    return response({'verdicts':[{'claim_id':cid,'status':'supported','reason':'Direct evidence.',
                                  'evidence':[{'source_id':'S1','quote':quote}]}]})


def test_invalid_batch_recovers_in_smaller_calls():
    llm=MagicMock(); llm.generate.side_effect=[response('not JSON'), supported('C1'), supported('C2')]
    result, metrics=verify_batches(llm,*fixture())
    assert [v.status for v in result.verdicts]==['supported','supported']
    assert len(metrics)==llm.generate.call_count==3
    assert len(json.loads(llm.generate.call_args_list[1].kwargs['prompt'])['claims'])==1


def test_failed_repair_preserves_good_claim_and_rejects_bad_one():
    llm=MagicMock(); llm.generate.side_effect=[response({'verdicts':'bad'}), supported('C1'), response('invalid again')]
    result, metrics=verify_batches(llm,*fixture())
    assert [v.status for v in result.verdicts]==['supported','unverified']
    assert result.verdicts[1].evidence==[]
    assert 'bounded recovery' in result.verdicts[1].reason
    assert len(metrics)==3


def test_recovery_does_not_accept_fabricated_quotes():
    llm=MagicMock(); llm.generate.side_effect=[response('invalid'), supported('C1','Invented source quotation.'), supported('C2')]
    result,_=verify_batches(llm,*fixture())
    assert [v.status for v in result.verdicts]==['unverified','supported']


def test_provider_failure_is_not_swallowed():
    llm=MagicMock(); llm.generate.side_effect=TimeoutError('provider timeout')
    with pytest.raises(TimeoutError): verify_batches(llm,*fixture())
    assert llm.generate.call_count==1
