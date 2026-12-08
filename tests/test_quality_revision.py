import json
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from app.agents.coverage_recovery import verify_passages, repair_coverage, passages
from app.agents.deep_research import review_report
from app.schemas.evidence import Analysis, Verification, Source, TaskFinding

class Task(NS):
    def model_dump(self): return vars(self)


def response(value):
    return NS(content=json.dumps(value),model='mock',latency_seconds=.1,finish_reason='stop',token_usage=NS(model_dump=lambda:{'total_tokens':50}))


def source(i,url,text):
    return Source(source_id=i,url=url,title=i,content=text,retrieved_at='2026-12-09')


def setup():
    task=Task(task_id='T1',title='State management',description='State management for A',search_query='A state site:docs.a.test')
    plan=NS(tasks=[task]); s=source('S1','https://docs.a.test/state','A saves state checkpoints.')
    f=[TaskFinding(task_id='T1',search_query=task.search_query,status='completed',sources=[s])]
    a=Analysis(claims=[{'claim_id':'C1','text':'A saves state checkpoints.','source_ids':['S1']}])
    v=Verification(verdicts=[{'claim_id':'C1','status':'unverified','evidence':[],'reason':'Quote invalid.'}])
    b=[{'task_id':'T1','claim_ids':['C1'],'source_ids':['S1']}]
    return plan,f,a,v,b


def pv(cid='C1',ids=['P1'],status='supported'):
    return response({'verdicts':[{'claim_id':cid,'status':status,'passage_ids':ids,'reason':'Direct passage.'}]})


def test_passage_ids_resolve_verbatim_evidence():
    p,f,a,v,b=setup(); service=MagicMock();service.generate.return_value=pv()
    result,m=verify_passages(service,a.claims,f[0].sources)
    assert result[0].status=='supported'
    assert result[0].evidence[0].quote==f[0].sources[0].content
    assert len(m)==1


def test_unknown_passage_rejected():
    p,f,a,v,b=setup(); service=MagicMock();service.generate.return_value=pv(ids=['P999'])
    result,_=verify_passages(service,a.claims,f[0].sources)
    assert result[0].status=='unverified'
    assert not result[0].evidence


def test_uncovered_task_can_recover_without_search():
    p,f,a,v,b=setup(); service=MagicMock(); search=MagicMock();service.generate.return_value=pv()
    aa,ff,vv,bb,m=repair_coverage(service,search,'Research A',p,a,f,v,b)
    assert vv.verdicts[0].status=='supported'
    assert v.verdicts[0].status=='unverified'
    search.search.assert_not_called()


def test_uncovered_task_searches_new_primary_evidence_and_keeps_scope():
    p,f,a,v,b=setup(); service=MagicMock(); search=MagicMock()
    search.search.return_value=[source('S2','https://docs.a.test/restore','A restores persisted state.'),source('BAD','https://other.test/restore','Wrong site.')]
    service.generate.side_effect=[pv(ids=[],status='unverified'),response({'claims':[{'claim_id':'C1','text':'A restores persisted state.','source_ids':['S2']}],'gaps':[]}),pv('C2')]
    aa,ff,vv,bb,m=repair_coverage(service,search,'Research A site:docs.a.test',p,a,f,v,b)
    assert len(aa.claims)==2 and vv.verdicts[1].status=='supported'
    assert [s.source_id for s in ff[0].sources]==['S1','S2']
    assert 'site:docs.a.test' in search.search.call_args.args[0]
    assert len(m)==3 and len(bb)==2


def test_independent_comparison_requires_non_migration_evidence():
    p,f,a,v,b=setup(); f[0].sources[0].url='https://docs.a.test/en/guides/migration/from-b'
    v=Verification(verdicts=[{'claim_id':'C1','status':'supported','reason':'Direct evidence','evidence':[{'source_id':'S1','quote':'A saves state checkpoints.'}]}])
    llm=MagicMock();search=MagicMock();search.search.return_value=[]
    _,_,checked,_,_=repair_coverage(llm,search,'Compare A and B independently site:docs.a.test site:docs.b.test',p,a,f,v,b)
    assert checked.verdicts[0].status=='unverified'
    assert 'migration-guide' in checked.verdicts[0].reason
    llm.generate.assert_not_called()


def test_already_supported_task_does_not_repeat_search_or_llm():
    p,f,a,v,b=setup(); v=Verification(verdicts=[{'claim_id':'C1','status':'supported','reason':'Direct evidence','evidence':[{'source_id':'S1','quote':'A saves state checkpoints.'}]}])
    llm=MagicMock();search=MagicMock();repair_coverage(llm,search,'Research A',p,a,f,v,b)
    llm.generate.assert_not_called();search.search.assert_not_called()


def narrative(text): return {'paragraphs':[{'text':text,'claim_ids':['C1'],'kind':'finding'}]}
def test_reviewer_feedback_rewrites_and_rechecks_section():
    p,f,a,v,b=setup(); v=Verification(verdicts=[{'claim_id':'C1','status':'supported','reason':'Direct evidence','evidence':[{'source_id':'S1','quote':'A saves state checkpoints.'}]}])
    sections=[{'key':'T1','heading':'State','claim_ids':['C1'],'narrative':narrative('A prevents all failures.'),'synthesis':False}, {'key':'synthesis','heading':'Conclusion','claim_ids':['C1'],'narrative':narrative('A saves state checkpoints.'),'synthesis':True}]
    llm=MagicMock();llm.generate.side_effect=[response({'passed':False,'feedback':'Remove unsupported guarantee.'}), response(narrative('A saves state checkpoints.')),response({'passed':True,'feedback':'Grounded.'}),response({'passed':True,'feedback':'Grounded.'}),response({'passed':True,'feedback':'Covered.'})]
    reviews,m=review_report(llm,'Research A',p,sections,a,v,revise=True)
    assert all(x['passed'] for x in reviews)
    assert sections[0]['narrative']['paragraphs'][0]['text']=='A saves state checkpoints.'
    assert 'Remove unsupported guarantee.' in llm.generate.call_args_list[1].kwargs['prompt']
    assert len(m)==5


def test_failed_revision_cannot_be_published_or_count_as_coverage():
    p,f,a,v,b=setup(); v=Verification(verdicts=[{'claim_id':'C1','status':'supported','reason':'Direct evidence','evidence':[{'source_id':'S1','quote':'A saves state checkpoints.'}]}])
    sections=[{'key':'T1','heading':'State','claim_ids':['C1'],'narrative':narrative('A prevents all failures.'),'synthesis':False}]
    llm=MagicMock();llm.generate.side_effect=[response({'passed':False,'feedback':'Unsupported guarantee.'}),response(narrative('A guarantees no errors.')),response({'passed':False,'feedback':'Still unsupported.'}),response({'passed':True,'feedback':'Covered.'})]
    reviews,_=review_report(llm,'Research A',p,sections,a,v,revise=True)
    assert not reviews[0]['passed'] and not reviews[-1]['passed']
    coverage=json.loads(llm.generate.call_args_list[-1].kwargs['prompt'])
    assert 'prevents all failures' not in json.dumps(coverage)
    assert not coverage['published_sections'][0]['narrative_approved']


def test_passage_from_another_claims_source_cannot_support_claim():
    a=Analysis(claims=[{'claim_id':'C1','text':'A saves checkpoints.','source_ids':['S1']}, {'claim_id':'C2','text':'B uses flows.','source_ids':['S2']}])
    src=[source('S1','https://docs.a.test/state','A saves execution checkpoints.'),source('S2','https://docs.b.test/flow','B uses explicit workflow flows.')]
    llm=MagicMock();llm.generate.return_value=response({'verdicts':[{'claim_id':'C1','status':'supported','reason':'Direct passage.','passage_ids':['P2']},{'claim_id':'C2','status':'supported','reason':'Direct passage.','passage_ids':['P2']}]})
    results,_=verify_passages(llm,a.claims,src)
    assert [v.status for v in results]==['unverified','supported']
