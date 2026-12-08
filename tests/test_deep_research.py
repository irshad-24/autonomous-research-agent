import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.agents.deep_research import (investigate, verify_batches, draft_report, review_report,
    render_deep_report, Narrative, valid_narrative, followup_query)
from app.schemas.evidence import Source, TaskFinding, Claim, Analysis, Verification
from app.tools.web_search import split_search_scope

class Task(SimpleNamespace):
    def model_dump(self): return vars(self)

def task(i, name, domain):
    return Task(task_id=i,title=name,description=f'Investigate {name}', search_query=f'{name} 2026 site:{domain}',priority='high',depends_on=[])

def source(i, domain, content):
    return Source(source_id=i,url=f'https://{domain}/{i}',title=f'Document {i}',content=content,retrieved_at='2026-12-09')

def finding(t, items):
    return TaskFinding(task_id=t.task_id,search_query=t.search_query,status='completed',sources=items)

def response(payload):
    return SimpleNamespace(content=json.dumps(payload), model='mock',latency_seconds=.1,
        token_usage=SimpleNamespace(model_dump=lambda:{'input_tokens':20,'output_tokens':30,'total_tokens':50}),finish_reason='stop')

def raw_claim(i,text,sid): return {'claim_id':i,'text':text,'source_ids':[sid]}

def verdict(i,sid,quote):
    return {'claim_id':i,'status':'supported','reason':'Direct evidence.','evidence':[{'source_id':sid,'quote':quote}]}

def para(text,ids,kind='finding'): return {'text':text,'claim_ids':ids,'kind':kind}

def fixture():
    a=task('T1','Framework A','docs.a.test'); b=task('T2','Framework B','docs.b.test')
    sa=source('SA','docs.a.test','Framework A saves execution checkpoints. Framework A resumes saved execution.')
    sb=source('SB','docs.b.test','Framework B uses explicit flows. Framework B supports typed state.')
    plan=SimpleNamespace(tasks=[a,b])
    query='Compare A and B site:docs.a.test site:docs.b.test'
    return plan,query,[finding(a,[sa]),finding(b,[sb])]


def test_task_analysis_is_separate_and_uses_full_excerpt():
    plan,query,findings=fixture()
    long='Earlier introductory evidence. '*30+'Framework A saves execution checkpoints.'
    findings[0].sources[0].content=long
    service=MagicMock(); search=MagicMock(); search.search.return_value=[]
    service.generate.side_effect=[response({'claims':[raw_claim('C1','A saves checkpoints.','SA')],'gaps':[]}),response({'claims':[raw_claim('C1','B uses explicit flows.','SB')],'gaps':[]})]
    analysis,returned,batches,metrics=investigate(service,search,query,plan,findings)
    assert [c.claim_id for c in analysis.claims]==['C1','C2']
    assert [b['task_id'] for b in batches]==['T1','T2']
    assert len(metrics)==2
    first=json.loads(service.generate.call_args_list[0].kwargs['prompt'])
    second=json.loads(service.generate.call_args_list[1].kwargs['prompt'])
    assert first['sources'][0]['content']==long
    assert [s['source_id'] for s in second['sources']]==['SB']


def test_gap_followup_preserves_scope_and_adds_new_evidence():
    plan,query,findings=fixture(); plan.tasks=plan.tasks[:1]; findings=findings[:1]
    extra=source('SX','docs.a.test','A pauses at an explicit approval checkpoint.')
    outside=source('BAD','unrelated.test','Unrelated content.')
    search=MagicMock(); search.search.return_value=[outside,extra,extra]
    service=MagicMock(); service.generate.side_effect=[
        response({'claims':[raw_claim('C1','A saves checkpoints.','SA')],'gaps':['Approval API site:unrelated.test']}),
        response({'claims':[raw_claim('C1','A pauses for approval.','SX')],'gaps':[]})]
    analysis,updated,batches,metrics=investigate(service,search,query,plan,findings)
    assert len(analysis.claims)==2
    assert [s.source_id for s in updated[0].sources]==['SA','SX']
    assert split_search_scope(search.search.call_args.args[0])[1]==['docs.a.test']
    assert '2026' in search.search.call_args.args[0]
    assert len(batches)==2 and len(metrics)==2


def test_independent_verification_rejects_fabricated_quote():
    plan,query,findings=fixture()
    analysis=Analysis(claims=[Claim(**raw_claim('C1','A saves checkpoints.','SA')),Claim(**raw_claim('C2','B uses explicit flows.','SB'))])
    batches=[{'task_id':'T1','claim_ids':['C1'],'source_ids':['SA']},{'task_id':'T2','claim_ids':['C2'],'source_ids':['SB']}]
    service=MagicMock();service.generate.side_effect=[response({'verdicts':[verdict('C1','SA','Framework A saves execution checkpoints.')]}),response({'verdicts':[verdict('C2','SB','Fabricated quotation with no evidence.')]})]
    checked,metrics=verify_batches(service,analysis,findings,batches)
    assert [v.status for v in checked.verdicts]==['supported','unverified']
    assert len(metrics)==2


def test_narrative_rejects_missing_or_unknown_ids():
    claims=[Claim(**raw_claim('C1','A saves checkpoints.','SA')),Claim(**raw_claim('C2','A resumes execution.','SA'))]
    for ids in (['C1'], ['C1','C2','C99']):
        narrative=Narrative.model_validate({'paragraphs':[para('Test paragraph.',ids)]})
        assert not valid_narrative(narrative,claims,require_all=True)


def test_narrative_and_comparison_are_rendered_as_cited_prose():
    plan,query,findings=fixture()
    claims=[raw_claim('C1','A saves execution checkpoints.','SA'),raw_claim('C2','A resumes saved execution.','SA'),raw_claim('C3','B uses explicit flows.','SB'),raw_claim('C4','B supports typed state.','SB')]
    analysis=Analysis(claims=claims)
    verification=Verification(verdicts=[verdict('C1','SA','Framework A saves execution checkpoints.'),verdict('C2','SA','Framework A resumes saved execution.'),verdict('C3','SB','Framework B uses explicit flows.'),verdict('C4','SB','Framework B supports typed state.')])
    batches=[{'task_id':'T1','claim_ids':['C1','C2'],'source_ids':['SA']},{'task_id':'T2','claim_ids':['C3','C4'],'source_ids':['SB']}]
    service=MagicMock();service.generate.side_effect=[
        response({'paragraphs':[para('A saves execution checkpoints and can resume saved execution. Together, these features provide a way to preserve progress.',['C1','C2'],'interpretation')]}),
        response({'paragraphs':[para('B uses explicit flows and supports typed state.',['C3','C4'])]}),
        response({'paragraphs':[para('A provides checkpoint and resumption features, whereas the evidence for B establishes explicit flows and typed state. This evidence does not establish that either lacks the other features.',['C1','C2','C3','C4'],'interpretation')]}),
        *[response({'passed':True,'feedback':'Grounded and clear.'}) for _ in range(4)]]
    sections,ids,m1=draft_report(service,query,plan,analysis,verification,batches)
    reviews,m2=review_report(service,query,plan,sections,analysis,verification)
    report,reasons=render_deep_report(query,plan,findings,analysis,verification,sections,ids,reviews)
    assert not reasons
    assert '## Executive synthesis and practical conclusions' in report
    assert '## Framework A' in report and '## Framework B' in report
    assert '**Interpretation:** A provides checkpoint' in report
    assert '[1] [2]' in report
    assert 'https://docs.a.test/SA' in report and 'https://docs.b.test/SB' in report
    assert len(m1)==3 and len(m2)==4
    assert not any(line.startswith('- A saves') for line in report.splitlines())


def test_failed_narrative_review_cannot_publish_unsupported_prose():
    plan,query,findings=fixture();plan.tasks=plan.tasks[:1];findings=findings[:1]
    a=Analysis(claims=[raw_claim('C1','A saves execution checkpoints.','SA')]);v=Verification(verdicts=[verdict('C1','SA','Framework A saves execution checkpoints.')])
    sections=[{'key':'T1','heading':'Framework A','claim_ids':['C1'],'synthesis':False,'narrative':{'paragraphs':[para('Invented claims about B.',['C1'])]}}]
    report,reasons=render_deep_report(query,plan,findings,a,v,sections,{'T1':['C1']},[{'key':'T1','passed':False,'feedback':'Unsupported prose.'}])
    assert 'Invented claims about B' not in report
    assert 'A saves execution checkpoints. [1]' in report
    assert reasons and 'narrative not approved' in report


def test_no_evidence_does_not_generate_fake_sections():
    plan,query,findings=fixture();findings=[f.model_copy(update={'status':'no_evidence','sources':[]}) for f in findings]
    service=MagicMock();search=MagicMock()
    a,f,b,m=investigate(service,search,query,plan,findings)
    v,vm=verify_batches(service,a,f,b)
    sections,ids,dm=draft_report(service,query,plan,a,v,b)
    report,reasons=render_deep_report(query,plan,f,a,v,sections,ids,[])
    assert not sections and reasons and 'No claims met' in report
    service.generate.assert_not_called()
