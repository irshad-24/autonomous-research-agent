"""Generate a separate quality-revision report from an existing terminal run.

The original PostgreSQL run and report are never overwritten. Only the new
revision's successful LLM steps are saved to the existing report-step table.
"""
import argparse
import logging
from pathlib import Path
from uuid import UUID
from app.agents.coverage_recovery import repair_coverage
from app.agents.deep_research import draft_report,review_report,render_deep_report
from app.schemas.evidence import Analysis,Verification,TaskFinding
from app.schemas.planner import ResearchPlan
from app.services.managed_runs import get_run,research_clients,settings
from app.services.report_checkpoints import ReportCheckpointStore


def recover_once(service, search, query, plan, analysis, findings, verification, batches, *, checkpoint):
    """Save the complete recovery stage, not just its individual LLM calls."""
    data = {'query': query, 'plan': plan.model_dump(mode='json'),
            'analysis': analysis.model_dump(mode='json'),
            'findings': [f.model_dump(mode='json') for f in findings],
            'verification': verification.model_dump(mode='json'), 'batches': batches}
    key = checkpoint.key('coverage:result:v1', Analysis, 'Coverage recovery snapshot v1', data)
    saved = checkpoint.load(key)
    if saved is not None:
        logging.getLogger(__name__).info('Reusing completed coverage recovery snapshot')
        return (Analysis.model_validate(saved['analysis']),
                [TaskFinding.model_validate(f) for f in saved['findings']],
                Verification.model_validate(saved['verification']), saved['batches'], saved['metrics'])
    a, f, v, b, m = repair_coverage(service, search, query, plan, analysis, findings,
                                      verification, batches, checkpoint=checkpoint)
    checkpoint.save(key, {'analysis': a.model_dump(mode='json'),
                          'findings': [item.model_dump(mode='json') for item in f],
                          'verification': v.model_dump(mode='json'),
                          'batches': b, 'metrics': m})
    return a, f, v, b, m


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('execution_id',type=UUID)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(name)s %(message)s')
    uid=str(args.execution_id)
    run=get_run(uid)
    if run['status'] not in ('partial','completed'):
        raise SystemExit('Only terminal completed/partial research runs can be revised by this script.')
    state=run['state']
    if state.get('research_depth')!='deep' or not all(k in state for k in ('research_plan','analysis','verification','findings','task_batches')):
        raise SystemExit('The saved run lacks deep research evidence and verification.')
    query=state['query'];plan=ResearchPlan.model_validate(state['research_plan'])
    a=Analysis.model_validate(state['analysis']); v=Verification.model_validate(state['verification'])
    f=[TaskFinding.model_validate(item) for item in state['findings']];b=state['task_batches']
    print(f'Reusing {len(a.claims)} claims and {sum(len(x.sources) for x in f)} source records. Original run will not be modified.',flush=True)
    service,search=research_clients()
    store=ReportCheckpointStore(settings(),'quality-revision:'+uid)
    a,f,v,b,m=recover_once(service,search,query,plan,a,f,v,b,checkpoint=store)
    print('Coverage recovery complete.',flush=True)
    sections,ids,m1=draft_report(service,query,plan,a,v,b,checkpoint=store)
    reviews,m2=review_report(service,query,plan,sections,a,v,checkpoint=store,revise=True)
    report,reasons=render_deep_report(query,plan,f,a,v,sections,ids,reviews)
    path=Path('reports')/f'quality-revision-{uid}.md';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(report,encoding='utf-8')
    print('Status:', 'partial' if reasons else 'completed')
    print('Supported findings by task:', {k:len(x) for k,x in ids.items()})
    print('Narrative approvals:',sum(x['passed'] for x in reviews if x['key']!='coverage'),'/',len(sections))
    approved={x['key'] for x in reviews if x['passed']}
    prose=' '.join(p['text'] for s in sections if s['key'] in approved and s['narrative'] for p in s['narrative']['paragraphs'])
    print('Approved narrative words (excluding limitations and fallback findings):',len(prose.split()))
    print('Report:',path)
    print('Original run remains unchanged. This is a separate revision artifact, not a new dashboard run.')

if __name__=='__main__': main()
