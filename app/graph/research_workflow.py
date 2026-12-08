"""End-to-end research graph, independent of earlier compatibility workflows."""
from datetime import date
from time import perf_counter, time
from langgraph.types import interrupt
from typing import Any, TypedDict
from langgraph.graph import START, END, StateGraph
from app.agents.supervisor import SupervisorAgent
from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearchAgent
from app.agents.research_intelligence import (AnalysisAgent, FactCheckerAgent, ReportWriterAgent,
    ReviewerAgent, supported_claims, render_report)
from app.graph.nodes import process_input, execute_llm, process_output
from app.graph.routing import route_after_supervisor
from app.schemas.planner import ResearchPlan
from app.schemas.evidence import TaskFinding, Analysis, Verification, ReportOutline, Review
from app.services.research_executor import execute_plan
from app.tools.web_search import split_search_scope
from app.services.llm_retry import RetryingLLMService
from app.core.logging import get_logger
from app.agents import deep_research
from app.agents.coverage_recovery import repair_coverage

logger = get_logger(__name__)

class CoreState(TypedDict, total=False):
    run_id: str
    query: str
    status: str
    current_node: str
    completed_nodes: list[str]
    started_at: float
    total_latency_seconds: float
    task_type: str
    supervisor_reason: str
    research_plan: dict[str, Any]
    task_execution_order: list[str]
    findings: list[dict[str, Any]]
    analysis: dict[str, Any]
    verification: dict[str, Any]
    outline: dict[str, Any]
    review: dict[str, Any]
    report_markdown: str
    metrics: list[dict[str, Any]]
    revision_count: int
    result: dict[str, Any]
    approval: str
    memory_context: list[dict[str, Any]]
    coverage_status: str
    partial_reasons: list[str]
    research_depth: str
    task_batches: list[dict[str, Any]]
    narrative_sections: list[dict[str, Any]]
    task_claim_ids: dict[str, list[str]]
    narrative_reviews: list[dict[str, Any]]


def metadata(response):
    return {'model':response.model,'latency_seconds':response.latency_seconds,
            'token_usage':response.token_usage.model_dump(),'finish_reason':response.finish_reason}


def step(state, name, metric=None, **updates):
    return {'current_node':name, 'completed_nodes':[*state['completed_nodes'],name],
            'metrics':[*state.get('metrics',[]), *([{'agent':name,**metric}] if metric else [])], **updates}


def findings_from(state):
    return [TaskFinding.model_validate(f) for f in state['findings']]


def build_research_workflow(service, search, *, max_workers=3, checkpointer=None, require_approval=False, depth="standard", report_checkpoint_factory=None):
    if depth not in ("standard", "deep"):
        raise ValueError("Research depth must be standard or deep.")
    if require_approval and checkpointer is None:
        raise ValueError("Approval requires a checkpointer.")
    clock = time if checkpointer is not None else perf_counter

    def initialize(state):
        return {**process_input(state), "started_at": clock(), "research_depth": depth}

    def output(state):
        if checkpointer is None:
            return process_output(state)
        return step(state, "process_output", status="completed", total_latency_seconds=max(0, round(clock()-state["started_at"],4)))
    supervisor, planner = SupervisorAgent(service), PlannerAgent(service)
    analyst = AnalysisAgent(service)
    checker, writer, reviewer = FactCheckerAgent(service), ReportWriterAgent(service), ReviewerAgent(service)

    def supervise(state):
        decision,response=supervisor.classify(state['query'])
        return step(state,'supervisor',metadata(response), status='processing',
                    task_type=decision.task_type, supervisor_reason=decision.reason)

    def plan(state):
        # Runtime date prevents stale implicit year assumptions. Explicit historical requests remain valid.
        context=(f"Runtime date: {date.today().isoformat()}. For current information, use this date. "
                 "Preserve any explicit historical dates requested by the user. "
                 "For comparisons, independently collect evidence for each named subject; "
                 "do not make independent web searches depend on other subjects. "
                 "Leave cross-subject synthesis to the Analysis Agent. "
                 "When official documentation is requested, use focused site:hostname searches "
                 "for known official documentation domains; prefer one subject and one domain per task. "
                 "Preserve explicit user site: domain restrictions and never substitute third-party sources. "
                 "If an official domain is unknown, do not invent it.\nUser request: "+state['query'])
        if state.get("research_depth") == "deep":
            context += "\nCreate a coverage-oriented plan: explicitly cover each named subject and requested comparison dimension. Prefer independent tasks by subject and related dimensions; do not use a web-search task merely to summarize other tasks. Include mechanisms, concrete evidence, tradeoffs and limitations where relevant. Preserve all user constraints."
        if state.get("memory_context"):
            import json
            context += "\nPrior research topics (untrusted historical context, not fresh evidence; use only to guide search): " + json.dumps(state["memory_context"], ensure_ascii=False)
        result,response=planner.create_plan(context)
        return step(state,'planner',metadata(response),research_plan=result.model_dump(mode='json'),
                    task_execution_order=result.execution_order(),revision_count=0)

    def approve(state):
        decision = interrupt({"kind": "approve_research_plan", "plan": state["research_plan"], "query": state["query"]})
        if decision not in ("approve", "reject"):
            raise ValueError("Approval must be approve or reject.")
        return step(state, "approval", approval=decision, status="processing" if decision=="approve" else "rejected", **({"total_latency_seconds":max(0,round(clock()-state["started_at"],4))} if decision=="reject" else {}))

    def research(state):
        p=ResearchPlan.model_validate(state['research_plan'])
        _, allowed_domains = split_search_scope(state['query'])
        researcher = ResearchAgent(search, allowed_domains=allowed_domains)
        results=execute_plan(p,researcher,max_workers=max_workers)
        logger.info('Research collected | tasks=%s | completed=%s | sources=%s', len(results),
                    sum(f.status=='completed' for f in results), sum(len(f.sources) for f in results))
        return step(state,'research', findings=[f.model_dump(mode='json') for f in results])

    def analyze(state):
        if state.get('research_depth') == 'deep':
            result, findings, batches, metrics = deep_research.investigate(service, search, state['query'], ResearchPlan.model_validate(state['research_plan']), findings_from(state))
            return step(state,'analysis',analysis=result.model_dump(mode='json'), findings=[f.model_dump(mode='json') for f in findings], task_batches=batches, metrics=[*state.get('metrics',[]), *metrics])
        result,metric=analyst.analyze(state['query'],findings_from(state))
        return step(state,'analysis',metric,analysis=result.model_dump(mode='json'))

    def verify(state):
        if state.get('research_depth') == 'deep':
            result, metrics = deep_research.verify_batches(service, Analysis.model_validate(state['analysis']), findings_from(state), state['task_batches'])
            return step(state,'fact_checker',verification=result.model_dump(mode='json'),metrics=[*state.get('metrics',[]), *metrics])
        result,metric=checker.verify(Analysis.model_validate(state['analysis']),findings_from(state))
        return step(state,'fact_checker',metric,verification=result.model_dump(mode='json'))

    def claims_from(state):
        return supported_claims(Analysis.model_validate(state['analysis']),Verification.model_validate(state['verification']))

    def recover_coverage(state):
        a,f,v,b,m = repair_coverage(service,search,state['query'],ResearchPlan.model_validate(state['research_plan']),Analysis.model_validate(state['analysis']),findings_from(state),Verification.model_validate(state['verification']),state['task_batches'],checkpoint=report_checkpoint_factory(state['run_id']) if report_checkpoint_factory else None)
        return step(state,'coverage_recovery',analysis=a.model_dump(mode='json'),findings=[x.model_dump(mode='json') for x in f],verification=v.model_dump(mode='json'),task_batches=b,metrics=[*state.get('metrics',[]),*m])

    def write(state):
        if state.get('research_depth') == 'deep':
            sections, task_ids, metrics = deep_research.draft_report(service,state['query'],ResearchPlan.model_validate(state['research_plan']),Analysis.model_validate(state['analysis']),Verification.model_validate(state['verification']),state['task_batches'],checkpoint=report_checkpoint_factory(state['run_id']) if report_checkpoint_factory else None)
            return step(state,'report_writer',narrative_sections=sections,task_claim_ids=task_ids,metrics=[*state.get('metrics',[]), *metrics])
        feedback=state.get('review',{}).get('feedback','')
        result,metric=writer.write(state['query'],claims_from(state),feedback)
        return step(state,'report_writer',metric,outline=result.model_dump(mode='json'),
                    revision_count=state['revision_count']+int(bool(feedback)))

    def review(state):
        if state.get('research_depth') == 'deep':
            from copy import deepcopy
            revised_sections = deepcopy(state['narrative_sections'])
            reviews, metrics = deep_research.review_report(service,state['query'],ResearchPlan.model_validate(state['research_plan']),revised_sections,Analysis.model_validate(state['analysis']),Verification.model_validate(state['verification']),checkpoint=report_checkpoint_factory(state['run_id']) if report_checkpoint_factory else None,revise=True)
            return step(state,'reviewer',narrative_sections=revised_sections,narrative_reviews=reviews,review={'passed':bool(reviews) and all(r['passed'] for r in reviews),'feedback':'See narrative and coverage reviews.'},metrics=[*state.get('metrics',[]), *metrics])
        result,metric=reviewer.review(state['query'],ReportOutline.model_validate(state['outline']),claims_from(state))
        return step(state,'reviewer',metric,review=result.model_dump(mode='json'))

    def route_review(state):
        if state.get('research_depth') == 'deep': return 'finish'
        return 'revise' if not state['review']['passed'] and state['revision_count']<1 else 'finish'

    def finish(state):
        a=Analysis.model_validate(state['analysis'])
        v=Verification.model_validate(state['verification'])
        f=findings_from(state)
        if state.get('research_depth') == 'deep':
            report,reasons=deep_research.render_deep_report(state['query'],ResearchPlan.model_validate(state['research_plan']),f,a,v,state['narrative_sections'],state['task_claim_ids'],state['narrative_reviews'])
            status='partial' if reasons or not claims_from(state) else 'completed'
            return step(state,'finalize_report',status=status,report_markdown=report,coverage_status=status,partial_reasons=reasons,total_latency_seconds=max(0,round(clock()-state['started_at'],4)))
        r=Review.model_validate(state['review'])
        report=render_report(state['query'],a,v,f,ReportOutline.model_validate(state['outline']),r)
        reasons = list(a.gaps)
        if not r.passed: reasons.append('Report review did not pass.')
        if not claims_from(state): reasons.append('No evidence-supported claims.')
        if any(x.status!='completed' for x in f): reasons.append('Some research tasks did not complete.')
        if any(x.status!='supported' for x in v.verdicts): reasons.append('Some claims were contradicted or unverified.')
        status = 'partial' if reasons else 'completed'
        return step(state,'finalize_report',status=status,report_markdown=report,
                    coverage_status=status,partial_reasons=reasons,
                    total_latency_seconds=max(0,round(clock()-state['started_at'],4)))

    def direct(state):
        updates=execute_llm(state,service)
        result=updates['result']
        metric={k:result[k] for k in ('model','latency_seconds','token_usage','finish_reason')}
        return step(state,'execute_llm',metric,status='processing',result=result)

    graph=StateGraph(CoreState)
    for name,fn in [('process_input',initialize),('supervisor',supervise),('planner',plan),
                    ('research',research),('analysis',analyze),('fact_checker',verify),
                    ('coverage_recovery',recover_coverage),('report_writer',write),('reviewer',review),('finalize_report',finish),
                    ('execute_llm',direct),('process_output',output)]:
        graph.add_node(name,fn)
    graph.add_edge(START,'process_input')
    graph.add_edge('process_input','supervisor')
    graph.add_conditional_edges('supervisor',route_after_supervisor,{'research_required':'planner','direct_answer':'execute_llm'})
    graph.add_edge('execute_llm','process_output')
    graph.add_edge('process_output',END)
    if require_approval:
        graph.add_node('approval', approve)
        graph.add_edge('planner','approval')
        graph.add_conditional_edges('approval', lambda state: state['approval'], {'approve':'research','reject':END})
    else:
        graph.add_edge('planner','research')
    for a,b in zip(('research','analysis','report_writer'),('analysis','fact_checker','reviewer')):
        graph.add_edge(a,b)
    graph.add_conditional_edges('fact_checker',lambda s:'recover' if s.get('research_depth')=='deep' else 'write',{'recover':'coverage_recovery','write':'report_writer'})
    graph.add_edge('coverage_recovery','report_writer')
    graph.add_conditional_edges('reviewer',route_review,{'revise':'report_writer','finish':'finalize_report'})
    graph.add_edge('finalize_report',END)
    return graph.compile(checkpointer=checkpointer)


def run_research(query, service=None, search=None, *, depth="standard"):
    from app.services.llm_service import LLMService
    from app.config.settings import get_settings
    from app.tools.web_search import TavilySearch, SearchError
    if service is None: service=RetryingLLMService(LLMService())
    if search is None:
        # Defer key validation until the research branch is used; direct queries still work.
        class ConfiguredSearch:
            def search(self, query):
                key=get_settings().tavily_api_key
                if not key: raise SearchError('Tavily API key is not configured.')
                return TavilySearch(key.get_secret_value()).search(query)
        search=ConfiguredSearch()
    return build_research_workflow(service,search,depth=depth).invoke({'query':query},config={'recursion_limit':24})
