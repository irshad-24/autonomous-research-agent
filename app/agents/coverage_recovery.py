"""One bounded post-verification research pass for uncovered tasks.

The verifier selects IDs of exact passages instead of reproducing quotations.
Every replacement still needs a semantic verdict and a valid source reference.
"""
import logging
import re
from urllib.parse import urlsplit
from typing import Literal
from pydantic import Field
from app.schemas.evidence import StrictModel, Analysis, Verification, Verdict, EvidenceQuote
from app.agents.research_intelligence import InvalidAgentOutput, validate_verdicts, supported_claims
from app.agents.deep_research import TaskAnalysis, payload, report_call
from app.services.provider_output import recoverable_output_error
from app.tools.web_search import apply_user_scope, split_search_scope, scoped_query, matches_domain, SearchError

logger = logging.getLogger(__name__)

class PassageVerdict(StrictModel):
    claim_id: str
    status: Literal['supported', 'contradicted', 'unverified']
    passage_ids: list[str] = Field(max_length=3)
    reason: str = Field(min_length=1,max_length=500)

class PassageVerification(StrictModel):
    verdicts: list[PassageVerdict] = Field(max_length=4)


def passages(sources):
    """Bounded verbatim chunks, no model-generated quotation strings."""
    records = {}
    for source in sources:
        # Adjacent windows overlap so a sentence crossing a boundary is visible.
        text = source.content[:1800]
        for start in range(0,len(text),350):
            quote = text[start:start+480].strip()
            if len(quote) < 10: continue
            pid = f'P{len(records)+1}'
            records[pid] = {'passage_id':pid,'source_id':source.source_id,
                            'url':source.url,'text':quote}
    return records


def verify_passages(service, claims, sources, *, checkpoint=None, stage='passage'):
    if not claims: return [], []
    cited={sid for c in claims for sid in c.source_ids}
    # Bound context to three source excerpts per call, with round-robin claim coverage.
    lookup={s.source_id:s for s in sources if s.source_id in cited}
    ordered=list(dict.fromkeys(sid for j in range(max(len(c.source_ids) for c in claims)) for c in claims for sid in c.source_ids[j:j+1] if sid in lookup))
    sources={i:lookup[i] for i in ordered[:3]}
    records=passages(sources.values())
    if not records:
        return [], []
    metrics=[]
    try:
        result, metric = report_call(service,PassageVerification,
            'Judge each claim independently against the exact supplied passages. Select passage IDs, not quotations. '
            'Supported requires direct support for every material assertion including scope, version and date. '
            'For comparisons, prefer primary evidence from each subject; a vendor migration guide is not neutral '
            'evidence about its competitor. Do not infer a feature is absent because it is not mentioned. '
            'Use unverified for insufficient evidence, contradicted only for explicit counterevidence. '
            'Return exactly one verdict for each claim; at most three passage IDs from its listed source IDs. '
            'An unverified verdict has no passage IDs.',
            {'claims':[c.model_dump() for c in claims],'passages':list(records.values())},
            checkpoint=checkpoint,stage=stage)
        metrics.append({'agent':'fact_checker',**metric})
    except InvalidAgentOutput as exc:
        if exc.metrics is not None: metrics.append({'agent':'fact_checker',**exc.metrics})
        return [],metrics
    except Exception as exc:
        if not recoverable_output_error(exc): raise
        return [],metrics
    converted=[]
    for v in result.verdicts:
        evidence=[]
        if v.status!='unverified' and v.passage_ids and len(set(v.passage_ids))==len(v.passage_ids) and all(i in records for i in v.passage_ids):
            evidence=[EvidenceQuote(source_id=records[i]['source_id'],quote=records[i]['text']) for i in v.passage_ids]
        converted.append(Verdict(claim_id=v.claim_id,status=v.status,reason=v.reason,evidence=evidence))
    verified=validate_verdicts(Analysis(claims=claims),Verification(verdicts=converted),sources)
    return verified.verdicts,metrics


def migration_guide(source):
    path=urlsplit(source.url).path.lower()
    return bool(re.search(r'/(?:migration|migrating-from[^/]*|migration-guide)(?:/|$)',path))


def repair_coverage(service,search,query,plan,analysis,findings,verification,batches,*,checkpoint=None,max_tasks=3):
    """Prioritize zero-supported tasks; preserve every original claim; update verdicts only on new evidence assessment.

    Up to one re-verification call and one new search/analysis/verification per
    uncovered task. Max three tasks per run, max 48 total claims as before.
    """
    claims=list(analysis.claims)
    by_id={c.claim_id:c for c in claims}
    verdicts={v.claim_id:v for v in verification.verdicts}
    batch_list=[dict(b) for b in batches]
    by_task={f.task_id:f for f in findings}
    metrics=[]
    _,allowed=split_search_scope(query)
    # For explicitly independent comparisons on multiple named domains, require
    # a technical source beyond a vendor migration guide. This is an evidence
    # suitability rule, not a declaration that the guide is factually wrong.
    independent = len(allowed)>1 and bool(re.search(r'\bindependent(?:ly)?\b',query,re.I)) and bool(re.search(r'\b(compare|comparison|versus)\b',query,re.I))
    all_sources={s.source_id:s for f in findings for s in f.sources}
    if independent:
        for cid,v in list(verdicts.items()):
            if v.status=='supported' and v.evidence and all(e.source_id in all_sources and migration_guide(all_sources[e.source_id]) for e in v.evidence):
                verdicts[cid]=Verdict(claim_id=cid,status='unverified',evidence=[],reason='Only vendor migration-guide evidence was available; independent feature documentation is required for this comparison.')
    tried=0
    for task in plan.tasks:
        ids=list(dict.fromkeys(i for b in batches if b['task_id']==task.task_id for i in b['claim_ids'] if i in by_id))
        if any(i in verdicts and verdicts[i].status=='supported' for i in ids): continue
        if tried>=max_tasks: break
        tried+=1
        finding=by_task.get(task.task_id)
        saved=list(finding.sources) if finding else []
        # Prefer claims already assessed as unverified, not contradicted ones.
        pending=[by_id[i] for i in ids if i in verdicts and verdicts[i].status=='unverified'][:2]
        if pending:
            recovered, m=verify_passages(service,pending,[s for s in saved if not independent or not migration_guide(s)],checkpoint=checkpoint,stage='coverage:existing:'+task.task_id)
            metrics.extend(m)
            for v in recovered:
                if v.status!='unverified': verdicts[v.claim_id]=v
        if any(i in verdicts and verdicts[i].status=='supported' for i in ids): continue
        slots=48-len(claims)
        if slots<=0: continue
        original,domains=split_search_scope(apply_user_scope(task.search_query,allowed))
        # Preserve original constraints; avoid model-generated domain changes.
        targeted=scoped_query(original[:340]+' '+task.title[:90]+' technical reference examples limitations',domains)
        logger.info('Coverage recovery search | task=%s',task.task_id)
        try:
            known={s.source_id for s in saved}
            distinct=[]
            for source in search.search(targeted):
                if source.source_id not in known and matches_domain(source.url,domains) and (not independent or not migration_guide(source)):
                    distinct.append(source);known.add(source.source_id)
                if len(distinct)==3: break
        except SearchError:
            continue
        if not distinct: continue
        if finding:
            by_task[task.task_id]=finding.model_copy(update={'sources':saved+distinct,'status':'completed','error':None})
        else:
            from app.schemas.evidence import TaskFinding
            by_task[task.task_id]=TaskFinding(task_id=task.task_id,search_query=targeted,status='completed',sources=distinct)
        try:
            extracted,metric=report_call(service,TaskAnalysis,
                'Investigate only this research task using the listed new evidence. Extract up to two atomic '
                'directly supported findings. Prefer subject-specific primary technical documentation, not '
                'marketing comparisons. Retain version and configuration qualifiers; do not infer absent features. '
                'Only list gaps relevant to this task. Use exact source IDs.',
                {'task':task.model_dump(),'overall_context':query,'sources':payload(distinct)},
                checkpoint=checkpoint,stage='coverage:analysis:'+task.task_id)
            metrics.append({'agent':'analysis',**metric})
        except InvalidAgentOutput as exc:
            if exc.metrics is not None: metrics.append({'agent':'analysis',**exc.metrics})
            continue
        except Exception as exc:
            if not recoverable_output_error(exc): raise
            continue
        new=[]; valid={s.source_id for s in distinct}
        for c in extracted.claims:
            if not set(c.source_ids)<=valid or any(c.text.casefold()==x.text.casefold() for x in claims+new): continue
            cid=next(f'C{i}' for i in range(1,1000) if f'C{i}' not in by_id and all(x.claim_id!=f'C{i}' for x in new))
            new.append(c.model_copy(update={'claim_id':cid}))
            if len(new)>=min(2,slots): break
        if not new: continue
        recovered,m=verify_passages(service,new,distinct,checkpoint=checkpoint,stage='coverage:new:'+task.task_id)
        metrics.extend(m)
        returned={v.claim_id:v for v in recovered}
        for c in new:
            claims.append(c);by_id[c.claim_id]=c
            verdicts[c.claim_id]=returned.get(c.claim_id) or Verdict(claim_id=c.claim_id,status='unverified',reason='Recovery evidence could not be verified.',evidence=[])
        batch_list.append({'task_id':task.task_id,'claim_ids':[c.claim_id for c in new],'source_ids':[s.source_id for s in distinct]})
    # Old gap statements are kept for audit; do not erase gaps solely because a
    # single additional finding passed. Final coverage review assesses actual text.
    return Analysis(claims=claims,gaps=analysis.gaps),list(by_task.values()),Verification(verdicts=list(verdicts.values())),batch_list,metrics
