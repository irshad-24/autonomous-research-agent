"""Bounded task-level investigation and evidence-grounded narrative synthesis.

Uses existing search/MCP and retry interfaces. No extra external providers.
"""
import logging
from app.services.provider_output import recoverable_output_error
from typing import Literal
from pydantic import Field
from app.schemas.evidence import StrictModel, Claim, Analysis, Verification, Review, Verdict
from app.agents.research_intelligence import (
    structured, InvalidAgentOutput, validate_verdicts, collect_sources,
    supported_claims, clean_text,
)
from app.tools.web_search import (split_search_scope, apply_user_scope, scoped_query,
                                  matches_domain, SearchError)

class TaskAnalysis(StrictModel):
    claims: list[Claim] = Field(max_length=4)
    gaps: list[str] = Field(default_factory=list, max_length=3)

class Paragraph(StrictModel):
    text: str = Field(min_length=1, max_length=1800)
    claim_ids: list[str] = Field(min_length=1, max_length=12)
    kind: Literal['finding', 'interpretation']

class Narrative(StrictModel):
    paragraphs: list[Paragraph] = Field(min_length=1, max_length=5)


def payload(sources):
    return [{'source_id':s.source_id, 'title':s.title[:160], 'url':s.url,
             'published_date':s.published_date, 'content':s.content[:1800]} for s in sources]


def followup_query(task, finding, gaps, allowed):
    # Preserve the original search terms (including time/geographic constraints)
    # and the effective task domain even when a model-generated gap is misleading.
    original, domains = split_search_scope(apply_user_scope(finding.search_query, allowed))
    import re
    gap = re.sub(r'(?i)\bsite:[^\s]+', '', ' '.join(gaps)).strip()
    if not gap:
        gap = ' '.join(str(getattr(task,'title','')).split()) + ' details examples limitations'
    return scoped_query(original[:300] + ' ' + gap[:160], domains)


def investigate(service, search, query, plan, findings):
    """Extract up to four claims per source batch; at most one follow-up per
    initially successful task. Preserve source IDs and task attribution.
    """
    _, allowed = split_search_scope(query)
    tasks = {t.task_id:t for t in plan.tasks}
    all_claims, all_gaps, batches, output, metrics = [], [], [], [], []
    for finding in findings:
        task = tasks[finding.task_id]
        if finding.status != 'completed' or not finding.sources:
            all_gaps.append(f'{task.task_id}: {task.title}: no usable initial evidence ({finding.status}).')
            output.append(finding)
            continue
        sources = list(finding.sources)
        task_claims, unresolved = [], []
        def analyze_batch(items, previous_gaps=None):
            if not items:
                return [], []
            data = {'overall_question_context':query, 'task':task.model_dump(), 'sources':payload(items), 'previous_findings':[c.text for c in task_claims], 'previous_gaps':previous_gaps or []}
            result, metric = structured(service, TaskAnalysis,
                'Investigate ONLY the task title, description and search scope. The overall user question is context, not a checklist for this task. Report only gaps that belong to this task. For comparisons, use each subject’s own primary documentation for claims about that subject; attribute any vendor comparison explicitly, never infer that a competitor lacks a feature from silence. Extract up to four detailed atomic findings, each preferably under 350 characters directly supported by the provided excerpts. Cover mechanisms, concrete examples, advantages, limitations and caveats where relevant. Preserve exact scope and dates. Do not fill gaps with prior knowledge. Identify important missing evidence separately. Use only the listed source IDs. Avoid repeating facts merely to increase claim count. In a follow-up, use earlier findings only as context; extract new claims from the new excerpts. Return all still unresolved previous gaps plus newly identified gaps; consider a gap resolved only when directly supported by a new claim.', data)
            metrics.append({'agent':'analysis', **metric})
            valid = {s.source_id for s in items}
            seen = set()
            new = []
            for claim in result.claims:
                if claim.claim_id in seen or not set(claim.source_ids) <= valid:
                    raise InvalidAgentOutput('Task analysis contains invalid or duplicate IDs.')
                seen.add(claim.claim_id)
                if any(c.text.casefold() == claim.text.casefold() for c in task_claims + new):
                    continue
                claim = claim.model_copy(update={'claim_id':f'C{len(all_claims)+len(new)+1}'})
                new.append(claim)
            all_claims.extend(new)
            task_claims.extend(new)
            if new:
                batches.append({'task_id':task.task_id, 'claim_ids':[c.claim_id for c in new],
                                'source_ids':[s.source_id for s in items]})
            return new, result.gaps
        _, unresolved = analyze_batch(sources[:3])
        if unresolved or len(task_claims)<3:
            alternate = followup_query(task, finding, unresolved, allowed)
            if alternate != finding.search_query:
                try:
                    _, domains = split_search_scope(alternate)
                    existing = {s.source_id for s in sources}
                    # Also retain only truly distinct evidence excerpts.
                    additional = []
                    for source in search.search(alternate):
                        if source.source_id not in existing and matches_domain(source.url,domains):
                            additional.append(source)
                            existing.add(source.source_id)
                        if len(additional) == 3: break
                    if additional:
                        sources.extend(additional)
                        new_claims, followup_gaps = analyze_batch(additional, unresolved)
                        if new_claims:
                            unresolved = followup_gaps
                        else:
                            unresolved = list(dict.fromkeys([*unresolved, *followup_gaps]))
                except SearchError as exc:
                    unresolved = [*unresolved, 'Follow-up search unavailable: '+str(exc)]
        all_gaps.extend(f'{task.task_id}: {gap}' for gap in unresolved)
        output.append(finding.model_copy(update={'sources':sources}))
    return Analysis(claims=all_claims,gaps=all_gaps[:48]), output, batches, metrics


logger = logging.getLogger(__name__)


def verify_batches(service, analysis, findings, batches):
    """Recover malformed verifier output without approving unsupported claims.

    At most three structured calls per original multi-claim batch: the initial
    request and, on invalid output, two smaller requests. A singleton gets one
    repair attempt. Transport/provider failures still propagate for checkpoint
    recovery. Failed calls with reported usage count toward the run metrics.
    """
    sources = collect_sources(findings)
    claims = {c.claim_id: c for c in analysis.claims}
    verdicts, metrics = [], []

    def attempt(local_claims, available, *, repair=False):
        local = Analysis(claims=local_claims)
        cited = {sid for claim in local_claims for sid in claim.source_ids}
        selected = {i: s for i, s in available.items() if i in cited}
        instruction = (
            'Independently verify each claim against the supplied excerpts. '
            'Supported requires every material part of the claim to be directly supported, '
            'including scope, date and version; otherwise unverified, or contradicted if explicit contrary evidence exists. '
            'Return one verdict for each exact claim ID. Include exact verbatim evidence quotations '
            'of 10 to 500 characters and listed source IDs. Use at most two quotations per verdict. '
            'Keep reason under 500 characters. For unverified claims use an empty evidence list. '
            'For comparative claims use primary evidence for each subject or clearly attribute a source-specific opinion; do not infer missing features from silence. Never invent evidence or IDs.'
        )
        if repair:
            instruction += (' Previous output failed validation. Return a single valid JSON object '
                            'matching the schema exactly, without extra keys or commentary. '
                            'Use unverified with empty evidence if unsure.')
        try:
            result, metric = structured(service, Verification, instruction,
                {'claims': [c.model_dump() for c in local_claims], 'sources': payload(list(selected.values()))})
        except InvalidAgentOutput as exc:
            if exc.metrics is not None:
                metrics.append({'agent': 'fact_checker', **exc.metrics})
            logger.warning('Verification output invalid | claims=%s | repair=%s',
                           len(local_claims), repair)
            return None
        metrics.append({'agent': 'fact_checker', **metric})
        return validate_verdicts(local, result, selected).verdicts

    def unresolved(local_claims):
        return [Verdict(claim_id=c.claim_id, status='unverified', evidence=[],
                        reason='Verifier output remained invalid after bounded recovery; claim was not verified.')
                for c in local_claims]

    for batch in batches:
        local_claims = [claims[i] for i in batch['claim_ids']]
        if not local_claims:
            continue
        available = {i: sources[i] for i in batch['source_ids'] if i in sources}
        result = attempt(local_claims, available)
        if result is not None:
            verdicts.extend(result)
            continue
        middle = len(local_claims) // 2
        parts = ([local_claims[:middle], local_claims[middle:]] if middle else [local_claims])
        for part in parts:
            result = attempt(part, available, repair=True)
            verdicts.extend(result if result is not None else unresolved(part))
    return Verification(verdicts=verdicts), metrics


def valid_narrative(narrative, claims, *, require_all):
    expected={c.claim_id for c in claims}
    actual={i for p in narrative.paragraphs for i in p.claim_ids}
    return bool(actual) and actual<=expected and (not require_all or actual==expected)


def report_call(service, schema, instruction, data, *, checkpoint=None, stage, validate=None):
    key = checkpoint.key(stage, schema, instruction, data) if checkpoint is not None else None
    cached = checkpoint.load(key) if checkpoint is not None else None
    if cached is not None:
        result = schema.model_validate(cached['result'])
        metric = cached['metric']
        if validate is None or validate(result):
            logger.info('Reusing saved report step | stage=%s', stage)
            return result, metric
    result, metric = structured(service, schema, instruction, data)
    if validate is not None and not validate(result):
        raise InvalidAgentOutput('Narrative claim references do not match verified evidence.', metrics=metric)
    if checkpoint is not None:
        checkpoint.save(key, {'result':result.model_dump(mode='json'),'metric':metric})
    return result, metric


def draft_report(service, query, plan, analysis, verification, batches, *, checkpoint=None):
    supported={c.claim_id:c for c in supported_claims(analysis,verification)}
    task_ids={t.task_id:[] for t in plan.tasks}
    for b in batches:
        task_ids[b['task_id']].extend(i for i in b['claim_ids'] if i in supported and i not in task_ids[b['task_id']])
    sections, metrics=[], []
    def attempt(key, heading, ids, synthesis, repair=False):
        claims=[supported[i] for i in ids]
        # Keep the complete verified claim text; omit repeated source IDs because
        # the narrative cites claim IDs and the deterministic renderer resolves sources.
        data={'question':query,'section':heading,'verified_claims':[{'claim_id':c.claim_id,'text':c.text} for c in claims]}
        if synthesis:
            instruction=('Write a substantive executive synthesis and conclusion, preferably two to four explanatory paragraphs where evidence warrants. Compare subjects, explain tradeoffs and practical implications only where justified by the verified claims. Clearly label interpretations. Do not introduce factual claims beyond the supplied evidence or imply unverified coverage. Cite claim IDs for every paragraph. Avoid generic filler; identify missing comparison evidence.')
        else:
            instruction=('Write a detailed research subsection in coherent explanatory paragraphs, not a bullet list. Group related verified findings into coherent explanatory paragraphs. Do not introduce new mechanisms, benefits or comparisons merely to reach a word count. For implications, explicitly identify them as conditional interpretations and cite all premises. Never assert that a feature is absent because the supplied evidence is silent. Distinguish factual findings from interpretations. Use every supplied claim ID at least once and attach relevant claim IDs to each paragraph. Do not invent facts, examples, numbers or citations. Avoid padding when evidence is sparse.')
        if repair:
            instruction += ' Previous draft failed. Return a valid JSON object with one to three concise grounded paragraphs. Keep every paragraph below 1500 characters and cite the exact claim IDs.'
        try:
            narrative, metric=report_call(service,Narrative,instruction,data,checkpoint=checkpoint,stage='draft:'+key,
                validate=lambda n:valid_narrative(n,claims,require_all=not synthesis))
            metrics.append({'agent':'report_writer',**metric})
            return narrative.model_dump()
        except InvalidAgentOutput as exc:
            if exc.metrics is not None: metrics.append({'agent':'report_writer',**exc.metrics})
            logger.warning('Narrative invalid | section=%s | repair=%s',key,repair)
            return None
        except Exception as exc:
            if not recoverable_output_error(exc): raise
            logger.warning('Recoverable provider rejection | stage=report_writer | section=%s | repair=%s',key,repair)
            return None
    def draft(key, heading, ids, synthesis=False):
        if not ids: return
        # Keep synthesis intact for cross-topic comparisons; if a synthesis fails,
        # attempt once more with concise output rather than split unrelated halves.
        content = attempt(key,heading,ids,synthesis)
        if content is not None:
            sections.append({'key':key,'heading':heading,'claim_ids':ids,'narrative':content,'synthesis':synthesis})
            return
        if synthesis or len(ids)==1:
            content=attempt(key,heading,ids,synthesis,True)
            sections.append({'key':key,'heading':heading,'claim_ids':ids,'narrative':content,'synthesis':synthesis})
            return
        middle=len(ids)//2
        for i,part in enumerate((ids[:middle],ids[middle:]),1):
            part_key=f'{key}.{i}'
            part_heading=f'{heading} — Part {i}'
            content=attempt(part_key,part_heading,part,False,True)
            sections.append({'key':part_key,'heading':part_heading,'claim_ids':part,'narrative':content,'synthesis':False})
    for task in plan.tasks:
        draft(task.task_id,task.title,task_ids[task.task_id])
    synthesis_ids=list(dict.fromkeys(i for ids in task_ids.values() for i in ids[:2]))
    if synthesis_ids:
        draft('synthesis','Executive synthesis and practical conclusions',synthesis_ids,True)
    return sections, task_ids, metrics


def review_report(service, query, plan, sections, analysis, verification, *, checkpoint=None, revise=False):
    supported={c.claim_id:c for c in supported_claims(analysis,verification)}
    results, metrics=[], []
    def evaluate(key,instruction,data):
        try:
            result, metric=report_call(service,Review,instruction,data,checkpoint=checkpoint,stage='review:'+key)
            metrics.append({'agent':'reviewer',**metric})
            return {'key':key,**result.model_dump()}
        except InvalidAgentOutput as exc:
            if exc.metrics is not None: metrics.append({'agent':'reviewer',**exc.metrics})
            return {'key':key,'passed':False,'feedback':'Reviewer returned invalid output.'}
        except Exception as exc:
            if not recoverable_output_error(exc): raise
            logger.warning('Recoverable provider rejection | stage=reviewer | section=%s',key)
            return {'key':key,'passed':False,'feedback':'Provider rejected the review request; narrative was not approved.'}
    for section in sections:
        claims=[supported[i] for i in section['claim_ids']]
        raw=section['narrative']
        if raw is None:
            results.append({'key':section['key'],'passed':False,'feedback':'Draft invalid or missing.'})
            continue
        narrative=Narrative.model_validate(raw)
        if not valid_narrative(narrative,claims,require_all=not section['synthesis']):
            results.append({'key':section['key'],'passed':False,'feedback':'Invalid paragraph references.'})
            continue
        instruction = ('Audit every paragraph against its cited verified claim IDs, not other claims in the input. '
            'Fail if any factual assertion, comparison, example or inference is not justified by those claims, '
            'or if interpretation is presented as established fact. A conditional interpretation may connect '
            'supported premises without claiming an unmeasured benefit or undocumented mechanism. '
            'Fail if prose overstates evidence or invents details. Give specific actionable feedback.')
        data = {'question':query,'section':section['heading'],'narrative':raw,
                'verified_claims':[{'claim_id':c.claim_id,'text':c.text} for c in claims]}
        audit = evaluate(section['key'],instruction,data)
        if revise and not audit['passed']:
            # One feedback-driven rewrite, then independent re-review. Never approve
            # a replacement on the basis of the earlier review or on length alone.
            try:
                replacement, metric = report_call(service, Narrative,
                    'Repair the draft using the reviewer feedback. Remove every unsupported assertion; '
                    'write coherent paragraphs using only the supplied verified claims. '
                    'Do not treat missing evidence as proof of absence. Do not introduce new facts. '
                    'Keep the scope and qualifications of the claims. Label conditional interpretations. '
                    'Cite every paragraph with all relevant exact claim IDs. Use all supplied claims for a '
                    'task section. Do not pad. Prefer accurate paraphrase over ambitious speculation.',
                    {**data, 'review_feedback': audit['feedback']}, checkpoint=checkpoint,
                    stage='revise:'+section['key'],
                    validate=lambda n:valid_narrative(n,claims,require_all=not section['synthesis']))
                metrics.append({'agent':'report_writer',**metric})
                replacement_raw = replacement.model_dump()
                revised_audit = evaluate(section['key']+':revision',instruction,{**data,'narrative':replacement_raw})
                audit = {**revised_audit,'key':section['key']}
                if audit['passed']:
                    section['narrative'] = replacement_raw
                    logger.info('Revised narrative approved | section=%s',section['key'])
            except InvalidAgentOutput as exc:
                if exc.metrics is not None: metrics.append({'agent':'report_writer',**exc.metrics})
                audit = {**audit,'feedback':'Narrative revision failed structural validation; '+audit['feedback']}
            except Exception as exc:
                if not recoverable_output_error(exc): raise
                audit = {**audit,'feedback':'Provider rejected narrative revision; '+audit['feedback']}
        results.append(audit)
    if sections:
        passed_keys = {r['key'] for r in results if r['passed']}
        results.append(evaluate('coverage',
            'Check whether the user research question is substantively covered across the approved tasks and verified findings. For comparisons, require balanced coverage of named subjects and requested dimensions. Fail for missing topics, missing limitations or lack of comparison evidence. This is a bounded sample of verified findings per task; do not assume unlisted coverage. Judge the material that will actually be published, not rejected drafts. Treat a missing or rejected synthesis as a gap for a comparison. Evaluate completeness, not factual truth or word count. Give specific missing topics as feedback.',
            {'question':query,'tasks':[{'id':t.task_id,'title':t.title,'description':t.description[:400]} for t in plan.tasks],
             'verified_findings':[{'task':s['heading'],'claims':[supported[i].text for i in s['claim_ids'][:2]]} for s in sections if not s['synthesis']], 'published_sections':[{'task':s['heading'],'narrative_approved':s['key'] in passed_keys,'sample':' '.join(p['text'] for p in s['narrative']['paragraphs'])[:450] if s['key'] in passed_keys and s['narrative'] else 'Evidence findings only; no approved narrative.'} for s in sections if not s['synthesis']], 'synthesis_sample': ' '.join(p['text'] for s in sections if s['synthesis'] and s['narrative'] and s['key'] in passed_keys for p in s['narrative']['paragraphs'])[:900]}))
    if revise and results and results[-1]['key']=='coverage':
        approved = {r['key'] for r in results if r['passed']}
        missing = [t.task_id for t in plan.tasks if not any(
            not x['synthesis'] and (x['key']==t.task_id or x['key'].startswith(t.task_id+'.'))
            and x['key'] in approved for x in sections)]
        if missing or 'synthesis' not in approved:
            extra = 'No approved narrative for tasks: '+(', '.join(missing) or 'none')+'.'
            if 'synthesis' not in approved: extra += ' Executive synthesis not approved.'
            results[-1] = {**results[-1],'passed':False,'feedback':(extra+' '+results[-1]['feedback'])[:1000]}
    return results, metrics


def render_deep_report(query, plan, findings, analysis, verification, sections, task_ids, reviews):
    sources=collect_sources(findings)
    supported={c.claim_id:c for c in supported_claims(analysis,verification)}
    verdicts={v.claim_id:v for v in verification.verdicts}
    passed={r['key'] for r in reviews if r['passed']}
    used={}
    def cite(ids):
        refs=[]
        for cid in ids:
            for e in verdicts[cid].evidence:
                source=sources[e.source_id]
                n=used.setdefault(source.url,(len(used)+1,source))[0]
                if n not in refs: refs.append(n)
        return ' '.join(f'[{n}]' for n in refs)
    lines=['# Research report','', '**Research question:** '+clean_text(query),'',
           '## Research methodology','',
           f'The system planned {len(plan.tasks)} research tasks, searched the web, extracted task-level findings and reviewed claims against retrieved source excerpts. It checked generated narrative paragraphs against verified claims. These automated checks do not independently establish truth.','']
    reasons=list(analysis.gaps)
    for f in findings:
        if f.status!='completed': reasons.append(f'{f.task_id}: {f.status} — {f.error or "No usable evidence."}')
    for task in plan.tasks:
        if len(task_ids.get(task.task_id,[]))<2:
            reasons.append(f'{task.task_id}: limited supported evidence for {task.title}.')
    for section in sorted(sections,key=lambda s:not s['synthesis']):
        ids=section['claim_ids']
        if section['key']=='synthesis' and section['key'] not in passed:
            reasons.append('Executive synthesis did not pass narrative review.')
            continue
        lines.extend(['## '+clean_text(section['heading']),''])
        if section['key'] in passed and section['narrative']:
            for p in Narrative.model_validate(section['narrative']).paragraphs:
                label='**Interpretation:** ' if p.kind=='interpretation' else ''
                lines.extend([label+clean_text(p.text)+' '+cite(p.claim_ids),''])
        else:
            reasons.append(section['heading']+': narrative review failed; only supported findings retained.')
            lines.extend(['**Evidence-supported findings (narrative not approved):**',''])
            for cid in ids: lines.extend([clean_text(supported[cid].text)+' '+cite([cid]),''])
    if not supported: lines.extend(['No claims met the evidence-support checks.',''])
    for r in reviews:
        if not r['passed']: reasons.append(r['key']+': '+r['feedback'])
    if any(v.status!='supported' for v in verification.verdicts): reasons.append('Some extracted claims remain unverified or contradicted.')
    lines.extend(['## Coverage and limitations',''])
    for task in plan.tasks:
        lines.append(f'- {task.task_id} — '+clean_text(task.title)+f': {len(task_ids.get(task.task_id,[]))} supported findings.')
    for reason in dict.fromkeys(reasons): lines.append('- '+clean_text(reason))
    for claim in analysis.claims:
        verdict=verdicts.get(claim.claim_id)
        if verdict and verdict.status!='supported':
            lines.append(f'- **{verdict.status}:** '+clean_text(claim.text)+' — '+clean_text(verdict.reason))
    lines.extend(['','## References',''])
    for n,s in used.values(): lines.append(f'{n}. '+clean_text(s.title)+' — <'+s.url+'>')
    return '\n'.join(lines)+'\n',list(dict.fromkeys(reasons))
