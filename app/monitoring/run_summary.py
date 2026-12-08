"""Pure reporting helpers. Missing prices or token counts remain unknown."""
from decimal import Decimal


def summarize(state, prices=None):
    prices = prices or {}
    metrics = state.get('metrics', [])
    keys = ('input_tokens','output_tokens','total_tokens')
    totals = {k:sum(m.get('token_usage',{}).get(k) or 0 for m in metrics) for k in keys}
    missing = {k:sum(m.get('token_usage',{}).get(k) is None for m in metrics) for k in keys}
    costs=[]
    for m in metrics:
        u=m.get('token_usage',{})
        p=prices.get(m.get('model'))
        if p is None or u.get('input_tokens') is None or u.get('output_tokens') is None:
            costs.append(None)
        else:
            costs.append((Decimal(str(p['input']))*u['input_tokens']+Decimal(str(p['output']))*u['output_tokens'])/Decimal(1000000))
    return {'successful_llm_calls':len(metrics),'reported_token_totals':totals,'missing_token_calls':missing,
            'llm_latency_seconds':round(sum(m.get('latency_seconds',0) for m in metrics),4),
            'estimated_llm_cost_usd':str(sum(costs,Decimal(0))) if costs and all(c is not None for c in costs) else None,
            'cost_note':'Estimates cover successful calls with available token metadata only; excludes retries with unreported usage and external search fees.',
            'research_tasks':len(state.get('findings',[])), 'source_count':sum(len(f.get('sources',[])) for f in state.get('findings',[])),
            'verdict_counts':{v:sum(x.get('status')==v for x in state.get('verification',{}).get('verdicts',[])) for v in ('supported','contradicted','unverified')}}
