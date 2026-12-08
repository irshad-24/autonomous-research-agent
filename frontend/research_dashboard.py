"""Local research dashboard: background jobs, live checkpoints, approvals, audit evidence."""
import os
import httpx
import streamlit as st

BASE = os.getenv('RESEARCH_API_URL', 'http://127.0.0.1:18000').rstrip('/')
TERMINAL = {'completed', 'partial', 'rejected', 'failed'}
BUSY = {'queued', 'started', 'scheduled', 'deferred'}


def request(method, path, **kwargs):
    with httpx.Client(timeout=15, trust_env=False) as client:
        response = client.request(method, BASE + path, **kwargs)
        response.raise_for_status()
        return response.json()


@st.cache_data(ttl=300, show_spinner=False)
def pdf_bytes(execution_id):
    with httpx.Client(timeout=30, trust_env=False) as client:
        response = client.get(BASE + '/runs/' + execution_id + '/pdf')
        response.raise_for_status()
        return response.content


def queue_action(path, payload=None):
    job = request('POST', path, json=payload) if payload is not None else request('POST', path)
    st.session_state['job_id'] = job['job_id']
    st.session_state['active_id'] = job['execution_id']
    return job


st.set_page_config(page_title='Autonomous Research Studio', page_icon='🔎', layout='wide')
st.title('Autonomous Research Studio')
st.caption('Research planning · evidence-backed analysis · human approval · persistent audit trail')
with st.sidebar:
    st.header('New investigation')
    with st.form('research_request'):
        query = st.text_area('Research question', height=140, max_chars=10000,
                             placeholder='Compare the evidence on ...')
        approval = st.checkbox('Approve research plan before searching', value=True)
        submitted = st.form_submit_button('Start research', type='primary', use_container_width=True)
    if submitted:
        if not query.strip():
            st.warning('Enter a research question.')
        else:
            try:
                queue_action('/jobs', {'query': query, 'require_approval': approval})
                st.success('Research job queued.')
            except httpx.HTTPError:
                st.error('Unable to submit. Check API and Redis.')
    st.divider()
    st.caption('Local single-user application. Automated evidence checks do not establish independent truth.')


@st.fragment(run_every='3s')
def live_dashboard():
    try:
        listing = request('GET', '/runs')
        if isinstance(listing, dict): listing = listing.get('value', [])
        runs = {str(row['execution_id']): row for row in listing}
        active = st.session_state.get('active_id')
        if active and active not in runs:
            runs[active] = {'query': 'New investigation (waiting for worker)', 'status': 'queued'}
        job = None
        if st.session_state.get('job_id'):
            try: job = request('GET', '/jobs/' + st.session_state['job_id'])
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 404: raise
                st.session_state.pop('job_id', None)
        if job:
            st.caption(f"Background job: {job['job_status']} · {job['action']}")
            if job.get('error'): st.error(job['error'])
        if not runs:
            st.info('Start a new investigation using the sidebar.')
            return
        keys = list(runs)
        select_index = keys.index(active) if active in keys else 0
        selected = st.selectbox('Research execution', keys, index=select_index,
                                format_func=lambda key: f"{runs[key]['query'][:95]} · {runs[key]['status']}",
                                key=f"selected-{active or 'history'}")
        try:
            view = request('GET', '/runs/' + selected)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (404, 409):
                st.info('Waiting for worker or checkpoint. This panel refreshes automatically.')
                return
            raise
        state = view.get('state', {})
        summary = view.get('summary', {})
        status = view['status']
        st.subheader(view['query'])
        st.write(f"**Status:** {status.replace('_',' ').title()}")
        if view.get('error_type'): st.error(f"Execution error: {view['error_type']}")
        if status == 'partial':
            st.warning('Partial report: some evidence or review requirements remain unresolved.')
        cells = st.columns(4)
        cells[0].metric('LLM calls', summary.get('successful_llm_calls', 0))
        cells[1].metric('Reported tokens', summary.get('reported_token_totals', {}).get('total_tokens', 0))
        cells[2].metric('Sources', summary.get('source_count', 0))
        cost = summary.get('estimated_llm_cost_usd')
        cells[3].metric('Est. LLM cost', f'${float(cost):.5f}' if cost is not None else 'Not available')
        st.caption(summary.get('cost_note', ''))
        nodes = state.get('completed_nodes', [])
        st.markdown('**Completed workflow nodes**')
        st.write(' → '.join(nodes) or 'Waiting for initial checkpoint')
        if status not in TERMINAL:
            st.caption('Current checkpoint: ' + str(state.get('current_node', 'not available')))
        current_job_busy = bool(job and job.get('execution_id') == selected and job.get('job_status') in BUSY)
        if status == 'awaiting_approval':
            st.info('The plan is saved. Review the tasks before authorizing external research.')
            a,b = st.columns(2)
            for col, decision in ((a,'approve'), (b,'reject')):
                if col.button(decision.title(), key=selected+decision, disabled=current_job_busy, use_container_width=True):
                    queue_action('/jobs/runs/' + selected + '/decision', {'decision': decision})
                    st.rerun()
        elif status in ('failed','running','queued') and not current_job_busy:
            with st.expander('Recovery controls'):
                st.caption('Resume only if the original worker is no longer running. Concurrent mutation is rejected by the database lock.')
                if st.button('Resume saved execution', key=selected+'resume'):
                    queue_action('/jobs/runs/' + selected + '/resume')
                    st.rerun()
        tabs = st.tabs(['Report', 'Plan', 'Sources & claims', 'Monitoring', 'History & memory'])
        with tabs[0]:
            report = state.get('report_markdown')
            if report:
                st.markdown(report, unsafe_allow_html=False)
                a,b = st.columns(2)
                a.download_button('Download Markdown', report.encode('utf-8'), file_name='research-'+selected+'.md', mime='text/markdown', key=selected+'md')
                try:
                    b.download_button('Download PDF', pdf_bytes(selected), file_name='research-'+selected+'.pdf', mime='application/pdf', key=selected+'pdf')
                except httpx.HTTPError: b.warning('PDF export unavailable.')
            elif state.get('result'):
                st.markdown(state['result'].get('content',''), unsafe_allow_html=False)
            else: st.info('Report will appear when execution finishes.')
            for reason in state.get('partial_reasons', []): st.write('• '+reason)
        with tabs[1]:
            plan = state.get('research_plan', {})
            if plan:
                st.write(plan.get('goal', ''))
                for task in plan.get('tasks', []):
                    with st.expander(task['task_id']+' · '+task['title'], expanded=True):
                        st.write(task['description'])
                        st.code(task['search_query'], language=None)
                        st.caption('Priority: '+task['priority']+' · Depends on: '+(', '.join(task['depends_on']) or 'None'))
            else: st.info('No research plan yet (direct answers do not require one).')
        with tabs[2]:
            for finding in state.get('findings', []):
                with st.expander(f"{finding['task_id']} · {finding['status']} · {len(finding.get('sources', []))} sources"):
                    if finding.get('error'): st.warning(finding['error'])
                    st.caption(f"Tool latency: {finding.get('latency_seconds', 0):.2f}s")
                    st.write(finding['search_query'])
                    for source in finding.get('sources', []):
                        st.write(source['title'])
                        st.text(source['url'])
                        st.caption(source['source_id'])
                        st.text(source['content'])
            claims = {c['claim_id']:c for c in state.get('analysis',{}).get('claims',[])}
            for verdict in state.get('verification',{}).get('verdicts',[]):
                claim = claims.get(verdict['claim_id'],{})
                with st.expander(f"{verdict['claim_id']} · {verdict['status']}"):
                    st.write(claim.get('text',''))
                    st.write(verdict['reason'])
                    for quote in verdict.get('evidence',[]):
                        st.caption(quote['source_id']); st.text(quote['quote'])
        with tabs[3]:
            st.metric('Successful LLM call latency (sum)', f"{summary.get('llm_latency_seconds',0):.3f}s")
            metrics = [{'agent': m['agent'], 'model':m.get('model'), 'latency_s':m.get('latency_seconds'),
                        'tokens':m.get('token_usage',{}).get('total_tokens')} for m in state.get('metrics',[])]
            if metrics: st.dataframe(metrics, hide_index=True, use_container_width=True)
            st.write('Claim verification counts', summary.get('verdict_counts',{}))
            st.caption('Local checkpoint/task telemetry is shown here. Optional LangSmith tracing records model and search spans separately.')
        with tabs[4]:
            st.write('Historical research topics recalled (not current evidence)')
            st.json(state.get('memory_context', []))
            if status in TERMINAL or status == 'awaiting_approval':
                try: st.dataframe(request('GET', '/runs/' + selected + '/history'), hide_index=True, use_container_width=True)
                except httpx.HTTPError: st.caption('Checkpoint history unavailable.')
            else: st.caption('Full checkpoint history is available when this worker segment stops.')
    except httpx.HTTPError:
        st.error('Backend not reachable or temporarily unavailable. Check Docker service status.')


live_dashboard()
