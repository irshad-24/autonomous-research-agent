"""PostgreSQL-backed managed runs for a local, single-user development deployment.

Checkpoint state and run metadata are deliberately separate. A per-run advisory
lock prevents concurrent approval/resume calls. There is no HTTP authentication
in this local prototype; do not expose the API to a public network.
"""
import json
import logging
import os
from contextlib import contextmanager
from uuid import UUID, uuid4

from dotenv import load_dotenv
from app.monitoring.run_summary import summarize

logger=logging.getLogger(__name__)

class RunNotFound(Exception): pass
class RunConflict(Exception): pass


def settings():
    load_dotenv()
    uri=os.environ.get('RESEARCH_DATABASE_URL','')
    if not uri: raise RuntimeError('Set RESEARCH_DATABASE_URL in .env.')
    return uri


def setup_storage():
    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver
    uri=settings()
    with psycopg.connect(uri,autocommit=True) as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS research_runs (
            execution_id uuid PRIMARY KEY, query text NOT NULL,
            require_approval boolean NOT NULL, status text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(), error_type text
        )''')
        from app.services.report_checkpoints import DDL
        conn.execute(DDL)
    with PostgresSaver.from_conn_string(uri) as saver:
        saver.setup()


def memory():
    if os.getenv('RESEARCH_MEMORY_ENABLED','false').lower()!='true': return None
    from app.memory.history_memory import HistoryMemory
    return HistoryMemory()


def research_clients():
    from app.services.llm_service import LLMService
    from app.services.llm_retry import RetryingLLMService
    from app.config.settings import get_settings
    from app.tools.web_search import TavilySearch, SearchError
    class Search:
        def search(self, query):
            key=get_settings().tavily_api_key
            if not key or not key.get_secret_value().strip(): raise SearchError('Tavily API key is not configured.')
            return TavilySearch(key.get_secret_value()).search(query)
    search=Search()
    if os.getenv('RESEARCH_MCP_URL'):
        from app.tools.mcp_search import MCPSearch
        search=MCPSearch(os.environ['RESEARCH_MCP_URL'])
    redis_url=os.getenv('RESEARCH_REDIS_URL','')
    if redis_url:
        from redis import Redis
        from app.services.search_cache import CachedSearch
        search=CachedSearch(search,Redis.from_url(redis_url,socket_timeout=2,socket_connect_timeout=2))
    from app.monitoring.tool_trace import TracedSearch
    return RetryingLLMService(LLMService()),TracedSearch(search)

def graph_for(saver, approval):
    from app.graph.research_workflow import build_research_workflow
    from app.services.report_checkpoints import ReportCheckpointStore
    service,search=research_clients()
    return build_research_workflow(service,search,checkpointer=saver,require_approval=approval,depth=os.getenv("RESEARCH_DEPTH","standard").lower(),report_checkpoint_factory=lambda run_id: ReportCheckpointStore(settings(),run_id))


def config(execution_id):
    return {'configurable':{'thread_id':str(execution_id)},'recursion_limit':24}


def snapshot_payload(snapshot):
    state=dict(snapshot.values or {})
    state.pop('started_at',None)
    pending=[i.value for task in snapshot.tasks for i in getattr(task,'interrupts',())]
    return state,pending


def run_view(row, graph):
    state,pending=snapshot_payload(graph.get_state(config(row['execution_id'])))
    status=row['status']
    if pending: status='awaiting_approval'
    elif state.get('status') in ('completed','partial','rejected') and status!='failed': status=state['status']
    try:
        prices=json.loads(os.getenv('RESEARCH_LLM_PRICES_JSON','{}'))
        if not isinstance(prices,dict): prices={}
    except ValueError: prices={}
    try: metrics=summarize(state,prices)
    except (ValueError,TypeError,KeyError,ArithmeticError): metrics=summarize(state)
    return {'execution_id':str(row['execution_id']),'query':row['query'],'status':status,
            'created_at':row['created_at'].isoformat(),'updated_at':row['updated_at'].isoformat(),
            'error_type':row['error_type'],'pending_approval':pending,'state':state,'summary':metrics}


@contextmanager
def locked_run(execution_id):
    import psycopg
    from psycopg.rows import dict_row
    from langgraph.checkpoint.postgres import PostgresSaver
    uid=UUID(str(execution_id))
    uri=settings()
    with psycopg.connect(uri,autocommit=True,row_factory=dict_row) as conn:
        locked=conn.execute('SELECT pg_try_advisory_lock(hashtextextended(%s,0)) AS locked',(str(uid),)).fetchone()['locked']
        if not locked: raise RunConflict('This run is already being processed.')
        try:
            row=conn.execute('SELECT * FROM research_runs WHERE execution_id=%s',(uid,)).fetchone()
            if not row: raise RunNotFound('Run not found.')
            with PostgresSaver.from_conn_string(uri) as saver:
                yield conn,row,graph_for(saver,row['require_approval'])
        finally:
            conn.execute('SELECT pg_advisory_unlock(hashtextextended(%s,0))',(str(uid),))


def update(conn, uid, status, error=None):
    return conn.execute('UPDATE research_runs SET status=%s,error_type=%s,updated_at=now() WHERE execution_id=%s RETURNING *',(status,error,uid)).fetchone()


def advance(conn,row,graph,value):
    uid=row['execution_id']
    row=update(conn,uid,'running')
    try:
        graph.invoke(value,config(uid),durability='sync')
    except Exception as exc:
        logger.warning('Managed run failed | execution_id=%s | error_type=%s',uid,type(exc).__name__)
        row=update(conn,uid,'failed',type(exc).__name__)
        return run_view(row,graph)
    state,pending=snapshot_payload(graph.get_state(config(uid)))
    status='awaiting_approval' if pending else state.get('status','failed')
    if status not in ('awaiting_approval','completed','partial','rejected'): status='failed'
    row=update(conn,uid,status)
    if status in ('completed','partial'):
        try:
            m=memory()
            if m: m.remember(str(uid),state)
        except Exception:
            logger.warning('Optional memory write failed | execution_id=%s',uid)
    return run_view(row,graph)


def start_run(query,require_approval=True,execution_id=None):
    import psycopg
    query=query.strip()
    if not query or len(query)>10000: raise ValueError('Query must be 1–10000 characters.')
    uid=UUID(str(execution_id)) if execution_id is not None else uuid4()
    with psycopg.connect(settings(),autocommit=True) as conn:
        conn.execute('INSERT INTO research_runs(execution_id,query,require_approval,status) VALUES (%s,%s,%s,%s)',(uid,query,require_approval,'queued'))
    context=[]
    try:
        m=memory()
        if m: context=m.recall(query)
    except Exception: logger.warning('Optional memory lookup failed.')
    with locked_run(uid) as (conn,row,graph):
        return advance(conn,row,graph,{'query':query,'memory_context':context})


def decide(execution_id,decision):
    from langgraph.types import Command
    if decision not in ('approve','reject'): raise ValueError('Invalid decision.')
    with locked_run(execution_id) as (conn,row,graph):
        _,pending=snapshot_payload(graph.get_state(config(row['execution_id'])))
        if not pending: raise RunConflict('No pending approval.')
        return advance(conn,row,graph,Command(resume=decision))


def resume_run(execution_id):
    with locked_run(execution_id) as (conn,row,graph):
        snapshot=graph.get_state(config(row['execution_id']))
        state,pending=snapshot_payload(snapshot)
        if pending: raise RunConflict('Submit an approval decision first.')
        if state.get('status') in ('completed','partial','rejected') and not snapshot.next: raise RunConflict('Run is already terminal.')
        if not snapshot.next:
            if state: raise RunConflict('No pending checkpoint to resume.')
            return advance(conn,row,graph,{'query':row['query']})
        return advance(conn,row,graph,None)


def get_run(execution_id):
    # Read-only access must not contend with the mutation advisory lock.
    import psycopg
    from psycopg.rows import dict_row
    from langgraph.checkpoint.postgres import PostgresSaver
    uid=UUID(str(execution_id))
    uri=settings()
    with psycopg.connect(uri,row_factory=dict_row) as conn:
        row=conn.execute('SELECT * FROM research_runs WHERE execution_id=%s',(uid,)).fetchone()
        if not row: raise RunNotFound('Run not found.')
    with PostgresSaver.from_conn_string(uri) as saver:
        return run_view(row,graph_for(saver,row['require_approval']))


def list_runs(limit=50):
    import psycopg
    from psycopg.rows import dict_row
    with psycopg.connect(settings(),row_factory=dict_row) as conn:
        return conn.execute('SELECT * FROM research_runs ORDER BY created_at DESC LIMIT %s',(max(1,min(limit,100)),)).fetchall()


def history(execution_id):
    with locked_run(execution_id) as (_,row,graph):
        items=[]
        for snap in graph.get_state_history(config(row['execution_id']),limit=40):
            items.append({'created_at':snap.created_at,'next_nodes':list(snap.next),'current_node':snap.values.get('current_node'),
                          'completed_nodes':snap.values.get('completed_nodes',[]),'status':snap.values.get('status'),
                          'errors':[str(type(task.error).__name__) for task in snap.tasks if task.error]})
        return list(reversed(items))
