"""Redis Queue transport for managed research. Jobs are not automatically replayed."""
import os
from uuid import UUID, uuid4
from dotenv import load_dotenv

QUEUE_NAME = 'research-jobs'


def connection():
    from redis import Redis
    load_dotenv()
    return Redis.from_url(os.environ['RESEARCH_REDIS_URL'])


def queue():
    from rq import Queue
    from rq.serializers import JSONSerializer
    return Queue(QUEUE_NAME, connection=connection(), serializer=JSONSerializer)


def execute_job(action, execution_id, query=None, require_approval=True, decision=None):
    """A worker returns identifiers, never the full report or secrets to the queue."""
    from app.services import managed_runs as runs
    if action == 'start':
        result = runs.start_run(query, require_approval, execution_id=execution_id)
    elif action == 'decision':
        result = runs.decide(execution_id, decision)
    elif action == 'resume':
        result = runs.resume_run(execution_id)
    else:
        raise ValueError('Unknown job action.')
    return {'execution_id': result['execution_id'], 'run_status': result['status']}


def submit(action, *, execution_id=None, query=None, require_approval=True, decision=None):
    if action not in ('start', 'decision', 'resume'):
        raise ValueError('Unknown job action.')
    if action == 'start':
        query = (query or '').strip()
        if not 1 <= len(query) <= 10000:
            raise ValueError('Query must be 1–10000 characters.')
        execution_id = str(uuid4())
    else:
        execution_id = str(UUID(str(execution_id)))
        if action == 'decision' and decision not in ('approve', 'reject'):
            raise ValueError('Invalid approval decision.')
    job_id = str(uuid4())
    job = queue().enqueue(execute_job, action, execution_id, query, require_approval, decision,
                          job_id=job_id, job_timeout=1800, result_ttl=86400, failure_ttl=604800,
                          meta={'execution_id': execution_id, 'action': action})
    return {'job_id': job.id, 'execution_id': execution_id, 'job_status': 'queued'}


def job_view(job_id):
    from rq.job import Job
    from rq.serializers import JSONSerializer
    job = Job.fetch(str(UUID(str(job_id))), connection=connection(), serializer=JSONSerializer)
    status = job.get_status(refresh=True)
    status = getattr(status, 'value', status)
    result = job.return_value() if status == 'finished' else None
    return {'job_id': job.id, 'execution_id': job.meta.get('execution_id'),
            'action': job.meta.get('action'), 'job_status': status,
            'result': result,
            'error': 'Worker job failed. Inspect worker logs and saved run before resuming.' if status in ('failed','stopped','canceled') else None}
