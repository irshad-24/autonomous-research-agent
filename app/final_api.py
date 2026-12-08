from uuid import UUID
from typing import Literal
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field
from app.services import background_jobs as jobs, managed_runs as runs
from app.services.pdf_export import report_pdf

router = APIRouter(tags=['Background research and exports'])

class Start(BaseModel):
    query: str = Field(min_length=1, max_length=10000)
    require_approval: bool = True

class Decision(BaseModel):
    decision: Literal['approve', 'reject']


def enqueue(action, **kwargs):
    try: return jobs.submit(action, **kwargs)
    except ValueError as exc: raise HTTPException(400, str(exc)) from None
    except Exception: raise HTTPException(503, 'Research queue unavailable.') from None

@router.post('/jobs', status_code=202)
def submit(request: Start):
    return enqueue('start', query=request.query, require_approval=request.require_approval)

@router.post('/jobs/runs/{execution_id}/decision', status_code=202)
def decide(execution_id: UUID, request: Decision):
    return enqueue('decision', execution_id=execution_id, decision=request.decision)

@router.post('/jobs/runs/{execution_id}/resume', status_code=202)
def resume(execution_id: UUID):
    return enqueue('resume', execution_id=execution_id)

@router.get('/jobs/{job_id}')
def status(job_id: UUID):
    from rq.exceptions import NoSuchJobError
    try: return jobs.job_view(job_id)
    except NoSuchJobError: raise HTTPException(404, 'Job not found or expired.') from None
    except Exception: raise HTTPException(503, 'Research queue unavailable.') from None

@router.get('/runs/{execution_id}/pdf')
def pdf(execution_id: UUID):
    try: view = runs.get_run(execution_id)
    except runs.RunNotFound: raise HTTPException(404, 'Run not found.') from None
    except Exception: raise HTTPException(503, 'Saved report unavailable.') from None
    text = view['state'].get('report_markdown')
    if not text: raise HTTPException(404, 'No report generated.')
    return Response(report_pdf(text), media_type='application/pdf',
                    headers={'Content-Disposition': f'attachment; filename="research-{execution_id}.pdf"'})
