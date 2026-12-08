"""Local managed-run API; mount alongside the existing routers."""
from uuid import UUID
from typing import Literal
from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from app.services import managed_runs as runs

router=APIRouter(prefix='/runs',tags=['Persistent research'])
class StartRequest(BaseModel):
    query:str=Field(min_length=1,max_length=10000)
    require_approval:bool=True
class Decision(BaseModel):
    decision:Literal['approve','reject']

def call(fn,*args):
    try: return fn(*args)
    except runs.RunNotFound as exc: raise HTTPException(404,str(exc)) from None
    except runs.RunConflict as exc: raise HTTPException(409,str(exc)) from None
    except ValueError as exc: raise HTTPException(400,str(exc)) from None
    except Exception: raise HTTPException(503,'Managed storage or configuration unavailable. Check local logs and setup.') from None

@router.post('')
def start(request:StartRequest): return call(runs.start_run,request.query,request.require_approval)
@router.get('')
def listing(): return call(runs.list_runs)
@router.get('/{execution_id}')
def detail(execution_id:UUID): return call(runs.get_run,execution_id)
@router.post('/{execution_id}/decision')
def decision(execution_id:UUID,request:Decision): return call(runs.decide,execution_id,request.decision)
@router.post('/{execution_id}/resume')
def resume(execution_id:UUID): return call(runs.resume_run,execution_id)
@router.get('/{execution_id}/history')
def history(execution_id:UUID): return call(runs.history,execution_id)
@router.get('/{execution_id}/report',response_class=PlainTextResponse)
def report(execution_id:UUID):
    view=call(runs.get_run,execution_id)
    if not view['state'].get('report_markdown'): raise HTTPException(404,'No report generated.')
    return view['state']['report_markdown']
