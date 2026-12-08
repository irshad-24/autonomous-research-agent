"""Additive API: preserves the tested Day 2 /query endpoint."""
import os
from fastapi import APIRouter
from app.schemas.research import ResearchRequest
from app.graph.research_workflow import run_research
from app.agents.research_intelligence import InvalidAgentOutput
from app.core.exceptions import LLMServiceError

router=APIRouter(tags=['Agentic research'])

@router.post('/research')
def research(request: ResearchRequest):
    try:
        result=run_research(request.query,depth=os.getenv("RESEARCH_DEPTH","standard").lower())
    except InvalidAgentOutput as exc:
        raise LLMServiceError(str(exc)) from None
    result.pop('started_at',None)
    return result
