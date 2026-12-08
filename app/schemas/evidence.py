"""Validated data contracts for research, verification and reporting."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

class Source(StrictModel):
    source_id: str
    url: str
    title: str
    content: str
    score: float | None = None
    published_date: str | None = None
    retrieved_at: str

class TaskFinding(StrictModel):
    task_id: str
    search_query: str
    status: Literal['completed', 'no_evidence', 'failed', 'blocked']
    sources: list[Source] = Field(default_factory=list)
    error: str | None = None
    latency_seconds: float = Field(default=0, ge=0)

class Claim(StrictModel):
    claim_id: str = Field(pattern=r'^C[1-9][0-9]*$')
    text: str = Field(min_length=1, max_length=600)
    source_ids: list[str] = Field(min_length=1, max_length=5)

class Analysis(StrictModel):
    claims: list[Claim] = Field(max_length=48)
    gaps: list[str] = Field(default_factory=list, max_length=48)

class EvidenceQuote(StrictModel):
    source_id: str
    quote: str = Field(min_length=10, max_length=500)

class Verdict(StrictModel):
    claim_id: str
    status: Literal['supported', 'contradicted', 'unverified']
    reason: str = Field(min_length=1, max_length=500)
    evidence: list[EvidenceQuote] = Field(default_factory=list, max_length=5)

class Verification(StrictModel):
    verdicts: list[Verdict] = Field(max_length=48)

class Section(StrictModel):
    heading: str = Field(min_length=1, max_length=100)
    claim_ids: list[str] = Field(min_length=1, max_length=12)

class ReportOutline(StrictModel):
    sections: list[Section] = Field(max_length=8)

class Review(StrictModel):
    passed: bool
    feedback: str = Field(min_length=1, max_length=1000)
