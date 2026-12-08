# Autonomous Multi-Agent Research & Intelligence Platform

An evidence-aware, agentic AI research application built with Python, LangGraph, Groq and FastAPI. It decomposes complex questions into research tasks, retrieves web evidence, verifies claims, and produces cited reports through a recoverable multi-agent workflow.

![Python 3.11](https://img.shields.io/badge/Python-3.11-blue) ![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-4B8B3B) ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688) ![Tests](https://img.shields.io/badge/Tests-160%20passed-brightgreen)

**Project scope:** feature-complete local portfolio prototype, not a commercial research service. The application has been tested end-to-end with live providers; research completeness and factual accuracy remain bounded by retrieval quality and automated judgment.

## Highlights

- **Seven specialized agents:** Supervisor, Planner, Researcher, Analyst, Fact-Checker, Report Writer and Reviewer.
- **Autonomous planning and execution:** dependency-aware concurrent research, direct-answer routing, and optional human approval before searching.
- **Tool integration:** read-only Model Context Protocol (MCP) web-search tool using Tavily; Redis search caching.
- **Evidence-grounded research:** task-level claim extraction, source references, quotation validation, and explicit supported, contradicted or unverified verdicts.
- **Deep research:** bounded follow-up search, task-level coverage recovery, narrative drafting, comparative synthesis and reviewer-driven rewriting.
- **Recoverable execution:** PostgreSQL graph checkpoints and persisted successful report steps; Redis/RQ background jobs; Chroma semantic topic memory through a separate service.
- **Reliability and observability:** native structured output for supported Groq models, bounded retries, configurable pacing, safe provider diagnostics, token usage, latency and estimated cost tracking.
- **Application delivery:** FastAPI, Streamlit dashboard, Markdown/PDF export, Docker Compose deployment and automated tests.

## Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit dashboard]
    UI --> API[FastAPI]
    API --> Q[(Redis / RQ queue)]
    Q --> W[Research worker]
    W --> G[LangGraph workflow]
    G --> L[Groq LLM]
    G --> M[MCP search client]
    M --> S[MCP web-search server]
    S --> T[Tavily search]
    G --> P[(PostgreSQL checkpoints and report steps)]
    G --> C[Memory service]
    C --> CH[(Chroma)]
    G --> R[(Redis search cache)]
    API --> P
    API --> E[Markdown / PDF export]
    E --> UI
```

The full application starts with `app.complete_app:app`. The API accepts jobs and exposes run history and reports; a background worker executes the graph. Research state is durable in PostgreSQL rather than being tied to the dashboard session. Semantic memory provides historical topic context, not verified factual evidence.

### Agent workflow

```mermaid
flowchart TD
    A[Input] --> B[Supervisor]
    B -->|Direct answer| C[LLM response]
    B -->|Research required| D[Planner]
    D --> E{Approval enabled?}
    E -->|Yes| F{Human decision}
    F -->|Reject| Z[Stop]
    F -->|Approve| G[Researcher]
    E -->|No| G
    G --> H[Analyst]
    H --> I[Fact-Checker]
    I --> J{Deep mode?}
    J -->|Yes| K[Bounded coverage recovery]
    J -->|No| L[Report Writer]
    K --> L
    L --> M[Reviewer]
    M -->|Bounded revision| L
    M -->|Finalize| N[Cited report and limitations]
```

| Agent | Responsibility |
| --- | --- |
| Supervisor | Classify the request and select direct-answer or research execution. |
| Planner | Create research tasks with priorities and dependency relationships. |
| Researcher | Execute eligible tasks concurrently and collect relevant source excerpts. |
| Analyst | Extract task-level findings and identify evidence gaps. |
| Fact-Checker | Assess claims against retrieved passages; reject missing or invalid evidence. |
| Report Writer | Compose supported findings and, in deep mode, explanatory narrative and synthesis. |
| Reviewer | Check grounding and coverage, trigger bounded revision, and retain a conservative fallback when necessary. |

### Research modes

| Mode | Behaviour |
| --- | --- |
| `standard` | Concise evidence-backed findings and a structured report. |
| `deep` | Task-local analysis, additional search, batched verification, bounded coverage recovery and reviewed narrative sections. |

The mode is selected with `RESEARCH_DEPTH` and saved in newly created run state. A partial report is an intentional outcome when evidence or coverage is inadequate; a failed execution is a separate operational status.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Language and schemas | Python 3.11, Pydantic |
| Agent orchestration | LangGraph, LangChain |
| Model provider | Groq, `openai/gpt-oss-20b` (tested configuration) |
| Research tools | Tavily, MCP, HTTPX |
| API and dashboard | FastAPI, Uvicorn, Streamlit |
| Persistence | PostgreSQL 16, Chroma |
| Queue and cache | Redis 7, RQ |
| Observability | Python logging, local execution metrics, optional LangSmith |
| Deployment and testing | Docker Compose, pytest |

## Getting started

### 1. Prerequisites

- Git and Docker with Compose v2 (Docker Desktop is suitable for Windows).
- Valid Groq and Tavily API keys, with sufficient quotas for live research.
- Available local ports for the services below. A first memory-service startup may download an embedding model.

### 2. Clone and configure

```powershell
git clone https://github.com/irshad-24/autonomous-research-agent.git
cd autonomous-research-agent
Copy-Item .env.example .env
```

Open `.env` and fill in the placeholders. Preserve the existing example's settings and add missing entries from the following configuration as needed. Never commit real API keys, database passwords or `.env` files.

```dotenv
GROQ_API_KEY=YOUR_GROQ_API_KEY
TAVILY_API_KEY=YOUR_TAVILY_API_KEY
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-20b
RESEARCH_POSTGRES_PASSWORD=YOUR_UNIQUE_HEX_PASSWORD
RESEARCH_DATABASE_URL=postgresql://research:YOUR_UNIQUE_HEX_PASSWORD@127.0.0.1:55432/research
RESEARCH_REDIS_URL=redis://127.0.0.1:6380/0
RESEARCH_MEMORY_ENABLED=true
RESEARCH_MEMORY_URL=http://127.0.0.1:18081
RESEARCH_DEPTH=deep
LANGSMITH_TRACING=false
LANGCHAIN_TRACING_V2=false
```

Use the same unique, URL-safe database password on both database configuration lines. For an existing PostgreSQL volume, use the password with which it was initialized; changing `.env` alone does not rotate that password. Compose overrides backend connection URLs with internal service addresses. The host URLs above correspond to the tested local deployment; adjust them if changing the host ports in Compose.

Optional conservative LLM pacing (useful for constrained provider quotas):

```dotenv
RESEARCH_LLM_MIN_CALL_INTERVAL=35
RESEARCH_LLM_RETRY_FLOOR=60
RESEARCH_LLM_MAX_ATTEMPTS=5
RESEARCH_LLM_MAX_WAIT_SECONDS=300
```

Pacing applies to the configured service instance; it is not a distributed quota manager. These settings were used successfully for a separate saved-run revision. Longer investigations can still exceed account quotas or the background job timeout (1,800 seconds in the supplied job configuration). Avoid simultaneous live runs when provider quotas are tight.

### 3. Build and launch

From the repository root in PowerShell:

```powershell
$compose = @(
    '-f', 'compose.infrastructure.yml',
    '-f', 'compose.memory.yml',
    '-f', 'compose.application.yml'
)

docker compose @compose build api memory
docker compose @compose up -d --no-build --wait
docker compose @compose ps
```

Reinitialize `$compose` in each new PowerShell session. The API startup initializes the persistent storage schema. The API, dashboard, worker and MCP server share an application image.

| Service | Local access |
| --- | --- |
| Dashboard | [http://127.0.0.1:18501](http://127.0.0.1:18501) |
| FastAPI Swagger UI | [http://127.0.0.1:18000/docs](http://127.0.0.1:18000/docs) |
| API health | [http://127.0.0.1:18000/health](http://127.0.0.1:18000/health) |
| Memory service | `127.0.0.1:18081` |
| PostgreSQL | `127.0.0.1:55432` |
| Redis | `127.0.0.1:6380` |
| MCP server | Internal Docker service, port 8082 |
| Research worker | Internal RQ consumer |

The API is designed for local single-user access. Do not expose it to an untrusted network.

### 4. Run the application

1. Open the dashboard and submit a focused research question.
2. Enable approval to inspect the generated plan before research starts.
3. Approve the plan and monitor the execution, sources and checkpoint history.
4. Inspect supported and unverified claims, report coverage, and estimated token cost.
5. Download the report as Markdown or PDF. Review limitations before using the findings.

Example question:

> Explain LangGraph's checkpoint persistence and human-in-the-loop mechanisms using only official documentation from site:docs.langchain.com. Cite the relevant evidence and describe limitations.

For a broader comparison, explicitly specify the dimensions to investigate and the documentation domains for each subject. The output may be partial when evidence cannot be verified.

## API overview

Use Swagger UI for request and response schemas. The dashboard uses the background-job API for managed execution.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Application health |
| POST | `/query` | Original query interface |
| POST | `/research` | Synchronous research |
| POST | `/jobs` | Queue a managed investigation |
| GET | `/jobs/{job_id}` | Inspect background job status |
| POST | `/jobs/runs/{execution_id}/decision` | Queue plan approval or rejection |
| POST | `/jobs/runs/{execution_id}/resume` | Queue recovery of an eligible saved run |
| GET | `/runs` | List persisted runs |
| GET | `/runs/{execution_id}` | Retrieve saved execution state |
| GET | `/runs/{execution_id}/history` | Inspect checkpoint history |
| GET | `/runs/{execution_id}/report` | Retrieve Markdown report |
| GET | `/runs/{execution_id}/pdf` | Download PDF report |

Example background request (consumes live provider credits):

```powershell
$body = @{
    query = 'Explain LangGraph persistence using site:docs.langchain.com'
    require_approval = $true
} | ConvertTo-Json

$job = Invoke-RestMethod -Method Post `
    -Uri 'http://127.0.0.1:18000/jobs' `
    -ContentType 'application/json' -Body $body
$job
```

Use the returned execution ID to inspect the plan and the dashboard to approve it. RQ's successful job status describes queue execution, not research completeness; inspect the managed run status separately.

## Recovery and saved-report revision

PostgreSQL stores graph-node checkpoints. Resume an eligible failed investigation only after the previous worker job is no longer running. Earlier completed graph nodes need not be repeated, but calls inside an unfinished node may be repeated. Successful report steps are stored separately, enabling reuse when their inputs match.

For an existing terminal deep-mode run, an optional revision CLI creates a separate Markdown report without overwriting the original execution. Replace the example ID with a real execution UUID:

```powershell
$id = 'YOUR_EXECUTION_UUID'
docker compose @compose exec `
    -e RESEARCH_LLM_MIN_CALL_INTERVAL=35 `
    -e RESEARCH_LLM_RETRY_FLOOR=60 `
    -e RESEARCH_LLM_MAX_ATTEMPTS=5 `
    -e RESEARCH_LLM_MAX_WAIT_SECONDS=300 `
    worker python -m scripts.revise_saved_research $id

New-Item -ItemType Directory -Force reports | Out-Null
docker compose @compose cp "worker:/project/reports/quality-revision-$id.md" ./reports/
```

Run the revision when no other research job is active. This operation can make additional provider calls. Successful revision steps and coverage snapshots can be reused on subsequent attempts. Copy the output before recreating the worker; the revision file is not a replacement for the dashboard report.

## Testing and observed results

Run the full regression suite without sending optional traces:

```powershell
docker compose @compose exec `
    -e LANGSMITH_TRACING=false `
    -e LANGCHAIN_TRACING_V2=false `
    worker python -m pytest -q

docker compose @compose exec worker python -m pip check
docker compose @compose exec worker python -m scripts.check_mcp
```

**Final local validation:** 160 tests passed in 3.28 seconds, no broken requirements, and all seven services running (six reported healthy; the worker had no displayed health check). These are observed results, not a guarantee for every installation. The MCP check exercises the connection and tool discovery.

### Deep research case study: LangGraph vs. CrewAI

The test question requested architecture, orchestration, advantages, limitations, state management and human approval for both frameworks, using only their official documentation domains.

| Observed metric | Initial deep report | Saved-report revision |
| --- | ---: | ---: |
| Source records in original run | 35 | 35 reused, with targeted additional searches |
| Original extracted claims | 42 | 42 reused as input |
| Supported findings reported | 18 | 14 |
| Research tasks with supported findings | 4 of 6 | 4 of 6 |
| Narrative approvals | 0 of 6 | 4 of 5 |
| Approved narrative words (excluding limitations and fallback findings) | 0 | 427 |
| Overall research status | Partial | Partial |

The revision recovered supported findings for LangGraph orchestration, reused persisted report steps, and completed successfully with conservative rate-limit pacing. Two requested topics still lacked supported findings in the revised report (state management/human approval and comparative trade-offs). Stricter source filtering also reduced the accepted finding count. The 80% narrative approval rate measures automated review of generated sections, not independently verified factual accuracy or overall topic completeness. The revision is a separate artifact, and the reported metrics do not constitute a general research benchmark.

## Observability and operational commands

```powershell
docker compose @compose logs --tail=80 worker mcp
docker compose @compose ps
```

Execution monitoring includes recorded LLM calls, reported token usage, latency, estimated model cost, tool events and workflow checkpoints. Configure `RESEARCH_LLM_PRICES_JSON` with input/output USD per million tokens for your exact model and provider plan if cost estimates are desired. Estimates do not include search fees, unreported retry usage or account-specific billing differences. LangSmith is optional; remote tracing authorization was not fully verified in the final deployment. Enabling it may send research inputs and outputs to an external service.

To stop services while retaining named volumes:

```powershell
docker compose @compose stop
```

Avoid `docker compose down -v` unless you deliberately intend to delete persisted research, cache/queue and memory data.

## Repository structure

```text
autonomous-research-agent/
├── app/
│   ├── agents/          # Planning, research, verification, writing, recovery
│   ├── graph/           # LangGraph workflows
│   ├── schemas/         # Structured data contracts
│   ├── services/        # LLM, queue, persistence, retries, exports
│   ├── tools/           # MCP and web search
│   ├── memory/          # Semantic memory client
│   ├── monitoring/      # Run summaries and tool traces
│   ├── main.py
│   └── complete_app.py  # Full application entry point
├── frontend/            # Streamlit research dashboard
├── memory_service/      # Dockerized Chroma service
├── scripts/             # CLI, storage setup, diagnostics and revision
├── tests/               # Automated regression tests
├── compose.infrastructure.yml
├── compose.memory.yml
├── compose.application.yml
├── Dockerfile.application
├── requirements-docker.txt
└── README.md
```

## Known limitations and future work

- Search retrieval uses bounded excerpts, not comprehensive full-document reading. Evidence availability, freshness and source quality vary.
- Automated verification checks evidence support but cannot establish objective truth. Source bias, version differences and semantic judgment errors remain possible.
- Coverage recovery and narrative revision are bounded. Missing evidence may lead to partial reports and factual fallback sections instead of comprehensive synthesis.
- The revised comparison is one live case study, not a broad, independently scored research-quality evaluation.
- Rate-limit pacing is local, not global. Daily quotas, provider outages and job timeouts may still interrupt research. Failed jobs are not automatically replayed after ambiguous worker crashes.
- Local single-user deployment does not implement public authentication, tenant isolation or hardened production security. Dependency ranges are not a reproducible lockfile.
- Full-page retrieval, richer evaluation datasets, better source deduplication and distributed quota management are potential future improvements, not completed features.

## Author

**Shaikh Irshad** — Computer Science & Engineering (AI & ML)

GitHub: [irshad-24](https://github.com/irshad-24)

This project demonstrates end-to-end agentic AI engineering: orchestration, tool integration, evidence handling, recovery, monitoring and application deployment, with explicit reporting of limitations.
