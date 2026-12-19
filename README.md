# Domain-to-Agent (D2A) AI Platform

A full-stack AI-agent engineering platform that transforms natural-language domain problems into specialized, testable, observable, and continuously improvable AI agents.

> **Disclosure:** The bundled 12-case Urban Waterlogging benchmark (`backend/app/data/waterlogging_test_cases.json`) is a **synthetic engineering dataset** designed for repeatable prototype validation. Results are **not** field-validated municipal engineering conclusions.

---

## Product Lifecycle

**Build → Evaluate → Diagnose → Improve → Compare → Approve**

1. **Agent Builder (`/builder`)** — Submit a natural-language domain problem. The Master Agent LangGraph workflow (`understand_domain → select_tools → generate_evals → compile_agent_v1`) compiles an executable `AgentSpec v1`, selects only allowlisted deterministic tools, generates machine-evaluable criteria, and persists everything to PostgreSQL.
2. **Agent Lab (`/agent-lab`)** — Run the real 12-case synthetic benchmark against any agent version. Inspect genuine metrics (Precision, Recall, F1, Accuracy, Evaluation Score, Task Completion, Average Latency, Estimated Cost in INR), Confusion Matrix, Criterion Pass/Fail breakdown, Latency chart, Version Comparison, and an expandable filterable Execution Trace Explorer.
3. **Agent Evolution (`/evolution`)** — Provide natural-language feedback. The Master Agent Optimization Graph (`load_v1_traces → diagnose_failures → propose_agent_v2 → run_v2_tests`) diagnoses real stored failures, creates an immutable `v2` (never overwriting `v1`), re-executes the exact same 12 cases, displays honest deltas & trade-offs, and supports transactional human approval.

---

## Technology Stack

| Layer | Technologies |
|-------|-------------|
| Backend | Python 3.12+, FastAPI, Pydantic v2, LangGraph StateGraph, SQLAlchemy 2.0, psycopg 3 |
| Database | PostgreSQL / Supabase PostgreSQL (`UUID`, `TIMESTAMPTZ`, `JSONB`, FK constraints, indexes) |
| LLM Adapter | Google Gemini (`google-genai`), OpenAI-compatible SDK, plus explicitly labeled Deterministic Development Mode |
| Frontend | React 18, TypeScript, Vite, Tailwind CSS v4, React Router, Lucide React, Recharts |
| Testing | Pytest (unit + API integration), Vitest + React Testing Library |

---

## Directory Structure

```text
D2A/
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI app, CORS, middleware, error handlers
│   │   ├── config.py                  # Pydantic Settings & LLM provider resolution
│   │   ├── db/
│   │   │   ├── schema.sql             # Complete PostgreSQL / Supabase schema
│   │   │   ├── session.py             # Strict PostgreSQL SQLAlchemy engine & health probe
│   │   │   ├── repository.py          # Transactional CRUD repository
│   │   │   └── migrations/            # Versioned SQL migration + runner CLI
│   │   ├── models/
│   │   │   ├── database_models.py     # SQLAlchemy 2.0 ORM models
│   │   │   └── schemas.py             # Pydantic v2 API / AgentSpec / Trace / Metrics schemas
│   │   ├── master_agent/
│   │   │   ├── state.py               # LangGraph state definitions
│   │   │   ├── prompts.py             # Structured LLM system prompts
│   │   │   ├── tools_registry.py      # Allowlisted deterministic tool registry
│   │   │   ├── waterlogging_tools.py  # 5 executable deterministic engineering tools
│   │   │   ├── architect.py           # Domain understanding, tool selection, AgentSpec v1
│   │   │   ├── evaluator.py           # Machine-evaluable criteria generation
│   │   │   ├── optimizer.py           # Trace diagnosis, v2 proposal, config diff
│   │   │   └── graph.py               # LangGraph Creation, Execution & Optimization graphs
│   │   ├── routers/                   # health.py, agents.py, runs.py, optimize.py
│   │   ├── services/                  # llm_service, execution_service, evaluation_service,
│   │   │                              # metrics_service, trace_service, dataset_service
│   │   ├── data/
│   │   │   └── waterlogging_test_cases.json
│   │   └── utils/logging.py           # Structured logging with secret redaction
│   ├── tests/                         # Unit + integration + end-to-end API tests
│   ├── requirements.txt
│   ├── pytest.ini
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── components/                # Layout, MetricCard, ConfusionMatrix, StatusBadge, Dialog, Toast
│   │   ├── context/AppContext.tsx     # Health, agent list, selected agent, notifications
│   │   ├── lib/api.ts                 # Typed REST API client + safe formatters
│   │   ├── pages/                     # BuilderPage, AgentLabPage, EvolutionPage
│   │   ├── types/api.ts               # Shared TypeScript interfaces
│   │   └── test/                      # Vitest + RTL tests
│   ├── package.json
│   ├── vite.config.ts
│   └── .env.example
├── docker-compose.yml                 # Local PostgreSQL 16 service
└── README.md
```

---

## Database Setup (PostgreSQL / Supabase)

Runtime persistence strictly requires PostgreSQL (`DATABASE_URL`). D2A does **not** silently fall back to SQLite or in-memory storage.

### Option A: Local PostgreSQL via Docker Compose
```bash
docker compose up -d
```
Use in `backend/.env`:
```env
DATABASE_URL=postgresql+psycopg://postgres:postgres_dev_password@localhost:5432/d2a
```
*(Docker Compose automatically initializes `backend/app/db/schema.sql` on first start.)*

### Option B: Hosted Supabase PostgreSQL
1. Create a Supabase project and copy the Postgres connection string (pooler or direct).
2. Set `DATABASE_URL` in `backend/.env` with `?sslmode=require`.
3. Run migrations:
   ```bash
   cd backend
   .\.venv\Scripts\python.exe -m app.db.migrations.run_migrations
   ```
   *(Or paste `backend/app/db/schema.sql` into the Supabase SQL Editor.)*

### Tables Created
- `agents` — agent metadata, active & approved version pointers
- `agent_versions` — immutable versioned `AgentSpec` (`JSONB`), domain understanding, lifecycle status (`draft`, `tested`, `approved`, `superseded`)
- `evaluation_criteria` — machine-evaluable checks per version
- `execution_runs` — benchmark run metadata, aggregate metrics (`JSONB`), latency, status
- `execution_traces` — per-case inputs, tools invoked, outputs, evidence reports, criterion results, outcomes (`TP`, `TN`, `FP`, `FN`, `ERROR`)
- `feedback_events` — user feedback, failure diagnosis, proposed diffs

---

## Environment Variables

Copy `backend/.env.example` to `backend/.env`:

| Variable | Description |
|----------|-------------|
| `DATABASE_URL` | **Required.** PostgreSQL or Supabase connection URL |
| `AUTO_INIT_DB` | Set `true` to auto-apply `schema.sql` on backend startup (default `false`) |
| `LLM_PROVIDER` | `gemini` \| `openai_compatible` \| `deterministic_dev` (optional auto-detect) |
| `ALLOW_DETERMINISTIC_DEV_MODE` | Explicitly allow labeled deterministic dev mode when no LLM key is set (default `true`) |
| `GEMINI_API_KEY` | Google Gemini API key (`google-genai`) |
| `GEMINI_MODEL` | Defaults to `gemini-2.5-flash` |
| `OPENAI_COMPATIBLE_API_KEY` | OpenAI-compatible provider key |
| `OPENAI_COMPATIBLE_BASE_URL` | Defaults to `https://api.openai.com/v1` |
| `OPENAI_COMPATIBLE_MODEL` | Defaults to `gpt-4o-mini` |
| `USD_TO_INR_RATE` | Pricing conversion rate for estimated LLM cost reporting (default `84.5`) |
| `CORS_ORIGINS` | Allowed frontend origins (default `http://localhost:5173,http://127.0.0.1:5173`) |

---

## Running Backend & Frontend

### 1. Backend (FastAPI)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
Copy-Item .env.example .env   # edit DATABASE_URL (and optional LLM keys)
.\.venv\Scripts\python.exe -m app.db.migrations.run_migrations
.\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```
- API Docs (OpenAPI / Swagger): `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

### 2. Frontend (React + Vite)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

---

## REST API Reference

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET` | `/health` | DB connectivity, schema check, LLM mode, dataset & tool status |
| `GET` | `/tools` | Metadata for all allowlisted deterministic tools |
| `POST` | `/agents/build` | Run Master Agent Creation Graph & persist AgentSpec v1 |
| `GET` | `/agents` | List all persisted agents |
| `GET` | `/agents/{id}` | Agent detail including versions, criteria & latest run summaries |
| `GET` | `/agents/{id}/versions` | List all versions for an agent |
| `GET` | `/agents/{id}/versions/{version_id}` | Single version detail |
| `POST` | `/agents/{id}/versions/{version_id}/run-tests` | Execute 12-case benchmark & persist traces/metrics |
| `GET` | `/agents/{id}/versions/{version_id}/runs` | List execution runs for a version |
| `GET` | `/runs/{run_id}` | Run summary & metrics |
| `GET` | `/runs/{run_id}/traces?filter=all\|passed\|failed\|fp\|fn\|missing_evidence` | Filterable case-level execution traces |
| `POST` | `/agents/{id}/optimize` | Diagnose traces, generate immutable v2, rerun benchmark, return deltas |
| `GET` | `/agents/{id}/feedback-events` | Persisted feedback & diagnosis history |
| `POST` | `/agents/{id}/versions/{version_id}/approve` | Transactionally approve version & supersede prior approved version |

---

## Running Automated Tests

### Backend (`pytest`)
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest
```
To run integration tests against a real PostgreSQL test database:
```powershell
$env:TEST_DATABASE_URL="postgresql+psycopg://postgres:postgres@localhost:5432/d2a_test"
.\.venv\Scripts\python.exe -m pytest
```
*(When `TEST_DATABASE_URL` is unset, pytest uses an isolated temporary SQLite file solely inside test fixtures so unit/API contract tests run cleanly without affecting runtime strictness.)*

### Frontend (`vitest` + production build)
```powershell
cd frontend
npm test
npm run build
```

---

## Troubleshooting

- **`DATABASE_URL is not configured` (503):** Copy `backend/.env.example` to `backend/.env`, set a valid PostgreSQL/Supabase URL, and restart FastAPI.
- **`Schema Pending` in top bar:** Connected to PostgreSQL, but tables are missing. Run `python -m app.db.migrations.run_migrations` inside `backend/`.
- **LLM shows `Dev Mode (Deterministic)`:** No `GEMINI_API_KEY` or `OPENAI_COMPATIBLE_API_KEY` is configured. All deterministic engineering calculations and benchmark metrics still execute identically, and the UI explicitly labels non-LLM orchestration.
- **CORS errors:** Ensure `CORS_ORIGINS` in `backend/.env` includes your frontend URL (default `http://localhost:5173`).

---

## Known Limitations

- The demonstration domain uses a **12-case synthetic dataset** constructed from explicit physical rules (`DCR >= 1.0` with confirmed connectivity); it is not validated against live municipal sensors or field flood logs.
- Deterministic tool-only benchmark execution incurs **₹0.00** LLM cost; LLM token cost estimates (when a live provider key is configured) use configurable per-1M-token rates in `.env` and are estimates, not provider invoices.
- Dynamic 2D hydrodynamic modeling and downstream tidal/lake tailwater backwater simulations are outside the prototype scope.
