# Multi-Source Chat Assistant

A conversation-scoped multi-source AI analyst built with **FastAPI**, **LangGraph**, **PostgreSQL (`pgvector` + Full-Text Search + Row-Level Security)**, **S3-compatible object storage (Tigris)**, **Google Gemini**, **LangSmith**, **ReportLab / Matplotlib**, and **React + TypeScript + Recharts**.

Users can load the **VoltKart sample bundle** (6 relational CSV tables + 8 policy/business documents) in one click or upload custom `.csv`, `.pdf`, `.docx`, and `.txt` files, ask SQL, RAG, Hybrid, or Web-augmented questions, inspect inline citations, generate interactive charts, and export conversations to PDF.

**Explainer Video:** https://drive.google.com/file/d/1QsCGT1xJaP83h-vozWffn2EWxa9rLze3/view?usp=sharing

---

## 1. Setup and Run Steps (Clone to Working App)

### Prerequisites
- **Python** `3.12+` (tested on `3.14`)
- **Node.js** `20+` and `npm`
- **PostgreSQL** with `pgvector` extension (e.g., [Neon](https://neon.tech/) or any local/managed PostgreSQL with `pgvector`)
- **S3-compatible bucket** (e.g., [Tigris](https://www.tigrisdata.com/)) for raw uploads and PDF exports
- **Google Gemini API key** (`GEMINI_API_KEY`)
- *(Optional)* **Tesseract OCR** (`brew install tesseract` on macOS) for scanned image-only PDFs
- *(Optional)* **LangSmith API key** (`LANGSMITH_API_KEY`) for trace observability

### 1.1 Clone and Configure Environment

```bash
git clone https://github.com/Sameetpatro/codemonk.git
cd codemonk
cp .env.example backend/.env
```

Edit `backend/.env` with your credentials:
- `DATABASE_URL`: PostgreSQL owner/app connection string (`postgresql+asyncpg://...`)
- `RESTRICTED_SQL_DATABASE_URL`: Read-only `analytics_reader` connection string used for RLS-scoped SQL execution
- `GEMINI_API_KEY`: Your Gemini API key (`GEMINI_MODEL=gemini-flash-lite-latest`, `EMBEDDING_MODEL=gemini-embedding-001`, `EMBEDDING_DIMENSION=768`)
- `S3_ENDPOINT_URL`, `S3_REGION`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, `S3_BUCKET_NAME`
- *(Optional)* `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY=...`, `LANGSMITH_PROJECT=codemonk-obs`

> On first startup, `database.py` automatically creates missing schemas, tables, extensions, and the `analytics_reader` role idempotently without dropping existing data.

### 1.2 Backend Setup & Run (`http://localhost:8000`)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host :: --port 8000
```

Verify backend health:
```bash
curl http://localhost:8000/health
# {"status":"ok","database":"ok"}
```

### 1.3 Frontend Setup & Run (`http://localhost:5173`)

In a second terminal:
```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser, click **Load VoltKart Sample Data** (or **Create Empty Chat** to upload your own files), and start asking questions.

### 1.4 Quick Start / Stop Script

After initial dependency setup (`backend/.venv` and `frontend/node_modules`), you can start, check, or stop both servers at once using `server.sh`:

```bash
./server.sh start    # Start backend (:8000) and frontend (:5173)
./server.sh status   # Check running status
./server.sh stop     # Stop both servers
./server.sh restart  # Restart both servers
```

---

## 2. Architecture Overview

### System & LangGraph Orchestration Diagram

```mermaid
flowchart TD
    UI["React + TypeScript UI (:5173)"] -->|REST / JSON| API["FastAPI Backend (:8000)"]
    API --> ING["Ingestion Pipeline<br/>CSV Profiler + FK Discovery<br/>PDF/DOCX/TXT + OCR + Embeddings"]
    API --> EXP["PDF Export & Charts<br/>Matplotlib + ReportLab"]
    ING --> PG[("PostgreSQL<br/>pgvector + FTS + RLS")]
    ING --> S3[("Tigris S3<br/>Uploads & Exports")]
    EXP --> S3

    API --> LG["LangGraph Chat Turn"]

    subgraph LG["LangGraph Main Workflow (langgraph_main.py)"]
        direction TB
        START(["__start__"]) --> IG["input_guardrails"]
        IG -->|blocked| OV["output_validation<br/>(Citation Hydration)"]
        IG -->|ok| GC["greeting_check"]
        GC -->|bypass| CE["collect_evidence<br/>(Merge + Persist + Chart)"]
        GC -->|plan| PL["planner<br/>(Follow-up Resolution + Routing)"]

        PL -.->|Send parallel/single| SQL["sql_agent subgraph<br/>load_schema -> generate_sql -> validate_and_execute_sql"]
        PL -.->|Send parallel/single| RAG["rag_agent subgraph<br/>hybrid_search -> query_rewrite -> rank_and_format"]
        PL -.->|Send parallel/single| WEB["web_agent subgraph<br/>formulate_query -> search_and_fetch"]

        SQL --> CE
        RAG --> CE
        WEB --> CE
        CE --> AG["answer_generation<br/>(Grounded Synthesis)"]
        AG --> OV
        OV --> END(["__end__"])
    end

    SQL -->|Read-only RLS| PG
    RAG -->|Vector + FTS RRF| PG
    LG -.->|Traces & Tokens| LS["LangSmith Cloud"]
```

### Codebase Structure

**Backend (`task/backend/`)**
- `main.py` — FastAPI app, lifespan initialization, and REST endpoints (conversations, messages, files, sample loader, schema, charts, PDF exports)
- `langgraph_main.py` — Main LangGraph `StateGraph` (`input_guardrails`, `greeting_check`, `planner`, parallel `sql_agent` / `rag_agent` / `web_agent` fan-out via `Send`, `collect_evidence`, `answer_generation`, `output_validation`)
- `sql_agent.py` — `SQLAgent` 3-node subgraph (`load_schema` → `generate_sql` → `validate_and_execute_sql` with repair loop), SQLGlot AST validation, and restricted `analytics_reader` RLS execution
- `rag_agent.py` — `RAGAgent` 3-node subgraph (`hybrid_search` → conditional `query_rewrite` → `rank_and_format`) using `pgvector` cosine similarity + PostgreSQL FTS + Reciprocal Rank Fusion (RRF) and document date/version awareness
- `web_agent.py` — `WebAgent` 2-node subgraph (`formulate_query` → `search_and_fetch`) with DuckDuckGo search, SSRF/private-IP blocking, and parallel page fetching
- `database.py` — Async PostgreSQL engine + restricted SQL pool, idempotent schema initialization (`init_database`), S3 storage adapter, secret redaction, and LangSmith configuration
- `ingestion.py` — Multi-file upload, VoltKart sample loader, CSV profiling & automatic FK relationship discovery, PDF/DOCX/TXT extraction (+ OCR fallback), chunking, and Gemini embeddings
- `citations.py` — Shared Gemini REST client with per-turn token tracking, evidence normalization, deterministic citation verification/hydration, bounded conversation memory, and grounded answer synthesis
- `pdf_export.py` — Interactive Recharts spec builder, Matplotlib PNG chart renderer, and ReportLab snapshot PDF exporter
- `models.py` — SQLAlchemy ORM models and Pydantic schemas

**Frontend (`task/frontend/src/`)**
- `App.tsx`, `api.ts`, `main.tsx`, `index.css` — Minimal three-column workspace (left conversation list, center chat + charts, right sources/files panel)
- `components/`: `ConversationSidebar.tsx`, `ChatThread.tsx`, `FileDrawer.tsx`, `ChartRenderer.tsx`

---

## 3. Requirements Coverage & Bonus Features

### Core Requirements
- **Multi-table SQL with Joins & Aggregations**: Uploaded CSVs are profiled and stored in isolated `uploaded_data.ds_*` tables with PostgreSQL Row-Level Security (`app.conversation_id`). Foreign-key relationships are automatically discovered via uniqueness, type match, column-name affinity (`>= 0.70`), and referential overlap (`>= 95%`), and SQLGlot AST validation enforces read-only `SELECT`/`WITH` execution via the `analytics_reader` role.
- **RAG with Date/Version Awareness**: Documents (`.pdf`, `.docx`, `.txt`) are parsed, chunked with metadata (`document_date`, `doc_family`, `version_label`), embedded via `gemini-embedding-001`, and queried using hybrid `pgvector` + `websearch_to_tsquery` RRF ranking that prioritizes the latest document version in each family.
- **Hybrid SQL + RAG Reasoning**: Independent tasks from the planner execute concurrently in LangGraph (`Send`) and merge in `collect_evidence`, enabling grounded reasoning across quantitative SQL rows and qualitative policy rules (e.g., separating return eligibility windows from restocking fees).
- **Follow-up Conversation Memory**: Bounded context (`conversation.summary`, last 12 completed messages, and `prior_evidence_highlights`) is passed to the planner and SQL/RAG agents to resolve pronouns (`"their"`, `"those customers"`, `"that store"`) while keeping standalone questions isolated.
- **Optional Web Search with URL Safety**: Gated server-side by `web_search_enabled` (never bypassed by prompt/LLM) and protected by DNS/IP validation (`validate_safe_public_url`) against SSRF/private networks.
- **Verifiable Citations**: Every inline `[sql_ev_XXX]` / `[rag_ev_XXX]` / `[web_ev_XXX]` tag is deterministically verified against persisted `Evidence` rows and conversation ownership in `output_validation`, stripping unverified citations.
- **Persistent Conversations, Charts & PDF Export**: Conversations, messages, file versions, evidence, chart specs (`ChartArtifact`), and snapshot PDF exports (`ReportExport` via Matplotlib + ReportLab) persist in PostgreSQL and S3.

### Bonus Features Attempted
1. **Full LangGraph + LangSmith Observability**: Exposed `input_guardrails`, `greeting_check`, `planner`, parallel `sql_agent` / `rag_agent` / `web_agent` nodes (each with internal subgraphs), `collect_evidence`, `answer_generation`, and `output_validation` as first-class traced nodes with thread grouping (`session_id`), latency, errors, and full-turn token usage.
2. **Automatic Multi-Table Join Discovery (No Manual Approval)**: Automatically confirms high-confidence FK edges on ingestion and enforces grain-safe SQL generation (`COUNT(DISTINCT ...)`, CTEs before joining sibling child tables) without requiring users to click "Confirm All".
3. **Scanned PDF OCR Fallback**: Extracts text from image-based PDF pages via PyMuPDF + `pytesseract` when native text extraction is empty.
4. **One-Click VoltKart Sample Bundle**: Loads all 6 CSV tables and 8 policy/strategy documents into a fresh conversation in one click while allowing additional custom file uploads at any time.

---

## 4. Known Limitations & Future Improvements

### Known Limitations
- **Transient LLM Provider Errors**: Occasional `HTTP 503` / rate-limit spikes from the external Gemini API can fail an answer synthesis or SQL step if retries are exhausted.
- **DuckDuckGo Web Search Reliability**: `ddgs` scraping can occasionally time out or rate-limit in local/cloud environments compared to a dedicated search API.
- **Heuristic FK Discovery**: Automatic relationship discovery relies on column-name affinity (`>= 0.70`), unique target keys, and `>= 95%` data overlap; custom CSVs with completely unrelated key names (e.g., `uid` vs `buyer_ref`) rely on LLM schema inference rather than an explicit discovered edge.
- **Single-Process Async Background Tasks**: File ingestion and PDF export run in FastAPI `BackgroundTasks` rather than a distributed worker queue; a server restart during processing marks in-flight jobs as `INTERRUPTED` (recoverable via retry).
- **Non-Streaming Responses**: Chat turns wait for full graph execution and synthesis before returning JSON, rather than streaming tokens/progress incrementally.

### What I Would Improve With More Time
- **Server-Sent Events (SSE) Streaming**: Stream live LangGraph node progress (`planner` → `sql_agent` / `rag_agent` → `answer_generation`) and incremental answer tokens to the UI.
- **Dedicated Worker Queue**: Move document ingestion, OCR, embedding batches, and PDF rendering to a durable queue (e.g., Celery/ARQ + Redis) for horizontal scaling and automatic retries.
- **Managed Search API**: Support Tavily/Brave/Google Custom Search as configurable backends for `WebAgent` alongside DuckDuckGo.
- **Automated Evaluation Suite**: Add a repeatable golden-dataset eval harness in LangSmith (`langsmith.evaluate`) tracking SQL exactness, citation precision, and hybrid policy accuracy across model updates.
