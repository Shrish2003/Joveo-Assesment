# Talent Market Scout Agent

An AI-powered, human-in-the-loop talent market intelligence agent that transforms hiring requests into evidence-backed market briefs using real job postings.

Built with **Python**, **LangGraph**, and **LangChain**, the agent integrates with the **Adzuna Jobs API**, **Google Gemini** (`langchain-google-genai`), and the **Frankfurter FX API** to clarify ambiguous requests, gather and filter real job postings, perform deterministic demand, compensation, and skills analytics, and export structured **JSON** and **Markdown** market briefs.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Proposed Solution](#2-proposed-solution)
3. [Key Features](#3-key-features)
4. [Technology Stack](#4-technology-stack)
5. [System Architecture](#5-system-architecture)
6. [LangGraph Workflow](#6-langgraph-workflow)
7. [Human-in-the-Loop Architecture](#7-human-in-the-loop-architecture)
8. [Graph State Design](#8-graph-state-design)
9. [Job Search and Data Collection](#9-job-search-and-data-collection)
10. [Market Analysis Engine](#10-market-analysis-engine)
11. [Batch Processing and Scalability](#11-batch-processing-and-scalability)
12. [Confidence Scoring and Hiring Outlook](#12-confidence-scoring-and-hiring-outlook)
13. [Structured Output and Report Generation](#13-structured-output-and-report-generation)
14. [Sample Runs](#14-sample-runs)
15. [Project Structure](#15-project-structure)
16. [Installation and Setup](#16-installation-and-setup)
17. [Running the Application](#17-running-the-application)
18. [Output Files](#18-output-files)
19. [Error Handling and Edge Cases](#19-error-handling-and-edge-cases)
20. [Testing](#20-testing)
21. [Security and Credential Management](#21-security-and-credential-management)
22. [Known Limitations](#22-known-limitations)
23. [Future Improvements](#23-future-improvements)
24. [Assessment Alignment](#24-assessment-alignment)
25. [Conclusion](#25-conclusion)

---

## 1. Problem Statement

Hiring teams, recruiters, and customer success managers (CSMs) routinely start every hiring campaign with the same questions:
- How competitive is this role in this location?
- How many relevant jobs are currently open?
- What compensation are employers offering?
- Which skills should the job description lead with?
- Which employers are actively hiring?
- Is the role favourable, competitive, or hard to fill?

Answering these manually requires hours of repetitive searches across job boards, produces inconsistent spreadsheets, and rarely preserves posting-level traceability for client conversations.

---

## 2. Proposed Solution

**Talent Market Scout Agent** automates market intelligence through a hybrid **LLM + deterministic Python** pipeline orchestrated by an explicit LangGraph `StateGraph`:

1. **Intake** a hiring request (`role`, `location`, optional `seniority`, `work_mode`, `currency`, `target_postings`, `details`).
2. **Assess clarity** and determine whether key details are missing or ambiguous.
3. **Pause for human clarification** (`interrupt()`) when needed, asking 1–3 targeted questions, and resume on the same thread (`Command(resume=...)`).
4. **Generate a structured search plan** with title variants, country/location filters, date window, and target count.
5. **Optionally pause for plan review**, allowing the user to approve or edit title variants and location filters.
6. **Fetch real job postings** via a model-bound LangChain `@tool` (`search_jobs`) backed by the Adzuna API (with deterministic fallback if tool calling fails).
7. **Deduplicate and filter postings** by title relevance and exclusion terms.
8. **Broaden searches** automatically (at most twice) when relevant postings fall below threshold.
9. **Extract skills in parallel batches** using LangGraph `Send` when handling up to 500 postings.
10. **Compute demand, compensation, and skills metrics** deterministically in Python.
11. **Synthesize a verified market brief** with confidence labels, hiring outlook, and recommendations.
12. **Export validated JSON and Markdown** reports via Streamlit UI or CLI.

---

## 3. Key Features

- **Intelligent Request Assessment:** Evaluates role/location specificity before searching and skips clarification on clear requests.
- **Human-in-the-Loop Clarification & Same-Thread Resume:** Isolated `interrupt()` nodes with `MemorySaver` + `JsonPlusSerializer` checkpointing (`thread_id`).
- **Optional Search-Plan Approval & Editing:** Inspect and edit 1–8 title variants or clear `where` for country-wide search before fetching.
- **Model-Driven Job API Tool Calling:** `@tool(response_format="content_and_artifact")` `search_jobs` executed via LangGraph `ToolNode`.
- **Adzuna API Integration:** Country-routed search across 19 supported countries, pagination (1–3 pages × 50), in-memory page caching, sliding-window rate limiting, and `Retry-After` Tenacity backoff.
- **Deduplication & Relevance Filtering:** Cross-query ID merge, normalized fingerprint deduplication, and multi-word role-drift protection.
- **Controlled Search Broadening:** Up to `MAX_BROADEN_RETRIES = 2` deterministic broadening passes.
- **Parallel Batch Analysis (`Send`):** Splits postings into `BATCH_SIZE = 50` chunks capped at `MAX_CONCURRENCY = 3`.
- **Deterministic Analytics:** Demand/recency/top employers, salary normalization/quartiles/Frankfurter FX conversion, and skill counting (at most once per posting with alias merging).
- **Confidence & Hiring Outlook:** Rule-based `High`/`Medium`/`Low` confidence tags and `Favourable`/`Competitive`/`Hard to fill` ratings backed by posting IDs.
- **Numerical Hallucination Guard:** `verify_narrative_numbers()` checks every number in LLM-written prose against computed `Fact` objects and falls back to deterministic templates on mismatch.
- **Dual Interfaces & Security:** Streamlit web UI (`app.py`), CLI (`cli.py`), primary/fallback Gemini models, `SecretRedactingFilter`, and `sanitize_public_url()`.

---

## 4. Technology Stack

| Category | Technology | Responsibility in This Project |
|---|---|---|
| Language | Python `>=3.11` (tested on `3.12.0`) | Core runtime, typed models, deterministic metric computation |
| Agent framework | `langgraph>=1.2,<2`, `langchain>=1,<2`, `langchain-core>=1,<2` | Explicit `StateGraph`, `ToolNode`, `Send` fan-out, `interrupt()` / `Command(resume=...)`, `MemorySaver` |
| LLM | `langchain-google-genai>=4,<5` (Google Gemini) | Structured clarity/planning/extraction/narrative calls and tool-calling (`gemini-3.5-flash-lite` + fallback `gemini-3.8-flash`) |
| Structured data & validation | `pydantic>=2`, `pydantic-settings` | Input/output contracts (`HiringRequest`, `SearchPlan`, `MarketBrief`), `.env` configuration |
| Job data provider | Adzuna Jobs API (`v1`) | Live job-posting search across 19 countries |
| External integrations | `httpx`, `tenacity`, Frankfurter FX API (`api.frankfurter.dev`) | Adzuna HTTP requests, retry/backoff, and live FX rate conversion |
| UI & tabular display | `streamlit`, `pandas` | Interactive web UI, charts, evidence tables, JSON/Markdown downloads |
| Testing | `pytest`, `respx` | Offline unit, graph integration, HTTP mock, and Streamlit `AppTest` suites |
| Environment management | `python-dotenv`, `setuptools` | `.env` loading and editable package installation (`pyproject.toml`) |

---

## 5. System Architecture

```mermaid
flowchart TB
    UI["Streamlit UI (app.py, ui/components.py) & CLI (cli.py)"] --> SCHEMAS["Pydantic Schemas (src/talent_scout/schemas/)"]
    SCHEMAS --> GRAPH["LangGraph StateGraph + ScoutState + MemorySaver (src/talent_scout/graph/)"]
    GRAPH --> HITL["Clarify & Plan Review Nodes (ask_clarification, review_plan)"]
    GRAPH --> PLAN["Search Planning Node (plan_search)"]
    GRAPH --> FETCH["Fetch Agent + ToolNode + Fallback (fetch_agent, search_jobs, fallback_search)"]
    FETCH --> ADZUNA["AdzunaClient (src/talent_scout/integrations/adzuna.py)"]
    GRAPH --> PROC["Process & Broaden Nodes (process_postings, broaden_search)"]
    PROC --> SERVICES1["Dedupe & Relevance Services (dedupe.py, relevance.py)"]
    GRAPH --> ANALYSE["Parallel Batch Extraction & Metrics (extract_batch via Send, compute_metrics)"]
    ANALYSE --> LLM["Gemini Integration (src/talent_scout/integrations/llm.py)"]
    ANALYSE --> FX["Frankfurter FX Client (src/talent_scout/integrations/fx.py)"]
    ANALYSE --> SERVICES2["Demand, Salary, Skills & Confidence Services"]
    GRAPH --> BRIEF["Brief Synthesis & Verification (write_brief.py, outlook.py, render.py)"]
    BRIEF --> OUTPUTS["Validated MarketBrief JSON & Markdown Reports"]
```

- **Presentation Layer (`app.py`, `cli.py`, `ui/components.py`):** Validates `HiringRequest` intake, creates per-session `thread_id`s, invokes or streams the compiled graph with `build_run_config(thread_id)`, renders forms for `interrupt()` payloads, and exports JSON/Markdown.
- **Schema & Config Layer (`src/talent_scout/schemas/`, `config.py`, `logging_setup.py`):** Enforces strict Pydantic v2 contracts, centralizes operational limits, and redacts credentials across logs and public URLs.
- **Orchestration Layer (`src/talent_scout/graph/`):** Manages `ScoutState`, conditional routing (`routing.py`), `MemorySaver` checkpointing (`builder.py`), and node execution (`nodes/`).
- **Integration & Service Layer (`integrations/`, `tools/`, `services/`):** Isolates external API calls (`adzuna.py`, `llm.py`, `fx.py`, `search_jobs`) from pure deterministic Python analytics (`dedupe.py`, `relevance.py`, `demand.py`, `salary.py`, `skills.py`, `confidence.py`, `outlook.py`, `render.py`).

---

## 6. LangGraph Workflow

```mermaid
flowchart TD
    START(["START"]) --> ASSESS["assess_request"]
    ASSESS -->|"failure"| END_NODE(["END"])
    ASSESS -->|"pending_questions"| ASK["ask_clarification (interrupt)"]
    ASK --> ASSESS
    ASSESS -->|"clear"| PLAN["plan_search"]
    PLAN --> REVIEW["review_plan (optional interrupt)"]
    REVIEW --> FETCH["fetch_agent"]
    FETCH -->|"tool_calls & rounds < 3"| TOOLS["ToolNode (search_jobs)"]
    TOOLS -->|"needs more rounds"| FETCH
    TOOLS -->|"done"| PROCESS["process_postings"]
    FETCH -->|"no tool_calls / error"| FALLBACK["fallback_search"]
    FALLBACK --> PROCESS
    PROCESS -->|"failure"| END_NODE
    PROCESS -->|"relevant < min & retries < 2"| BROADEN["broaden_search"]
    BROADEN --> FETCH
    PROCESS -->|"0 relevant & retries exhausted"| METRICS["compute_metrics"]
    PROCESS -->|"sufficient / retries exhausted"| SEND["extract_batch (Send batches of 50)"]
    SEND --> METRICS
    METRICS --> WRITE["write_brief"]
    WRITE --> END_NODE
```

Conditional edges in `src/talent_scout/graph/routing.py` govern all branching:
- **`route_clarity`:** Routes to `__end__` on `failure`, `ask_clarification` when `pending_questions` is non-empty, or `plan_search` when clear.
- **`route_fetch` & `route_tools`:** Manage the tool-calling loop up to `MAX_TOOL_ROUNDS = 3`, falling back to `fallback_search` if the model fails or emits no valid tool calls.
- **`route_postings`:** Routes to `broaden_search` when `len(relevant) < min_relevant_postings` and `retry_count < MAX_BROADEN_RETRIES` (2); otherwise routes to `compute_metrics` (if 0 postings) or fans out disjoint `Send("extract_batch", ...)` slices.

Because `ask_clarification` and `review_plan` sit in dedicated nodes after upstream LLM nodes have already committed to checkpointed state, resuming with `Command(resume=...)` continues from the paused node on the same `thread_id` without restarting the workflow.

---

## 7. Human-in-the-Loop Architecture

```mermaid
sequenceDiagram
    participant U as User (UI / CLI)
    participant A as App / CLI (thread_id)
    participant G as StateGraph + MemorySaver
    participant L as Gemini (assess_request)

    U->>A: Submit HiringRequest (e.g. Role="Engineer", Location="Texas")
    A->>G: invoke/stream({"request": req}, config(thread_id))
    G->>L: assess_request
    L-->>G: is_clear=False, 2 questions
    G->>G: ask_clarification -> interrupt(ClarificationRequest)
    G-->>A: __interrupt__ payload saved in MemorySaver
    A-->>U: Render 1-3 questions (e.g. specialization, city)
    U->>A: Submit answers ("Software", "Austin")
    A->>G: invoke/stream(Command(resume={"answers": ...}), config(thread_id))
    G->>G: ask_clarification appends QA to qa_log, increments clarification_round
    G->>L: assess_request (with qa_log) -> normalized="Software Engineer, Austin"
    G->>G: plan_search -> review_plan -> fetch_agent -> ... -> write_brief
    G-->>A: Final MarketBrief (JSON + Markdown)
```

- **Ambiguity Detection:** `assess_request` uses `CLARITY_SYSTEM` (`prompts.py`) to detect broad roles (`"Engineer"`, `"Manager"`) or multi-city regions (`"Texas"`) while never asking about optional fields (`seniority`, `work_mode`, `currency`). Clear requests (`"Data Analyst, Bangalore"`) skip `ask_clarification` immediately.
- **Vague Answers & Round Cap:** `MAX_CLARIFICATION_ROUNDS = 2` prevents infinite clarification loops; if a user gives vague answers (`"any"`, `"not sure"`) or reaches round 2, the agent selects a documented default and records it in `assumptions`.
- **Optional Plan Review (`review_plan`):** When enabled (`--review-plan` in CLI or **Review search plan before searching** in Streamlit), the graph pauses after `plan_search` so the user can approve or edit `title_variants` (1–8) and `where` (including blank for country-wide search).

---

## 8. Graph State Design

`ScoutState` (`src/talent_scout/graph/state.py`) is a `TypedDict(total=False)` persisted via `MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_CHECKPOINT_MODELS))`:

| State field | Data stored | Purpose | Reducer / behavior |
|---|---|---|---|
| `request` | `HiringRequest` | Raw user intake parameters | Overwrite |
| `normalized` | `NormalizedRequest` | Resolved role, city, country code, label | Overwrite |
| `pending_questions` | `list[ClarificationQuestion]` | Questions for current clarification round | Overwrite (cleared after answers) |
| `clarification_round` | `int` | Completed clarification rounds (`0..2`) | Overwrite |
| `qa_log` | `list[QA]` | Full Q&A audit trail | `operator.add` |
| `assumptions` | `list[str]` | Assumptions made during clarity/plan/FX | `operator.add` |
| `review_plan` | `bool` | Whether `review_plan` pauses | Overwrite |
| `plan` | `SearchPlan` | Active queries, broader titles, filters, target | Overwrite |
| `messages` | `list[AnyMessage]` | Tool-calling conversation history | `add_messages` (cleared on broaden via `RemoveMessage(REMOVE_ALL_MESSAGES)`) |
| `tool_rounds` | `int` | Tool rounds used in current fetch pass | Overwrite (reset to `0` on broaden) |
| `fallback_results` | `list[SearchResult]` | Direct `search_jobs` artifacts if model skipped tools | Overwrite |
| `raw_postings` | `list[JobPosting]` | Unique-ID postings accumulated across attempts | Overwrite (merged by `merge_by_id`) |
| `relevant_postings` | `list[JobPosting]` | Deduplicated, relevance-filtered postings (capped at `target_postings`) | Overwrite |
| `duplicates_removed` | `int` | Fingerprint duplicates collapsed | Overwrite |
| `api_total` | `int \| None` | Maximum healthy single-query Adzuna match count | Overwrite |
| `retry_count` | `int` | Broaden retries executed (`0..2`) | Overwrite |
| `search_attempts` | `list[SearchAttempt]` | Query & cumulative-count log per attempt | `operator.add` |
| `extractions` | `list[PostingSkills]` | Verified per-posting extracted skills | `operator.add` |
| `batch_errors` | `list[str]` | Batch-level extraction errors | `operator.add` |
| `errors` | `list[str]` | Non-fatal fetch/tool errors | `operator.add` |
| `metrics` | `MarketMetrics` | Deterministic demand, salary, and skill metrics | Overwrite |
| `brief` | `MarketBrief` | Final Pydantic brief | Overwrite |
| `brief_markdown` | `str` | Rendered Markdown report | Overwrite |
| `failure` | `str` | Terminal failure message (routes to `END`) | Overwrite |

---

## 9. Job Search and Data Collection

- **Adzuna Client (`src/talent_scout/integrations/adzuna.py`):** Queries `https://api.adzuna.com/v1/api/jobs/{country}/search/{page}` across 19 `SUPPORTED_COUNTRIES` (`gb`, `us`, `in`, `ca`, `au`, `nz`, `sg`, `za`, `br`, `mx`, `pl`, `ch`, `at`, `be`, `de`, `es`, `fr`, `it`, `nl`) with `results_per_page=50`, `sort_by="date"`, `max_days_old` (`1..90`), optional `where`, and optional `distance` (`0..300` km).
- **Rate Limits & Retries:** Thread-safe sliding-window `RateLimiter` (`ADZUNA_MAX_PER_MINUTE=25`, `ADZUNA_MAX_PER_DAY=250`) plus Tenacity retries (`ADZUNA_MAX_ATTEMPTS=3`) on `429`, `5xx`, and timeouts (`ADZUNA_TIMEOUT_SECONDS=15.0`), honoring `Retry-After` up to 30s.
- **Deduplication (`dedupe.py`):** `merge_by_id()` merges overlapping queries by `id`, then `dedupe_postings()` collapses fingerprint duplicates (`title | normalized_company | location | first 100 chars of description`), keeping the posting with disclosed salary and newest timestamp.
- **Relevance Filtering (`relevance.py`):** Matches significant title tokens (expanding `sr`→`senior`, `jr`→`junior`), enforces `exclude_terms`, and skips single-word generic active titles when a multi-word role is active.
- **Controlled Broadening (`process.py`):** Capped at `MAX_BROADEN_RETRIES = 2`. Retry 1 adds multi-word `broader_titles` and widens `max_days_old >= 60`, `distance_km >= 75`; retry 2 strips seniority/work-mode modifiers and switches to `broader_where`.

---

## 10. Market Analysis Engine

### A. Demand and Volume (`services/demand.py`)
Computes `collected` (`len(raw_postings)`), `duplicates_removed`, `relevant_postings`, `api_reported_matches` (max healthy single-query Adzuna count), `unique_employers` (excluding unnamed postings), top 10 `EmployerCount` records with `posting_ids`, 7-day / 30-day recency counts, and `median_age_days`.

### B. Compensation Analysis (`services/salary.py` & `integrations/fx.py`)
- Excludes `salary_is_predicted` (`!= False`) postings and postings citing an explicit currency different from `source_currency` (never mixing raw INR and USD values).
- Normalizes hourly (`× 2080`), monthly (`× 12`), and annual (`× 1`) pay using explicit period cues near matching salary bounds. Under `ADZUNA_SALARY_PERIOD=unconfirmed` (default), salaries without explicit period cues are excluded as `ambiguous_period_excluded`.
- Enforces currency plausibility bounds (`_PLAUSIBILITY_BOUNDS`), converts currencies via Frankfurter (`https://api.frankfurter.dev/v1/latest`, cached in `_FX_CACHE`, rejecting JSON booleans), and requires `usable_count >= 5` before computing P25, median, and P75 (`statistics.quantiles(..., method="inclusive")`). If FX fails, salaries remain in `source_currency` with an explicit note.

### C. Skills Intelligence (`services/skills.py` & `nodes/analyse.py`)
- Gemini (`EXTRACTION_SYSTEM`) extracts 1–3 word canonical skills from `<ads>` snippets (`[:600]` chars).
- `filter_hallucinated_skills()` rejects generic action verbs/duty clauses (`"developing"`, `"working"`, `"designing software applications"`) and verifies literal word-boundary presence in the posting's `title + description` (case-sensitive for `Go` and `R`).
- `aggregate_skills()` normalizes spelling variants (`"Postgres"` → `"PostgreSQL"`, `"PowerBI"` → `"Power BI"`, etc.), counts each skill **at most once per posting**, and returns the top 15 `SkillStat` records with `count`, `share`, and `posting_ids`.

---

## 11. Batch Processing and Scalability

```mermaid
flowchart LR
    REL["relevant_postings (up to 500)"] --> SPLIT["route_postings slices into BATCH_SIZE=50"]
    SPLIT --> S1["Send extract_batch #0 (0..49)"]
    SPLIT --> S2["Send extract_batch #1 (50..99)"]
    SPLIT --> SN["Send extract_batch #k (max_concurrency=3)"]
    S1 --> MERGE["ScoutState reducers: extractions + batch_errors"]
    S2 --> MERGE
    SN --> MERGE
    MERGE --> COMP["compute_metrics -> MarketMetrics"]
```

- When `relevant_postings` exceeds 200 (up to `MAX_POSTINGS = 500`), `route_postings()` fans out disjoint slices of `BATCH_SIZE = 50` via LangGraph `Send("extract_batch", ...)`.
- `build_run_config(thread_id)` (`src/talent_scout/config.py`) sets `"max_concurrency": MAX_CONCURRENCY` (`3`) in both `app.py` and `cli.py`, limiting concurrent Gemini batch calls.
- If a batch fails, `extract_batch` records the redacted error in `batch_errors` without crashing the run, and `skills_confidence` caps confidence at `Medium`.

---

## 12. Confidence Scoring and Hiring Outlook

- **Confidence Thresholds (`services/confidence.py`):**
  - Base thresholds: `n >= 50` → `High`; `20 <= n < 50` → `Medium`; `n < 20` → `Low`.
  - Any insight with `relevant_postings < 30` is forced to `Low`.
  - Salary confidence is capped at `Medium` if `disclosure_rate < 20%` or `IQR / median > 0.5`.
  - Skills confidence is capped at `Medium` if `coverage < 60%` or `failed_batches > 0`.
- **Hiring Outlook (`services/outlook.py`):**
  - Returns `Competitive` (`Low`) if `relevant < 10`, `unique_employers < 5`, or top employer share `> 50%`.
  - Otherwise: `Hard to fill` if `relevant >= 100 and unique_employers >= 40`; `Competitive` if `unique_employers >= 15`; `Favourable` otherwise (confidence capped at `Medium` since job ads omit candidate-supply data).

---

## 13. Structured Output and Report Generation

- Structured-output LLM nodes (`assess_request`, `plan_search`, `extract_batch`, `write_brief`) use `.with_structured_output(schema)` with `.with_retry(stop_after_attempt=2)` and `.with_fallbacks([fallback])` (`structured()` in `integrations/llm.py`), while `fetch_agent` uses `tool_model()` (`bind_tools` + `ChatGoogleGenerativeAI(max_retries=2)` + `.with_fallbacks(...)`).
- `build_facts()` builds deterministic `Fact` objects before calling `BriefNarrative`.
- `verify_narrative_numbers()` validates that every number in LLM-generated `summary` and `insights` matches the deterministic `Fact` numbers; on any mismatch or LLM failure, deterministic templates are used instead.
- Final outputs conform to `MarketBrief` (`schemas/brief.py`) and render to Markdown (`services/render.py`).

Representative JSON shape (synthetic placeholders):
```json
{
  "role": "Data Analyst",
  "location": "Bangalore, India",
  "status": "complete",
  "summary": "Synthetic example summary.",
  "hiring_outlook": {"rating": "Competitive", "reason": "...", "confidence": "Medium"},
  "metrics": {"demand": {"...": "..."}, "salary": {"...": "..."}, "skills": {"...": "..."}},
  "insights": [{"metric_id": "demand.volume", "confidence": "High", "supporting_postings": 50, "evidence_posting_ids": ["..."]}],
  "recommendations": {"job_title": "Data Analyst", "salary_band": null, "top_skills": ["SQL", "Python"]},
  "run_notes": {"questions_asked": [], "search_attempts": [], "assumptions": [], "limitations": [], "errors": []},
  "evidence": [{"id": "...", "title": "...", "url": "https://www.adzuna.in/details/..."}]
}
```

---

## 14. Sample Runs

Two live sample runs are committed under `samples/` (each containing `brief.json`, `brief.md`, `request.json`, and `questions.json`):

1. **Clear Request (`Data Analyst`, `Bangalore, India`, `mid`, `hybrid`, `INR`):**
   - Files: [brief.json](samples/clear_data_analyst_bangalore/brief.json) · [brief.md](samples/clear_data_analyst_bangalore/brief.md) · [request.json](samples/clear_data_analyst_bangalore/request.json) · [questions.json](samples/clear_data_analyst_bangalore/questions.json)
   - Behavior: Skips clarification (`questions.json` = `[]`), broadens twice to strip `mid`/`hybrid` modifiers, and finishes with `status: "complete"`, `50` relevant postings (`215` collected, `377` `api_reported_matches`) across `42` employers, `Competitive (Medium)` outlook, `6%` (`3/50`) disclosed INR pay, and top skills `SQL (6)`, `ETL (3)`, `Python (3)`.

2. **Ambiguous Request (`Engineer`, `Texas` → clarified to `"Software"`, `"Austin"`):**
   - Files: [brief.json](samples/ambiguous_engineer_texas/brief.json) · [brief.md](samples/ambiguous_engineer_texas/brief.md) · [request.json](samples/ambiguous_engineer_texas/request.json) · [questions.json](samples/ambiguous_engineer_texas/questions.json)
   - Behavior: Pauses via `interrupt()` with 2 questions (`[q1]` type of engineer, `[q2]` Texas city), resumes on the same thread, and finishes with `status: "complete"`, `103` relevant postings (`294` collected, `1178` `api_reported_matches`) across `56` employers, `Hard to fill (Medium)` outlook, `30.1%` (`31/103`) disclosed USD pay, and top skills `Java (9)`, `TypeScript (6)`, `.NET (5)`.

*(Sample metrics reflect live Adzuna snapshots at generation time and are not static guarantees.)*

---

## 15. Project Structure

```text
.
├── app.py                     # Streamlit entry point (session state, HITL forms, downloads)
├── cli.py                     # CLI entry point (interrupt/resume + --out export)
├── pyproject.toml             # Package metadata, dependencies, pytest config (-m 'not live')
├── requirements.txt           # Direct runtime & test dependencies
├── requirements.lock          # Pinned environment lockfile
├── .env.example               # Placeholder environment variable template
├── .gitignore                 # Excludes .env, .venv/, caches, *.pdf, *.log
├── README.md                  # Project documentation
├── WRITEUP.md                 # 1-page architecture & evaluation write-up
├── src/talent_scout/
│   ├── config.py              # Settings, operational limits, build_run_config, SUPPORTED_COUNTRIES
│   ├── logging_setup.py       # SecretRedactingFilter, redact_secrets, sanitize_public_url
│   ├── prompts.py             # Versioned system prompts
│   ├── graph/
│   │   ├── state.py           # ScoutState TypedDict & reducers
│   │   ├── builder.py         # StateGraph wiring & MemorySaver checkpointer
│   │   ├── routing.py         # Conditional edges & Send batch fan-out
│   │   └── nodes/             # clarify.py, plan.py, fetch.py, process.py, analyse.py, write_brief.py
│   ├── integrations/          # adzuna.py, llm.py, fx.py
│   ├── schemas/               # request.py, search.py, posting.py, analysis.py, brief.py
│   ├── services/              # dedupe.py, relevance.py, demand.py, salary.py, skills.py, confidence.py, outlook.py, render.py
│   └── tools/jobs.py          # @tool search_jobs
├── ui/components.py           # Streamlit forms, progress labels, brief & download rendering
├── samples/                   # Committed clear & ambiguous sample outputs
└── tests/                     # conftest.py, offline fixtures, unit/, integration/
```

---

## 16. Installation and Setup

### Prerequisites
- Python `>=3.11` (developed and verified on `3.12.0`)
- Git
- Adzuna API credentials (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`) from [developer.adzuna.com](https://developer.adzuna.com/)
- Google Gemini API key (`GOOGLE_API_KEY`) from [aistudio.google.com](https://aistudio.google.com/)

### Clone and Install

```bash
git clone https://github.com/Shrish2003/Joveo-Assesment.git
cd Joveo-Assesment
python -m venv .venv
```

Activate the virtual environment:
- **Windows PowerShell:** `.\.venv\Scripts\Activate.ps1` *(if blocked, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`)*
- **macOS / Linux:** `source .venv/bin/activate`

Install dependencies and the editable package:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Environment Configuration

```bash
cp .env.example .env   # PowerShell: Copy-Item .env.example .env
```

Edit `.env` locally with your real credentials (never commit `.env`):

| Variable | Purpose | Required / Optional | Example placeholder |
|---|---|---|---|
| `ADZUNA_APP_ID` | Adzuna application ID | Required | `your_adzuna_app_id_here` |
| `ADZUNA_APP_KEY` | Adzuna secret API key | Required | `your_adzuna_app_key_here` |
| `GOOGLE_API_KEY` | Google Gemini API key | Required | `your_google_api_key_here` |
| `LLM_MODEL` | Primary Gemini model | Optional (default `gemini-3.5-flash-lite`) | `gemini-3.5-flash-lite` |
| `LLM_FALLBACK_MODEL` | Fallback Gemini model | Optional (default `gemini-3.8-flash`) | `gemini-3.8-flash` |
| `ADZUNA_SALARY_PERIOD` | Pay-period convention (`unconfirmed` or `annual`) | Optional (default `unconfirmed`) | `unconfirmed` |
| `MIN_RELEVANT_POSTINGS` | Broaden threshold | Optional (default `30`) | `30` |
| `TARGET_POSTINGS` | Default posting cap (`30..500`) | Optional (default `150`) | `150` |
| `BATCH_SIZE` | `Send` extraction batch size | Optional (default `50`) | `50` |
| `ADZUNA_MAX_PER_MINUTE` | Client per-minute limit | Optional (default `25`) | `25` |
| `ADZUNA_MAX_PER_DAY` | Client daily limit | Optional (default `250`) | `250` |
| `LOG_LEVEL` | Python logging level | Optional (default `INFO`) | `INFO` |

---

## 17. Running the Application

### Streamlit UI
```bash
streamlit run app.py
```
Open `http://localhost:8501`. Use the sidebar to load presets (**Example: Clear**, **Example: Ambiguous**) or enter custom inputs, optionally check **Review search plan before searching**, submit, answer any clarification questions, inspect charts and evidence links, download `market_brief.json` / `market_brief.md`, or click **New Request / Reset**.

### CLI
Inspect supported flags with `python cli.py --help` (`--role`, `--location`, `--seniority {any,entry,mid,senior,lead}`, `--work-mode {any,remote,hybrid,onsite}`, `--currency`, `--target`, `--review-plan`, `--out`):

```bash
# Clear hiring request with INR target currency and file export
python cli.py --role "Data Analyst" --location "Bangalore, India" --seniority mid --work-mode hybrid --currency INR --target 150 --out samples/my_clear_run

# Ambiguous hiring request (pauses interactively in terminal)
python cli.py --role "Engineer" --location "Texas" --out samples/my_ambiguous_run
```

---

## 18. Output Files

- **Streamlit Downloads:** `market_brief.json` and `market_brief.md`
- **CLI `--out <dir>` Exports:** `brief.json`, `brief.md`, `request.json`, and `questions.json`
- **Reading Results:** Check `status` (`complete` vs `limited_data`), `hiring_outlook` + `confidence`, `metrics` (`demand`, `salary`, `skills`), `insights` (each with `confidence` and `evidence_posting_ids`), and `run_notes` (`questions_asked`, `search_attempts`, `assumptions`, `limitations`, `errors`). When `salary.usable_count < 5`, quartiles remain `None` rather than extrapolating.

---

## 19. Error Handling and Edge Cases

| Case | Implemented Handling |
|---|---|
| `>200` postings | Disjoint `Send` batches (`BATCH_SIZE=50`, `MAX_CONCURRENCY=3`, up to `MAX_POSTINGS=500`) |
| Niche role / small location | Broadens up to `MAX_BROADEN_RETRIES=2` and continues honestly (`limited_data` if `<30`) |
| Vague request / vague answer | Up to `MAX_CLARIFICATION_ROUNDS=2` via `interrupt()`; vague answers resolve with logged assumptions |
| Blank `role` and `location` | Blocked in UI and short-circuited in `assess_request` without calling Gemini |
| Missing / hourly / annual / mixed salary | Predicted & explicit mismatched currencies excluded; period cues normalized; `unconfirmed` excludes ambiguous periods |
| Adzuna `429` / timeout / `5xx` / empty | Tenacity 3-attempt `Retry-After` backoff; healthy empty search proceeds to `write_brief`; total failure sets `failure` + UI `Retry` |
| Malformed LLM / batch / FX failure | Primary retry + fallback model (`llm.py`), `batch_errors` tracking, deterministic brief templates, local-currency FX fallback |

---

## 20. Testing

`pyproject.toml` configures `addopts = "-m 'not live'"`, so `pytest` runs exclusively offline using `respx` HTTP mocks, deterministic fake LLMs, saved Adzuna fixtures, and Streamlit `AppTest` (no live API calls):

```bash
pytest -v
```

Latest verified offline suite result: **`86 passed in 25.58s`** across:
- **Unit tests (`tests/unit/`):** `test_schemas.py` (`T-01`), `test_adzuna.py` (`T-02`, `T-03`, `AUD-012`, `429` exhaustion), `test_processing.py` (`T-04`, `T-05`, `T-10`, `AUD-010`), `test_analysis.py` (`T-06`, `T-07`, `T-33`–`T-35`, `AUD-004`, `AUD-013`, `AUD-014`, mixed-currency/FX bool), `test_brief.py` (`T-09`, `T-11`, `T-12`, `T-37`, `T-38`, `AUD-011`, `MTA-006`), `test_llm_aud006.py` (`AUD-006`), `test_security_aud002.py` (`AUD-002`).
- **Integration tests (`tests/integration/`):** `test_graph_s3.py`–`test_graph_s6.py` (checkpointing, `interrupt()`/`Command(resume=)`, broadening, `Send`, `MAX_CONCURRENCY=3`, narrative verification, CLI `--out`) and `test_ui_s7.py` (Streamlit `AppTest` `T-29`, `AUD-005`, `AUD-007`, `AUD-015`, `MTA-008`).

---

## 21. Security and Credential Management

- Credentials (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `GOOGLE_API_KEY`) are loaded strictly from environment variables / `.env`; `.env` and `.env.*` are excluded in `.gitignore` while `.env.example` contains placeholders only.
- `SecretRedactingFilter` (`logging_setup.py`) attaches to root loggers and suppresses verbose `httpx`/`httpcore` logs so Adzuna query-param credentials are never logged.
- `redact_secrets()` scrubs error strings before UI display (`app.py`), and `sanitize_public_url()` enforces `http(s)://` and strips `app_id`, `app_key`, `api_key`, `key`, `token`, `secret`, and `utm_source` from all stored and displayed evidence URLs.

---

## 22. Known Limitations

- **Snippet-only job descriptions:** Adzuna returns ~500-character snippets, so skill frequencies are lower bounds.
- **Sparse & unconfirmed salaries:** Disclosed pay rates can be low (e.g., 6% in Bangalore Data Analyst), and `ADZUNA_SALARY_PERIOD=unconfirmed` excludes postings lacking explicit period cues.
- **Demand-only hiring outlook:** Outlook reflects advertised posting volume and employer counts without candidate-supply or application-rate data.
- **In-memory checkpointing:** `MemorySaver` stores thread state in process memory; restarting the server clears active threads.
- **Not deployed / no cross-session memory:** No public cloud deployment or LangGraph `Store` long-term memory is configured.

---

## 23. Future Improvements

- Persistent SQLite/PostgreSQL LangGraph checkpointer and `Store` for user currency/target defaults.
- Full-text job-description enrichment and supply-side talent pool signals.
- Persistent HTTP connection pooling in `AdzunaClient`, TTL-bounded caches, and observability/tracing dashboards.

---

## 24. Assessment Alignment

| Assessment requirement | Implementation |
|---|---|
| LangGraph `StateGraph` | `build_graph()` in `src/talent_scout/graph/builder.py` |
| Typed state | `ScoutState` in `src/talent_scout/graph/state.py` |
| Human-in-the-loop | `interrupt()` in `ask_clarification` / `review_plan`; `Command(resume=...)` in `app.py` / `cli.py` |
| Checkpointer | `MemorySaver` + `JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_CHECKPOINT_MODELS)` |
| Conditional routing | `route_clarity`, `route_fetch`, `route_tools`, `route_postings` in `routing.py` |
| LangChain jobs tool | `@tool(response_format="content_and_artifact")` `search_jobs` in `tools/jobs.py` + `ToolNode` |
| Structured output | Pydantic v2 models (`schemas/*.py`) + `.with_structured_output()` |
| Parallel analysis (`RC-04`) | `Send("extract_batch", ...)` with `BATCH_SIZE=50`, `MAX_CONCURRENCY=3` |
| JSON and Markdown | `MarketBrief` JSON + `render_markdown()` |
| Optional extras | Streamlit UI (`RC-01`), Plan Review (`RC-03`), Retry/Fallback (`RC-05`); `RC-02` & `ST-01` omitted |

---

## 25. Conclusion

Talent Market Scout Agent demonstrates a structured, fault-tolerant agentic workflow: explicit LangGraph orchestration, true same-thread human-in-the-loop interruption, model-driven `@tool` execution with deterministic fallbacks, Pydantic-enforced LLM boundaries, Python-computed evidence-backed analytics, and reproducible CLI/UI execution.
