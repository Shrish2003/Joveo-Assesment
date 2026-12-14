# Joveo Talent Market Scout Agent — Technical Write-Up

## 1. Architecture & State Design

The agent uses an explicit `langgraph.graph.StateGraph` (`ScoutState`) rather than an autonomous ReAct loop. Separating LLM judgment (clarity, planning, skill extraction, narrative) from deterministic Python metrics (dedupe, relevance, salary/FX, demand, confidence, outlook) ensures every number is code-computed and traceable to Adzuna IDs.

```mermaid
flowchart LR
    S([START]) --> A[assess_request]
    A -->|ambiguous| Q[ask_clarification] --> A
    A -->|clear| P[plan_search] --> R[review_plan] --> F[fetch_agent]
    F -->|tool call| T[tools] --> F
    F -->|fallback| FB[fallback_search] --> PR[process_postings]
    T --> PR
    PR -->|broaden ≤2| B[broaden_search] --> F
    PR -->|sufficient| E[extract_batch via Send] --> C[compute_metrics] --> W[write_brief] --> END([END])
    PR -->|0 postings| C
```

`ScoutState` holds `HiringRequest`, `NormalizedRequest`, `qa_log`, `SearchPlan`, `search_attempts`, `raw_postings`, `relevant_postings`, `MarketMetrics`, and `MarketBrief`. Accumulators (`qa_log`, `search_attempts`, `extractions`, `errors`, `assumptions`) use `operator.add` reducers so retries and parallel `Send` batches (`BATCH_SIZE = 50`, `MAX_CONCURRENCY = 3`) merge safely. Gemini calls use Pydantic `with_structured_output`, Tenacity retries, and fallback (`LLM_MODEL` → `LLM_FALLBACK_MODEL`).

## 2. Human-in-the-Loop Pause & Resume

Pauses live in dedicated nodes (`ask_clarification`, `review_plan`) via LangGraph `interrupt()`, compiled with `MemorySaver` and `JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_CHECKPOINT_MODELS)`. Isolating `interrupt()` prevents upstream LLM nodes from re-running when resuming via `Command(resume=...)` on the same `thread_id`.

- **Clarification (`ask_clarification`):** Pauses on ambiguous requests (e.g., `"Engineer"` in `"Texas"`) with 1–3 structured questions for up to `MAX_CLARIFICATION_ROUNDS = 2` rounds.
- **Plan Review (`review_plan`):** Optionally pauses (`--review-plan` or UI checkbox) to approve or edit up to 8 title variants, `where`, and `target_postings` (`30–500`).

## 3. Evaluation & Failure Modes

- **Verification Status:** Offline tests pass (`pytest -q`: **78 passed in 49.58s** across schemas, Adzuna, dedupe, salary/FX/skills/outlook, `Send`/interrupts, secret redaction, and `AppTest`). Live Gemini, Adzuna, and Frankfurter FX passed in Phase 9 (`samples/clear_data_analyst_bangalore/`: 58 postings; `samples/ambiguous_engineer_texas/`: 96 postings). **Unverified:** real Chrome browser UI (`T-29` `BLOCKED` on `DevToolsActivePort` `ENOENT`), clean-clone setup (`T-31`), and live 3-pair test (`T-28`).
- **Known Failure Modes:** (1) **Snippet-only descriptions** (~500 chars from Adzuna) understate skill percentages; (2) **Title-rule relevance** uses token/negative guards rather than semantic matching; (3) **Sparse/predicted salaries** (5% disclosure in Bangalore Data Analyst; predicted pay excluded from disclosed bands); (4) **Unconfirmed pay periods** (`ADZUNA_SALARY_PERIOD=unconfirmed` excludes ambiguous periods); (5) **Demand-only outlook** uses provisional thresholds without candidate supply data.

## 4. What's Next

1. **Full-text descriptions** from an additional ATS/job-board source to improve skill recall.
2. **Supply-side signals** (candidate pool/applicant ratios) to calibrate outlook beyond demand-only metrics.
3. **Persistent checkpointer** (SQLite/PostgreSQL) replacing in-memory `MemorySaver` across restarts.
4. **Saved preferences & final checks:** Persist user defaults, regenerate `samples/` after `AUD-004`/`AUD-009`/`AUD-011`, and complete Chrome `T-29` and clean-clone `T-31`.
