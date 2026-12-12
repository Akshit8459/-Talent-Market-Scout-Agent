# Talent Market Scout Agent — File-by-File Tasks & Testing Checklist

Each file is implemented and tested incrementally.

---

## Phase 1: Core State, Config & Tooling

- [x] **`.gitignore`, `.env.example`, `pyproject.toml`**
  - *Purpose:* Repo hygiene, environment variable template, and pinned dependencies (`langgraph>=1.2.0`, `pydantic>=2.10.0`, `httpx`, `tenacity`, `numpy`, `streamlit`, `pytest`).

- [x] **`src/scout/__init__.py` & `src/scout/config.py`**
  - *What it does:* Defines global constants (`MAX_HTTP_REQUESTS=8`, `MIN_POSTINGS=15`, `MAX_RETRIES=2`, `BATCH_SIZE=40`, `MAX_CONCURRENCY=4`, `OFFLINE_MODE`, `ENABLE_PLAN_APPROVAL`) and the LLM provider factory (`get_llm()`).
  - *Test:* Verify `config.py` loads `.env` cleanly and `get_llm()` initializes without error.

- [x] **`src/scout/state.py`**
  - *What it does:* Defines all Pydantic v2 schemas (`ParsedIntent`, `SearchPlan`, `SalaryNormalization`, `JobPosting`, `EvidenceReference`, `BatchInput`, `BatchAnalysis`, `PercentileBand`, `CompensationStats`, `MarketInsight`, `MarketBrief`, `RunNotes`) with cross-field `model_validator`s, plus `ScoutState` `TypedDict` (including `messages: Annotated[list[AnyMessage], add_messages]`).
  - *Test:* Unit-check schema instantiation and validator rejections (`p25 > median`, `recent > total`).

- [x] **`src/scout/tools/adzuna.py` & `fixtures/`**
  - *What it does:* Implements `@tool search_jobs` with Adzuna REST API integration, atomic thread-scoped HTTP budget counter (`MAX_HTTP_REQUESTS=8`), `tenacity` exponential backoff on `429`/timeouts, fast-fail on `401`/`403`, and `OFFLINE_MODE=true` deterministic fixture loading (`clear_bangalore.json`, `ambiguous_texas.json`, `large_250_postings.json`).
  - *Test:* Verify offline fixture loading and hard budget cap enforcement.

---

## Phase 2: Graph Nodes (Intake -> Fetch)

- [ ] **`src/scout/nodes/intake.py`**
  - *What it does:* `intake_node` uses `llm.with_structured_output(ParsedIntent).with_retry(stop_after_attempt=3)` to extract role, location, seniority, work mode, employment type, currency, and ambiguity flags.
  - *Test:* Verify structured extraction on clear and ambiguous prompts.

- [ ] **`src/scout/nodes/validate_request.py`**
  - *What it does:* `validate_request_node` applies deterministic ambiguity rules (generic roles like `"Engineer"`, broad regions like `"Texas"`), prepares 1–3 `pending_questions`, and enforces `clarification_rounds < 1` (applying documented defaults on round 1). Includes `route_after_validation`.
  - *Test:* Verify clear skip, ambiguous flag, and vague-answer default resolution.

- [ ] **`src/scout/nodes/clarify.py`**
  - *What it does:* `clarify_node` calls `interrupt({"type": "clarification", "questions": pending_questions})` on line 1 (zero pre-interrupt side effects), validates resume payloads via `validate_answers()`, merges `clarification_qa` idempotently by question key, and increments `clarification_rounds`.
  - *Test:* Run `tests/test_hitl_resume.py` (Cases 1–6).

- [ ] **`src/scout/nodes/planner.py`**
  - *What it does:* `plan_search_node` generates `SearchPlan` using a deterministic broadening ladder (`attempt 0 -> 1 -> 2` expanding title variants, location scope, and `days_back` `30 -> 60 -> 90`). Includes optional `approve_plan_node` HITL pause when `ENABLE_PLAN_APPROVAL=true`.
  - *Test:* Verify broadening ladder parameters per attempt.

- [ ] **`src/scout/nodes/fetcher.py`**
  - *What it does:* `fetch_agent_node` invokes `llm.bind_tools([search_jobs])` and slices `tool_calls` to `MAX_HTTP_REQUESTS - http_requests_used` before returning `AIMessage`. Pairs with LangGraph `ToolNode`.
  - *Test:* Run `tests/test_search_and_budget.py` (Cases 7–10).

---

## Phase 3: Deterministic Analytics & Map-Reduce

- [ ] **`src/scout/utils/relevance.py`**
  - *What it does:* 5-dimension deterministic relevance scorer (`[0.0, 1.0]`) with title hard-gate and `< 0.50` exclusion.
  - *Test:* Verify scoring weights and hard-gate rejection.

- [ ] **`src/scout/utils/dedupe.py`**
  - *What it does:* Primary `id` + secondary `(norm_title, norm_company, norm_location)` hash deduplication.
  - *Test:* Verify duplicate removal across overlapping pages.

- [ ] **`src/scout/utils/salary.py`**
  - *What it does:* Per-posting `SalaryNormalization`, period annualization (`hourly * 2080`, `monthly * 12`), static FX conversion, USD plausibility bounds (`$5k–$1.5M`), contractor separation, and `numpy.percentile` min/max/midpoint calculations.
  - *Test:* Verify missing, hourly, monthly, FX, and contractor handling.

- [ ] **`src/scout/utils/skills.py`**
  - *What it does:* Deterministic alias canonicalization (`"Postgres" -> "PostgreSQL"`, `"K8s" -> "Kubernetes"`) and per-posting `set()` deduplication.
  - *Test:* Verify no skill is counted more than once per posting.

- [ ] **`src/scout/nodes/normalizer.py` & `src/scout/nodes/evidence_gate.py`**
  - *What it does:* `normalize_filter_dedupe_node` runs parse -> relevance -> dedupe. `validate_evidence_node` + `empty_evidence_node` + `route_after_evidence` manage retry/exhaustion/empty-evidence routing.
  - *Test:* Verify sparse-market retry and zero-posting fallback.

- [ ] **`src/scout/nodes/analyzer.py` & `src/scout/nodes/aggregator.py`**
  - *What it does:* `fan_out_batches` slices `deduped_postings` into disjoint chunks (`<= 40`) via `Send()`. `analyze_batch_node` extracts per-posting skills. `aggregate_evidence_node` merges results in pure Python and assigns per-insight confidence (`High`/`Medium`/`Low`).
  - *Test:* Run `tests/test_analytics.py` (Cases 11–13).

---

## Phase 4: Brief Generation, Provenance & Entrypoints

- [ ] **`src/scout/utils/provenance.py` & `src/scout/utils/renderer.py`**
  - *What it does:* `provenance.py` audits every `EvidenceReference` and `supporting_posting_ids` against `deduped_postings`. `renderer.py` exports `brief.json` and sanitized client-ready `brief.md`.
  - *Test:* Run `tests/test_provenance.py` (Case 14).

- [ ] **`src/scout/nodes/brief_generator.py`**
  - *What it does:* `generate_brief_node` produces `MarketBrief` via structured LLM output, runs `provenance.py`, and falls back to a deterministic template if LLM retries fail.
  - *Test:* Verify structured brief output and template fallback.

- [ ] **`src/scout/graph.py`**
  - *What it does:* Wires all 11 nodes, `ToolNode`, 3 conditional gates, `Send` map-reduce (`max_concurrency=4`), and `InMemorySaver`.
  - *Test:* Run full `pytest -v` (all 14 tests).

- [ ] **`main.py`, `app.py`, `samples/`, `docs/architecture_writeup.md`**
  - *What it does:* Interactive CLI runner (`main.py`), minimal Streamlit UI (`app.py`), live Adzuna sample runs (`samples/`), and 1-page architecture writeup.
  - *Test:* Execute live Adzuna runs for `"Data Analyst, Bangalore"` and `"Engineer, Texas"`.
