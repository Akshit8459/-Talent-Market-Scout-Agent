# Talent Market Scout Agent — Full Architecture & Implementation Plan

## 1. System Architecture & Design Philosophy

The **Talent Market Scout Agent** is a hybrid deterministic-agentic pipeline built on LangGraph and LangChain that transforms an unstructured hiring request into an auditable, evidence-backed talent market brief (JSON + Markdown). Every claim, salary quartile, employer count, and skill frequency in the final output traces directly to verified job-posting records rather than LLM estimation.

```mermaid
flowchart TB
    subgraph Interface["1. Interface & Persistence Layer"]
        CLI["CLI Runner (main.py)"]
        UI["Minimal Web UI (app.py - Streamlit)"]
        Checkpointer["InMemorySaver Checkpointer\n(Thread-Scoped State Snapshots)"]
        Store["InMemoryStore (Optional)\n(Cross-Run Currency Defaults)"]
    end

    subgraph Graph["2. LangGraph StateGraph (11 Nodes + ToolNode)"]
        Intake["1. intake_node\n(LLM Intent Extraction)"]
        ValReq["2. validate_request_node\n(Ambiguity & Field Validation)"]
        Clarify["3. clarify_node\n(Idempotent HITL interrupt)"]
        Planner["4. plan_search_node\n(Query & Broadening Strategy)"]
        ApprovePlan["4b. approve_plan_node [Optional]\n(HITL Search Plan Review)"]
        FetchAgent["5a. fetch_agent_node\n(LLM Tool Decision + Budget Slicer)"]
        Tools["5b. tool_node (ToolNode)\n(Executes @tool search_jobs)"]
        NormFilter["6. normalize_filter_dedupe_node\n(Normalize -> Relevance -> Dedupe)"]
        ValEv["7. validate_evidence_node\n(Sufficiency & Retry Gate)"]
        EmptyEv["7b. empty_evidence_node\n(Zero-Posting Graceful Fallback)"]
        MapWorkers["8. analyze_batch_node (Send API)\n(Parallel Job-Level Extraction)"]
        AggPy["9. aggregate_evidence_node\n(Pure Python Stats, Skills & Confidence)"]
        BriefGen["10. generate_brief_node\n(MarketBrief + Provenance Audit)"]
    end

    subgraph External["3. External Services & Offline Fixtures"]
        LLM["LLM Provider\n(with_structured_output + Retries)"]
        Adzuna["Adzuna REST API\n(GET /v1/api/jobs/{country}/search/{page})"]
        Fixtures["Offline JSON Fixtures\n(Deterministic pytest Suite)"]
    end

    CLI & UI <-->|"invoke() / Command(resume=...)"| Graph
    Graph <--> Checkpointer
    Graph <--> Store

    Intake & Planner & FetchAgent & MapWorkers & BriefGen <--> LLM
    Tools <--> Adzuna
    Tools -.->|"OFFLINE_MODE=true"| Fixtures
    BriefGen --> Deliverables["brief.json + brief.md + run_transcript.txt"]
```

### Strict Architectural Division of Responsibilities

**Agentic LLM Responsibilities (Bounded & Schema-Enforced):**
- Extracting structured hiring fields and ambiguity flags from raw user text (`intake_node`).
- Synthesizing search title variants and relaxation queries (`plan_search_node`).
- Deciding which tool calls and pagination queries to execute (`fetch_agent_node`).
- Extracting unstructured technical skills per individual job description (`analyze_batch_node`).
- Writing the 2–3 sentence executive summary, hiring outlook rationale, and job description recommendations grounded strictly in pre-computed Python facts (`generate_brief_node`).

**Deterministic Python Responsibilities (Zero Hallucination):**
- Request validation, clarification answer validation, and intent revalidation (`validate_request_node`, `clarify_node`).
- Hard HTTP request budget enforcement (`fetch_agent_node`, `@tool search_jobs`).
- Posting normalization, 5-dimension relevance scoring, and composite deduplication (`normalize_filter_dedupe_node`).
- Per-posting FX conversion, annualization (`hourly * 2080`, `monthly * 12`), outlier exclusion, range-based percentiles (`P25`, `P50`, `P75`), per-posting skill deduplication, alias canonicalization, and per-insight confidence assignment (`aggregate_evidence_node`).
- Cross-field Pydantic validation and `posting_id` / URL / timestamp provenance verification (`generate_brief_node`).

---

## 2. Control Flow Graph (CFG) & State Machine Rules

The graph comprises **11 named nodes** (including the optional plan-approval node and empty-evidence node), **1 `ToolNode`**, **3 conditional routing gates**, **2 bounded cycles** (HITL revalidation capped at 1 round; search broadening capped at 2 retries), and **1 bounded map-reduce fan-out** (`Send` API with `max_concurrency=4`).

```mermaid
stateDiagram-v2
    [*] --> intake_node
    intake_node --> validate_request_node

    state "Gate 1: route_after_validation" as G1 <<choice>>
    validate_request_node --> G1
    G1 --> clarify_node : is_ambiguous == True\n& clarification_rounds < 1
    G1 --> plan_search_node : is_ambiguous == False\nOR clarification_rounds >= 1

    clarify_node --> validate_request_node : interrupt() -> Command(resume=answers)\n(clarification_rounds += 1)

    state "Gate 1b: route_after_plan" as G1b <<choice>>
    plan_search_node --> G1b
    G1b --> approve_plan_node : ENABLE_PLAN_APPROVAL == True
    G1b --> fetch_agent_node : ENABLE_PLAN_APPROVAL == False
    approve_plan_node --> fetch_agent_node : interrupt(plan) -> Command(resume=plan)

    state "Bounded Agentic Tool Loop" as ToolLoop {
        [*] --> fetch_agent_node
        fetch_agent_node --> tool_node : tool_calls present\n& http_requests_used < MAX_HTTP_REQUESTS
        tool_node --> fetch_agent_node
        fetch_agent_node --> [*] : no tool_calls\nOR budget exhausted\nOR hard API error
    }

    ToolLoop --> normalize_filter_dedupe_node
    normalize_filter_dedupe_node --> validate_evidence_node

    state "Gate 2: route_after_evidence" as G2 <<choice>>
    validate_evidence_node --> G2
    G2 --> plan_search_node : relevant_count < 15\n& broadening_attempt < 2\n& http_requests_used < MAX_HTTP_REQUESTS
    G2 --> empty_evidence_node : relevant_count == 0\n& (retries exhausted OR budget exhausted)
    G2 --> fan_out_batches : relevant_count >= 15\nOR (relevant_count > 0 & retries/budget exhausted)

    state "Gate 3: Send() Map-Reduce (max_concurrency=4)" as G3 <<fork>>
    fan_out_batches --> G3
    G3 --> analyze_batch_node_1 : Disjoint Batch 1 (<=40 jobs)
    G3 --> analyze_batch_node_2 : Disjoint Batch 2 (<=40 jobs)
    G3 --> analyze_batch_node_N : Disjoint Batch N (<=40 jobs)

    state "Reducer Join" as Join <<join>>
    analyze_batch_node_1 --> Join
    analyze_batch_node_2 --> Join
    analyze_batch_node_N --> Join

    Join --> aggregate_evidence_node
    empty_evidence_node --> aggregate_evidence_node
    aggregate_evidence_node --> generate_brief_node
    generate_brief_node --> [*]
```

### Explicit Exit Conditions & Loop Termination Invariants

| Condition / Failure Mode | Graph Behavior & Exit Path |
|---|---|
| Clear request (e.g., `"Data Analyst, Bangalore"`) | `validate_request_node` sets `is_ambiguous = False`; Gate 1 skips `clarify_node` directly to `plan_search_node`. |
| Ambiguous request + vague user reply (e.g., `"Engineer, Texas"` -> `"any"`) | `clarify_node` increments `clarification_rounds` to `1` and routes back to `validate_request_node`. Because `clarification_rounds >= 1`, Gate 1 applies documented defaults (`Software Engineer`, `Texas` statewide), logs assumptions, and advances to `plan_search_node`. |
| Search broadening exhaustion | `validate_evidence_node` increments `broadening_attempt` (`0 -> 1 -> 2`). Once `broadening_attempt == 2`, Gate 2 never loops back to `plan_search_node`; it sets `search_exhausted = True` and proceeds with whatever postings were found. |
| HTTP budget exhaustion (`MAX_HTTP_REQUESTS = 8`) | Both `fetch_agent_node` and Gate 2 check `http_requests_used < 8`. Once reached, tool calls stop immediately, `limitations` records the budget cap, and existing postings proceed to analysis. |
| Zero relevant postings (`relevant_count == 0`) | Gate 2 routes to `empty_evidence_node` (skipping `Send` fan-out), populates zero-count stats, and `generate_brief_node` produces a valid low-confidence `MarketBrief` explaining why no matching roles were found. |
| API hard failure (HTTP 401/403/5xx after retries) | `@tool search_jobs` returns a structured error object; `fetch_agent_node` exits the tool loop cleanly and preserves any partial postings gathered prior to the failure. |
| LLM structured-output failure | Every structured LLM call uses `.with_structured_output(Schema).with_retry(stop_after_attempt=3)`. If all 3 attempts fail in `generate_brief_node`, a deterministic template fallback builds a valid `MarketBrief` directly from `aggregated_facts` so the run never crashes. |

---

## 3. Complete Data & Pydantic Schema Specification (`src/scout/state.py`)

Every inter-node contract and LLM output uses strict Pydantic v2 models with cross-field `model_validator` checks, per-posting FX provenance, and typed `Recommendations` and `RunNotes` structures.

```python
from datetime import datetime
from typing import Annotated, Literal, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field, HttpUrl, model_validator
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
import operator


# ==========================================
# 1. INTAKE & SEARCH PLANNING SCHEMAS
# ==========================================

class ParsedIntent(BaseModel):
    role: str = Field(description="Normalized target role title")
    location: str = Field(description="Target city, state/region, or country")
    seniority: Optional[str] = Field(default=None, description="Junior, Mid, Senior, Staff, Lead, or None")
    work_mode: Literal["remote", "hybrid", "onsite", "any"] = "any"
    employment_type: Literal["full_time", "contract", "part_time", "any"] = "any"
    target_currency: str = Field(default="USD", description="ISO 4217 code inferred from location or user prompt")
    is_ambiguous: bool = Field(description="True if role domain or geographic scope is underspecified")
    ambiguity_reason: Optional[str] = None
    clarifying_questions: list[str] = Field(default_factory=list, max_length=3)


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=5)
    location_query: str
    country_code: str = Field(min_length=2, max_length=2, description="2-letter Adzuna country code (e.g., 'in', 'us', 'gb')")
    days_back: int = Field(default=30, ge=1, le=365)
    target_postings: int = Field(default=100, ge=10, le=300)
    broadening_rationale: Optional[str] = None


# ==========================================
# 2. POSTING, FX & PROVENANCE SCHEMAS
# ==========================================

class SalaryNormalization(BaseModel):
    posting_id: str
    original_currency: str
    original_min: float = Field(gt=0)
    original_max: float = Field(gt=0)
    original_period: Literal["annual", "monthly", "weekly", "daily", "hourly"]
    annual_hours_assumption: int = 2080
    target_currency: str
    annual_min: float = Field(gt=0)
    annual_max: float = Field(gt=0)
    fx_rate: float = Field(gt=0)
    fx_source: str
    fx_date: str

    @model_validator(mode="after")
    def validate_bounds(self) -> "SalaryNormalization":
        if self.original_min > self.original_max:
            raise ValueError("original_min cannot exceed original_max")
        if self.annual_min > self.annual_max:
            raise ValueError("annual_min cannot exceed annual_max")
        return self


class JobPosting(BaseModel):
    id: str
    title: str
    company: str
    location: str
    created_at: Optional[datetime] = None
    employment_type: Literal["full_time", "contract", "part_time", "unknown"] = "unknown"
    work_mode: Literal["remote", "hybrid", "onsite", "unknown"] = "unknown"
    description: str
    url: HttpUrl
    source: str = "adzuna"
    observed_at: datetime
    relevance_score: float = Field(ge=0.0, le=1.0)
    relevance_reasons: list[str] = Field(default_factory=list)
    salary_normalization: Optional[SalaryNormalization] = None
    salary_excluded_reason: Optional[str] = None
    audit_metadata: dict[str, str] = Field(default_factory=dict)  # Sanitized minimal fields only (no raw PII)


class EvidenceReference(BaseModel):
    posting_id: str
    url: HttpUrl
    source: str
    observed_at: datetime


# ==========================================
# 3. PARALLEL BATCH WORKER CONTRACT (Send API)
# ==========================================

class BatchInput(BaseModel):
    batch_id: str
    postings: list[JobPosting]


class BatchExtractionItem(BaseModel):
    posting_id: str
    raw_skills: list[str] = Field(description="Technical and domain skills explicitly requested in this posting")


class BatchLLMResponse(BaseModel):
    items: list[BatchExtractionItem]


class BatchAnalysis(BaseModel):
    batch_id: str
    analyzed_posting_ids: list[str]
    extracted_skills: dict[str, list[str]]       # posting_id -> deduplicated canonical skills for that posting
    employer_counts: dict[str, int]              # normalized_company -> count in batch
    employer_posting_ids: dict[str, list[str]]   # normalized_company -> supporting posting_ids
    analysis_errors: list[str] = Field(default_factory=list)


# ==========================================
# 4. FINAL MARKET BRIEF & VALIDATORS
# ==========================================

class PercentileBand(BaseModel):
    p25: float = Field(gt=0)
    median: float = Field(gt=0)
    p75: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_quartile_order(self) -> "PercentileBand":
        if not (self.p25 <= self.median <= self.p75):
            raise ValueError(f"Invalid quartile order: {self.p25} <= {self.median} <= {self.p75}")
        return self


class CompensationStats(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    methodology_note: str = (
        "Range distribution computed separately across advertised annual full-time salary minimums "
        "and maximums (reflects posted pay bands, not accepted offer compensation)."
    )
    annual_hours_assumption: int = 2080
    fx_sources: list[str] = Field(default_factory=list)
    fx_conversion_date_range: str = "N/A (single currency)"
    min_salary_distribution: Optional[PercentileBand] = None
    max_salary_distribution: Optional[PercentileBand] = None
    midpoint_median: Optional[float] = Field(default=None, gt=0)
    disclosed_count: int = Field(ge=0)
    excluded_count: int = Field(ge=0)
    contractor_postings_separated: int = Field(ge=0)
    total_postings: int = Field(ge=0)
    disclosure_pct: float = Field(ge=0.0, le=100.0)
    supporting_posting_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_compensation_integrity(self) -> "CompensationStats":
        if self.disclosed_count > self.total_postings:
            raise ValueError("disclosed_count cannot exceed total_postings")
        expected_pct = round((self.disclosed_count / self.total_postings) * 100, 1) if self.total_postings else 0.0
        if abs(self.disclosure_pct - expected_pct) > 0.2:
            raise ValueError(f"disclosure_pct ({self.disclosure_pct}) mismatches computed ({expected_pct})")
        return self


class EmployerDemand(BaseModel):
    employer: str
    posting_count: int = Field(ge=1)
    supporting_posting_ids: list[str] = Field(min_length=1)


class SkillDemand(BaseModel):
    skill: str
    posting_count: int = Field(ge=1)
    frequency_pct: float = Field(ge=0.0, le=100.0)
    supporting_posting_ids: list[str] = Field(min_length=1)


class MarketInsight(BaseModel):
    claim: str
    confidence: Literal["High", "Medium", "Low"]
    supporting_posting_count: int = Field(ge=1)
    evidence: list[EvidenceReference] = Field(min_length=1)
    caveat: Optional[str] = None

    @model_validator(mode="after")
    def validate_evidence_integrity(self) -> "MarketInsight":
        ids = [ref.posting_id for ref in self.evidence]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate posting_id entries in MarketInsight.evidence")
        if self.supporting_posting_count < len(ids):
            raise ValueError("supporting_posting_count cannot be less than cited evidence references")
        return self


class Recommendations(BaseModel):
    suggested_job_title: str
    suggested_salary_band: Optional[str] = None
    recommended_skills: list[str]
    rationale: str


class RunNotes(BaseModel):
    questions_asked: list[str]
    answers_received: list[str]
    assumptions: list[str]
    search_attempts: int = Field(ge=0)
    search_exhausted: bool
    http_requests_used: int = Field(ge=0)
    api_postings_fetched: int = Field(ge=0)
    unique_postings_analyzed: int = Field(ge=0)
    limitations: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    total_postings: int = Field(ge=0)
    recent_postings_7d: int = Field(ge=0)
    top_employers: list[EmployerDemand]
    compensation: CompensationStats
    top_skills: list[SkillDemand]
    insights: list[MarketInsight]
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_reason: str
    run_notes: RunNotes

    @model_validator(mode="after")
    def validate_cross_field_consistency(self) -> "MarketBrief":
        if self.recent_postings_7d > self.total_postings:
            raise ValueError("recent_postings_7d cannot exceed total_postings")
        if self.compensation.total_postings != self.total_postings:
            raise ValueError("compensation.total_postings must equal brief.total_postings")
        for skill in self.top_skills:
            if skill.posting_count > self.total_postings:
                raise ValueError(f"Skill '{skill.skill}' count exceeds total_postings")
        for emp in self.top_employers:
            if emp.posting_count > self.total_postings:
                raise ValueError(f"Employer '{emp.employer}' count exceeds total_postings")
        for ins in self.insights:
            if ins.supporting_posting_count > self.total_postings:
                raise ValueError("Insight supporting_posting_count exceeds total_postings")
        return self


# ==========================================
# 5. LANGGRAPH STATE SCHEMA
# ==========================================

class ScoutState(TypedDict):
    thread_id: str
    raw_request: str
    messages: Annotated[list[AnyMessage], add_messages]
    parsed_intent: Optional[ParsedIntent]
    pending_questions: list[str]
    clarification_rounds: int
    clarification_qa: list[dict[str, str]]
    search_plan: Optional[SearchPlan]
    broadening_attempt: int
    search_exhausted: bool
    http_requests_used: int
    api_error: Optional[str]
    raw_postings: list[dict]
    deduped_postings: list[JobPosting]
    batch_results: Annotated[list[BatchAnalysis], operator.add]
    aggregated_facts: Optional[dict]
    market_brief: Optional[MarketBrief]
    assumptions: Annotated[list[str], operator.add]
```

---

## 4. Node-by-Node & Edge-by-Edge Specification

| # | Node / Edge | Type | Input State Keys | Output State Keys | Core Logic & Guardrails |
|---|---|---|---|---|---|
| 1 | `intake_node` | LLM Node | `raw_request` | `parsed_intent` | Calls `llm.with_structured_output(ParsedIntent).with_retry(stop_after_attempt=3)`. Infers `target_currency` from location (Bangalore -> INR, London -> GBP, Texas -> USD) unless explicitly specified by user. |
| 2 | `validate_request_node` | Deterministic Node | `parsed_intent`, `clarification_rounds`, `clarification_qa` | `parsed_intent`, `pending_questions`, `assumptions` | Checks deterministic rules: generic role (`"Engineer"`, `"Developer"`, `"Manager"`, `"Analyst"` without domain) or broad region (`"Texas"`, `"California"`, `"India"`, `"Remote"` without country) flags `is_ambiguous = True` and prepares 1–3 targeted `pending_questions`. If `clarification_rounds >= 1`, locks in documented defaults (`"Software Engineer"`, statewide/countrywide scope), logs assumptions, and clears `is_ambiguous = False`. |
| G1 | `route_after_validation` | Conditional Edge | `parsed_intent`, `clarification_rounds` | Route target | Returns `"clarify_node"` iff `parsed_intent.is_ambiguous` and `clarification_rounds < 1`; else `"plan_search_node"`. |
| 3 | `clarify_node` | HITL Interrupt Node | `pending_questions`, `parsed_intent`, `clarification_rounds` | `clarification_qa`, `parsed_intent`, `clarification_rounds`, `assumptions` | Strictly side-effect-free prior to `interrupt({"type": "clarification", "questions": pending_questions})`. On resume via `Command(resume=...)`, validates payload via `validate_answers()`, merges answers by question key (preventing duplicates on replay), updates `parsed_intent`, and increments `clarification_rounds`. |
| 4 | `plan_search_node` | LLM + Rule Node | `parsed_intent`, `broadening_attempt` | `search_plan`, `assumptions` | Synthesizes `SearchPlan`. Applies deterministic broadening ladder by `broadening_attempt`: 0 = Exact role variants + exact location + `days_back=30`; 1 = Adjacent role synonyms + metro/state expansion + `days_back=60`; 2 = Core domain keywords + statewide/national scope + `days_back=90`. |
| 4b | `approve_plan_node` | Optional HITL Node | `search_plan` | `search_plan`, `assumptions` | Active when `ENABLE_PLAN_APPROVAL=true`. Calls `interrupt({"type": "plan_approval", "plan": search_plan.model_dump()})`, allowing CSM to approve or edit `title_variants` / `days_back` before API spend. |
| 5a | `fetch_agent_node` | LLM Controller | `search_plan`, `http_requests_used`, `messages` | `messages` | Invokes `llm.bind_tools([search_jobs])`. Before returning `AIMessage`, inspects `tool_calls` and slices the list to `remaining = MAX_HTTP_REQUESTS - http_requests_used` so a single turn cannot exceed budget. |
| 5b | `tool_node` | LangGraph ToolNode | `messages` | `messages`, `raw_postings`, `http_requests_used`, `api_error` | Executes `@tool search_jobs` calls and appends retrieved raw posting dicts and updated request count to state. |
| 6 | `normalize_filter_dedupe_node` | Deterministic Node | `raw_postings`, `parsed_intent` | `deduped_postings`, `assumptions` | Pipeline order: (1) Parse raw Adzuna records into `JobPosting` with sanitized `audit_metadata` and per-posting `SalaryNormalization`; (2) Score relevance via 5-dimension rubric and drop `relevance_score < 0.50`; (3) Deduplicate by primary `id` and secondary `(norm_title, norm_company, norm_location)` hash. |
| 7 | `validate_evidence_node` | Deterministic Node | `deduped_postings`, `broadening_attempt`, `http_requests_used` | `broadening_attempt`, `search_exhausted` | Evaluates `len(deduped_postings) >= MIN_POSTINGS (15)`. If insufficient and `broadening_attempt < 2` and `http_requests_used < 8`, increments `broadening_attempt`. Otherwise sets `search_exhausted = (len(deduped_postings) < 15)`. |
| G2 | `route_after_evidence` | Conditional Edge | `deduped_postings`, `broadening_attempt`, `http_requests_used` | Route target | Routes to `"plan_search_node"` (retry), `"empty_evidence_node"` (0 postings & done), or `"fan_out_batches"` (`Send` objects). |
| G3 | `fan_out_batches` | Send Edge | `deduped_postings` | `list[Send]` | Partitions `deduped_postings` into disjoint chunks of `BATCH_SIZE = 40` (`batch_0`, `batch_1`, ...) and returns `[Send("analyze_batch_node", BatchInput(...)) ...]`. Compiled with `max_concurrency=4`. |
| 8 | `analyze_batch_node` | Parallel Worker | `BatchInput` | `batch_results` (`[BatchAnalysis]`) | Extracts `raw_skills` per posting via structured LLM output, deduplicates skills within each posting (`set()`), maps aliases via `utils/skills.py`, and records `employer_counts` + `employer_posting_ids`. Never computes batch salary medians. |
| 9 | `aggregate_evidence_node` | Deterministic Node | `deduped_postings`, `batch_results`, `parsed_intent`, `run_notes` inputs | `aggregated_facts` | Pure Python aggregation: verifies every posting ID was analyzed once, merges canonical skill counts across postings, ranks top employers, computes full-time `min_salary_distribution`, `max_salary_distribution`, and `midpoint_median` via `numpy.percentile`, and computes per-insight confidence tags. |
| 10 | `generate_brief_node` | LLM + Audit Node | `aggregated_facts`, `deduped_postings` | `market_brief` | Generates `MarketBrief` via structured output, then runs `utils/provenance.py` to verify every `EvidenceReference` and `supporting_posting_ids` entry against `deduped_postings` (ID, URL, source, timestamp). Falls back to deterministic template if LLM fails retries. |

---

## 5. Deterministic Analytics, Provenance & Confidence Engines

### A. 5-Dimension Deterministic Relevance Scoring (`src/scout/utils/relevance.py`)
Every raw posting is scored on a `[0.0, 1.0]` scale prior to deduplication:
- **Job Title Match (0.45):** Token overlap + role-family synonym match against `search_plan.title_variants` (hard gate: if title score is `0.0`, posting is rejected immediately).
- **Location Match (0.25):** Exact city/state/country substring or remote match consistent with `parsed_intent.location`.
- **Seniority Match (0.10):** Matches requested level (Senior, Junior, etc.) or neutral (`0.10`) if no seniority constraint was specified.
- **Work Mode Match (0.10):** Matches `remote` / `hybrid` / `onsite` or neutral (`0.10`) if `"any"`.
- **Employment Type Match (0.10):** Matches `full_time` / `contract` / `part_time` or neutral (`0.10`) if `"any"`.
- Postings with `relevance_score < 0.50` are excluded and their count is recorded in `RunNotes.limitations`.

### B. Currency-Independent Compensation & Range Percentile Engine (`src/scout/utils/salary.py`)
1. **Bounds Check:** If `salary_min is None` and `salary_max is None`, record as undisclosed (`salary_excluded_reason = None`). If only one bound is given, set `original_min = original_max = disclosed_value`. If `original_min > original_max`, exclude with `salary_excluded_reason = "inverted_bounds"`.
2. **Period Annualization:** `annual: x1`, `monthly: x12`, `weekly: x52`, `daily: x260`, `hourly: x2080` (recorded explicitly in `annual_hours_assumption = 2080`).
3. **FX Conversion & Plausibility Filter:**
   - Convert annualized amount to USD reference using a dated static FX table (`fx_source="ecb_static_2026_12"`, `fx_date="2026-12-01"`).
   - Exclude only demonstrably corrupt entries (`< $5,000/yr` or `> $1,500,000/yr` USD-equivalent) with `salary_excluded_reason = "outside_plausibility_bounds"`.
   - Convert eligible salaries into `parsed_intent.target_currency` and store the complete `SalaryNormalization` record on each `JobPosting`.
4. **Contract vs. Full-Time Separation:** Postings classified as `employment_type == "contract"` are counted in `contractor_postings_separated` and excluded from full-time annual salary percentiles so hourly contractor rates do not skew FTE salary bands.
5. **Range-Based Percentiles:** Compute `PercentileBand(p25, median, p75)` independently across all eligible FTE `annual_min` values (`min_salary_distribution`) and across all eligible FTE `annual_max` values (`max_salary_distribution`), plus `midpoint_median` across `(annual_min + annual_max) / 2`.

### C. Skill Canonicalization & Deduplicated Counting (`src/scout/utils/skills.py`)
- **Within-Posting Deduplication:** Each posting's extracted skill list is normalized to lowercase, mapped through a deterministic canonical dictionary (`{"postgres": "PostgreSQL", "postgresql": "PostgreSQL", "k8s": "Kubernetes", "react.js": "React", "reactjs": "React", "node": "Node.js", "nodejs": "Node.js", "aws": "AWS", "amazon web services": "AWS", "gcp": "GCP", "google cloud platform": "GCP", "powerbi": "Power BI", "ms excel": "Excel"}`), and wrapped in a `set()` so no skill is ever counted more than once per posting.
- **Cross-Batch Merge:** `aggregate_evidence_node` merges sets across `batch_results` keyed by `posting_id`, ensuring `posting_count <= total_postings` and retaining exact `supporting_posting_ids` for each top skill.

### D. Per-Insight Confidence Scoring Framework

| Insight Category | High Confidence | Medium Confidence | Low Confidence |
|---|---|---|---|
| Demand & Volume | >= 30 relevant postings with consistent employer/recency signal | 10–29 relevant postings | < 10 relevant postings |
| Skills Demand | >= 30 relevant postings AND top skills recur in >= 20% of postings | 10–29 relevant postings | < 10 relevant postings |
| Compensation | >= 25 salary-disclosing FTE postings AND >= 30% disclosure rate | 10–24 disclosing FTE postings OR 15%–29% disclosure rate | < 10 disclosing FTE postings (even if total posting count is High) |

*Note: If `search_exhausted == True`, `run_notes.search_exhausted` is set to `True` and a caveat is appended to affected insights without arbitrarily downgrading otherwise strong evidence.*

### E. Strict Provenance Audit (`src/scout/utils/provenance.py`)
Runs deterministically on the generated `MarketBrief`:
- Verifies every `EvidenceReference.posting_id` exists in `deduped_postings`.
- Verifies `str(ref.url) == str(posting.url)`, `ref.source == posting.source`, and `ref.observed_at == posting.observed_at`.
- Verifies every ID in `SkillDemand.supporting_posting_ids`, `EmployerDemand.supporting_posting_ids`, and `CompensationStats.supporting_posting_ids` exists in `deduped_postings`.
- Rejects or strips any unverified claim/reference and re-validates the `MarketBrief` model before rendering outputs.

---

## 6. Resilient Tool Calling & API Budget Governance (`src/scout/tools/adzuna.py`)

- **Endpoint & Parameters:** Queries Adzuna's REST endpoint `GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}` with `app_id`, `app_key`, `what`, `where`, `max_days_old`, `results_per_page=50`, and `Accept: application/json` header.
- **Two-Level Hard Budget (`MAX_HTTP_REQUESTS = 8`):**
  1. `fetch_agent_node` truncates excess parallel tool calls emitted in a single LLM turn to the remaining budget (`8 - http_requests_used`).
  2. Inside `@tool search_jobs`, a thread-scoped counter increments on every outbound HTTP call (including pagination and retry attempts). If `used >= 8`, the tool immediately returns `{"status": "budget_exhausted", "postings": []}` without making a network call.
- **Tenacity Resilience:** Outbound `httpx` requests are wrapped with `@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), retry=retry_if_exception_type((httpx.TimeoutException, RateLimitError)))`. HTTP 429 responses raise `RateLimitError` to trigger backoff; HTTP 401/403 fail fast with an actionable credential diagnostic.
- **Offline Fixture Toggle:** When `OFFLINE_MODE=true`, `@tool search_jobs` reads deterministically from `fixtures/` using the same input/output schema, allowing the entire `pytest` suite to run offline in seconds.

---

## 7. Human-in-the-Loop (HITL) Protocol & Edge-Case Matrix

In LangGraph 1.2, calling `interrupt()` pauses execution, persists the graph snapshot in `InMemorySaver`, and surfaces `__interrupt__` to the caller; resuming via `Command(resume=...)` restarts the interrupted node from its first line.

### Core HITL Rules Enforced in Code
- **Zero Side Effects Before `interrupt()`:** `validate_request_node` prepares and stores `pending_questions` in state before entering `clarify_node`, so `clarify_node` immediately calls `interrupt()` on line 1 with no pre-interrupt API or state mutations.
- **No Loops Around `interrupt()`:** `clarify_node` never wraps `interrupt()` in a `while` loop. Instead, `clarify_node` routes back to `validate_request_node`, which enforces `clarification_rounds < 1`.
- **Optional Second HITL Pause (`approve_plan_node`):** Controlled by `ENABLE_PLAN_APPROVAL` (default `false` for fast single-pause runs, toggleable to `true` in CLI/UI), pausing after `plan_search_node` so a recruiter can inspect or edit `title_variants` and `days_back` before API execution.

### 6-Scenario HITL Edge-Case Matrix

| Scenario | Deterministic Handling |
|---|---|
| 1. Complete answers | Maps answers by question index/key, updates `parsed_intent`, increments `clarification_rounds`, routes to `validate_request_node`. |
| 2. Partial answers | Applies provided fields; `validate_request_node` fills remaining unresolved fields with documented defaults (since `clarification_rounds == 1`) and logs them in `assumptions`. |
| 3. Vague answer (`"any"`, `"either"`, `"not sure"`) | Locks in concrete defaults (e.g., `"Software Engineer"` for `"Engineer"`, `"Texas statewide"` for `"Texas"`) and appends explicit notes to `assumptions`. |
| 4. Malformed resume payload | `validate_answers()` safely coerces strings/dicts/lists or falls back to documented defaults with a logged warning rather than raising an unhandled exception. |
| 5. Wrong or non-paused `thread_id` | `main.py` and `app.py` verify `bool(graph.get_state(config).next)` before sending `Command(resume=...)`, rejecting invalid or already-completed thread IDs cleanly. |
| 6. Duplicate resume call | `clarification_qa` is keyed by question string (idempotent dict merge rather than blind list append), preventing duplicate Q&A records if a client retries resume. |

---

## 8. Complete Repository Blueprint & Pinned `pyproject.toml`

```text
talent-market-scout/
├── .env.example                    # LLM_PROVIDER, OPENAI_API_KEY/GEMINI_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY, OFFLINE_MODE
├── .gitignore                      # Excludes .env, .venv, __pycache__, *.sqlite, Joveo_Talent_Agent_Assessment.pdf
├── pyproject.toml                  # Pinned Python >=3.11 and tested LangGraph/LangChain/Pydantic versions
├── README.md                       # Setup, architecture diagram, confidence & salary methodology, known limitations
│
├── src/scout/
│   ├── __init__.py
│   ├── config.py                   # MAX_HTTP_REQUESTS=8, MIN_POSTINGS=15, MAX_RETRIES=2, BATCH_SIZE=40, MAX_CONCURRENCY=4
│   ├── state.py                    # Frozen Pydantic schemas, cross-field validators & ScoutState TypedDict
│   ├── graph.py                    # StateGraph, ToolNode loop, HITL revalidation loop, Send(max_concurrency=4), InMemorySaver
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── intake.py               # 1. intake_node (structured extraction + .with_retry(3))
│   │   ├── validate_request.py     # 2. validate_request_node (re-runs after clarify_node; enforces round cap)
│   │   ├── clarify.py              # 3. clarify_node (idempotent interrupt() + validate_answers())
│   │   ├── planner.py              # 4. plan_search_node + 4b. optional approve_plan_node HITL pause
│   │   ├── fetcher.py              # 5a. fetch_agent_node (pre-ToolNode budget slicer) + 5b. ToolNode
│   │   ├── normalizer.py           # 6. normalize_filter_dedupe_node (sanitized audit fields + relevance + dedupe)
│   │   ├── evidence_gate.py        # 7. validate_evidence_node + 7b. empty_evidence_node
│   │   ├── analyzer.py             # 8. analyze_batch_node (strict BatchInput -> BatchAnalysis contract)
│   │   ├── aggregator.py           # 9. aggregate_evidence_node (pure Python stats, skills, per-insight confidence)
│   │   └── brief_generator.py      # 10. generate_brief_node (MarketBrief + provenance audit + template fallback)
│   ├── tools/
│   │   ├── __init__.py
│   │   └── adzuna.py               # @tool search_jobs (atomic HTTP budget counter, tenacity backoff, fixture mode)
│   └── utils/
│       ├── __init__.py
│       ├── relevance.py            # 5-dimension deterministic relevance scorer
│       ├── dedupe.py               # Primary job ID + secondary (title, company, location) hash deduplication
│       ├── salary.py               # Per-posting SalaryNormalization, FX table, USD plausibility check, range percentiles
│       ├── skills.py               # Per-posting set() deduplication + deterministic canonical alias dictionary
│       ├── provenance.py           # Validates posting_id, url, source, observed_at across all brief sections
│       └── renderer.py             # Exports brief.json + sanitized client-ready brief.md (never exposes raw payloads)
│
├── fixtures/                       # Synthetic offline fixtures ONLY for automated pytest runs
│   ├── clear_bangalore.json
│   ├── ambiguous_texas.json
│   └── large_250_postings.json
│
├── samples/                        # Real Adzuna API runs ONLY (generated before building optional UI)
│   ├── clear_data_analyst_bangalore/
│   │   ├── run_transcript.txt
│   │   ├── brief.json
│   │   └── brief.md
│   └── ambiguous_engineer_texas/
│       ├── run_transcript.txt
│       ├── brief.json
│       └── brief.md
│
├── tests/                          # 14 automated offline pytest tests
│   ├── test_hitl_resume.py
│   ├── test_search_and_budget.py
│   ├── test_analytics.py
│   └── test_provenance.py
│
├── docs/
│   ├── PLAN.md
│   ├── TASKS.md
│   └── architecture_writeup.md     # 1-page design document (Architecture, HITL, Failure Modes, What's Next)
│
├── main.py                         # Interactive CLI entry point handling interrupt() & Command(resume=...)
└── app.py                          # Minimal Streamlit UI (P2 — built only after P0/P1 & real samples pass)
```

---

## 9. 14-Case Automated Test Suite (`pytest`)

All 14 tests execute offline against `fixtures/` and deterministic LLM mocks in `< 10` seconds:

| Test Module | Case # & Name | Verification Assertion |
|---|---|---|
| `test_hitl_resume.py` | 1. Clear request skip | `"Data Analyst, Bangalore"` skips `clarify_node`; `clarification_qa == []`. |
| `test_hitl_resume.py` | 2. Ambiguous request interrupt | `"Engineer, Texas"` halts at `clarify_node` with `__interrupt__` containing 1–3 questions. |
| `test_hitl_resume.py` | 3. Same-thread resume | `Command(resume=...)` with matching `thread_id` restores checkpoint and advances to `plan_search_node`. |
| `test_hitl_resume.py` | 4. Vague answer revalidation | Reply `"any"` triggers `validate_request_node` default resolution (`Software Engineer`, `Texas` statewide) without infinite re-prompting. |
| `test_hitl_resume.py` | 5. Malformed / duplicate resume | Invalid resume types degrade gracefully; calling resume twice produces zero duplicate Q&A records. |
| `test_hitl_resume.py` | 6. Wrong `thread_id` guard | Attempting resume on an unknown or non-interrupted `thread_id` is rejected cleanly. |
| `test_search_and_budget.py` | 7. Sparse-market broadening | `< 15` postings increments `broadening_attempt` (`0 -> 1 -> 2`) and relaxes query scope. |
| `test_search_and_budget.py` | 8. Retry cap & exhaustion flag | Stops after 2 retries, sets `search_exhausted = True`, and continues with available evidence. |
| `test_search_and_budget.py` | 9. Two-level HTTP budget cap | Parallel tool calls exceeding `MAX_HTTP_REQUESTS = 8` are truncated and blocked inside `@tool search_jobs`. |
| `test_search_and_budget.py` | 10. API 429 / timeout backoff | Transient 429 and timeout errors retry via `tenacity` and degrade gracefully on hard failure. |
| `test_analytics.py` | 11. 250+ postings `Send` batching | 250 postings fan out into 7 disjoint batches (`<= 40` each), merge via `operator.add`, and analyze every posting once. |
| `test_analytics.py` | 12. Missing, hourly & FX salaries | Excludes `None` without zero-filling, converts hourly (`x2080`) & monthly (`x12`), separates contractors, and computes min/max quartiles. |
| `test_analytics.py` | 13. Per-posting skill canonicalization | Merges `"Postgres"`/`"PostgreSQL"` and `"K8s"`/`"Kubernetes"`, counting at most once per posting. |
| `test_provenance.py` | 14. Cross-field & ID/URL provenance | Rejects `P25 > median`, `recent > total`, and any `EvidenceReference` whose `posting_id` or `url` mismatches `deduped_postings`. |

---

## 10. Day-by-Day Execution Plan & Interview Defense Guide

### 3-Day Implementation Schedule
- **Day 1 — Core Graph, Hardened HITL & Live API Tool Loop:**
  1. Initialize repo, `.gitignore`, `.env.example`, `pyproject.toml`, `config.py`, and `state.py`.
  2. Implement `tools/adzuna.py` (live Adzuna search + atomic HTTP budget counter + `tenacity` backoff + `OFFLINE_MODE` fixture loader).
  3. Implement `intake.py`, `validate_request.py`, `clarify.py`, `planner.py`, `fetcher.py` (`ToolNode`), and `main.py`.
  4. Gate: Pass `pytest tests/test_hitl_resume.py` and confirm live Adzuna tool calls on `"Data Analyst, Bangalore"`.
- **Day 2 — Provenance Pipeline, Deterministic Analytics & Map-Reduce:**
  1. Implement `utils/relevance.py`, `utils/dedupe.py`, `utils/salary.py`, `utils/skills.py`, `normalizer.py`, and `evidence_gate.py`.
  2. Implement `analyzer.py` (`Send` parallel workers), `aggregator.py` (pure Python quartiles, skill counts, per-insight confidence), `utils/provenance.py`, `brief_generator.py`, and `utils/renderer.py`.
  3. Gate: Pass all 14 tests in `tests/` (`pytest -v`).
- **Day 3 — Real Sample Runs, Bonus Polish & Submission Package:**
  1. Run `main.py` against the live Adzuna API to generate and audit the two mandatory sample runs in `samples/` (`clear_data_analyst_bangalore`, `ambiguous_engineer_texas`).
  2. Add optional `approve_plan_node` second HITL toggle and lightweight `app.py` Streamlit UI.
  3. Write `README.md` and the 1-page `docs/architecture_writeup.md`.
  4. Record the 2–3 minute screen-share walkthrough and verify public GitHub repo cleanliness.

### 5-Point Live Interview Defense Guide
1. **Why LangGraph instead of a linear LangChain chain?** A linear chain cannot natively pause mid-execution for human clarification, loop conditionally on sparse search results with bounded retries, or fan out 250+ postings into parallel map-reduce workers with state reducers.
2. **How does `interrupt()` preserve execution and resume on the exact same workflow?** `interrupt()` raises a resumable pause signal serialized by `InMemorySaver` under a unique `thread_id`. Calling `graph.invoke(Command(resume=...), config)` reloads that checkpoint and restarts the interrupted node from line 1 with `interrupt()` returning the user's payload.
3. **Why are salary statistics and confidence tags computed in Python rather than by an LLM?** LLMs hallucinate arithmetic, double-count skills across batches, and cannot validly average batch medians. Deterministic Python guarantees exact `P25 <= median <= P75` range percentiles, currency/period traceability, and reproducible confidence thresholds.
4. **How do you guarantee two parallel `Send()` workers never count the same posting twice?** `normalize_filter_dedupe_node` deduplicates postings before fan-out, `fan_out_batches` slices `deduped_postings` into strictly disjoint index ranges (`[0:40]`, `[40:80]`, ...), and `aggregate_evidence_node` keys skill sets by `posting_id`.
5. **How can an interviewer audit a salary or skill claim in the brief back to real postings?** Every `MarketInsight` carries `EvidenceReference` objects (`posting_id`, `url`, `source`, `observed_at`), and `CompensationStats`, `SkillDemand`, and `EmployerDemand` store `supporting_posting_ids` verified by `utils/provenance.py` against the retrieved `JobPosting` records.
