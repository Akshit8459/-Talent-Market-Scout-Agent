# Talent Market Scout Agent — Architecture Write-up

## 1. Problem and objective

The Talent Market Scout Agent converts a hiring request into an evidence-backed talent market brief. It identifies relevant job postings, analyzes employer and skill demand, normalizes advertised compensation, and produces JSON and Markdown reports with traceable evidence.

## 2. Architecture

The application uses a LangGraph state machine with a typed `ScoutState`. Pydantic v2 models define the contracts for parsed hiring intent, search plans, job postings, salary normalization, batch analysis, evidence references, and the final market brief.

The graph consists of the following stages:

1. **Intake:** Converts the natural-language request into a structured `ParsedIntent`.
2. **Validation and clarification:** Detects generic role titles and broad geographic scopes. Uses LangGraph interrupts to request human clarification.
3. **Search planning:** Creates a structured search plan and applies a deterministic broadening ladder.
4. **Human plan approval:** Optionally pauses for review before external search.
5. **Search execution:** Uses an LLM-driven controller and an Adzuna search tool. The tool enforces a thread-scoped HTTP request budget.
6. **Normalization and deduplication:** Converts raw API records into validated `JobPosting` objects, applies deterministic relevance scoring, normalizes salary data, and removes duplicate postings.
7. **Evidence gate:** Checks evidence sufficiency and decides whether to broaden the search, analyze sparse evidence, or produce an empty-evidence result.
8. **Map-reduce analysis:** Splits postings into disjoint batches using LangGraph `Send`. Parallel workers extract posting-level skills.
9. **Aggregation:** Recomputes employer counts, skill frequencies, salary distributions, and recent-posting counts deterministically.
10. **Brief generation:** Produces a structured `MarketBrief`, validates evidence provenance, and falls back to a deterministic template if structured generation fails.
11. **Rendering:** Exports the final brief to JSON and sanitized Markdown.

## 3. State, control flow, and human oversight

`ScoutState` is shared across graph nodes. Message history uses LangGraph's message reducer, while parallel batch results and assumptions use additive reducers.

Human-in-the-loop interrupts support clarification and optional search-plan approval. The same checkpoint thread ID is used when resuming a paused workflow.

Search broadening is bounded to three attempts with recency windows of 30, 60, and 90 days. The Adzuna tool separately enforces a maximum HTTP request budget, including retries.

## 4. Evidence integrity and deterministic analytics

Every posting receives a stable source ID and is deduplicated using source identity and normalized content fingerprints. Relevance scoring uses five dimensions: title, location, seniority, work mode, and employment type.

Salary values are annualized and converted to the requested reporting currency using recorded per-posting FX metadata. Salary distributions are calculated separately over advertised annual salary minimums and maximums. Contractor postings are kept separate from full-time salary statistics.

Batch workers extract skills only. Employer demand, skill frequency, compensation statistics, and recency are recomputed from the collected postings. Evidence references and supporting posting IDs are audited against the normalized evidence set before a report is accepted.

## 5. Reliability and limitations

The workflow includes bounded retries, request-budget enforcement, structured-output validation, sparse-evidence handling, empty-evidence fallback, and deterministic report generation.

Offline fixtures support reproducible development demonstrations. They are synthetic and must not be interpreted as real market evidence. Live market coverage depends on Adzuna availability, query coverage, and the selected search window. Salary statistics describe advertised pay ranges rather than accepted compensation.

## 6. Deliverables

The application provides a command-line interface, a Streamlit interface, a LangGraph workflow, synthetic offline fixtures, and JSON/Markdown report exports. The architecture is designed to keep retrieval, evidence validation, deterministic analytics, and language-model generation as separate responsibilities.