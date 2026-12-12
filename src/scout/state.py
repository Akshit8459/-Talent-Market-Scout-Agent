"""Pydantic v2 schemas and LangGraph ScoutState definition."""

import operator
from datetime import datetime
from typing import Annotated, Literal, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, HttpUrl, model_validator
from typing_extensions import TypedDict


# ==========================================
# 1. INTAKE & SEARCH PLANNING SCHEMAS
# ==========================================


class ParsedIntent(BaseModel):
    role: str = Field(description="Normalized target role title")
    location: str = Field(description="Target city, state/region, or country")
    seniority: Optional[str] = Field(
        default=None, description="Junior, Mid, Senior, Staff, Lead, or None"
    )
    work_mode: Literal["remote", "hybrid", "onsite", "any"] = "any"
    employment_type: Literal["full_time", "contract", "part_time", "any"] = "any"
    target_currency: str = Field(
        default="USD", description="ISO 4217 code inferred from location or user prompt"
    )
    is_ambiguous: bool = Field(
        description="True if role domain or geographic scope is underspecified"
    )
    ambiguity_reason: Optional[str] = None
    clarifying_questions: list[str] = Field(default_factory=list, max_length=3)


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=5)
    location_query: str
    country_code: str = Field(
        min_length=2,
        max_length=2,
        description="2-letter Adzuna country code (e.g., 'in', 'us', 'gb')",
    )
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
    audit_metadata: dict[str, str] = Field(
        default_factory=dict
    )  # Sanitized minimal fields only (no raw PII)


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
    raw_skills: list[str] = Field(
        description="Technical and domain skills explicitly requested in this posting"
    )


class BatchLLMResponse(BaseModel):
    items: list[BatchExtractionItem]


class BatchAnalysis(BaseModel):
    batch_id: str
    analyzed_posting_ids: list[str]
    extracted_skills: dict[str, list[str]]  # posting_id -> deduplicated canonical skills
    employer_counts: dict[str, int]  # normalized_company -> count in batch
    employer_posting_ids: dict[str, list[str]]  # normalized_company -> supporting posting_ids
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
            raise ValueError(
                f"Invalid quartile order: {self.p25} <= {self.median} <= {self.p75}"
            )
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
        expected_pct = (
            round((self.disclosed_count / self.total_postings) * 100, 1)
            if self.total_postings
            else 0.0
        )
        if abs(self.disclosure_pct - expected_pct) > 0.2:
            raise ValueError(
                f"disclosure_pct ({self.disclosure_pct}) mismatches computed ({expected_pct})"
            )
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
            raise ValueError(
                "supporting_posting_count cannot be less than cited evidence references"
            )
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
            raise ValueError(
                "compensation.total_postings must equal brief.total_postings"
            )
        for skill in self.top_skills:
            if skill.posting_count > self.total_postings:
                raise ValueError(
                    f"Skill '{skill.skill}' count exceeds total_postings"
                )
        for emp in self.top_employers:
            if emp.posting_count > self.total_postings:
                raise ValueError(
                    f"Employer '{emp.employer}' count exceeds total_postings"
                )
        for ins in self.insights:
            if ins.supporting_posting_count > self.total_postings:
                raise ValueError(
                    "Insight supporting_posting_count exceeds total_postings"
                )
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
