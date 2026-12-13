
"""Search-plan generation and optional human approval."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout.config import ENABLE_PLAN_APPROVAL, get_llm
from scout.state import ParsedIntent, ScoutState, SearchPlan


PLANNER_SYSTEM_PROMPT = """
You are a talent-market research search planner.

Create a focused Adzuna search plan from the supplied hiring requirements.

Return a SearchPlan containing:
- title_variants: up to five realistic job-title search variants.
- location_query: a practical location string for the job search.
- country_code: the two-letter Adzuna country code.
- days_back: the requested recency window.
- target_postings: desired number of postings.
- broadening_rationale: a short explanation of the search strategy.

Rules:
1. Do not change the user's intended profession.
2. Prefer close title synonyms over unrelated roles.
3. Use the appropriate Adzuna country code:
   India=in, United States=us, United Kingdom=gb,
   Canada=ca, Australia=au, Germany=de, France=fr.
4. If the country cannot be identified confidently, use the location context
   and choose the most defensible country code. Do not invent a city.
5. Keep the initial search focused. The application will broaden it
   deterministically if evidence is insufficient.
6. Use 30 days for the initial recency window.
7. Aim for 100 postings unless the request specifies otherwise.
"""


# Deterministic fallback variants for common role families.
ROLE_VARIANTS = {
    "software engineer": [
        "Software Engineer",
        "Software Developer",
        "Backend Engineer",
        "Full Stack Engineer",
        "Application Developer",
    ],
    "data analyst": [
        "Data Analyst",
        "Business Data Analyst",
        "Reporting Analyst",
        "Business Intelligence Analyst",
        "Analytics Analyst",
    ],
    "data engineer": [
        "Data Engineer",
        "ETL Developer",
        "Analytics Engineer",
        "Big Data Engineer",
        "Data Platform Engineer",
    ],
    "backend engineer": [
        "Backend Engineer",
        "Backend Developer",
        "Software Engineer Backend",
        "API Developer",
        "Server Side Developer",
    ],
}


def _normalize(value: str) -> str:
    return " ".join(value.lower().strip().split())


def _country_from_location(location: str) -> str | None:
    """Infer common Adzuna country codes from an explicit location."""
    value = _normalize(location)

    mappings = {
        "india": "in",
        "bangalore": "in",
        "bengaluru": "in",
        "mumbai": "in",
        "delhi": "in",
        "hyderabad": "in",
        "pune": "in",
        "chennai": "in",
        "united states": "us",
        "usa": "us",
        "us": "us",
        "texas": "us",
        "california": "us",
        "new york": "us",
        "united kingdom": "gb",
        "uk": "gb",
        "london": "gb",
        "canada": "ca",
        "australia": "au",
        "germany": "de",
        "france": "fr",
        "netherlands": "nl",
        "ireland": "ie",
    }

    for place, code in mappings.items():
        if value == place or value.endswith(f", {place}"):
            return code

    return None


def _title_variants(role: str, attempt: int) -> list[str]:
    """Build deterministic title variants for each broadening attempt."""
    normalized = _normalize(role)

    base = ROLE_VARIANTS.get(
        normalized,
        [
            role,
            f"{role} Specialist",
            f"{role} Associate",
        ],
    )

    if attempt == 0:
        return base[:5]

    if attempt == 1:
        expanded = base + [
            f"Senior {role}",
            f"Junior {role}",
        ]
        return list(dict.fromkeys(expanded))[:5]

    # Attempt 2 focuses on core role keywords and adjacent domain wording.
    core = base[:2] + [
        f"{role} Specialist",
        f"{role} Consultant",
        f"{role} Professional",
    ]
    return list(dict.fromkeys(core))[:5]


def _location_for_attempt(location: str, attempt: int) -> str:
    """Broaden location scope without silently changing countries."""
    if attempt == 0:
        return location

    if attempt == 1:
        # For a city, allow the wider metro area.
        return f"{location} metropolitan area"

    # For the final attempt, search the wider stated state/region.
    return f"{location} and surrounding region"


def _days_for_attempt(attempt: int) -> int:
    return {0: 30, 1: 60, 2: 90}[attempt]


def plan_search_node(state: ScoutState) -> dict:
    """Generate a search plan and apply the deterministic broadening ladder."""
    intent: ParsedIntent | None = state.get("parsed_intent")

    if intent is None:
        raise ValueError("parsed_intent is required before planning a search.")

    attempt = state.get("broadening_attempt", 0)
    attempt = max(0, min(int(attempt), 2))

    llm = get_llm()
    structured_llm = llm.with_structured_output(SearchPlan).with_retry(
        stop_after_attempt=3
    )

    model_plan = structured_llm.invoke(
        [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Role: {intent.role}\n"
                    f"Location: {intent.location}\n"
                    f"Seniority: {intent.seniority or 'Not specified'}\n"
                    f"Work mode: {intent.work_mode}\n"
                    f"Employment type: {intent.employment_type}\n"
                    f"Target currency: {intent.target_currency}\n"
                    f"Broadening attempt: {attempt}"
                )
            ),
        ]
    )

    if not isinstance(model_plan, SearchPlan):
        model_plan = SearchPlan.model_validate(model_plan)

    country_code = (
        _country_from_location(intent.location)
        or model_plan.country_code.lower()
    )

    # The ladder owns these parameters; the model cannot override them.
    plan = model_plan.model_copy(
        update={
            "title_variants": _title_variants(intent.role, attempt),
            "location_query": _location_for_attempt(intent.location, attempt),
            "country_code": country_code,
            "days_back": _days_for_attempt(attempt),
            "broadening_rationale": (
                f"Deterministic broadening attempt {attempt}: "
                f"title variants expanded according to the configured ladder; "
                f"location scope and recency window adjusted."
            ),
        }
    )

    assumptions: list[str] = []

    if _country_from_location(intent.location) is None:
        assumptions.append(
            f"Country code '{country_code}' was retained from the model-generated "
            "search plan because the location did not match a configured mapping."
        )

    return {
        "search_plan": plan,
        "assumptions": assumptions,
    }


def approve_plan_node(state: ScoutState) -> dict:
    """
    Optional human approval/edit step.

    Enable with ENABLE_PLAN_APPROVAL=true.
    Resume payload may be:
      - {"approved": true}
      - {"approved": false}
      - {"approved": true, "edits": {"days_back": 60, ...}}
      - a direct SearchPlan-compatible dictionary
    """
    if not ENABLE_PLAN_APPROVAL:
        return {}

    plan = state.get("search_plan")
    if plan is None:
        raise ValueError("search_plan is required before plan approval.")

    # Pause for review. No external work is performed before the interrupt.
    resume_value: Any = interrupt(
        {
            "type": "plan_approval",
            "plan": plan.model_dump(mode="json"),
            "instructions": (
                "Approve this search plan or provide edits to its fields."
            ),
        }
    )

    if resume_value is None:
        return {}

    if isinstance(resume_value, bool):
        if not resume_value:
            raise ValueError("Search plan was not approved.")
        return {}

    if not isinstance(resume_value, dict):
        raise ValueError("Plan approval must be a boolean or dictionary.")

    approved = resume_value.get("approved", True)
    if approved is False:
        raise ValueError("Search plan was not approved.")

    edits = resume_value.get("edits", resume_value)

    if not isinstance(edits, dict):
        raise ValueError("Plan edits must be provided as a dictionary.")

    # Do not pass the approval control field into the Pydantic model.
    edits = {
        key: value
        for key, value in edits.items()
        if key != "approved"
    }

    updated_plan = plan.model_copy(update=edits)
    # Revalidate edited values, including country code, bounds and title count.
    updated_plan = SearchPlan.model_validate(updated_plan.model_dump())

    return {
        "search_plan": updated_plan,
        "assumptions": ["Search plan was reviewed and approved by a human."],
    }
