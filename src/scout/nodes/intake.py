
"""Extract structured hiring intent from a raw user request."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from scout.config import get_llm
from scout.state import ParsedIntent, ScoutState


INTAKE_SYSTEM_PROMPT = """
You are the intake component of a Talent Market Scout Agent.

Your task is to convert a user's raw hiring request into a structured
hiring intent.

Extract these fields carefully:

- role: The job title or role being recruited for.
- location: The requested geographic location.
- seniority: Explicit seniority, if provided.
- work_mode: Remote, hybrid, onsite, or unknown.
- employment_type: Full-time, part-time, contract, internship, or unknown.
- target_currency: Currency for compensation reporting, if identifiable.
- is_ambiguous: Whether the request lacks enough specificity for reliable
  talent-market research.
- ambiguity_reason: Brief explanation if the request is ambiguous.
- clarifying_questions: Up to three concise questions that would resolve
  important ambiguities.

Important rules:

1. Do not invent missing hiring requirements.
2. Use "unknown" for fields that cannot be determined, where supported
   by the schema.
3. A specific role and location should generally be considered clear.
   Example: "Data Analyst, Bangalore".
4. Generic titles such as "Engineer" may be ambiguous because they do
   not identify the engineering discipline.
5. Broad geographic descriptions such as "Texas" may require clarification
   about the relevant city or hiring region.
6. Do not ask about every missing optional field. Ask only questions
   that materially affect the search.
7. If the request is sufficiently clear, set is_ambiguous to false
   and return an empty clarifying_questions list.
8. Return only information supported by the user's request.
"""


def intake_node(state: ScoutState) -> dict:
    """
    Parse the user's raw hiring request into a ParsedIntent object.

    Returns:
        State update containing parsed_intent.
    """
    raw_request = state.get("raw_request", "").strip()

    if not raw_request:
        raise ValueError("raw_request cannot be empty.")

    llm = get_llm()

    structured_llm = llm.with_structured_output(ParsedIntent).with_retry(
        stop_after_attempt=3
    )

    result = structured_llm.invoke(
        [
            SystemMessage(content=INTAKE_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Extract the hiring requirements from this request:\n\n"
                f"{raw_request}"
            ),
        ]
    )

    # Defensive validation in case a provider returns an unexpected object.
    if isinstance(result, ParsedIntent):
        parsed_intent = result
    else:
        try:
            parsed_intent = ParsedIntent.model_validate(result)
        except ValidationError as exc:
            raise ValueError(
                "The LLM returned an invalid ParsedIntent response."
            ) from exc

    return {
        "parsed_intent": parsed_intent,
        "messages": [
            HumanMessage(content=f"Parsed hiring request: {raw_request}")
        ],
    }
