
"""LLM-driven job-search controller with a pre-dispatch budget guard."""

from __future__ import annotations

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.messages import BaseMessage

from scout.config import MAX_HTTP_REQUESTS, get_llm
from scout.state import ScoutState
from scout.tools.adzuna import search_jobs


FETCHER_SYSTEM_PROMPT = """
You are the job-search controller for a Talent Market Scout Agent.

You have access to the search_jobs tool. Use it to retrieve job postings
matching the approved search plan.

Search strategy:
1. Use the exact role and location variants from the search plan.
2. Search only within the supplied country code and recency window.
3. Prefer separate targeted searches over unrelated broad searches.
4. Do not invent job postings, employers, URLs, or salary information.
5. Do not repeat an identical search request.
6. Use the tool only when it can retrieve relevant job-posting evidence.
7. Respect the search plan's target posting count.
8. If the available tool budget is insufficient, prioritize the most
   relevant title and location combinations.

After tool results are returned, determine whether another search is useful.
Do not claim that the market has been comprehensively searched unless
the available evidence supports that conclusion.
"""


def _build_messages(state: ScoutState) -> list[BaseMessage]:
    """Build the controller conversation from the current graph state."""
    plan = state.get("search_plan")

    if plan is None:
        raise ValueError("search_plan is required before fetching postings.")

    messages: list[BaseMessage] = [
        SystemMessage(content=FETCHER_SYSTEM_PROMPT)
    ]

    # Preserve previous tool interactions and controller messages.
    messages.extend(state.get("messages", []))

    messages.append(
        HumanMessage(
            content=(
                "Execute the following search plan using search_jobs:\n\n"
                f"{plan.model_dump_json(indent=2)}\n\n"
                "Use only the remaining available search budget."
            )
        )
    )

    return messages


def fetch_agent_node(state: ScoutState) -> dict:
    """
    Invoke the LLM with search_jobs and cap tool calls before ToolNode.

    The HTTP budget is a dispatch-level guard. The search_jobs tool itself
    must enforce the hard budget for every actual HTTP request, including
    pagination and retries.
    """
    used = max(0, state.get("http_requests_used", 0))
    remaining = max(0, MAX_HTTP_REQUESTS - used)

    if remaining == 0:
        return {
            "messages": [
                AIMessage(
                    content=(
                        "HTTP search budget exhausted. No additional "
                        "search tool calls will be dispatched."
                    )
                )
            ],
            "search_exhausted": True,
        }

    llm = get_llm()
    tool_enabled_llm = llm.bind_tools([search_jobs])

    response = tool_enabled_llm.invoke(_build_messages(state))

    if not isinstance(response, AIMessage):
        raise TypeError(
            "The tool-enabled chat model must return an AIMessage."
        )

    tool_calls = response.tool_calls

    if not tool_calls:
        return {"messages": [response]}

    # Cap the number of calls passed to LangGraph's ToolNode.
    allowed_tool_calls = tool_calls[:remaining]

    if len(allowed_tool_calls) < len(tool_calls):
        response = response.model_copy(
            update={"tool_calls": allowed_tool_calls}
        )

    return {"messages": [response]}
