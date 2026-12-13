
"""LangGraph orchestration for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

try:
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError:  # Compatibility with older LangGraph releases.
    from langgraph.checkpoint.memory import MemorySaver as InMemorySaver

from langgraph.types import Send

from scout.config import MAX_CONCURRENCY, MAX_HTTP_REQUESTS
from scout.state import ScoutState
from scout.tools.adzuna import search_jobs

from scout.nodes.intake import intake_node
from scout.nodes.validate_request import (
    validate_request_node,
    route_after_validation,
)
from scout.nodes.clarify import clarify_node
from scout.nodes.planner import plan_search_node, approve_plan_node
from scout.nodes.fetcher import fetch_agent_node
from scout.nodes.normalizer import normalize_filter_dedupe_node
from scout.nodes.evidence_gate import (
    validate_evidence_node,
    route_after_evidence,
    empty_evidence_node,
)
from scout.nodes.analyzer import fan_out_batches, analyze_batch_node
from scout.nodes.aggregator import aggregate_evidence_node
from scout.nodes.brief_generator import generate_brief_node

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Search tool result collection
# ---------------------------------------------------------------------

def _decode_tool_content(content: Any) -> dict[str, Any] | None:
    """Convert a ToolMessage content value into a result dictionary."""

    if isinstance(content, dict):
        return content

    if isinstance(content, list):
        text_parts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        content = "\n".join(text_parts)

    if not isinstance(content, str):
        return None

    try:
        decoded = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Could not decode Adzuna tool response.")
        return None

    return decoded if isinstance(decoded, dict) else None


def collect_search_results_node(state: ScoutState) -> dict:
    """
    Collect only the ToolMessages produced by the latest tool-call cycle.

    The normalizer consumes raw_postings, so this node bridges the
    LangChain tool-message contract and the ScoutState data contract.
    """

    messages = state.get("messages", [])

    # Find the most recent assistant message that dispatched tools.
    last_tool_call_index = None

    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]

        if isinstance(message, AIMessage) and message.tool_calls:
            last_tool_call_index = index
            break

    if last_tool_call_index is None:
        return {}

    new_postings: list[dict[str, Any]] = []
    requests_used = state.get("http_requests_used", 0)
    errors: list[str] = []
    budget_exhausted = False

    for message in messages[last_tool_call_index + 1:]:
        if not isinstance(message, ToolMessage):
            continue

        payload = _decode_tool_content(message.content)

        if payload is None:
            errors.append("An Adzuna tool response could not be decoded.")
            continue

        postings = payload.get("postings", [])

        if isinstance(postings, list):
            new_postings.extend(
                item for item in postings if isinstance(item, dict)
            )

        try:
            requests_used = max(
                requests_used,
                int(payload.get("http_requests_used", requests_used)),
            )
        except (TypeError, ValueError):
            pass

        if payload.get("status") == "budget_exhausted":
            budget_exhausted = True

        if payload.get("status") == "error":
            error = payload.get("error")
            if error:
                errors.append(str(error))

    updates: dict[str, Any] = {
        "raw_postings": state.get("raw_postings", []) + new_postings,
        "http_requests_used": requests_used,
    }

    if errors:
        updates["api_error"] = "; ".join(errors)

    if budget_exhausted or requests_used >= MAX_HTTP_REQUESTS:
        updates["search_exhausted"] = True

    return updates


def route_after_fetch(state: ScoutState) -> str:
    """Continue the tool loop when the latest assistant message has tool calls."""

    messages = state.get("messages", [])

    if not messages:
        return "normalize"

    last_message = messages[-1]

    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"

    return "normalize"


# ---------------------------------------------------------------------
# Search broadening
# ---------------------------------------------------------------------

def broaden_search_node(state: ScoutState) -> dict:
    """Advance the deterministic search broadening ladder."""

    current_attempt = int(state.get("broadening_attempt", 0))

    if current_attempt >= 2:
        return {
            "search_exhausted": True,
            "assumptions": [
                "The configured search broadening ladder has been exhausted."
            ],
        }

    next_attempt = current_attempt + 1

    return {
        "broadening_attempt": next_attempt,
        "search_exhausted": False,
        "api_error": None,
        "assumptions": [
            f"Search broadening attempt {next_attempt} started."
        ],
    }


def route_into_analysis(state: ScoutState) -> str | list[Send]:
    """
    Route evidence to retry, empty fallback, or parallel analysis.

    If the HTTP budget is exhausted, do not start another search attempt.
    """

    posting_count = len(state.get("deduped_postings", []))
    budget_used = int(state.get("http_requests_used", 0))

    if budget_used >= MAX_HTTP_REQUESTS or state.get("search_exhausted"):
        if posting_count == 0:
            return "empty_evidence"
        return fan_out_batches(state)

    route = route_after_evidence(state)

    if route == "retry_search":
        return "retry_search"

    if route == "empty_evidence":
        return "empty_evidence"

    return fan_out_batches(state)


# ---------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------

def build_graph(checkpointer=None):
    """Build and compile the complete Talent Market Scout graph."""

    workflow = StateGraph(ScoutState)

    # Core workflow nodes.
    workflow.add_node("intake_node", intake_node)
    workflow.add_node("validate_request_node", validate_request_node)
    workflow.add_node("clarify_node", clarify_node)
    workflow.add_node("plan_search_node", plan_search_node)
    workflow.add_node("approve_plan_node", approve_plan_node)

    workflow.add_node("fetch_agent_node", fetch_agent_node)
    workflow.add_node(
        "adzuna_tools",
        ToolNode([search_jobs]),
    )
    workflow.add_node(
        "collect_search_results_node",
        collect_search_results_node,
    )

    workflow.add_node(
        "normalize_filter_dedupe_node",
        normalize_filter_dedupe_node,
    )
    workflow.add_node(
        "validate_evidence_node",
        validate_evidence_node,
    )
    workflow.add_node(
        "broaden_search_node",
        broaden_search_node,
    )
    workflow.add_node(
        "empty_evidence_node",
        empty_evidence_node,
    )

    # Map-reduce analysis.
    workflow.add_node("analyze_batch_node", analyze_batch_node)
    workflow.add_node(
        "aggregate_evidence_node",
        aggregate_evidence_node,
    )
    workflow.add_node(
        "generate_brief_node",
        generate_brief_node,
    )

    # Entry.
    workflow.add_edge(START, "intake_node")
    workflow.add_edge("intake_node", "validate_request_node")

    # Clarification HITL loop.
    workflow.add_conditional_edges(
        "validate_request_node",
        route_after_validation,
        {
            "clarify_node": "clarify_node",
            "plan_search_node": "plan_search_node",
        },
    )
    workflow.add_edge("clarify_node", "validate_request_node")

    # Planning and optional approval.
    workflow.add_edge("plan_search_node", "approve_plan_node")
    workflow.add_edge("approve_plan_node", "fetch_agent_node")

    # Agent/tool execution loop.
    workflow.add_conditional_edges(
        "fetch_agent_node",
        route_after_fetch,
        {
            "tools": "adzuna_tools",
            "normalize": "normalize_filter_dedupe_node",
        },
    )

    workflow.add_edge(
        "adzuna_tools",
        "collect_search_results_node",
    )
    workflow.add_edge(
        "collect_search_results_node",
        "fetch_agent_node",
    )

    # Normalize and validate collected evidence.
    workflow.add_edge(
        "normalize_filter_dedupe_node",
        "validate_evidence_node",
    )

    # Retry, empty fallback, or Send-based map-reduce.
    workflow.add_conditional_edges(
        "validate_evidence_node",
        route_into_analysis,
        {
            "retry_search": "broaden_search_node",
            "empty_evidence": "empty_evidence_node",
        },
    )

    workflow.add_edge("broaden_search_node", "plan_search_node")

    # Parallel workers converge at the deterministic aggregator.
    workflow.add_edge(
        "analyze_batch_node",
        "aggregate_evidence_node",
    )

    workflow.add_edge(
        "aggregate_evidence_node",
        "generate_brief_node",
    )
    workflow.add_edge(
        "empty_evidence_node",
        "generate_brief_node",
    )

    workflow.add_edge("generate_brief_node", END)

    if checkpointer is None:
        checkpointer = InMemorySaver()

    return workflow.compile(checkpointer=checkpointer)


# Compiled application used by the CLI and Streamlit interface.
graph = build_graph()
app = graph


def run_scout(
    request: str,
    *,
    thread_id: str,
    resume: Any = None,
) -> dict[str, Any]:
    """
    Run or resume a Scout workflow.

    Use the same thread_id when resuming an interrupt. Use a new thread_id
    for an independent research request.
    """

    if not thread_id.strip():
        raise ValueError("thread_id must be a non-empty string.")

    config = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": MAX_CONCURRENCY,
    }

    if resume is not None:
        from langgraph.types import Command

        result = graph.invoke(
            Command(resume=resume),
            config=config,
        )
    else:
        initial_state: ScoutState = {
            "thread_id": thread_id,
            "raw_request": request,
            "messages": [],
            "parsed_intent": None,
            "pending_questions": [],
            "clarification_rounds": 0,
            "clarification_qa": [],
            "search_plan": None,
            "broadening_attempt": 0,
            "search_exhausted": False,
            "http_requests_used": 0,
            "api_error": None,
            "raw_postings": [],
            "deduped_postings": [],
            "batch_results": [],
            "aggregated_facts": None,
            "market_brief": None,
            "assumptions": [],
        }

        result = graph.invoke(
            initial_state,
            config=config,
        )

    return result
