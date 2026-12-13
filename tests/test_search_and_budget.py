
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from scout.nodes import fetcher
from scout.config import MAX_HTTP_REQUESTS
from scout.state import SearchPlan


def make_state(used=0):
    return {
        "raw_request": "Data Analyst, Bangalore",
        "http_requests_used": used,
        "raw_postings": [],
        "api_error": None,
    }


def make_tool_call(call_id):
    return {
        "name": "search_jobs",
        "args": {
            "what": "Data Analyst",
            "where": "Bangalore",
        },
        "id": call_id,
        "type": "tool_call",
    }


def mock_fetch_llm(monkeypatch, tool_calls):
    response = AIMessage(
        content="Searching job listings.",
        tool_calls=tool_calls,
    )

    bound_llm = MagicMock()
    bound_llm.invoke.return_value = response

    llm = MagicMock()
    llm.bind_tools.return_value = bound_llm

    monkeypatch.setattr(fetcher, "get_llm", lambda: llm)
    return llm, bound_llm


def test_fetcher_binds_search_jobs_tool(monkeypatch):
    llm, bound = mock_fetch_llm(monkeypatch, [])

    fetcher.fetch_agent_node(make_state())

    llm.bind_tools.assert_called_once()
    bound.invoke.assert_called_once()


def test_fetcher_returns_ai_message(monkeypatch):
    mock_fetch_llm(monkeypatch, [make_tool_call("call-1")])

    result = fetcher.fetch_agent_node(make_state())

    assert isinstance(result["messages"][-1], AIMessage)


def test_fetcher_limits_tool_calls_to_remaining_budget(monkeypatch):
    calls = [
        make_tool_call(f"call-{index}")
        for index in range(MAX_HTTP_REQUESTS + 3)
    ]
    mock_fetch_llm(monkeypatch, calls)

    result = fetcher.fetch_agent_node(make_state(used=0))

    returned_calls = result["messages"][-1].tool_calls

    assert len(returned_calls) <= MAX_HTTP_REQUESTS


def test_fetcher_does_not_schedule_calls_when_budget_is_exhausted(monkeypatch):
    calls = [make_tool_call("call-1")]
    mock_fetch_llm(monkeypatch, calls)

    result = fetcher.fetch_agent_node(
        make_state(used=MAX_HTTP_REQUESTS)
    )

    assert result["messages"][-1].tool_calls == []


def test_fetcher_respects_partially_used_budget(monkeypatch):
    used = MAX_HTTP_REQUESTS - 2
    calls = [
        make_tool_call(f"call-{index}")
        for index in range(5)
    ]
    mock_fetch_llm(monkeypatch, calls)

    result = fetcher.fetch_agent_node(make_state(used=used))

    assert len(result["messages"][-1].tool_calls) <= 2


def test_fetcher_does_not_return_negative_budget(monkeypatch):
    mock_fetch_llm(
        monkeypatch,
        [make_tool_call("call-1")],
    )

    result = fetcher.fetch_agent_node(
        make_state(used=MAX_HTTP_REQUESTS + 5)
    )

    assert result["messages"][-1].tool_calls == []
