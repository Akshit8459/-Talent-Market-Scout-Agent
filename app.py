
"""Streamlit UI for Talent Market Scout."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import streamlit as st

from scout.graph import run_scout
from scout.utils.renderer import (
    render_brief_json,
    render_brief_markdown,
)


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(
    page_title="Talent Market Scout",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 Talent Market Scout")
st.caption(
    "Evidence-backed talent market research powered by LangGraph, "
    "Adzuna, and structured LLM analysis."
)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "graph_result" not in st.session_state:
    st.session_state.graph_result = None

if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None

if "request_text" not in st.session_state:
    st.session_state.request_text = ""


def get_interrupt_value(item):
    value = getattr(item, "value", item)
    return value if isinstance(value, dict) else {}


def start_run(request: str):
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.request_text = request
    st.session_state.pending_interrupt = None

    st.session_state.graph_result = run_scout(
        request,
        thread_id=st.session_state.thread_id,
    )

    interrupts = st.session_state.graph_result.get("__interrupt__", [])
    st.session_state.pending_interrupt = (
        get_interrupt_value(interrupts[0]) if interrupts else None
    )


def resume_run(payload):
    st.session_state.graph_result = run_scout(
        "",
        thread_id=st.session_state.thread_id,
        resume=payload,
    )

    interrupts = st.session_state.graph_result.get("__interrupt__", [])
    st.session_state.pending_interrupt = (
        get_interrupt_value(interrupts[0]) if interrupts else None
    )


with st.form("research_request"):
    request = st.text_input(
        "Hiring request",
        value=st.session_state.request_text,
        placeholder="Data Analyst, Bangalore",
    )
    submitted = st.form_submit_button(
        "Run market research",
        type="primary",
    )

if submitted:
    if not request.strip():
        st.error("Enter a hiring request first.")
    else:
        with st.spinner("Researching the talent market..."):
            start_run(request.strip())
        st.rerun()


pending = st.session_state.pending_interrupt

if pending:
    interrupt_type = pending.get("type")

    if interrupt_type == "clarification":
        st.subheader("Clarification required")
        questions = pending.get("questions", [])

        with st.form("clarification_form"):
            answers = {}
            for index, question in enumerate(questions):
                answers[question] = st.text_input(
                    question,
                    key=f"clarification_{index}",
                )

            submitted_answers = st.form_submit_button("Submit answers")

        if submitted_answers:
            payload = {
                "answers": {
                    question: answer
                    for question, answer in answers.items()
                    if answer.strip()
                }
            }

            with st.spinner("Resuming research..."):
                resume_run(payload)
            st.rerun()

    elif interrupt_type == "plan_approval":
        st.subheader("Search plan approval")
        st.json(pending.get("plan", {}))

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Approve plan", type="primary"):
                with st.spinner("Continuing search..."):
                    resume_run({"approved": True})
                st.rerun()

        with col2:
            if st.button("Reject plan"):
                st.warning(
                    "The search plan was rejected. Start a new request "
                    "to create another research run."
                )


result = st.session_state.graph_result

if result and not result.get("__interrupt__"):
    brief = result.get("market_brief")

    if brief is not None:
        st.divider()
        st.header("Market brief")

        col1, col2, col3 = st.columns(3)
        col1.metric("Relevant postings", brief.total_postings)
        col2.metric("Recent postings (7 days)", brief.recent_postings_7d)
        col3.metric("Hiring outlook", brief.hiring_outlook)

        st.write(brief.summary)
        st.caption(brief.hiring_outlook_reason)

        left, right = st.columns(2)

        with left:
            st.subheader("Top employers")
            if brief.top_employers:
                st.dataframe(
                    [
                        {
                            "Employer": item.employer,
                            "Postings": item.posting_count,
                        }
                        for item in brief.top_employers
                    ],
                    use_container_width=True,
                )
            else:
                st.info("No employer demand could be estimated.")

        with right:
            st.subheader("Top skills")
            if brief.top_skills:
                st.dataframe(
                    [
                        {
                            "Skill": item.skill,
                            "Postings": item.posting_count,
                            "Frequency": f"{item.frequency_pct:.1f}%",
                        }
                        for item in brief.top_skills
                    ],
                    use_container_width=True,
                )
            else:
                st.info("No posting-level skill evidence was available.")

        st.subheader("Compensation")
        compensation = brief.compensation

        st.write(f"Currency: **{compensation.currency}**")
        st.write(f"Salary disclosure: **{compensation.disclosure_pct:.1f}%**")
        st.write(compensation.methodology_note)

        if compensation.min_salary_distribution:
            st.write("Advertised salary minimums")
            st.json(
                compensation.min_salary_distribution.model_dump()
            )

        if compensation.max_salary_distribution:
            st.write("Advertised salary maximums")
            st.json(
                compensation.max_salary_distribution.model_dump()
            )

        st.subheader("Evidence-backed insights")
        for insight in brief.insights:
            with st.expander(insight.claim):
                st.write(f"Confidence: {insight.confidence}")
                st.write(f"Supporting postings: {insight.supporting_posting_count}")
                if insight.caveat:
                    st.caption(insight.caveat)
                for reference in insight.evidence:
                    st.markdown(
                        f"- [{reference.posting_id}]({reference.url}) "
                        f"— {reference.source}"
                    )

        st.subheader("Recommendations")
        st.write(
            f"**Suggested title:** "
            f"{brief.recommendations.suggested_job_title}"
        )
        st.write(brief.recommendations.rationale)
        if brief.recommendations.recommended_skills:
            st.write(
                ", ".join(brief.recommendations.recommended_skills)
            )

        st.subheader("Run notes and limitations")
        st.json(brief.run_notes.model_dump(mode="json"))

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        json_content = render_brief_json(brief)
        markdown_content = render_brief_markdown(brief)

        json_path = OUTPUT_DIR / "brief.json"
        markdown_path = OUTPUT_DIR / "brief.md"

        json_path.write_text(json_content, encoding="utf-8")
        markdown_path.write_text(markdown_content, encoding="utf-8")

        st.download_button(
            "Download JSON brief",
            data=json_content,
            file_name="brief.json",
            mime="application/json",
        )
        st.download_button(
            "Download Markdown brief",
            data=markdown_content,
            file_name="brief.md",
            mime="text/markdown",
        )

        with st.expander("Full structured brief"):
            st.json(brief.model_dump(mode="json"))
