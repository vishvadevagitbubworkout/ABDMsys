"""Small LangGraph workflow for the hackathon prototype."""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents.mcp_retrieval_agent import (
    RetrievalAgentError,
    retrieve_with_mcp_agent,
)
from services.clinical_summarizer import (
    MODEL,
    ClinicalSummaryError,
    summarize_patient_records,
)
from services.summary_guardrail import verify_timeline
from services.reconciliation import reconcile_patient_records


MAX_SUMMARY_ATTEMPTS = 2


class HealthWorkflowState(TypedDict, total=False):
    patient_id: str
    retrieval_result: dict
    reconciled_result: dict
    timeline: list
    verification: dict
    verification_feedback: list
    summary_attempt: int
    status: str
    error: str


def _retrieve(state: HealthWorkflowState) -> dict:
    try:
        result = retrieve_with_mcp_agent(state["patient_id"])
        return {"retrieval_result": result, "status": "retrieved"}
    except RetrievalAgentError as error:
        return {"status": "failed", "error": str(error)}


def _reconcile(state: HealthWorkflowState) -> dict:
    reconciled = reconcile_patient_records(state["retrieval_result"])
    return {"reconciled_result": reconciled, "status": "reconciled"}


def _summarize(state: HealthWorkflowState) -> dict:
    attempt = state.get("summary_attempt", 0) + 1
    try:
        timeline = summarize_patient_records(
            state["patient_id"],
            state["reconciled_result"],
            MODEL,
            verification_feedback=state.get("verification_feedback"),
        )
        return {
            "timeline": timeline,
            "summary_attempt": attempt,
            "status": "summary_generated",
        }
    except ClinicalSummaryError as error:
        return {
            "summary_attempt": attempt,
            "status": "summary_error",
            "error": str(error),
        }


def _verify(state: HealthWorkflowState) -> dict:
    result = verify_timeline(
        state.get("timeline", []),
        state["retrieval_result"],
    )
    return {
        "verification": result,
        "verification_feedback": result.get("issues", []),
        "status": "verified" if result.get("verified") else "verification_failed",
    }


def _after_retrieval(state: HealthWorkflowState) -> str:
    return "summarize" if state.get("status") == "retrieved" else "failed"


def _after_summary(state: HealthWorkflowState) -> str:
    if state.get("status") == "summary_generated":
        return "verify"
    if state.get("summary_attempt", 0) < MAX_SUMMARY_ATTEMPTS:
        return "summarize"
    return "failed"


def _after_verification(state: HealthWorkflowState) -> str:
    if state.get("verification", {}).get("verified"):
        return "done"
    if state.get("summary_attempt", 0) < MAX_SUMMARY_ATTEMPTS:
        return "summarize"
    return "failed"


def _build_graph():
    graph = StateGraph(HealthWorkflowState)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("reconcile", _reconcile)
    graph.add_node("summarize", _summarize)
    graph.add_node("verify", _verify)
    graph.add_node("done", lambda state: {"status": "completed"})
    graph.add_node("failed", lambda state: {"status": "failed"})
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        _after_retrieval,
        {"summarize": "reconcile", "failed": "failed"},
    )
    graph.add_edge("reconcile", "summarize")
    graph.add_conditional_edges(
        "summarize",
        _after_summary,
        {"verify": "verify", "summarize": "summarize", "failed": "failed"},
    )
    graph.add_conditional_edges(
        "verify",
        _after_verification,
        {"summarize": "summarize", "done": "done", "failed": "failed"},
    )
    graph.add_edge("done", END)
    graph.add_edge("failed", END)
    return graph.compile()


WORKFLOW = _build_graph()


def run_health_workflow(patient_id: str) -> dict:
    """Run retrieval, local summary generation and independent verification."""
    result = WORKFLOW.invoke(
        {
            "patient_id": patient_id,
            "summary_attempt": 0,
            "verification_feedback": [],
        }
    )
    if result.get("status") != "completed":
        reason = result.get("error") or "Summary did not pass evidence verification"
        raise RuntimeError(reason)
    return result
