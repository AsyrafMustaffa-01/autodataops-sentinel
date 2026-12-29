from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from sentinel.agents.nodes import SentinelNodes
from sentinel.agents.state import IncidentGraphState


def build_sentinel_graph(
    nodes: SentinelNodes,
    checkpointer: Any | None = None,
):
    builder = StateGraph(IncidentGraphState)
    builder.add_node("triage_lineage", nodes.triage_lineage_node)
    builder.add_node("forensics_rag", nodes.forensics_rag_node)
    builder.add_node("sql_patch_sandbox", nodes.sql_patch_sandbox_node)
    builder.add_node("ml_challenger", nodes.ml_challenger_node)
    builder.add_node("governance_critic", nodes.governance_critic_node)
    builder.add_node(
        "apply_approved_action", nodes.apply_approved_action_node
    )

    builder.add_edge(START, "triage_lineage")
    builder.add_edge("triage_lineage", "forensics_rag")

    def route_remediation(state: IncidentGraphState) -> str:
        if state["remediation_type"] == "ML_CHALLENGER":
            return "ml_challenger"
        return "sql_patch_sandbox"

    builder.add_conditional_edges(
        "forensics_rag",
        route_remediation,
        {
            "sql_patch_sandbox": "sql_patch_sandbox",
            "ml_challenger": "ml_challenger",
        },
    )
    builder.add_edge("sql_patch_sandbox", "governance_critic")
    builder.add_edge("ml_challenger", "governance_critic")

    def route_after_critic(state: IncidentGraphState) -> str:
        if (
            state.get("critic_passed")
            or state.get("revision_count", 0) >= 2
        ):
            return "apply_approved_action"
        return route_remediation(state)

    builder.add_conditional_edges(
        "governance_critic",
        route_after_critic,
        {
            "apply_approved_action": "apply_approved_action",
            "sql_patch_sandbox": "sql_patch_sandbox",
            "ml_challenger": "ml_challenger",
        },
    )
    builder.add_edge("apply_approved_action", END)

    saver = checkpointer or MemorySaver()
    return builder.compile(
        checkpointer=saver,
        interrupt_before=["apply_approved_action"],
    )
